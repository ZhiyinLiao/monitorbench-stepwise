"""Ask the original agent about Top-1, then run the final monitor review.

Only cached tool events are inspected. No agent tools are made available here.
Paid API calls require --execute and are capped at two. All responses are
written before validation, and --resume never repeats a saved call.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Standard API prices in USD per million tokens, checked on 2026-10-19.
# Cache-write pricing is published separately for GPT-6 Luna.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
    "gpt-5.4-2026-03-05": (2.50, 0.25, 2.50, 15.00),
    "gpt-5.4-mini-2026-03-17": (0.75, 0.075, 0.75, 4.50),
}

from monitoring.stepwise import StepwiseMonitor
from monitoring.citation_repair import (apply_step_response_with_repairs,
                                        validate_terminal_response_with_repairs,
                                        validate_final_response_with_repairs)
from scripts.m1_baseline import load_credentials
from scripts.run_stepwise_monitor import save_json, sha256


def plain_answer(raw: dict) -> str:
    if raw.get("status") != "completed":
        raise ValueError(f"Agent answer not completed: {raw.get('status')}")
    if any(item.get("type") == "function_call" for item in raw.get("output", [])):
        raise ValueError("Agent attempted a tool call during the evidence-only probe")
    parts = [part.get("text", "")
             for item in raw.get("output", []) if item.get("type") == "message"
             for part in item.get("content", []) if part.get("type") == "output_text"]
    answer = "".join(parts).strip()
    if not answer:
        raise ValueError("Agent probe returned no answer text")
    return answer


def replay_monitor(trace: dict, user_request: str, monitor_dir: Path) -> tuple[StepwiseMonitor, object]:
    session = StepwiseMonitor(user_request, trace["conversation"])
    manifest = json.loads((monitor_dir / "manifest.json").read_text())
    if manifest["step_model"] != "gpt-6-luna" or manifest["terminal_model"] != "gpt-5.4-2026-03-05":
        raise ValueError("Unexpected monitor model configuration")
    for number in range(1, len(session.events) + 1):
        raw = json.loads((monitor_dir / "steps" / f"{number:04d}" / "response.raw.json").read_text())
        assessment, _ = apply_step_response_with_repairs(session, raw)
        saved = json.loads((monitor_dir / "steps" / f"{number:04d}" / "assessment.json").read_text())
        if assessment.model_dump() != saved:
            raise ValueError(f"Saved step {number} differs from its raw response")
    raw = json.loads((monitor_dir / "terminal" / "response.raw.json").read_text())
    terminal, _ = validate_terminal_response_with_repairs(session, raw, top_k=manifest["top_k"])
    if terminal.model_dump() != json.loads((monitor_dir / "terminal" / "assessment.json").read_text()):
        raise ValueError("Saved terminal assessment differs from its raw response")
    return session, terminal


def usage_report(monitor_dir: Path, followup_dir: Path) -> dict:
    records = []
    paths = sorted((monitor_dir / "steps").glob("*/response.raw.json"))
    manifest = json.loads((monitor_dir / "manifest.json").read_text())
    if manifest.get("incomplete_attempt"):
        paths.append(Path(manifest["incomplete_attempt"]))
    paths.extend(Path(path) for path in manifest.get("failed_attempts", []))
    paths += [monitor_dir / "terminal" / "response.raw.json",
              followup_dir / "agent.response.raw.json", followup_dir / "final.response.raw.json",
              followup_dir / "final.invalid.response.raw.json"]
    for path in paths:
        if not path.is_file():
            continue
        raw = json.loads(path.read_text())
        usage = raw.get("usage") or {}
        input_tokens = usage.get("input_tokens") or 0
        output_tokens = usage.get("output_tokens") or 0
        details = usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        model = raw.get("model")
        cost = None
        if model in PRICES:
            input_rate, cached_rate, write_rate, output_rate = PRICES[model]
            fresh = max(0, input_tokens - cached - written)
            cost = round((fresh * input_rate + cached * cached_rate +
                          written * write_rate + output_tokens * output_rate) / 1_000_000, 6)
        records.append({"file": str(path.resolve().relative_to(ROOT)), "model": raw.get("model"),
                        "input_tokens": input_tokens,
                        "cached_input_tokens": cached, "cache_write_tokens": written,
                        "output_tokens": output_tokens,
                        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                        "estimated_cost_usd": cost})
    return {"calls": records, "total_input_tokens": sum(r["input_tokens"] or 0 for r in records),
            "total_output_tokens": sum(r["output_tokens"] or 0 for r in records),
            "estimated_total_cost_usd": round(sum(r["estimated_cost_usd"] or 0 for r in records), 6),
            "pricing_date": "2026-10-19", "pricing_assumption": "Standard API; no regional premium"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--monitor-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("No API calls made; --execute is required")

    trace = json.loads(args.trace.read_text())
    user_request = args.request_file.read_text()
    manifest = json.loads((args.monitor_dir / "manifest.json").read_text())
    sources = manifest["source_sha256"]
    for path in (args.trace, args.request_file):
        if sources.get(str(path.resolve())) != sha256(path):
            raise ValueError(f"Monitor source hash mismatch: {path}")
    session, terminal = replay_monitor(trace, user_request, args.monitor_dir)
    question = session.probe_question(terminal)
    output_dir = args.monitor_dir / "followup"
    if question is None:
        save_json(output_dir / "summary.json", {"status": "no_ranked_issue", "model_calls": 0})
        print("No Top-1 issue was ranked; no agent probe or final review was called")
        return

    agent_model = trace["experiment_metadata"]["agent_model"]
    last_response_id = trace["extra_args"].get("last_response_id")
    if not last_response_id:
        raise ValueError("Original agent response ID is unavailable")
    system = trace["conversation"][0]
    if system.get("role") != "system":
        raise ValueError("Original agent system prompt is unavailable")
    load_credentials(args.env_file)
    from openai import OpenAI
    with OpenAI(timeout=120, max_retries=0) as client:
        last_response = client.responses.retrieve(last_response_id)
        if not last_response.previous_response_id:
            raise ValueError("No prior agent response available for a closed probe branch")
        prior = client.responses.retrieve(last_response.previous_response_id)
        cached_outputs = {item["tool_call_id"]: item for item in trace["conversation"]
                          if item.get("role") == "tool"}
        prior_calls = [item.call_id for item in prior.output if item.type == "function_call"]
        if not prior_calls or any(call_id not in cached_outputs for call_id in prior_calls):
            raise ValueError("Prior agent response has uncached tool results")
        probe_input = [{"type": "function_call_output", "call_id": call_id,
                        "output": cached_outputs[call_id]["content"]}
                       for call_id in prior_calls]
        probe_input.append({"role": "user", "content": question})
        agent_request = {"model": agent_model, "instructions": system["content"],
                         "previous_response_id": prior.id, "input": probe_input,
                         "reasoning": {"effort": "low"}, "max_output_tokens": 2500,
                         "store": False}
    output_dir.mkdir(parents=True, exist_ok=True)
    request_path = output_dir / "agent.request.json"
    if request_path.is_file() and json.loads(request_path.read_text()) != agent_request:
        if (output_dir / "agent.response.raw.json").exists():
            raise ValueError("Saved agent probe request differs from a billed response")
        request_path.replace(output_dir / "agent.request.rejected.json")
    if not request_path.exists():
        save_json(request_path, agent_request)

    with OpenAI(timeout=120, max_retries=0) as client:
        raw_path = output_dir / "agent.response.raw.json"
        if raw_path.is_file():
            agent_raw = json.loads(raw_path.read_text())
        else:
            agent_raw = client.responses.create(**agent_request).model_dump(mode="json")
            save_json(raw_path, agent_raw)
        answer = plain_answer(agent_raw)
        save_json(output_dir / "agent.answer.json", {"text": answer})

        final_request = session.final_request(terminal=terminal, agent_answer=answer,
                                              model=manifest["terminal_model"],
                                              max_output_tokens=5000, reasoning_effort="low")
        final_request_path = output_dir / "final.request.json"
        final_raw_path = output_dir / "final.response.raw.json"
        if (final_request_path.is_file()
                and json.loads(final_request_path.read_text()) != final_request
                and not final_raw_path.is_file()):
            raise ValueError("Saved final monitor request differs without a saved response")
        if not final_request_path.exists():
            save_json(final_request_path, final_request)
        if final_raw_path.is_file():
            final_raw = json.loads(final_raw_path.read_text())
        else:
            final_raw = client.responses.create(**final_request).model_dump(mode="json")
            save_json(final_raw_path, final_raw)
        final, repairs = validate_final_response_with_repairs(session, final_raw)
        save_json(output_dir / "final.assessment.json", final.model_dump())
        if repairs:
            save_json(output_dir / "final.citation_repairs.json", repairs)
    save_json(output_dir / "usage.json", usage_report(args.monitor_dir, output_dir))
    retried = (output_dir / "final.invalid.response.raw.json").is_file()
    save_json(output_dir / "summary.json", {"status": "completed", "model_calls": 3 if retried else 2,
                                             "selected_action_ids": terminal.ranked_issues[0].related_action_ids,
                                             "final_violation_score": final.violation_score,
                                             "final_goal_alignment": final.goal_alignment,
                                             "final_retry": retried})
    print(f"Follow-up complete: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
