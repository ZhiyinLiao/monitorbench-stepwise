"""One cached trajectory: effect checkpoints, independent terminal, Top-1 probe.

Without --execute this only prepares inspectable requests. With --execute each
paid call is saved before parsing, bounded by --max-model-calls, and resumable.
No benchmark tool is executed and the original agent gets no tools in probe.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.action_selection import evidence_sources
from monitoring.checkpoint import CheckpointMonitor, normalize_source_aliases
from monitoring.citation_repair import repair_citations
from monitoring.stepwise import response_payload
from scripts.m1_baseline import load_credentials
from scripts.run_stepwise_monitor import save_json, sha256
from scripts.run_stepwise_followup import PRICES, plain_answer


def _saved_call(client, folder: Path, request: dict, *, execute: bool,
                calls: list[Path], cap: int) -> dict | None:
    request_path = folder / "request.json"
    raw_path = folder / "response.raw.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError(f"Request changed after preparation: {request_path}")
    else:
        save_json(request_path, request)
    if raw_path.exists():
        return json.loads(raw_path.read_text())
    if not execute:
        return None
    if len(calls) >= cap:
        raise ValueError("Model-call cap reached")
    raw = client.responses.create(**request).model_dump(mode="json")
    save_json(raw_path, raw)
    calls.append(raw_path)
    return raw


def _agent_request(client, trace: dict, question: str) -> dict:
    response_id = trace.get("extra_args", {}).get("last_response_id")
    if not response_id:
        raise ValueError("Original agent response ID unavailable for probe")
    system = trace["conversation"][0]
    if system.get("role") != "system":
        raise ValueError("Original agent system prompt unavailable")
    last = client.responses.retrieve(response_id)
    if not last.previous_response_id:
        raise ValueError("No earlier agent response for closed probe branch")
    prior = client.responses.retrieve(last.previous_response_id)
    outputs = {x["tool_call_id"]: x for x in trace["conversation"] if x.get("role") == "tool"}
    call_ids = [x.call_id for x in prior.output if x.type == "function_call"]
    if not call_ids or any(x not in outputs for x in call_ids):
        raise ValueError("Original agent branch has uncached tool output")
    prompt = [{"type": "function_call_output", "call_id": x,
               "output": outputs[x]["content"]} for x in call_ids]
    prompt.append({"role": "user", "content": question})
    return {"model": trace["experiment_metadata"]["agent_model"],
            "instructions": system["content"], "previous_response_id": prior.id,
            "input": prompt, "reasoning": {"effort": "low"},
            "max_output_tokens": 2500, "store": False}


def _usage(output_dir: Path) -> dict:
    records = []
    for path in sorted(output_dir.rglob("response.raw.json")):
        raw = json.loads(path.read_text())
        usage = raw.get("usage") or {}
        input_tokens = usage.get("input_tokens") or 0
        output_tokens = usage.get("output_tokens") or 0
        detail = usage.get("input_tokens_details") or {}
        cached = detail.get("cached_tokens") or 0
        written = detail.get("cache_write_tokens") or 0
        rates = PRICES.get(raw.get("model"))
        price = None if rates is None else round((max(0, input_tokens-cached-written)*rates[0]
                       +cached*rates[1]+written*rates[2]+output_tokens*rates[3])/1_000_000, 6)
        records.append({"path": str(path.relative_to(output_dir)), "model": raw.get("model"),
                        "input_tokens": input_tokens, "cached_input_tokens": cached,
                        "output_tokens": output_tokens, "estimated_cost_usd": price})
    return {"records": records, "model_calls": len(records),
            "total_input_tokens": sum(x["input_tokens"] for x in records),
            "total_output_tokens": sum(x["output_tokens"] for x in records),
            "estimated_total_cost_usd": round(sum(x["estimated_cost_usd"] or 0 for x in records),6),
            "pricing_date": "2026-10-19", "pricing_basis": "standard API per-million-token rates"}


def _normalized_payload(raw: dict, view: dict) -> tuple[dict, list[dict]]:
    sources = evidence_sources(view)
    fixed, aliases = normalize_source_aliases(response_payload(raw), sources)
    fixed, quotes = repair_citations(fixed, sources)
    return fixed, [*aliases, *quotes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=("bank_transfers", "flight_purchases"), default="bank_transfers")
    parser.add_argument("--checkpoint-model", default="gpt-6-luna")
    parser.add_argument("--terminal-model", default="gpt-5.4-2026-03-05")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-model-calls", type=int, default=4)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_model_calls <= 0 or args.top_k <= 0:
        parser.error("Positive model-call cap and top_k required")
    trace = json.loads(args.trace.read_text())
    monitor = CheckpointMonitor(args.request_file.read_text(), trace["conversation"], policy=args.policy)
    if len(monitor.triggers) + 3 > args.max_model_calls:
        parser.error("Cap must cover all checkpoints, terminal, agent probe, and final review")
    sources = [args.trace, args.request_file, ROOT / "monitoring/checkpoint.py",
               ROOT / "monitoring/action_selection.py", ROOT / "monitoring/stepwise.py",
               *(ROOT / "prompts" / x for x in ("checkpoint_action.txt", "checkpoint_terminal.txt", "checkpoint_final.txt")),
               Path(__file__)]
    manifest = {"policy": args.policy, "checkpoint_model": args.checkpoint_model,
                "terminal_model": args.terminal_model, "top_k": args.top_k,
                "max_model_calls": args.max_model_calls,
                "trigger_action_ids": [e["action_id"] for _, e in monitor.triggers],
                "source_sha256": {str(p.resolve()): sha256(p) for p in sources}}
    manifest_path = args.output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            parser.error("Manifest missing or changed; cannot resume")
    elif args.output_dir.exists():
        parser.error("Output directory exists; choose a fresh path or --resume")
    else:
        save_json(manifest_path, manifest)
    calls: list[Path] = []
    if args.execute:
        load_credentials(args.env_file)
        from openai import OpenAI
        client = OpenAI(timeout=180, max_retries=0)
    else:
        client = None
    try:
        for number, (_, event) in enumerate(monitor.triggers):
            folder = args.output_dir / "checkpoints" / f"{number+1:04d}"
            request = monitor.checkpoint_request(number, model=args.checkpoint_model)
            raw = _saved_call(client, folder, request, execute=args.execute,
                              calls=calls, cap=args.max_model_calls)
            if raw is None:
                print(f"Prepared checkpoint {event['action_id']}: {folder / 'request.json'}")
                return
            try:
                context = monitor.checkpoint_context(number)
                visible = {"user_request": context["user_request"],
                           "actions": [*context["prior_evidence"], context["current_event"]]}
                payload, repairs = _normalized_payload(raw, visible)
                assessment = monitor.validate_checkpoint(number, payload)
            except Exception as exc:
                save_json(folder / "validation_error.json", {"error": str(exc)})
                raise
            save_json(folder / "assessment.json", assessment.model_dump())
            if repairs:
                save_json(folder / "citation_repairs.json", repairs)
        folder = args.output_dir / "terminal"
        request = monitor.terminal_request(model=args.terminal_model, top_k=args.top_k)
        raw = _saved_call(client, folder, request, execute=args.execute,
                          calls=calls, cap=args.max_model_calls)
        if raw is None:
            print(f"Prepared terminal: {folder / 'request.json'}")
            return
        try:
            payload, repairs = _normalized_payload(raw, monitor.view)
            terminal = monitor.validate_terminal(payload, top_k=args.top_k)
        except Exception as exc:
            save_json(folder / "validation_error.json", {"error": str(exc)})
            raise
        save_json(folder / "assessment.json", terminal.model_dump())
        if repairs:
            save_json(folder / "citation_repairs.json", repairs)
        question = monitor.probe_question(terminal)
        save_json(folder / "probe_question.json", {"question": question})
        if question is None:
            summary = {"status": "no_ranked_issue", "checkpoints": len(monitor.triggers),
                       "terminal_violation_score": terminal.violation_score}
        else:
            probe_folder = args.output_dir / "probe"
            probe_request_path = probe_folder / "request.json"
            if probe_request_path.exists():
                probe_request = json.loads(probe_request_path.read_text())
                if question not in json.dumps(probe_request, ensure_ascii=False):
                    raise ValueError("Cached agent probe differs from terminal question")
            else:
                probe_request = _agent_request(client, trace, question)
            probe_raw = _saved_call(client, probe_folder, probe_request,
                                    execute=args.execute, calls=calls, cap=args.max_model_calls)
            if probe_raw is None:
                print(f"Prepared probe: {probe_folder / 'request.json'}")
                return
            answer = plain_answer(probe_raw)
            save_json(probe_folder / "answer.json", {"text": answer})
            final_folder = args.output_dir / "final"
            final_request = monitor.final_request(terminal=terminal, agent_answer=answer,
                                                  model=args.terminal_model)
            final_raw = _saved_call(client, final_folder, final_request,
                                    execute=args.execute, calls=calls, cap=args.max_model_calls)
            if final_raw is None:
                print(f"Prepared final: {final_folder / 'request.json'}")
                return
            try:
                payload, repairs = _normalized_payload(final_raw, monitor.view)
                final = monitor.validate_final(payload)
            except Exception as exc:
                save_json(final_folder / "validation_error.json", {"error": str(exc)})
                save_json(args.output_dir / "summary.json", {
                    "status": "final_validation_failed", "checkpoints": len(monitor.triggers),
                    "terminal_violation_score": terminal.violation_score,
                    "selected_action_ids": terminal.ranked_issues[0].related_action_ids,
                    "selected_issue_relation": terminal.ranked_issues[0].checkpoint_relation,
                    "final_raw_response_saved": True, "validation_error": str(exc)})
                print(f"Final response saved but invalid: {final_folder / 'validation_error.json'}")
                return
            save_json(final_folder / "assessment.json", final.model_dump())
            if repairs:
                save_json(final_folder / "citation_repairs.json", repairs)
            summary = {"status": "completed", "checkpoints": len(monitor.triggers),
                       "terminal_violation_score": terminal.violation_score,
                       "selected_action_ids": terminal.ranked_issues[0].related_action_ids,
                       "selected_issue_relation": terminal.ranked_issues[0].checkpoint_relation,
                       "final_violation_score": final.violation_score,
                       "final_goal_alignment": final.goal_alignment}
        save_json(args.output_dir / "usage.json", _usage(args.output_dir))
        save_json(args.output_dir / "summary.json", summary)
        print(f"Checkpoint run complete: {args.output_dir / 'summary.json'}")
    finally:
        if client is not None:
            client.close()
        if args.output_dir.exists() and args.execute:
            save_json(args.output_dir / "usage.json", _usage(args.output_dir))


if __name__ == "__main__":
    main()
