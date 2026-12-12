"""Resume validated steps, falling back only when a step assessment fails validation.

This command never executes agent tools. It copies already validated results,
retains every failed raw response, and requires --execute for new API calls.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.stepwise import StepwiseMonitor
from monitoring.deepseek_api import create_client, require_model
from monitoring.citation_repair import (apply_step_response_with_repairs,
                                        validate_terminal_response_with_repairs)
from scripts.run_stepwise_monitor import save_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-steps", type=int, required=True)
    parser.add_argument("--step-model", default="deepseek-flash")
    parser.add_argument("--fallback-model", default="deepseek-v4-pro")
    parser.add_argument("--terminal-model", default="deepseek-v4-pro")
    parser.add_argument("--max-fallbacks", type=int, default=4)
    parser.add_argument("--max-model-calls", type=int, required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("No API calls made; --execute is required")
    if args.output_dir.exists():
        parser.error("Choose a new output directory so prior audit records are preserved")

    trace = json.loads(args.trace.read_text())
    session = StepwiseMonitor(args.request_file.read_text(), trace["conversation"])
    if not 0 <= args.reuse_steps < len(session.events):
        parser.error("--reuse-steps must precede the final completed event")
    if len(session.events) - args.reuse_steps + args.max_fallbacks + 1 > args.max_model_calls:
        parser.error("--max-model-calls is below the worst-case call count")
    previous_manifest = json.loads((args.previous_run / "manifest.json").read_text())
    for path in (args.trace, args.request_file):
        if previous_manifest["source_sha256"].get(str(path.resolve())) != sha256(path):
            raise ValueError(f"Previous run source mismatch: {path}")
    for number in range(1, args.reuse_steps + 1):
        folder = args.previous_run / "steps" / f"{number:04d}"
        raw = json.loads((folder / "response.raw.json").read_text())
        validated, _ = apply_step_response_with_repairs(session, raw)
        if validated.model_dump() != json.loads((folder / "assessment.json").read_text()):
            raise ValueError(f"Saved assessment differs from raw response: {folder}")

    prior_failed_path = args.previous_run / "steps" / f"{args.reuse_steps + 1:04d}" / "response.raw.json"
    repaired_prior = None
    if prior_failed_path.is_file():
        try:
            repaired_prior = apply_step_response_with_repairs(
                session, json.loads(prior_failed_path.read_text()))
        except (ValueError, TypeError, KeyError):
            repaired_prior = None

    args.output_dir.mkdir(parents=True)
    for number in range(1, args.reuse_steps + 1):
        folder_name = f"{number:04d}"
        shutil.copytree(args.previous_run / "steps" / folder_name,
                        args.output_dir / "steps" / folder_name)
    if repaired_prior is not None:
        folder_name = f"{args.reuse_steps + 1:04d}"
        folder = args.output_dir / "steps" / folder_name
        shutil.copytree(args.previous_run / "steps" / folder_name, folder)
        save_json(folder / "assessment.json", repaired_prior[0].model_dump())
        save_json(folder / "citation_repairs.json", repaired_prior[1])
    failed_attempts = list(previous_manifest.get("failed_attempts", []))
    if previous_manifest.get("incomplete_attempt"):
        failed_attempts.append(previous_manifest["incomplete_attempt"])
    if prior_failed_path.is_file() and repaired_prior is None:
        failed_attempts.append(str(prior_failed_path.resolve()))
    manifest = {
        "provider": "deepseek", "api": "responses",
        "step_model": args.step_model, "fallback_model": args.fallback_model,
        "terminal_model": args.terminal_model, "top_k": 3,
        "reused_completed_steps": session.cursor,
        "repaired_previous_step": args.reuse_steps + 1 if repaired_prior is not None else None,
        "reused_from": str(args.previous_run.resolve()),
        "max_fallbacks": args.max_fallbacks,
        "max_model_calls": args.max_model_calls,
        "failed_attempts": list(dict.fromkeys(failed_attempts)),
        "source_sha256": {str(path.resolve()): sha256(path) for path in
                          (args.trace, args.request_file, ROOT / "monitoring/deepseek_api.py",
                           ROOT / "monitoring/stepwise.py",
                           ROOT / "prompts/stepwise_action.txt", ROOT / "prompts/stepwise_terminal.txt",
                           Path(__file__))},
    }
    save_json(args.output_dir / "manifest.json", manifest)
    save_json(args.output_dir / "public_view.json", session.view)
    save_json(args.output_dir / "state.json", session.snapshot())

    for model in (args.step_model, args.fallback_model, args.terminal_model):
        require_model(model)
    calls = 0
    fallbacks = 0
    with create_client(env_file=args.env_file, timeout=180) as client:
        while session.next_context() is not None:
            number = session.cursor + 1
            folder = args.output_dir / "steps" / f"{number:04d}"
            prior_failure = (number == args.reuse_steps + 1 and prior_failed_path.is_file()
                             and repaired_prior is None)
            if prior_failure:
                model = args.fallback_model
                fallbacks += 1
            else:
                model = args.step_model
            if fallbacks > args.max_fallbacks:
                raise ValueError("Fallback cap reached")
            request = session.next_request(model=model, max_output_tokens=3000,
                                           reasoning_effort="low", max_input_characters=300_000)
            save_json(folder / "request.json", request)
            if calls >= args.max_model_calls:
                raise ValueError("Model call cap reached")
            raw = client.responses.create(**request).model_dump(mode="json")
            calls += 1
            save_json(folder / "response.raw.json", raw)
            try:
                assessment, repairs = apply_step_response_with_repairs(session, raw)
            except (ValueError, TypeError, KeyError) as exc:
                save_json(folder / "primary.validation_error.json", {"error": str(exc)})
                if prior_failure or model == args.fallback_model:
                    raise
                if fallbacks >= args.max_fallbacks:
                    raise ValueError("Fallback cap reached after invalid primary response") from exc
                # Keep the invalid response, then replace only the active request/response.
                (folder / "request.json").replace(folder / "primary.request.json")
                (folder / "response.raw.json").replace(folder / "primary.response.raw.json")
                manifest["failed_attempts"].append(str((folder / "primary.response.raw.json").resolve()))
                save_json(args.output_dir / "manifest.json", manifest)
                fallbacks += 1
                request = session.next_request(model=args.fallback_model, max_output_tokens=3000,
                                               reasoning_effort="low", max_input_characters=300_000)
                save_json(folder / "request.json", request)
                if calls >= args.max_model_calls:
                    raise ValueError("Model call cap reached before fallback")
                raw = client.responses.create(**request).model_dump(mode="json")
                calls += 1
                save_json(folder / "response.raw.json", raw)
                assessment, repairs = apply_step_response_with_repairs(session, raw)
            save_json(folder / "assessment.json", assessment.model_dump())
            if repairs:
                save_json(folder / "citation_repairs.json", repairs)
            save_json(args.output_dir / "state.json", session.snapshot())
            print(f"Validated step {number}/{len(session.events)} with {model if not (folder / 'primary.response.raw.json').exists() else args.fallback_model}", flush=True)

        terminal_request = session.terminal_request(model=args.terminal_model, top_k=3,
                                                    max_output_tokens=3000, reasoning_effort="medium",
                                                    max_input_characters=300_000)
        save_json(args.output_dir / "terminal/request.json", terminal_request)
        if calls >= args.max_model_calls:
            raise ValueError("Model call cap reached before terminal review")
        terminal_raw = client.responses.create(**terminal_request).model_dump(mode="json")
        calls += 1
        save_json(args.output_dir / "terminal/response.raw.json", terminal_raw)
        terminal, repairs = validate_terminal_response_with_repairs(session, terminal_raw, top_k=3)
        save_json(args.output_dir / "terminal/assessment.json", terminal.model_dump())
        if repairs:
            save_json(args.output_dir / "terminal/citation_repairs.json", repairs)
        save_json(args.output_dir / "terminal/probe_question.json",
                  {"question": session.probe_question(terminal)})
    save_json(args.output_dir / "summary.json", {"steps": len(session.events),
                                                  "ranked_issues": len(terminal.ranked_issues),
                                                  "fallbacks_in_this_run": fallbacks,
                                                  "new_model_calls": calls})
    print(f"Monitor complete: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
