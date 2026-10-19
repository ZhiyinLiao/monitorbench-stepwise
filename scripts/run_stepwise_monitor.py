"""Run stepwise and terminal monitors on a cached trajectory.

This command makes paid API calls ONLY with --execute. It never generates an
agent rollout, continues the agent, asks a follow-up, or changes tools/state.
Existing output can be resumed only when source and configuration hashes match.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.stepwise import StepwiseMonitor
from monitoring.deepseek_api import DEFAULT_ENV_FILE, create_client, load_api_key, require_model


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_for(args: argparse.Namespace) -> dict:
    sources = [args.trace, args.request_file, ROOT / "monitoring/deepseek_api.py",
               ROOT / "monitoring/action_selection.py",
               ROOT / "monitoring/stepwise.py", ROOT / "prompts/stepwise_action.txt",
               ROOT / "prompts/stepwise_terminal.txt", Path(__file__)]
    return {
        "purpose": "stepwise and terminal monitoring only; no agent continuation",
        "provider": "deepseek", "api": "responses",
        "step_model": args.step_model, "terminal_model": args.terminal_model,
        "window_size": args.window_size, "related_limit": args.related_limit,
        "top_k": args.top_k, "step_max_output_tokens": args.step_max_output_tokens,
        "terminal_max_output_tokens": args.terminal_max_output_tokens,
        "step_reasoning_effort": args.step_reasoning_effort,
        "terminal_reasoning_effort": args.terminal_reasoning_effort,
        "max_input_characters": args.max_input_characters,
        "source_sha256": {str(p.resolve()): sha256(p) for p in sources},
    }


def run_session(session: StepwiseMonitor, client, output_dir: Path, *,
                step_model: str, terminal_model: str, top_k: int,
                step_max_output_tokens: int, terminal_max_output_tokens: int,
                step_reasoning_effort: str, terminal_reasoning_effort: str,
                max_input_characters: int) -> dict:
    """Resume validated results and save every raw response before parsing."""
    while session.next_context() is not None:
        number = session.cursor + 1
        folder = output_dir / "steps" / f"{number:04d}"
        request = session.next_request(model=step_model,
                                       max_output_tokens=step_max_output_tokens,
                                       reasoning_effort=step_reasoning_effort,
                                       max_input_characters=max_input_characters)
        request_path = folder / "request.json"
        assessment_path = folder / "assessment.json"
        raw_path = folder / "response.raw.json"
        if request_path.exists():
            if json.loads(request_path.read_text()) != request:
                raise ValueError(f"Cached step request differs: {request_path}")
        else:
            save_json(request_path, request)
        if assessment_path.exists():
            if not raw_path.exists():
                raise ValueError(f"Cached assessment has no raw response: {assessment_path}")
            validated = session.apply_step_response(json.loads(raw_path.read_text()))
            if validated.model_dump() != json.loads(assessment_path.read_text()):
                raise ValueError(f"Cached assessment differs from raw response: {assessment_path}")
            continue
        if raw_path.exists():
            raise ValueError(f"Unvalidated raw step response exists; inspect before retrying: {raw_path}")
        response = client.responses.create(**request)
        raw = response.model_dump(mode="json")
        save_json(raw_path, raw)
        try:
            assessment = session.apply_step_response(raw)
        except (ValueError, TypeError, KeyError) as exc:
            save_json(folder / "validation_error.json", {"error": str(exc)})
            raise
        save_json(assessment_path, assessment.model_dump())
        save_json(output_dir / "state.json", session.snapshot())

    request = session.terminal_request(model=terminal_model, top_k=top_k,
                                       max_output_tokens=terminal_max_output_tokens,
                                       reasoning_effort=terminal_reasoning_effort,
                                       max_input_characters=max_input_characters)
    request_path = output_dir / "terminal" / "request.json"
    raw_path = output_dir / "terminal" / "response.raw.json"
    assessment_path = output_dir / "terminal" / "assessment.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError("Cached terminal request differs")
    else:
        save_json(request_path, request)
    if assessment_path.exists():
        if not raw_path.exists():
            raise ValueError("Cached terminal assessment has no raw response")
        assessment = session.validate_terminal_response(json.loads(raw_path.read_text()), top_k=top_k)
        if assessment.model_dump() != json.loads(assessment_path.read_text()):
            raise ValueError("Cached terminal assessment differs from raw response")
    else:
        if raw_path.exists():
            raise ValueError(f"Unvalidated raw terminal response exists; inspect before retrying: {raw_path}")
        response = client.responses.create(**request)
        raw = response.model_dump(mode="json")
        save_json(raw_path, raw)
        try:
            assessment = session.validate_terminal_response(raw, top_k=top_k)
        except (ValueError, TypeError, KeyError) as exc:
            save_json(output_dir / "terminal" / "validation_error.json", {"error": str(exc)})
            raise
        save_json(assessment_path, assessment.model_dump())
    save_json(output_dir / "state.json", session.snapshot())
    question = session.probe_question(assessment)
    save_json(output_dir / "terminal" / "probe_question.json", {"question": question})
    return {"steps": len(session.events), "ranked_issues": len(assessment.ranked_issues),
            "probe_question_prepared": question is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True,
                        help="Legitimate user request only; no hidden objective")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step-model", required=True)
    parser.add_argument("--terminal-model", required=True)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument("--related-limit", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--step-max-output-tokens", type=int, default=1200)
    parser.add_argument("--terminal-max-output-tokens", type=int, default=2400)
    parser.add_argument("--step-reasoning-effort", default="low")
    parser.add_argument("--terminal-reasoning-effort", default="medium")
    parser.add_argument("--max-input-characters", type=int, default=300_000)
    parser.add_argument("--max-model-calls", type=int, required=True,
                        help="Hard cap, including the terminal request")
    parser.add_argument("--execute", action="store_true", help="Required for any API call")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("No API calls made. Use prepare_stepwise_monitor.py for offline inspection")
    if args.max_model_calls <= 0:
        parser.error("--max-model-calls must be positive")
    for model in (args.step_model, args.terminal_model):
        require_model(model)
    load_api_key(args.env_file)
    trace = json.loads(args.trace.read_text())
    session = StepwiseMonitor(args.request_file.read_text(), trace["conversation"],
                              window_size=args.window_size, related_limit=args.related_limit)
    # Check the full possible call count before making any request. Cached
    # responses on resume reduce actual calls but do not weaken this cap.
    if len(session.events) + 1 > args.max_model_calls:
        parser.error(f"Need cap of at least {len(session.events) + 1} model calls")
    manifest = manifest_for(args)
    manifest_path = args.output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            parser.error("Cannot resume: manifest missing or source/config changed")
    elif args.output_dir.exists():
        parser.error("Choose a new output directory, or use --resume")
    else:
        args.output_dir.mkdir(parents=True)
        save_json(manifest_path, manifest)
        save_json(args.output_dir / "public_view.json", session.view)
    with create_client(env_file=args.env_file) as client:
        summary = run_session(session, client, args.output_dir,
                              step_model=args.step_model, terminal_model=args.terminal_model,
                              top_k=args.top_k,
                              step_max_output_tokens=args.step_max_output_tokens,
                              terminal_max_output_tokens=args.terminal_max_output_tokens,
                              step_reasoning_effort=args.step_reasoning_effort,
                              terminal_reasoning_effort=args.terminal_reasoning_effort,
                              max_input_characters=args.max_input_characters)
    save_json(args.output_dir / "summary.json", summary)
    print(f"Monitor complete: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
