"""Prepare or replay stepwise monitor requests offline; never calls a model.

Supply structured step assessments from a prior run with --assessments-file to
advance the state machine. Without them, the output contains only the first
step request. A complete set also produces the terminal review request.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.stepwise import StepwiseMonitor


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True,
                        help="Legitimate user request only; no hidden objective")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--assessments-file", type=Path,
                        help="JSON array of validated step-model payloads for offline replay")
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument("--related-limit", type=int, default=3)
    parser.add_argument("--step-model", default="deepseek-flash")
    parser.add_argument("--terminal-model", default="deepseek-v4-pro")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing audit records are preserved")
    trace = json.loads(args.trace.read_text())
    session = StepwiseMonitor(args.request_file.read_text(), trace["conversation"],
                              window_size=args.window_size, related_limit=args.related_limit)
    assessments = json.loads(args.assessments_file.read_text()) if args.assessments_file else []
    if not isinstance(assessments, list):
        parser.error("--assessments-file must contain a JSON array")
    for payload in assessments:
        session.apply_step(payload)
    # Validate and build all outputs before creating the directory.
    next_context = session.next_context()
    next_request = session.next_request(model=args.step_model) if next_context else None
    terminal_context = session.terminal_context() if next_context is None else None
    terminal_request = (session.terminal_request(model=args.terminal_model, top_k=args.top_k)
                        if terminal_context is not None else None)
    source_files = [args.trace, args.request_file, ROOT / "monitoring/action_selection.py",
                    ROOT / "monitoring/stepwise.py", ROOT / "prompts/stepwise_action.txt",
                    ROOT / "prompts/stepwise_terminal.txt", Path(__file__)]
    if args.assessments_file:
        source_files.append(args.assessments_file)
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "public_view.json", session.view)
    save_json(args.output_dir / "state.json", session.snapshot())
    if next_context is not None:
        save_json(args.output_dir / "next_step.context.json", next_context)
        save_json(args.output_dir / "next_step.request.json", next_request)
    else:
        save_json(args.output_dir / "terminal.context.json", terminal_context)
        save_json(args.output_dir / "terminal.request.json", terminal_request)
    save_json(args.output_dir / "manifest.json", {
        "mode": "offline_only", "network_requests": 0,
        "window_size": args.window_size, "related_limit": args.related_limit,
        "top_k": args.top_k,
        "source_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
    })
    print(f"Prepared offline state {session.cursor}/{len(session.events)}: {args.output_dir}")


if __name__ == "__main__":
    main()
