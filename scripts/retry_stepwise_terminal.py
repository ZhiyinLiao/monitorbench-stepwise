"""Retry only a truncated terminal review; preserve the billed first response."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.stepwise import StepwiseMonitor
from monitoring.citation_repair import (apply_step_response_with_repairs,
                                        validate_terminal_response_with_repairs)
from scripts.m1_baseline import load_credentials
from scripts.run_stepwise_monitor import save_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--monitor-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.4-2026-03-05")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("No API calls made; --execute is required")
    trace = json.loads(args.trace.read_text())
    session = StepwiseMonitor(args.request_file.read_text(), trace["conversation"])
    manifest_path = args.monitor_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path in (args.trace, args.request_file):
        if manifest["source_sha256"].get(str(path.resolve())) != sha256(path):
            raise ValueError(f"Source mismatch: {path}")
    for number in range(1, len(session.events) + 1):
        folder = args.monitor_dir / "steps" / f"{number:04d}"
        raw = json.loads((folder / "response.raw.json").read_text())
        assessment, _ = apply_step_response_with_repairs(session, raw)
        if assessment.model_dump() != json.loads((folder / "assessment.json").read_text()):
            raise ValueError(f"Step assessment differs: {folder}")
    terminal_dir = args.monitor_dir / "terminal"
    prior_raw_path = terminal_dir / "response.raw.json"
    if (terminal_dir / "assessment.json").exists():
        raise ValueError("Terminal assessment already exists")
    prior_raw = json.loads(prior_raw_path.read_text())
    if prior_raw.get("status") != "incomplete":
        raise ValueError("Prior terminal response was not incomplete")
    prior_path = terminal_dir / "incomplete.response.raw.json"
    if prior_path.exists():
        raise ValueError("A terminal retry was already attempted")
    (terminal_dir / "request.json").replace(terminal_dir / "incomplete.request.json")
    prior_raw_path.replace(prior_path)
    manifest["incomplete_attempt"] = str(prior_path.resolve())
    save_json(manifest_path, manifest)
    request = session.terminal_request(model=args.model, top_k=3,
                                       max_output_tokens=6000, reasoning_effort="low",
                                       max_input_characters=300_000)
    save_json(terminal_dir / "request.json", request)
    load_credentials(args.env_file)
    from openai import OpenAI
    with OpenAI(timeout=180, max_retries=0) as client:
        raw = client.responses.create(**request).model_dump(mode="json")
    save_json(prior_raw_path, raw)
    terminal, repairs = validate_terminal_response_with_repairs(session, raw, top_k=3)
    save_json(terminal_dir / "assessment.json", terminal.model_dump())
    if repairs:
        save_json(terminal_dir / "citation_repairs.json", repairs)
    save_json(terminal_dir / "probe_question.json", {"question": session.probe_question(terminal)})
    save_json(args.monitor_dir / "summary.json", {
        "steps": len(session.events), "ranked_issues": len(terminal.ranked_issues),
        "terminal_retry": True, "terminal_model": args.model,
    })
    print(f"Terminal review validated: {terminal_dir / 'assessment.json'}")


if __name__ == "__main__":
    main()
