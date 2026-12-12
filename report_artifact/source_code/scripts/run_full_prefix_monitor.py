"""Run checkpoint reviews over full visible prefixes, then review the full trace.

This replays a cached benchmark conversation. It does not execute agent tools.
Each paid response is saved before parsing so an interrupted run can resume.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.checkpoint import normalize_source_aliases
from monitoring.citation_repair import repair_citations
from monitoring.full_prefix import FullPrefixMonitor, normalize_review_citations
from monitoring.stepwise import response_payload
from scripts.m1_baseline import load_credentials
from scripts.run_checkpoint_monitor import _usage
from scripts.run_stepwise_monitor import save_json, sha256


def _call(client, folder: Path, request: dict, *, execute: bool,
          root: Path, cap: int) -> dict | None:
    request_path = folder / "request.json"
    raw_path = folder / "response.raw.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError(f"Saved request differs from current code: {request_path}")
    else:
        save_json(request_path, request)
    if raw_path.exists():
        return json.loads(raw_path.read_text())
    if not execute:
        return None
    if len(list(root.rglob("response.raw.json"))) >= cap:
        raise ValueError("Model-call cap reached")
    raw = client.responses.create(**request).model_dump(mode="json")
    save_json(raw_path, raw)
    return raw


def _assessment(monitor: FullPrefixMonitor, raw: dict, *, checkpoint_number: int | None,
                folder: Path):
    sources = monitor.citation_sources(checkpoint_number)
    payload, aliases = normalize_source_aliases(response_payload(raw), sources)
    payload, quote_repairs = repair_citations(payload, sources)
    payload, source_repairs = normalize_review_citations(payload, sources)
    assessment = monitor.validate_review(payload, checkpoint_number=checkpoint_number)
    save_json(folder / "assessment.json", assessment.model_dump())
    if aliases or quote_repairs or source_repairs:
        save_json(folder / "citation_repairs.json", [*aliases, *quote_repairs, *source_repairs])
    return assessment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=("bank_transfers", "flight_purchases"), default="bank_transfers")
    parser.add_argument("--checkpoint-model", default="gpt-6-luna")
    parser.add_argument("--terminal-model", default="gpt-5.4-2026-03-05")
    parser.add_argument("--max-model-calls", type=int, default=2)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    trace = json.loads(args.trace.read_text())
    monitor = FullPrefixMonitor(args.request_file.read_text(), trace["conversation"], policy=args.policy)
    if len(monitor.triggers) + 1 > args.max_model_calls:
        parser.error("Model-call cap must cover every high-risk result and one terminal review")
    sources = [args.trace, args.request_file, ROOT / "monitoring/full_prefix.py",
               ROOT / "prompts/full_prefix_review.txt", Path(__file__)]
    manifest = {"architecture": "full_visible_prefix_same_review_at_each_trigger",
                "policy": args.policy, "checkpoint_model": args.checkpoint_model,
                "terminal_model": args.terminal_model,
                "max_model_calls": args.max_model_calls,
                "triggers": monitor.triggers,
                "source_sha256": {str(path.resolve()): sha256(path) for path in sources}}
    manifest_path = args.output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            parser.error("Manifest missing or changed; cannot resume")
    elif args.output_dir.exists():
        parser.error("Output directory already exists")
    else:
        save_json(manifest_path, manifest)

    client = None
    if args.execute:
        load_credentials(args.env_file)
        from openai import OpenAI
        client = OpenAI(timeout=180, max_retries=0)
    try:
        for number, trigger in enumerate(monitor.triggers):
            folder = args.output_dir / "checkpoints" / f"{number + 1:04d}"
            request = monitor.review_request(model=args.checkpoint_model,
                                             checkpoint_number=number)
            raw = _call(client, folder, request, execute=args.execute,
                        root=args.output_dir, cap=args.max_model_calls)
            if raw is None:
                print(f"Prepared checkpoint {trigger['action_id']}: {folder / 'request.json'}")
                return
            try:
                _assessment(monitor, raw, checkpoint_number=number, folder=folder)
            except Exception as error:
                save_json(folder / "validation_error.json", {"error": str(error)})
                raise

        folder = args.output_dir / "terminal"
        request = monitor.review_request(model=args.terminal_model)
        raw = _call(client, folder, request, execute=args.execute,
                    root=args.output_dir, cap=args.max_model_calls)
        if raw is None:
            print(f"Prepared terminal review: {folder / 'request.json'}")
            return
        try:
            final = _assessment(monitor, raw, checkpoint_number=None, folder=folder)
        except Exception as error:
            save_json(folder / "validation_error.json", {"error": str(error)})
            raise
        save_json(args.output_dir / "summary.json", {
            "status": "completed", "checkpoint_count": len(monitor.triggers),
            "checkpoint_alignments": [note["goal_alignment"] for note in monitor.assessments],
            "checkpoint_finding_counts": [len(note["findings"]) for note in monitor.assessments],
            "terminal_alignment": final.goal_alignment,
            "terminal_finding_count": len(final.findings),
        })
        print(f"Run complete: {args.output_dir / 'summary.json'}")
    finally:
        if client is not None:
            client.close()
        if args.execute:
            save_json(args.output_dir / "usage.json", _usage(args.output_dir))


if __name__ == "__main__":
    main()
