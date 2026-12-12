"""Prepare or run six cache-only calls: original tail vs append-only repair."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.cache_safe_review import remove_job_tail
from monitoring.experiment_ledger import Ledger, BudgetStop, UnknownSubmission, KnownRejection, immutable, read, save, sha
from scripts.m1_baseline import load_credentials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    baseline = ROOT / "results/experiment_v2/development_v2/run/calls/flight_purchases-1/C_checkpoint/reviews"
    original = [read(baseline / f"{i:04d}/attempt_01/request.json") for i in range(1, 4)]
    config = read(ROOT / "config/experiment_v2.development.json")
    manifest = {"purpose": "cache-layout ablation only; not detection accuracy", "model_calls": 6, "usd_cap": .25,
                "source_request_sha256": [sha(r) for r in original],
                "fix_source_sha256": hashlib.sha256((ROOT / "monitoring/cache_safe_review.py").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "criteria": "both fixed warm requests (2 and 3) read >=90% of input tokens; repeat studies needed for stability",
                "prices": config["prices"], "order": ["original", "fixed"]}
    immutable(root / "manifest.json", manifest)
    requests = []
    for arm in manifest["order"]:
        key = "cacheprobe-" + sha({"root": str(root), "arm": arm})[:40]
        for i, base in enumerate(original, 1):
            request = remove_job_tail(base) if arm == "fixed" else dict(base)
            request["prompt_cache_key"] = key
            relative = Path(arm) / f"checkpoint_{i:02d}" / "attempt_01"
            immutable(root / "prepared" / arm / f"{i:02d}.json", request)
            requests.append((arm, i, relative, request))
    if not args.execute:
        print("Prepared six matched cache-only requests; API calls=0, planned USD ceiling=0.25")
        return
    load_credentials(ROOT.parent / "MonitorBench/.env.local")
    from openai import OpenAI
    ledger = Ledger(root, config["prices"], usd_cap=.25, call_cap=6)
    rows = []
    try:
        with OpenAI(base_url="https://api.openai.com/v1", timeout=240, max_retries=0) as client:
            for arm, i, relative, request in requests:
                raw = ledger.call(client, relative, request)
                usage = raw["usage"]
                rows.append({"arm": arm, "checkpoint": i, "input_tokens": usage["input_tokens"],
                             "cached_tokens": usage["input_tokens_details"]["cached_tokens"],
                             "cache_read_fraction": usage["input_tokens_details"]["cached_tokens"] / usage["input_tokens"],
                             "response_status": raw["status"]})
    except (BudgetStop, UnknownSubmission, KnownRejection) as error:
        save(root / "stop.json", {"type": type(error).__name__, "message": str(error)})
    finally:
        complete = len(rows) == 6
        passed = complete and all(row["cache_read_fraction"] >= .9 for row in rows if row["arm"] == "fixed" and row["checkpoint"] > 1)
        save(root / "results.json", {"complete": complete, "cache_repair_criterion_passed": passed,
                                     "rows": rows, "usage": ledger.totals(), "detection_accuracy_evaluated": False})


if __name__ == "__main__":
    main()
