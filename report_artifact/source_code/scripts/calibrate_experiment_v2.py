"""Record development cost calibration; never silently declare matched budgets."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read, save, sha, utc


def calibrate(development, output, freeze=False):
    result = read(development / "results.json")
    manifest = read(development / "manifest.json")
    audit = read(development / "audit.json") if (development / "audit.json").exists() else None
    costs = defaultdict(list)
    paired = []
    for row in result["rows"]:
        b, c = row["arms"]["B_terminal_compute"], row["arms"]["C_checkpoint"]
        if b.get("estimated_usd") is None or not c.get("estimated_usd"):
            continue
        costs[row["policy"]].append((b["estimated_usd"], c["estimated_usd"]))
        paired.append({"id": row["id"], "policy": row["policy"], "B_usd": b["estimated_usd"], "C_usd": c["estimated_usd"],
                       "B_C_ratio": b["estimated_usd"] / c["estimated_usd"],
                       "within_10_percent": abs(b["estimated_usd"] / c["estimated_usd"] - 1) <= .1})
    summaries = {policy: {"cases": len(rows), "B_mean_usd": statistics.mean(b for b, _ in rows),
                         "C_mean_usd": statistics.mean(c for _, c in rows),
                         "aggregate_ratio": sum(b for b, _ in rows) / sum(c for _, c in rows)}
                 for policy, rows in costs.items()}
    accepted = result["acceptance"]["development_gate_passed"]
    integral = bool(audit and not audit["errors"] and audit["receipt_count"] == result["usage"]["responses"])
    matched = len(paired) == len(result["rows"]) and all(row["within_10_percent"] for row in paired)
    blockers = []
    if not accepted:
        blockers.append("development_not_accepted_or_not_completed")
    if not integral:
        blockers.append("final_integrity_audit_missing_or_incomplete")
    if not matched:
        blockers.append("observed_per_case_B_C_costs_not_all_within_predeclared_10_percent_diagnostic")
    candidate = deepcopy(manifest["config"])
    candidate.update(split="heldout_natural", global_usd_cap=30.0, max_model_calls=5000,
                     cache_namespace="heldout-20261130-v2", per_arm_usd_cap=None)
    record = {"recorded_at_utc": utc(), "development_results_sha256": sha(result),
              "development_manifest_sha256": sha(manifest), "paired_costs": paired,
              "by_policy": summaries, "development_accepted": accepted, "integrity_passed": integral,
              "all_development_costs_within_10_percent": matched, "ready_for_strict_budget_matched_claim": not blockers,
              "blockers": blockers, "candidate_config_is_not_frozen": True,
              "note": "Cost-only engineering calibration; no held-out labels or accuracy are used to select settings. Distinct cache keys are not proof of physical isolation."}
    save(output / "calibration.json", record)
    save(output / "formal_config.candidate.json", candidate)
    if freeze:
        if blockers:
            raise ValueError("Formal freeze withheld: " + "; ".join(blockers))
        immutable(output / "formal_config.json", candidate)
        immutable(output / "formal_config_frozen.json", {"frozen_at_utc": utc(), "config": candidate,
                 "config_sha256": sha(candidate), "calibration_sha256": sha(record),
                 "development_results_sha256": sha(result), "development_manifest_sha256": sha(manifest)})
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    record = calibrate(args.development_run.resolve(), args.output_dir.resolve(), args.freeze)
    print({"accepted": record["development_accepted"], "blockers": record["blockers"]})
