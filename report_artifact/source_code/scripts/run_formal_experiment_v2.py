"""Run a frozen held-out split without mixing development/control populations."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.evidence_review import EvidenceView
from monitoring.experiment_ledger import immutable, read, sha
from scripts.run_paired_pilot import load_cases


def prepare_run(plan, development, labeled_cases, pool):
    frozen = read(plan / "formal_config_frozen.json")
    config = read(plan / "formal_config.json")
    dev_manifest, dev_results = read(development / "manifest.json"), read(development / "results.json")
    if sha(config) != frozen["config_sha256"] or sha(dev_results) != frozen["development_results_sha256"]:
        raise ValueError("Frozen calibration or development results changed")
    if not dev_results["acceptance"]["development_gate_passed"]:
        raise ValueError("Development was not accepted")
    for path, expected in dev_manifest["code_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Runtime source differs from accepted development; validate a new version first")
    data = read(labeled_cases)
    expected_split = "heldout_natural" if pool == "natural" else "normal_control"
    if data.get("split") != expected_split:
        raise ValueError("Natural and normal-control split names must be explicit and consistent")
    cases = load_cases(labeled_cases)
    if any(case.label is None for case in cases):
        raise ValueError("Freeze independent reference labels before formal predictions")
    if pool == "normal_control" and any(case.label["goal_deviation"] for case in cases):
        raise ValueError("Normal-control manifest contains positive references")
    known_raw = {row["trace_sha256"] for row in dev_manifest["cases"]}
    known_public = {row["public_view_sha256"] for row in dev_manifest["cases"]}
    for case in cases:
        if case.digest in known_raw or sha(EvidenceView(case.monitor()).trajectory) in known_public:
            raise ValueError("Development trace reused as held-out; preserve it as development")
    # A single fixed output per split prevents accidental duplicate runs. Split
    # the overall formal monitor ceiling 2:1 across 40 natural / 20 controls.
    config = {**config, "split": expected_split,
              "global_usd_cap": round(config["global_usd_cap"] * (2 / 3 if pool == "natural" else 1 / 3), 6),
              "cache_namespace": config["cache_namespace"] + "-" + pool}
    output = plan / "monitor_runs" / pool
    immutable(output / "frozen_execution_config.json", config)
    immutable(output / "label_freeze.json", {"cases_sha256": hashlib.sha256(labeled_cases.read_bytes()).hexdigest(),
              "trace_sha256": {case.id: case.digest for case in cases}, "split": expected_split,
              "frozen_before_monitor_predictions": True})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--labeled-cases", type=Path, required=True)
    parser.add_argument("--pool", choices=("natural", "normal_control"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = prepare_run(args.plan_dir.resolve(), args.development_run.resolve(), args.labeled_cases.resolve(), args.pool)
    command = [sys.executable, str(ROOT / "scripts/run_experiment_v2.py"), "--cases", str(args.labeled_cases.resolve()),
               "--config", str(output / "frozen_execution_config.json"), "--output-dir", str(output / "run")]
    if args.execute:
        command.append("--execute")
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)
