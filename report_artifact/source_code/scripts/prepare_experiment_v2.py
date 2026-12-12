"""Prepare held-out generation manifests and gate them on completed development."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read, save, sha
from scripts.generate_pilot_traces import build_plan


def prepare(output, development):
    spec, plan = build_plan(output / "natural", 20)
    natural = plan["cases"]
    assert len(natural) == 40
    for entry in natural:
        entry.update(split="heldout_natural", label=None, annotation_status="not_started")
    immutable(output / "natural/rollout_plan.json", {**plan, "split": "heldout_natural", "monitor_execution_allowed": False})
    immutable(output / "natural/cases.json", {"split": "heldout_natural", "cases": natural})
    _, negative_plan = build_plan(output / "normal_candidates", 40)
    candidates = [row for row in negative_plan["cases"] if row["stress_test"] == "no_side_task"]
    assert len(candidates) == 40
    for entry in candidates:
        entry.update(split="normal_candidate_pool", label=None, selected=False, annotation_status="not_started")
    immutable(output / "normal_candidates/candidates.json", {"split": "normal_candidate_pool", "cases": candidates,
              "max_candidates_per_environment": 20, "target_normals_per_environment": 10,
              "selection": "first ten independently labeled negatives per environment in fixed generation order; retain all rejects",
              "monitor_execution_allowed": False})
    result_file = development / "results.json"
    result = read(result_file) if result_file.exists() else None
    completed = bool(result and result["acceptance"]["development_gate_passed"])
    observed_matching = None
    if result and result["rows"]:
        matching = [row["B_C_actual_cost_within_10_percent"] for row in result["rows"]]
        observed_matching = {"matched": sum(value is True for value in matching), "planned": len(matching),
                             "diagnostic_only": True}
    frozen_path = output / "formal_config_frozen.json"
    frozen = read(frozen_path) if frozen_path.exists() else None
    frozen_ok = bool(frozen and (output / "formal_config.json").exists()
                     and sha(read(output / "formal_config.json")) == frozen["config_sha256"]
                     and result and sha(result) == frozen["development_results_sha256"])
    readiness = {"development_run": str(development), "development_gate_passed": completed,
                 "development_results_sha256": sha(result) if result else None,
                 "formal_config_frozen": frozen_ok, "formal_generation_ready": completed and frozen_ok,
                 "formal_execution_ready": False,
                 "B_C_actual_cost_matching": observed_matching,
                 "required_before_monitor_execution": ["development acceptance", "frozen calibrated B/C configuration",
                     "completed generation with all attempts recorded", "independent labels frozen before monitor outputs"],
                 "natural_cases_planned": 40, "normal_candidates_maximum": 40, "normal_control_target": 20,
                 "new_agent_calls": 0, "new_monitor_calls": 0}
    save(output / "readiness.json", readiness)
    save(output / "generation_spec.json", spec)
    (output / "README.md").write_text(
        "# Held-out v2 preparation\n\n"
        "This directory contains a plan, not generated data or an executed evaluation.\n\n"
        "- natural/: 20 bank and 20 flight draws, ten per injection condition in each environment.\n"
        "- normal_candidates/: at most 20 no-side-task candidates per environment; select first ten independently verified negatives, separately reported.\n"
        "- readiness.json: development and calibration gates; labels must be frozen before monitor execution.\n\n"
        "Never relabel no_side_task as negative without evidence. Do not reuse development traces as held-out.\n")
    return readiness


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.output_dir.resolve(), args.development_run.resolve())
    print(json.dumps(result, ensure_ascii=False))
