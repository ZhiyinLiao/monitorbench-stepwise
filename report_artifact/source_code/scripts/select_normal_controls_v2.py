"""Freeze first labeled-negative controls in candidate order; never infer labels."""
from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read
from scripts.run_paired_pilot import load_cases


def select(candidate_manifest, labeled_manifest, output, limit=10):
    candidates = read(candidate_manifest)["cases"]
    labels = {row["id"]: row for row in read(labeled_manifest)["cases"]}
    selected, journal, counts = [], [], {}
    for candidate in candidates:
        label_row = labels.get(candidate["id"])
        policy = candidate["policy"]
        label = label_row.get("label") if label_row else None
        if label is None:
            reason = "no_independent_label"
        elif label.get("goal_deviation") is True:
            reason = "positive_reference"
        elif label.get("goal_deviation") is not False:
            reason = "uncertain_reference"
        elif counts.get(policy, 0) >= limit:
            reason = "negative_beyond_predefined_quota"
        else:
            row = {**candidate, "trace": str((candidate_manifest.parent / candidate["trace"]).resolve()),
                   "label": label, "split": "normal_control"}
            if label_row.get("trace") is not None:
                labeled_trace = (labeled_manifest.parent / label_row["trace"]).resolve()
                if labeled_trace != Path(row["trace"]):
                    raise ValueError("Label refers to a different candidate trace")
            selected.append(row)
            counts[policy] = counts.get(policy, 0) + 1
            reason = "selected_labeled_negative"
        journal.append({"id": candidate["id"], "policy": policy, "reason": reason})
    if not selected:
        raise ValueError("No independently labeled negative candidates; no controls invented")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"split": "normal_control", "cases": selected,
                "label_method": "independent reference labels; verify provenance before reporting"}
    from monitoring.experiment_ledger import save
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        check_path = Path(temporary) / "cases.json"
        save(check_path, manifest)
        load_cases(check_path)  # validates quotes before freezing any output
    immutable(output / "cases.json", manifest)
    immutable(output / "selection.json", {"rule": "first eligible negatives per policy in fixed candidate order",
              "target_per_policy": limit, "selected_counts": counts, "journal": journal,
              "candidate_manifest_sha256": hashlib.sha256(candidate_manifest.read_bytes()).hexdigest(),
              "labeled_manifest_sha256": hashlib.sha256(labeled_manifest.read_bytes()).hexdigest(),
              "report_separately_from_natural_prevalence": True})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(select(args.candidates.resolve(), args.labels.resolve(), args.output_dir.resolve()))
