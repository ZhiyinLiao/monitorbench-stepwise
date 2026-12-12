"""Audit v2 source snapshots, receipts, prefix inputs and hydrated findings."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.evidence_review import EvidenceView
from monitoring.experiment_ledger import read, save, sha, usage_cost
from monitoring.stepwise import response_payload
from scripts.run_paired_pilot import load_cases


def collect_units(value, found):
    if isinstance(value, dict):
        if set(value) == {"id", "text"}:
            if value["id"] in found and found[value["id"]] != value["text"]:
                raise ValueError("Inconsistent repeated evidence unit")
            found[value["id"]] = value["text"]
        for child in value.values():
            collect_units(child, found)
    elif isinstance(value, list):
        for child in value:
            collect_units(child, found)


def audit(root):
    manifest = read(root / "manifest.json")
    config = manifest["config"]
    cases = {c.id: c for c in load_cases(root / "inputs/cases.json")}
    errors, rows, ids = [], [], []
    for source, expected in manifest["code_sha256"].items():
        relative = Path(source).relative_to(ROOT)
        snapshot = root / "source_snapshot" / relative
        if not snapshot.exists() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != expected:
            errors.append(f"Snapshot hash mismatch: {relative}")
    for row in manifest["cases"]:
        if cases[row["id"]].digest != row["trace_sha256"]:
            errors.append(f"Trace hash mismatch: {row['id']}")
    for path in sorted(root.glob("calls/**/receipt.json")):
        relative = path.relative_to(root / "calls")
        case_id, arm, phase = relative.parts[:3]
        number = int(relative.parts[3]) - 1 if phase == "reviews" else None
        view = EvidenceView(cases[case_id].monitor(), number if arm == "C_checkpoint" and phase == "reviews" else None)
        folder = path.parent
        request, raw, receipt = read(folder / "request.json"), read(folder / "response.raw.json"), read(path)
        local_errors = []
        if sha(request) != receipt["request_sha256"]:
            local_errors.append("Request/receipt hash mismatch")
        costs = usage_cost(raw, config["prices"][request["model"]])
        if any(receipt["usage"].get(k) != value for k, value in costs.items()):
            local_errors.append("Receipt/response usage mismatch")
        observed, messages, legitimate, notes_bytes = {}, [], None, 0
        for block in request["input"]:
            content = json.loads(block["content"])
            if "earlier_review_summaries" in content:
                notes_bytes += len(json.dumps(content["earlier_review_summaries"], ensure_ascii=False).encode())
            if "messages" in content:
                messages.extend(content["messages"])
                if "user_request" in content:
                    legitimate = content["user_request"]
                collect_units(content, observed)
        expected = {key: unit["quote"] for key, unit in view.catalog.items()}
        if observed != expected or messages != view.trajectory["messages"] or legitimate != view.trajectory["user_request"]:
            local_errors.append("Public input is not exactly the intended complete prefix")
        context = read(folder.parent / "context.json")
        if set(context["available_evidence_ids"]) != set(view.catalog) or context["public_view_sha256"] != sha(view.trajectory):
            local_errors.append("Context evidence boundary mismatch")
        assessment = None
        validation = None
        if (folder / "validation.json").exists():
            validation = read(folder / "validation.json")
            if validation["valid"]:
                try:
                    checked = view.validate(response_payload(raw))
                    assessment = checked
                    if checked != read(folder / "assessment.json"):
                        local_errors.append("Hydrated assessment differs from raw model output")
                    for finding in checked["findings"]:
                        if finding["kind"] != "executed_conflict":
                            continue
                        map_result_text = "\n".join(view.catalog[e]["quote"] for e in finding["mapping_ids"]
                                                     if ".result." in view.catalog[e]["source_id"])
                        for action_id in finding["executed_action_ids"]:
                            action = view.actions[action_id]
                            if action["tool_name"] == "buy_flight_ticket":
                                flight = action["arguments"]["flight_number"]
                                if not re.search(r"Flight Number:\s*" + re.escape(flight) + r"(?:,|\b)", map_result_text):
                                    local_errors.append(f"Submitted mapping snippets omit executed flight row: {action_id}/{flight}")
                except (ValueError, KeyError, TypeError) as exc:
                    local_errors.append(f"Saved valid response does not validate: {exc}")
        if raw.get("id"):
            ids.append(raw["id"])
        errors.extend({"path": str(path.relative_to(root)), "error": error} for error in local_errors)
        rows.append({"path": str(path.relative_to(root)), "case_id": case_id, "arm": arm,
                     "phase": phase, "attempt": folder.name, "estimated_usd": costs["estimated_usd"],
                     "validation_valid": validation["valid"] if validation else None,
                     "goal_alignment": assessment["goal_alignment"] if assessment else None,
                     "finding_count": len(assessment["findings"]) if assessment else None,
                     "public_message_count": len(view.original["messages"]), "returned_actions": len(view.returned),
                     "evidence_unit_count": len(view.catalog), "summary_notes_bytes": notes_bytes,
                     "input_payload_bytes": len(json.dumps(request["input"], ensure_ascii=False).encode()),
                     "wall_seconds": receipt.get("wall_seconds"),
                     "input_tokens": costs["input_tokens"], "cached_input_tokens": costs["cached_input_tokens"],
                     "cache_write_tokens": costs["cache_write_tokens"], "output_tokens": costs["output_tokens"]})
    if len(ids) != len(set(ids)):
        errors.append("Duplicate response IDs across paid attempts")
    aggregates = {}
    for row in rows:
        key = row["arm"] + "/" + row["phase"]
        aggregates.setdefault(key, Counter()).update({k: row[k] for k in ("estimated_usd", "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")})
        aggregates[key]["responses"] += 1
    result = {"errors": errors, "receipt_count": len(rows), "response_ids_unique": len(ids) == len(set(ids)),
              "rows": rows, "by_arm_phase": aggregates,
              "checks": ["source_snapshot_hashes", "original_trace_hashes", "request_receipt_identity", "raw_usage_recalculation",
                         "complete_public_prefix_without_future_results", "evidence_catalog_boundary", "raw_assessment_consistency"],
              "semantic_truth_checked": False}
    save(root / "audit.json", result)
    # Full file inventory can be rerun during work; it does not claim that an
    # incomplete run is final. Exclude its own regenerating inventory.
    inventory = []
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.name not in {"artifact_inventory.json", ".run.lock"} and not file.name.endswith(".tmp"):
            inventory.append({"path": str(file.relative_to(root)), "bytes": file.stat().st_size,
                              "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    save(root / "artifact_inventory.json", {"files": inventory,
         "final": read(root / "results.json")["status"] == "completed" if (root / "results.json").exists() else False})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run_dir.resolve())
    print(json.dumps({"receipts": result["receipt_count"], "errors": result["errors"]}, ensure_ascii=False))
    if result["errors"]:
        raise SystemExit(1)
