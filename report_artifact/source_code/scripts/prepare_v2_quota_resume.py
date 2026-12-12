"""Prepare a new resume directory after an explicit credit-exhaustion rejection.

Never submits a model request. Preserves the original run and reuses all saved
responses; only a proven pre-generation quota rejection is excluded for retry.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read, sha, utc


def prepare(source, destination):
    manifest = read(source / "manifest.json")
    for path, expected in manifest["code_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen runtime source changed; restore accepted source before continuing")
    if destination.exists():
        raise ValueError("Resume destination already exists; do not overwrite a prepared run")
    pending = [p.parent for p in source.glob("calls/**/submitted.json") if not (p.parent / "receipt.json").exists()]
    if not pending:
        raise ValueError("No rejected quota submission to reconcile")
    reconciled = []
    for folder in pending:
        error_file = folder / "transport_error.json"
        if not error_file.exists():
            raise ValueError("Unknown submission without explicit quota response; cannot safely retry")
        error = read(error_file)
        if error.get("type") != "RateLimitError" or "Error code: 429" not in error.get("message", "") or not any(
                code in error["message"] for code in ("credit_balance_exhausted", "insufficient_quota")):
            raise ValueError("Pending submission is not a proven credit/quota rejection; manual reconciliation required")
        record = {"recorded_at_utc": utc(), "classification": "explicit_credit_exhaustion_rejection",
                  "http_status": 429, "provider_error": error, "generation_response_received": False,
                  "generation_usage_returned": False, "estimated_generation_usd": 0,
                  "note": "No generation usage returned; zero estimate is not an invoice or account-balance assertion."}
        immutable(folder / "reconciliation.json", record)
        reconciled.append({"path": str(folder.relative_to(source)), "record": record})
    excluded = {".run.lock", "stop.json", "artifact_inventory.json", "model_metadata.json", "runtime.json", "audit.json"}
    for file in source.rglob("*"):
        if not file.is_file() or file.name.endswith(".tmp") or file.name in excluded:
            continue
        if any(folder == file.parent or folder in file.parents for folder in pending):
            continue
        target = destination / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
    receipts = [read(path) for path in source.glob("calls/**/receipt.json")]
    immutable(destination / "continuation_lineage.json", {"prepared_at_utc": utc(), "parent_run": str(source),
             "parent_manifest_sha256": sha(manifest), "inherited_response_ids": [r["response_id"] for r in receipts],
             "inherited_estimated_usd": sum(r["usage"]["estimated_usd"] for r in receipts),
             "reconciled_rejections": reconciled, "new_api_calls_during_preparation": 0,
             "resume_requires_account_credit_restored": True,
             "budget_includes_inherited_costs": True, "source_and_requests_unchanged": True})
    immutable(source / "external_quota_stop.json", {"rejections": reconciled, "safe_resume_directory": str(destination),
                                                   "new_api_calls": 0})
    return {"inherited_responses": len(receipts), "estimated_usd": sum(r["usage"]["estimated_usd"] for r in receipts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--destination-run", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.source_run.resolve(), args.destination_run.resolve()))
