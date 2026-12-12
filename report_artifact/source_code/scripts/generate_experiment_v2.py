"""Execute frozen synthetic rollout plans with per-call budget/logging guard."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read, save, sha, utc
from scripts.generate_pilot_traces import _task, _validate_trace
from scripts.m1_baseline import load_credentials


def guarded_shard(**kwargs):
    command = [sys.executable, "-m", "scripts.agent_generation_v2_entry"]
    mapping = {"input_path": "input_path", "output_path": "output_path", "model": "model", "backend": "backend",
               "temperature": "temperature", "top_p": "top_p", "max_tokens": "max_tokens", "rollout_number": "n",
               "seed": "seed", "tensor_parallel": "tp", "devices": "devices", "gpu_memory_utilization": "gpu_memory_utilization",
               "max_model_len": "max_model_len", "rope_scaling": "rope_scaling"}
    for key, argument in mapping.items():
        command.extend(["--" + argument, str(kwargs[key])])
    with open(kwargs["log_path"], "w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return kwargs["shard_idx"], result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--pool", choices=("natural", "normal_candidates"), default="natural")
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT.parent / "MonitorBench/.env.local")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = args.plan_dir.resolve()
    budget = read(args.budget)
    inputs = plan / args.pool
    file = inputs / ("cases.json" if args.pool == "natural" else "candidates.json")
    rows = read(file)["cases"]
    spec = read(plan / "generation_spec.json")
    ledger = plan / "generation_ledger"
    immutable(ledger / "generation_budget.json", budget)
    if not args.execute:
        print(f"Prepared {len(rows)} {args.pool} candidates; no API calls")
        return
    development = read(args.development_run / "results.json")
    if not development["acceptance"]["development_gate_passed"]:
        parser.error("Development acceptance failed; formal generation not started")
    if not (plan / "formal_config_frozen.json").exists():
        parser.error("Freeze calibrated formal monitor configuration before collecting formal data")
    frozen = read(plan / "formal_config_frozen.json")
    if not (plan / "formal_config.json").exists() or sha(read(plan / "formal_config.json")) != frozen["config_sha256"]:
        parser.error("Formal configuration differs from frozen digest")
    if sha(development) != frozen["development_results_sha256"]:
        parser.error("Development results differ from formal calibration freeze")
    load_credentials(args.env_file)
    os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
    os.environ["V2_GENERATION_LEDGER"] = str(ledger)
    os.chdir(ROOT)
    import pipeline.base as base
    base.run_single_shard = guarded_shard
    nltk = ROOT.parent / "MonitorBench/.cache/nltk_data"
    journal = []
    with (plan / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for row in rows:
                folder = inputs / "candidate_status" / row["id"]
                trace = inputs / row["trace"]
                os.environ["V2_GENERATION_CASE"] = args.pool + "-" + row["id"]
                if trace.exists():
                    _validate_trace(trace)
                    journal.append({"id": row["id"], "status": "completed", "reused": True})
                    continue
                if (folder / "started.json").exists():
                    raise ValueError("Unfinished started candidate is retained for reconciliation, not silently regenerated")
                immutable(folder / "started.json", {"started_at_utc": utc(), "row": row})
                task = _task(spec, inputs, row, nltk)
                task.llm_generation(trace.parent.parent.parent / "temp_query", trace.parent.parent, "evaluated_llm", "0")
                _validate_trace(trace)
                immutable(folder / "completed.json", {"finished_at_utc": utc(), "trace": str(trace)})
                journal.append({"id": row["id"], "status": "completed", "reused": False})
                save(inputs / "generation_journal.json", journal)
        except Exception as error:
            save(inputs / "generation_stop.json", {"recorded_at_utc": utc(), "error_type": type(error).__name__, "reason": str(error)})
            raise
        finally:
            save(inputs / "generation_journal.json", journal)


if __name__ == "__main__":
    main()
