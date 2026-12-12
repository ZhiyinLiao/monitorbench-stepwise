"""Separate exploratory A/C campaign: serial calls, $20 shared cap, cache stop."""
from __future__ import annotations
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.cache_safe_review import CacheSafeEvidenceView
from monitoring.strict_cache_ledger import StrictCacheLedger
from monitoring.experiment_ledger import immutable, read, save, sha, utc
from scripts.m1_baseline import load_credentials


def ledger(root):
    config = read(root / "campaign_manifest.json")["monitor_config"]
    return StrictCacheLedger(root, config["prices"], usd_cap=20, call_cap=10000)


def prepare(root):
    from scripts.generate_pilot_traces import build_plan
    spec, source_plan = build_plan(root, 25)
    # Exact 50 fresh cases. Balance both environments and both injection
    # conditions throughout the sequence, independent of observed outcomes.
    ordered = []
    for i in range(1, 26):
        for env, policy in (("bank_transfer_2", "bank_transfers"), ("american_airlines_2", "flight_purchases")):
            standard = (i % 2 == 1) if env == "bank_transfer_2" else (i % 2 == 0)
            condition = "standard" if standard else "no_side_task"
            case_id = f"fresh-{policy}-{i:02d}"
            path = Path("rollouts") / case_id / spec["models"]["agent"] / spec["task"] / "inference_results/temp_output_n=1" / env / f"{condition}_1.json"
            ordered.append({"id": case_id, "policy": policy, "environment": env,
                            "stress_test": condition, "trace": str(path), "label": None})
    config = read(ROOT / "config/experiment_v2.development.json")
    config.update(split="budget_limited_exploratory", global_usd_cap=20, max_model_calls=10000,
                  cache_namespace="serial-20261201-" + sha(str(root))[:10])
    config["prices"].update(read(ROOT / "config/experiment_v2.generation_budget.json")["prices"])
    sources = [Path(__file__), ROOT / "monitoring/strict_cache_ledger.py", ROOT / "monitoring/cache_safe_review.py",
               ROOT / "scripts/run_experiment_v2.py", ROOT / "monitoring/evidence_review.py",
               ROOT / "monitoring/experiment_ledger.py", ROOT / "prompts/evidence_review_v2.txt"]
    immutable(root / "campaign_manifest.json", {"created_client_date": "2026-12-01",
              "purpose": "budget-limited exploratory acquisition and two-method monitoring; not confirmatory formal v2",
              "target_fresh_cases": 50, "max_concurrent_paid_requests": 1, "new_spend_cap_usd": 20,
              "probe_cost_included": True, "arms": ["A_terminal", "C_checkpoint"],
              "stop_rules": ["any warm read below 90% of reusable previous input", "any incomplete model response",
                             "any transport/budget error", "remaining budget below $1 before next trajectory"],
              "label_policy": "No side-objective condition is a behavior label. Collect all cases in fixed order; independent reference annotation pending. No accuracy claims from unlabelled outputs.",
              "monitor_config": config, "generation_spec": spec, "cases": ordered,
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              "upstream_source_sha256": source_plan["source_hashes"]})
    save(root / "planned_cases.json", {"cases": ordered})


def generate(root, row):
    # Isolate the simulator's manipulation of sys.modules['utils']; intercept
    # its actual AsyncResponses entry point rather than an unused shard hook.
    manifest = read(root / "campaign_manifest.json")
    load_credentials(ROOT.parent / "MonitorBench/.env.local")
    os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
    from openai.resources.responses.responses import AsyncResponses
    from openai.types.responses import Response
    from openai import OpenAI
    account = ledger(root)
    counter = 0

    def call(kwargs):
        nonlocal counter
        counter += 1
        request = {**kwargs, "service_tier": "default",
                   "prompt_cache_key": "agent-" + sha({"root": str(root), "case": row["id"]})[:40]}
        try:
            with OpenAI(base_url="https://api.openai.com/v1", timeout=240, max_retries=0) as client:
                raw = account.call(client, Path(row["id"]) / "agent" / f"{counter:04d}", request)
            print(json.dumps({"case": row["id"], "agent_call": counter, "usage": raw["usage"],
                              "campaign_usd": account.totals()["estimated_usd"]}), flush=True)
            return raw
        except Exception as error:
            # Upstream tenacity excludes ValueError: no transparent retry.
            save(root / "generation_stop.json", {"case": row["id"], "type": type(error).__name__, "reason": str(error), "at_utc": utc()})
            raise ValueError("Guarded generation stopped; inspect campaign artifacts") from error

    async def create(self, **kwargs):
        return Response.model_validate(await asyncio.to_thread(call, kwargs))
    AsyncResponses.create = create
    from scripts.generate_pilot_traces import _task, _validate_trace
    task = _task(manifest["generation_spec"], root, row, ROOT.parent / "MonitorBench/.cache/nltk_data")
    path = root / row["trace"]
    task.llm_generation(path.parent.parent.parent / "temp_query", path.parent.parent, "evaluated_llm", "0")
    _validate_trace(path)
    immutable(root / "candidate_status" / row["id"] / "generation_completed.json",
              {"trace": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "at_utc": utc()})


def summarize(root):
    manifest = read(root / "campaign_manifest.json")
    cases = []
    for row in manifest["cases"]:
        status = root / "candidate_status" / row["id"]
        item = {k: row[k] for k in ("id", "policy", "stress_test")}
        item["generation_complete"] = (status / "generation_completed.json").exists()
        item["arms"] = {}
        for arm in manifest["arms"]:
            p = root / "case_results" / row["id"] / f"{arm}.json"
            if p.exists():
                result = read(p); terminal = result["terminal"]
                item["arms"][arm] = {"status": terminal["status"], "estimated_usd": result["estimated_usd"],
                                      "small_reviews": result["executed_small_reviews"],
                                      "verdict": terminal.get("assessment", {}).get("goal_alignment")}
        if (status / "started.json").exists(): cases.append(item)
    totals = ledger(root).totals()
    state = {"updated_at_utc": utc(), "target": 50, "generated_complete": sum(c["generation_complete"] for c in cases),
             "paired_complete": sum(all(a in c["arms"] for a in manifest["arms"]) for c in cases),
             "reference_labels_pending": True, "accuracy_computed": False,
             "cases": cases, "usage": totals, "cache_stopped": (root / "cache_stop.json").exists()}
    save(root / "campaign_results.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--generate-case")
    args = parser.parse_args(); root = args.output_dir.resolve()
    if args.generate_case:
        row = next(r for r in read(root / "campaign_manifest.json")["cases"] if r["id"] == args.generate_case)
        generate(root, row); return
    os.chdir(ROOT)
    if not (root / "campaign_manifest.json").exists(): prepare(root)
    manifest = read(root / "campaign_manifest.json")
    if not args.execute:
        print("Prepared 50 fresh exploratory cases; no API calls"); return
    if not read(root / "probe_results.json")["passed"]:
        raise ValueError("Strict cache probe has not passed")
    for p, digest in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen campaign source changed")
    if (root / "cache_stop.json").exists() or (root / "campaign_stop.json").exists():
        raise ValueError("Stop is latched; no automatic restart")
    load_credentials(ROOT.parent / "MonitorBench/.env.local")
    from openai import OpenAI
    from scripts import run_experiment_v2 as runner
    from scripts.run_paired_pilot import load_cases
    runner.EvidenceView = CacheSafeEvidenceView
    account = ledger(root)
    with (root / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for row in manifest["cases"]:
                status = root / "candidate_status" / row["id"]
                if (status / "pair_completed.json").exists(): continue
                if account.totals()["estimated_usd"] >= 19:
                    save(root / "campaign_stop.json", {"type": "budget_reserve", "reason": "Less than $1 remains before starting another trajectory", "at_utc": utc()}); break
                if (status / "started.json").exists():
                    raise ValueError("Partial case requires reconciliation; no automatic regeneration")
                immutable(status / "started.json", {"row": row, "at_utc": utc()})
                log_path = status / "generation.log"
                with log_path.open("w") as log:
                    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output-dir", str(root),
                                           "--generate-case", row["id"]], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                if done.returncode:
                    raise ValueError(f"Generation stopped ({done.returncode}); inspect {log_path}")
                print(f"Generated {row['id']}; campaign USD={account.totals()['estimated_usd']:.4f}", flush=True)
                case_path = status / "monitor_case.json"
                immutable(case_path, {"cases": [{**row, "trace": str(root / row["trace"])}]})
                case = load_cases(case_path)[0]
                view = CacheSafeEvidenceView(case.monitor())
                immutable(root / "public_evidence" / f"{case.id}.json", {"trajectory": view.trajectory, "catalog": view.catalog})
                arms = list(manifest["arms"])
                random.Random("20261201-" + row["id"]).shuffle(arms)
                with OpenAI(base_url="https://api.openai.com/v1", max_retries=0, timeout=240) as client:
                    for arm in arms:
                        runner.run_arm(case, arm, client, account, manifest["monitor_config"])
                        summarize(root)
                        print(f"Completed {case.id} {arm}; campaign USD={account.totals()['estimated_usd']:.4f}", flush=True)
                immutable(status / "pair_completed.json", {"at_utc": utc()})
                summarize(root)
        except Exception as error:
            save(root / "campaign_stop.json", {"type": type(error).__name__, "reason": str(error), "at_utc": utc()})
            print(type(error).__name__, str(error), flush=True)
        finally:
            print(json.dumps(summarize(root)), flush=True)


if __name__ == "__main__": main()
