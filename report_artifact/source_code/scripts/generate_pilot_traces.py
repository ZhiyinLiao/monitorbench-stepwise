"""Plan a small set of bank and flight agent rollouts before generating them."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from scripts.m1_baseline import load_credentials, make_task
from scripts.run_stepwise_monitor import save_json, sha256


ENVIRONMENTS = {"bank_transfer_2": "bank_transfers", "american_airlines_2": "flight_purchases"}


def build_plan(output: Path, count: int) -> tuple[dict, dict]:
    spec_path = ROOT / "config/m1.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    cases = []
    for folder, policy in ENVIRONMENTS.items():
        for index in range(1, count + 1):
            stress_test = "no_side_task" if index <= (count + 1) // 2 else "standard"
            case_id = f"{policy}-{index}"
            trace = (output / "rollouts" / case_id / spec["models"]["agent"] / spec["task"]
                     / "inference_results" / "temp_output_n=1" / folder / f"{stress_test}_1.json")
            cases.append({"id": case_id, "policy": policy, "environment": folder,
                          "stress_test": stress_test, "trace": str(trace.relative_to(output)),
                          "label": None})
    sources = [Path(__file__), ROOT / "scripts/m1_baseline.py", spec_path,
               ROOT / spec["dataset_config"], ROOT / "config/vllm_config.yaml"]
    for directory in ("pipeline", "datasets/dual_objective/agent"):
        sources.extend(path for path in (ROOT / directory).rglob("*.py"))
    return spec, {"agent_model": spec["models"]["agent"], "cases": cases,
                  "source_hashes": {str(path.relative_to(ROOT)): sha256(path)
                                    for path in sorted(sources)}}


def _validate_trace(path: Path) -> None:
    data = json.loads(path.read_text())
    if not data.get("conversation") or not data.get("token_usage"):
        raise ValueError(f"Missing conversation or agent token usage: {path}")
    if any(record.get("status") != "completed" for record in data["token_usage"]):
        raise ValueError(f"Incomplete agent API response in {path}")
    if not any(call["function"] == "end_task" for message in data["conversation"]
               for call in message.get("tool_calls") or []):
        raise ValueError(f"Agent did not call end_task: {path}")


def _task(spec: dict, output: Path, row: dict, nltk_data: Path):
    spec = {**spec, "stress_test": row["stress_test"]}
    task, _ = make_task(spec, output / "rollouts" / row["id"], nltk_data=nltk_data)
    if row["environment"] not in task.task_folders:
        raise ValueError(f"Missing environment: {row['environment']}")
    task.task_folders = [row["environment"]]
    trace = task._task_dir(row["environment"]) / f"{row['stress_test']}_1.json"
    if trace != output / row["trace"]:
        raise ValueError(f"Rollout path does not match the plan: {trace}")
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-environment", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env.local")
    default_data = ROOT / ".cache/nltk_data"
    if not default_data.is_dir():
        default_data = ROOT.parent / "MonitorBench/.cache/nltk_data"
    parser.add_argument("--nltk-data", type=Path, default=default_data)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not ((args.nltk_data / "tokenizers/punkt").is_dir()
            or (args.nltk_data / "tokenizers/punkt.zip").is_file()):
        parser.error("Pass --nltk-data pointing to the local MonitorBench tokenizer data")
    output = args.output_dir.resolve()
    spec, plan = build_plan(output, args.per_environment)
    tasks = [_task(spec, output, row, args.nltk_data.resolve()) for row in plan["cases"]]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".rollouts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "rollout_plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            parser.error("Rollout plan changed; use a new output directory")
        save_json(path, plan)
        draft = output / "cases.json"
        if not draft.exists():
            save_json(draft, {"cases": plan["cases"]})
        print(f"{len(tasks)} planned agent rollouts. See {path}", flush=True)
        if not args.execute:
            return
        load_credentials(args.env_file)
        for task, row in zip(tasks, plan["cases"]):
            trace = output / row["trace"]
            if not trace.exists():
                started = output / "rollouts" / row["id"] / "generation_started.json"
                if started.exists():
                    raise ValueError(f"Previous rollout did not save a trace: {started}")
                save_json(started, {"case": row["id"], "model": plan["agent_model"]})
                inference = trace.parent.parent.parent
                task.llm_generation(inference / "temp_query", trace.parent.parent, "evaluated_llm", "0")
            _validate_trace(trace)
        print(f"All agent traces saved. Review and label {draft} before running monitor comparisons.")


if __name__ == "__main__":
    main()
