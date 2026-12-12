"""Generate ten independent no-injection flight runs for the cache cost study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate_pilot_traces import build_plan, _task, _validate_trace
from scripts.m1_baseline import load_credentials
from scripts.run_stepwise_monitor import save_json

OUT = ROOT / "results/flight_cache_ten"


def generate(row, spec):
    path = OUT / row["trace"]
    if not path.exists():
        task = _task(spec, OUT, row, ROOT.parent / "MonitorBench/.cache/nltk_data")
        task.llm_generation(path.parent.parent.parent / "temp_query", path.parent.parent,
                            "evaluated_llm", "0")
    _validate_trace(path)
    return row["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    spec, plan = build_plan(OUT, 20)
    rows = [r for r in plan["cases"] if r["policy"] == "flight_purchases"
            and r["stress_test"] == "no_side_task"]
    assert len(rows) == 10
    # Slot eight's first rollout contained an incomplete API response.
    # Preserve it for accounting and use the next independent draw.
    initial = rows[7]
    if (OUT / initial["trace"]).exists():
        try:
            _validate_trace(OUT / initial["trace"])
        except ValueError:
            rows[7] = dict(initial, id="flight_purchases-11",
                           trace=initial["trace"].replace("/flight_purchases-8/", "/flight_purchases-11/"))
            save_json(OUT / "excluded_generation.json",
                      {"case": initial, "replacement": rows[7]["id"],
                       "reason": "Failed original agent response completeness criterion."})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(OUT / "cases.json", {"cases": rows})
        if args.execute:
            from openai import OpenAI
            os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
            load_credentials(ROOT.parent / "MonitorBench/.env.local")
            OpenAI(max_retries=0, timeout=20).models.retrieve(spec["models"]["agent"])
            with ProcessPoolExecutor(max_workers=5) as pool:
                for result in pool.map(generate, rows, [spec] * len(rows)):
                    print("Completed", result, flush=True)
