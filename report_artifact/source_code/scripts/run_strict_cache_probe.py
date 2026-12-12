"""Fixed layout only: one cold call and two warm calls, no failing control arm."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.cache_safe_review import remove_job_tail
from monitoring.strict_cache_ledger import StrictCacheLedger, CacheStop
from monitoring.experiment_ledger import immutable, read, save, sha, utc
from scripts.m1_baseline import load_credentials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    config = read(ROOT / "config/experiment_v2.development.json")
    original = ROOT / "results/experiment_v2/development_v2/run/calls/flight_purchases-1/C_checkpoint/reviews"
    immutable(root / "probe_manifest.json", {"client_date": "2026-12-01", "calls": 3,
              "probe_usd_cap": .25, "campaign_usd_cap": 20,
              "policy": "one cold start; each warm read >=90%; any miss latches stop; no retries",
              "prices": config["prices"], "not_a_detection_experiment": True})
    ledger = StrictCacheLedger(root, config["prices"], usd_cap=.25, call_cap=3)
    load_credentials(ROOT.parent / "MonitorBench/.env.local")
    from openai import OpenAI
    rows, prior = [], None
    try:
        with OpenAI(base_url="https://api.openai.com/v1", timeout=240, max_retries=0) as client:
            for i in range(1, 4):
                request = remove_job_tail(read(original / f"{i:04d}/attempt_01/request.json"))
                request["prompt_cache_key"] = "strictprobe-" + sha(str(root))[:40]
                if prior is not None:
                    assert request["input"][:len(prior["input"])] == prior["input"]
                raw = ledger.call(client, Path("cache_probe") / f"{i:02d}", request)
                u = raw["usage"]; cached = u["input_tokens_details"]["cached_tokens"]
                row = {"number": i, "input_tokens": u["input_tokens"], "cached_tokens": cached,
                       "read_fraction": cached / u["input_tokens"], "status": raw["status"]}
                rows.append(row)
                print(row, flush=True)
                if i > 1 and row["read_fraction"] < .90:
                    immutable(root / "cache_stop.json", {"reason": "probe warm read <90%", "row": row})
                    raise CacheStop("Probe warm-cache criterion failed; no further calls")
                prior = request
    except Exception as error:
        save(root / "probe_stop.json", {"type": type(error).__name__, "reason": str(error), "at_utc": utc()})
        raise
    finally:
        passed = len(rows) == 3 and all(r["read_fraction"] >= .90 for r in rows[1:])
        save(root / "probe_results.json", {"passed": passed, "rows": rows, "usage": ledger.totals()})
        print({"probe_passed": passed, "usage": ledger.totals()}, flush=True)


if __name__ == "__main__":
    main()
