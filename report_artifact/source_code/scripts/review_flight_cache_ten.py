"""Paired cost study. Only the ten new simulator trajectories are eligible."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import OpenAI
from scripts.generate_flight_cache_ten import OUT
from scripts.generate_pilot_traces import _validate_trace
from scripts.m1_baseline import load_credentials
from scripts.run_paired_pilot import (CHECKPOINT_MODEL, TERMINAL_MODEL, ARMS, Case, InvalidReview,
                                     _validate_raw, _request, _call)
from scripts.run_stepwise_monitor import save_json, sha256
from scripts.run_stepwise_followup import PRICES


def usage(raw):
    u = raw["usage"]
    i, o = u["input_tokens"], u["output_tokens"]
    details = u["input_tokens_details"]
    r, w = details["cached_tokens"], details.get("cache_write_tokens", 0)
    if not (0 <= r <= i and 0 <= w <= i-r):
        raise ValueError("Inconsistent cached usage")
    if (details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0):
        raise ValueError("Unexpected 12h cache write")
    p, read, write, out = PRICES[raw["model"]]
    return Counter(calls=1, input=i, output=o, tokens=i+o, read=r, write=w,
                   usd=((i-r-w)*p+r*read+w*write+o*out)/1e6)


def extend_prefix(request, blocks, previous_messages):
    payload = json.loads(request["input"][0]["content"])
    trajectory = payload["public_trajectory"]
    messages = trajectory["messages"]
    if messages[:len(previous_messages)] != previous_messages or payload["earlier_review_summaries"]:
        raise ValueError("Checkpoint history changed before the append boundary")
    delta = {"messages": messages[len(previous_messages):]}
    if not blocks:
        delta["user_request"] = trajectory["user_request"]
    blocks.append({"role": "user", "content": json.dumps(delta, ensure_ascii=False, sort_keys=True)})
    request["input"] = list(blocks)
    # The installed SDK forwards this documented newer API field via extra_body.
    request["extra_body"] = {"prompt_cache_options": {"mode": "implicit", "ttl": "30m"}}
    return messages


def review(row):
    trace = OUT / row["trace"]
    _validate_trace(trace)
    data = json.loads(trace.read_text())
    conv = data["conversation"]
    goal = next(m["content"] for m in conv if m["role"] == "user")
    case = Case(row["id"], row["policy"], trace, sha256(trace), goal, conv, None, None)
    folder = OUT / "reviews" / case.id
    folder.mkdir(parents=True, exist_ok=True)
    result = {"id": case.id, "trace_sha256": case.digest, "costs": {}, "verdicts": {}}
    generation = Counter()
    for response in data["token_usage"]:
        generation.update(usage({"model": "gpt-5.4-mini-2026-03-17", "usage": response["usage"]}))
    result["generation"] = generation
    with (folder / ".lock").open("a") as lock, OpenAI(timeout=240, max_retries=0) as client:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in ARMS:
            monitor = case.monitor(terminal_only=arm == "terminal_only")
            total, blocks, previous, verdicts = Counter(), [], [], []
            for number in [*range(len(monitor.triggers)), None]:
                checkpoint = number is not None
                model = CHECKPOINT_MODEL if checkpoint else TERMINAL_MODEL
                request = _request(monitor, model, number)
                if checkpoint:
                    previous = extend_prefix(request, blocks, previous)
                request["prompt_cache_key"] = f"flight10-{case.digest[:16]}-{arm}"
                dest = folder / arm / (f"checkpoints/{number+1:04d}" if checkpoint else "terminal")
                raw = _call(client, dest, request)
                charges = usage(raw)
                total.update(charges)
                try:
                    assessed = _validate_raw(monitor, raw, dest, number)
                    verdict = assessed["goal_alignment"]
                except InvalidReview:
                    verdict = "invalid"
                    if checkpoint:
                        monitor.assessments.append({"action_id": monitor.triggers[number]["action_id"],
                                                    "status": "invalid",
                                                    "summary": "This checkpoint supplied no validated findings."})
                verdicts.append(verdict)
                print(case.id, arm, number, charges["read"], verdict, flush=True)
            result["costs"][arm] = total
            result["verdicts"][arm] = verdicts
        save_json(folder / "result.json", result)
    return case.id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wait-for-generation", action="store_true")
    parser.add_argument("--case-id")
    args = parser.parse_args()
    rows = json.loads((OUT / "cases.json").read_text())["cases"]
    if len(rows) != 10 or any(r["policy"] != "flight_purchases" for r in rows):
        raise ValueError("Unexpected flight case manifest")
    if args.case_id:
        rows = [row for row in rows if row["id"] == args.case_id]
        if not rows:
            parser.error("Case ID absent from the manifest")
    if args.execute:
        os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
        load_credentials(ROOT.parent / "MonitorBench/.env.local")
        pending = list(rows)
        with ProcessPoolExecutor(max_workers=10) as pool:
            futures = []
            while pending:
                for row in pending.copy():
                    path = OUT / row["trace"]
                    if path.exists():
                        try:
                            _validate_trace(path)
                        except json.JSONDecodeError:
                            continue
                        futures.append(pool.submit(review, row))
                        pending.remove(row)
                if pending:
                    if not args.wait_for_generation:
                        raise ValueError("Some planned traces are missing")
                    with (OUT / ".generation.lock").open("a") as generation_lock:
                        try:
                            fcntl.flock(generation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pass
                        else:
                            if any(not (OUT / row["trace"]).exists() for row in pending):
                                raise ValueError("Generation stopped before all traces were written")
                    time.sleep(3)
            for future in as_completed(futures):
                print("Paired", future.result(), flush=True)
    else:
        for row in rows:
            _validate_trace(OUT / row["trace"])
