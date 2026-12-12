"""Subprocess entry: audit and cap every synthetic agent Responses call.

No changes to upstream simulator/provider code are required. This wrapper is
selected explicitly by generate_experiment_v2.py, never by legacy experiments.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import immutable, read, sha, utc, reserve_cost, usage_cost


def guarded_call(request):
    from openai import OpenAI
    root = Path(os.environ["V2_GENERATION_LEDGER"])
    case_id = os.environ["V2_GENERATION_CASE"]
    config = read(root / "generation_budget.json")
    if request["model"] not in config["prices"]:
        raise ValueError("Unexpected generation model; not priced or authorized by this manifest")
    rates = config["prices"][request["model"]]
    request = {**request, "service_tier": "default"}
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".calls.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = [(p, read(p)) for p in root.glob("calls/**/receipt.json")]
        submissions = list(root.glob("calls/**/submitted.json"))
        pending = [p for p in submissions if not (p.parent / "receipt.json").exists() and not (p.parent / "rejected.json").exists()]
        if pending:
            raise ValueError("Unknown generation submission exists; reconcile before any retry")
        inherited = 0
        parent = None
        if request.get("previous_response_id"):
            matches = [(p, r) for p, r in receipts if r["response_id"] == request["previous_response_id"]]
            if len(matches) != 1:
                raise ValueError("Cannot bound inherited conversation; parent response not in this generation ledger")
            parent, record = matches[0]
            inherited = record["usage"]["input_tokens"] + record["usage"]["output_tokens"]
        # The base reservation bounds newly supplied data. Prior Responses state
        # is server-side and must also be reserved; do not price just the delta.
        additional = inherited * max(rates["input"], rates["cache_write"]) * 2 / 1e6
        reservation = reserve_cost(request, rates) * (2 if inherited > 200_000 else 1) + additional
        spent = sum(r["usage"]["estimated_usd"] for _, r in receipts)
        if len(submissions) >= config["max_model_calls"] or spent + reservation > config["global_usd_cap"]:
            raise ValueError("Generation call/USD cap reached before submission")
        number = 1 + len(list((root / "calls" / case_id).glob("*/submitted.json")))
        folder = root / "calls" / case_id / f"{number:04d}"
        immutable(folder / "request.json", request)
        immutable(folder / "submitted.json", {"started_at_utc": utc(), "request_sha256": sha(request),
                                               "reserved_usd": reservation, "inherited_token_bound": inherited,
                                               "parent_receipt": str(parent.relative_to(root)) if parent else None})
        started = time.monotonic()
        try:
            with OpenAI(base_url="https://api.openai.com/v1", timeout=240, max_retries=0) as client:
                raw = client.responses.create(**request).model_dump(mode="json")
        except Exception as error:
            status = getattr(error, "status_code", None)
            immutable(folder / "transport_error.json", {"error_type": type(error).__name__, "message": str(error), "http_status": status})
            if status in {400, 401, 403, 404, 413, 422}:
                immutable(folder / "rejected.json", {"http_status": status, "generation_usage_returned": False,
                                                     "estimated_generation_usd": 0})
            # ValueError is excluded by the upstream retry decorator. Never let
            # it transparently repeat a paid or unknown submission.
            raise ValueError(f"Generation transport stopped; inspect {folder}") from error
        immutable(folder / "response.raw.json", raw)
        usage = usage_cost(raw, rates)
        immutable(folder / "receipt.json", {"request_sha256": sha(request), "response_id": raw.get("id"),
                                             "model_returned": raw.get("model"), "service_tier": raw.get("service_tier"),
                                             "finished_at_utc": utc(), "wall_seconds": time.monotonic() - started, "usage": usage})
        if usage["estimated_usd"] > reservation + 1e-9:
            raise ValueError("Generation reservation exceeded; stop for reconciliation")
        return raw


def install_guard():
    from openai.resources.responses.responses import AsyncResponses
    from openai.types.responses import Response

    async def create(self, **kwargs):
        raw = await asyncio.to_thread(guarded_call, kwargs)
        return Response.model_validate(raw)

    AsyncResponses.create = create


if __name__ == "__main__":
    install_guard()
    from pipeline.generation.run import main
    main()
