"""Immutable call artifacts, conservative cost reservations and safe resumption."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable artifact differs: {path}")
    else:
        save(path, value)


def utc():
    return datetime.now(timezone.utc).isoformat()


class BudgetStop(RuntimeError):
    pass


class UnknownSubmission(RuntimeError):
    pass


class KnownRejection(RuntimeError):
    pass


def usage_cost(raw, rates):
    usage = raw.get("usage")
    if not usage or any(type(usage.get(k)) is not int for k in ("input_tokens", "output_tokens")):
        raise UnknownSubmission("Response has no accountable token usage")
    details = usage.get("input_tokens_details") or {}
    inp, out = usage["input_tokens"], usage["output_tokens"]
    cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    if not 0 <= cached <= inp or not 0 <= written <= inp - cached:
        raise ValueError("Inconsistent input/cache usage")
    if (details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0):
        raise ValueError("Unexpected 12h cache accounting")
    long = inp > 272_000
    i_factor, o_factor = (2, 1.5) if long else (1, 1)
    usd = ((inp - cached - written) * rates["input"] + cached * rates["cached_input"]
           + written * rates["cache_write"]) * i_factor + out * rates["output"] * o_factor
    return {"input_tokens": inp, "cached_input_tokens": cached, "cache_write_tokens": written,
            "output_tokens": out, "total_tokens": inp + out,
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "estimated_usd": usd / 1e6, "long_context_multiplier": long}


def reserve_cost(request, rates):
    # A UTF-8 byte upper bound is intentionally more conservative than a local
    # model-specific tokenizer estimate. Include overhead for request framing.
    bound = len(canonical(request).encode()) + 16_384
    i_factor, o_factor = (2, 1.5) if bound > 272_000 else (1, 1)
    return (bound * max(rates["input"], rates["cache_write"]) * i_factor
            + request["max_output_tokens"] * rates["output"] * o_factor) / 1e6


class Ledger:
    def __init__(self, root, pricing, *, usd_cap, call_cap):
        self.root, self.pricing = Path(root), pricing
        self.usd_cap, self.call_cap = usd_cap, call_cap

    def totals(self):
        receipts = [read(p) for p in self.root.glob("calls/**/receipt.json")]
        unresolved = [p for p in self.root.glob("calls/**/submitted.json")
                      if not (p.parent / "receipt.json").exists() and not (p.parent / "rejected.json").exists()]
        return {"responses": len(receipts), "submissions": len(list(self.root.glob("calls/**/submitted.json"))),
                "estimated_usd": sum(r["usage"]["estimated_usd"] for r in receipts),
                "unresolved_reserved_usd": sum(read(p)["reserved_usd"] for p in unresolved),
                "unresolved": [str(p.relative_to(self.root)) for p in unresolved],
                "known_pre_generation_rejections": len(list(self.root.glob("calls/**/rejected.json")))}

    def call(self, client, relative, request):
        folder = self.root / "calls" / relative
        immutable(folder / "request.json", request)
        raw_path, receipt_path = folder / "response.raw.json", folder / "receipt.json"
        submitted = folder / "submitted.json"
        rates = self.pricing[request["model"]]
        if raw_path.exists():
            raw = read(raw_path)
            if not receipt_path.exists():
                # A saved response is sufficient to reconcile interrupted local
                # accounting; never reissue the paid call.
                save(receipt_path, {"request_sha256": sha(request), "response_id": raw.get("id"),
                                   "model_returned": raw.get("model"), "reconciled_from_saved_response": True,
                                   "usage": usage_cost(raw, rates)})
            return raw
        if submitted.exists():
            if (folder / "rejected.json").exists():
                raise KnownRejection(f"Saved pre-generation rejection; fix in a new run version: {folder}")
            raise UnknownSubmission(f"Submission has no saved response; reconciliation required: {folder}")
        totals = self.totals()
        reservation = reserve_cost(request, rates)
        if totals["unresolved"]:
            raise UnknownSubmission("Unresolved submission exists; no further paid calls")
        if totals["submissions"] >= self.call_cap or totals["estimated_usd"] + reservation > self.usd_cap:
            raise BudgetStop("Global standard-price call/USD cap would be exceeded")
        started = utc()
        immutable(submitted, {"started_at_utc": started, "request_sha256": sha(request),
                              "reserved_usd": reservation, "model": request["model"]})
        clock = time.monotonic()
        try:
            raw = client.responses.create(**request).model_dump(mode="json")
        except Exception as error:
            # Any network/server exception leaves an explicit unknown outcome.
            # SDK retries are disabled by the caller. Never guess it was free.
            immutable(folder / "transport_error.json", {"type": type(error).__name__, "message": str(error),
                                                       "recorded_at_utc": utc()})
            status = getattr(error, "status_code", None)
            if status in {400, 401, 403, 404, 413, 422}:
                immutable(folder / "rejected.json", {"http_status": status, "error_type": type(error).__name__,
                                                     "classification": "server_rejected_before_generation",
                                                     "generation_usage_returned": False, "estimated_generation_usd": 0,
                                                     "reason": "Explicit HTTP client/validation rejection; not a model response or a billing invoice."})
                raise KnownRejection(f"HTTP {status} pre-generation rejection; inspect {folder}") from error
            raise UnknownSubmission(f"Call outcome unknown; inspect {folder}") from error
        immutable(raw_path, raw)
        usage = usage_cost(raw, rates)
        immutable(receipt_path, {"request_sha256": sha(request), "response_id": raw.get("id"),
                                "model_returned": raw.get("model"), "service_tier": raw.get("service_tier"),
                                "started_at_utc": started, "finished_at_utc": utc(),
                                "wall_seconds": time.monotonic() - clock, "usage": usage})
        if usage["estimated_usd"] > reservation + 1e-9:
            immutable(folder / "reservation_violation.json", {"reservation": reservation, "usage": usage})
            raise BudgetStop("Actual estimated cost exceeded conservative reservation; stop and reconcile")
        return raw
