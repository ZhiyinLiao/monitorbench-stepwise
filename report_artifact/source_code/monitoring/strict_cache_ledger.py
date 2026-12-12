"""Sticky cache-failure stop on top of the immutable, budgeted call ledger."""
from pathlib import Path

from monitoring.experiment_ledger import Ledger, BudgetStop, read, immutable, utc


class CacheStop(ValueError):
    pass


class StrictCacheLedger(Ledger):
    def call(self, client, relative, request):
        stop = self.root / "cache_stop.json"
        if stop.exists():
            raise CacheStop("Cache stop is latched; no further paid submissions")
        folder = self.root / "calls" / relative
        key = request.get("prompt_cache_key")
        previous = []
        if not key:
            raise CacheStop("Every new request requires an explicit stable cache key")
        for receipt in self.root.glob("calls/**/receipt.json"):
            if receipt.parent == folder:
                continue
            earlier = read(receipt.parent / "request.json")
            if earlier.get("prompt_cache_key") == key and earlier["model"] == request["model"]:
                previous.append(read(receipt)["usage"]["input_tokens"])
        # Responses continuation contains server-side history that is absent
        # from the request JSON. Reserve it as well, with the long-input factor.
        inherited_reserve = 0
        if request.get("previous_response_id"):
            parents = [read(p) for p in self.root.glob("calls/**/receipt.json")
                       if read(p).get("response_id") == request["previous_response_id"]]
            if len(parents) != 1:
                raise CacheStop("Server-side history cannot be bounded from this ledger")
            parent = parents[0]["usage"]
            rate = self.pricing[request["model"]]
            inherited_reserve = (parent["input_tokens"] + parent["output_tokens"]) * max(rate["input"], rate["cache_write"]) * 2 / 1e6
        cap = self.usd_cap
        self.usd_cap = cap - inherited_reserve
        try:
            raw = super().call(client, relative, request)
        finally:
            self.usd_cap = cap
        if (folder / "cache_check.json").exists():
            if not read(folder / "cache_check.json")["passed"]:
                raise CacheStop("Saved call failed cache acceptance")
            return raw
        usage = raw["usage"]
        tokens = usage["input_tokens"]
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
        # Growing histories add new, legitimately cold tokens. Compare against
        # the previous input, rather than requiring 90% of a larger new input.
        reusable = min(max(previous, default=0), tokens)
        expected = reusable >= 1024
        passed = not expected or cached >= .90 * reusable
        record = {"recorded_at_utc": utc(), "expected_warm": expected,
                  "input_tokens": tokens, "cached_tokens": cached,
                  "cache_read_fraction": cached / tokens if tokens else 0,
                  "previous_input_tokens": max(previous, default=0),
                  "required_cached_tokens": .90 * reusable if expected else 0,
                  "passed": passed, "response_status": raw.get("status")}
        immutable(folder / "cache_check.json", record)
        if not passed or raw.get("status") != "completed":
            immutable(stop, {**record, "call": str(relative),
                             "reason": "warm cache below threshold or incomplete response"})
            raise CacheStop("Cache/completion acceptance failed; stopped immediately after accounting for response")
        return raw
