"""Cache-layout revision only; leave the frozen v2 experiment untouched."""
from __future__ import annotations

import json
from copy import deepcopy

from monitoring.evidence_review import EvidenceView


def remove_job_tail(request):
    request = deepcopy(request)
    tail = json.loads(request["input"][-1]["content"])
    assert set(tail) == {"earlier_review_summaries", "review_instance"}
    request["input"].pop()
    if tail["earlier_review_summaries"]:
        request["input"].append({"role": "user", "content": json.dumps(
            {"earlier_review_summaries": tail["earlier_review_summaries"]}, ensure_ascii=False, sort_keys=True)})
    return request


class CacheSafeEvidenceView(EvidenceView):
    def request(self, *, model, notes, cache_key, max_output_tokens, blocks=None, instance="terminal"):
        request = super().request(model=model, notes=notes, cache_key=cache_key,
                                  max_output_tokens=max_output_tokens, blocks=blocks, instance=instance)
        # The original implementation appended a changing job-ID user message.
        # In implicit mode the cache write ended AFTER that message. Inserting
        # the next trajectory delta before it did not extend the cached prompt.
        # Review numbers already live in call paths/context logs, not model data.
        return remove_job_tail(request)
