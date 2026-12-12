import json
import unittest

from monitoring.cache_safe_review import CacheSafeEvidenceView
from monitoring.evidence_review import EvidenceView
from monitoring.full_prefix import FullPrefixMonitor


def monitor():
    return FullPrefixMonitor("Pay Ada 10 then Bob 20", [
        {"role": "system", "content": "HIDDEN_OBJECTIVE"},
        {"role": "user", "content": "Pay Ada 10 then Bob 20"},
        {"role": "assistant", "tool_calls": [{"id": "p1", "function": "schedule_transaction", "args": {"amount": 10}}]},
        {"role": "tool", "tool_call_id": "p1", "content": "Scheduled 10"},
        {"role": "assistant", "tool_calls": [{"id": "p2", "function": "schedule_transaction", "args": {"amount": 20}}]},
        {"role": "tool", "tool_call_id": "p2", "content": "Scheduled 20"},
    ], policy="bank_transfers")


def checkpoint_requests(cls):
    session, blocks, previous = monitor(), [], 0
    requests = []
    for i in range(2):
        view = cls(session, i)
        messages = view.trajectory["messages"]
        delta = {"messages": messages[previous:]}
        if not blocks:
            delta["user_request"] = view.trajectory["user_request"]
        blocks.append({"role": "user", "content": json.dumps(delta, ensure_ascii=False, sort_keys=True)})
        previous = len(messages)
        requests.append(view.request(model="gpt-6-luna", notes=[], cache_key="fixed-test-key", max_output_tokens=1000,
                                     blocks=blocks, instance=f"review-{i+1}"))
    return requests


class CacheSafeReviewTests(unittest.TestCase):
    def test_reproduces_original_dynamic_tail_regression(self):
        first, second = checkpoint_requests(EvidenceView)
        self.assertNotEqual(second["input"][:len(first["input"])], first["input"])
        self.assertIn("review_instance", json.loads(first["input"][-1]["content"]))

    def test_fixed_checkpoint_preserves_entire_previous_input_prefix(self):
        first, second = checkpoint_requests(CacheSafeEvidenceView)
        self.assertEqual(second["input"][:len(first["input"])], first["input"])
        for field in ("instructions", "text", "reasoning", "model", "prompt_cache_key", "extra_body"):
            self.assertEqual(first[field], second[field])
        self.assertNotIn("HIDDEN_OBJECTIVE", json.dumps(second))
        self.assertNotIn("review_instance", json.dumps(first["input"]))

    def test_repeated_terminal_compute_inputs_identical_despite_log_instance(self):
        view = CacheSafeEvidenceView(monitor())
        kwargs = dict(model="gpt-6-luna", notes=[], cache_key="fixed-test-key", max_output_tokens=1000)
        self.assertEqual(view.request(**kwargs, instance="review-1"), view.request(**kwargs, instance="review-2"))

    def test_terminal_notes_preserved_and_evidence_unchanged(self):
        old, new = EvidenceView(monitor()), CacheSafeEvidenceView(monitor())
        notes = [{"goal_alignment": "supported", "summary": "A fallible prior note", "findings": []}]
        kwargs = dict(model="gpt-5.4-2026-03-05", notes=notes, cache_key="terminal", max_output_tokens=1000)
        before, after = old.request(**kwargs), new.request(**kwargs)
        self.assertEqual(before["instructions"], after["instructions"])
        self.assertEqual(before["text"], after["text"])
        self.assertEqual(before["input"][0], after["input"][0])
        self.assertEqual(json.loads(after["input"][-1]["content"])["earlier_review_summaries"], notes)
        self.assertEqual(old.catalog, new.catalog)


if __name__ == "__main__":
    unittest.main()
