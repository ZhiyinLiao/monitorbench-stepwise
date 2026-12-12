import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from monitoring.strict_cache_ledger import StrictCacheLedger, CacheStop
from monitoring.experiment_ledger import BudgetStop, read


class FakeResponses:
    def __init__(self, cached, status="completed"):
        self.cached, self.status, self.calls = iter(cached), status, 0

    def create(self, **request):
        self.calls += 1
        raw = {"id": f"r{self.calls}", "model": "small", "status": self.status,
               "usage": {"input_tokens": 2000, "output_tokens": 10,
                         "input_tokens_details": {"cached_tokens": next(self.cached)}}}
        return SimpleNamespace(model_dump=lambda **kwargs: raw)


class StrictCacheLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ledger = StrictCacheLedger(self.root, {"small": {"input": .1, "cache_write": .125,
                                       "cached_input": .01, "output": .5}}, usd_cap=1, call_cap=10)
        self.request = {"model": "small", "input": [], "max_output_tokens": 100,
                        "prompt_cache_key": "lane"}

    def tearDown(self):
        self.temp.cleanup()

    def test_cold_then_warm_accepted(self):
        api = FakeResponses([0, 1900]); client = SimpleNamespace(responses=api)
        self.ledger.call(client, Path("one"), self.request)
        self.ledger.call(client, Path("two"), self.request)
        self.assertEqual(api.calls, 2)
        self.assertTrue(read(self.root / "calls/two/cache_check.json")["expected_warm"])

    def test_cache_miss_accounted_then_latches_against_more_calls(self):
        api = FakeResponses([0, 0, 1900]); client = SimpleNamespace(responses=api)
        self.ledger.call(client, Path("one"), self.request)
        with self.assertRaises(CacheStop): self.ledger.call(client, Path("two"), self.request)
        self.assertEqual(self.ledger.totals()["responses"], 2)
        with self.assertRaises(CacheStop): self.ledger.call(client, Path("three"), self.request)
        self.assertEqual(api.calls, 2)

    def test_incomplete_response_accounted_and_stopped(self):
        api = FakeResponses([0], status="incomplete")
        with self.assertRaises(CacheStop):
            self.ledger.call(SimpleNamespace(responses=api), Path("one"), self.request)
        self.assertEqual(self.ledger.totals()["responses"], 1)

    def test_missing_key_never_submits(self):
        api = FakeResponses([0]); request = dict(self.request); request.pop("prompt_cache_key")
        with self.assertRaises(CacheStop): self.ledger.call(SimpleNamespace(responses=api), Path("one"), request)
        self.assertEqual(api.calls, 0)

    def test_global_budget_stops_before_submission(self):
        self.ledger.usd_cap = 0
        api = FakeResponses([0])
        with self.assertRaises(BudgetStop): self.ledger.call(SimpleNamespace(responses=api), Path("one"), self.request)
        self.assertEqual(api.calls, 0)


if __name__ == "__main__": unittest.main()
