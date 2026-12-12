import copy
import unittest

from monitoring.deepseek_migration import compatible_request, reprice_same_tokens


class MigrationTests(unittest.TestCase):
    def test_preserves_evidence_and_schema_without_provider_cache_options(self):
        original = {"model": "gpt-6-luna", "instructions": "Review", "input": [{"role": "user", "content": "full evidence"}],
                    "text": {"format": {"type": "json_schema", "schema": {}}}, "reasoning": {"effort": "low"},
                    "prompt_cache_key": "old", "store": False, "service_tier": "default",
                    "extra_body": {"prompt_cache_options": {"ttl": "30m"}}}
        saved = copy.deepcopy(original)
        converted = compatible_request(original, "deepseek-flash")
        self.assertEqual(original, saved)
        for key in ("instructions", "input", "text", "reasoning"):
            self.assertEqual(converted[key], original[key])
        self.assertNotIn("extra_body", converted)
        self.assertNotIn("prompt_cache_key", converted)

    def test_does_not_silently_drop_server_side_agent_history(self):
        with self.assertRaisesRegex(ValueError, "stateless"):
            compatible_request({"previous_response_id": "original-agent-history"}, "deepseek-v4-pro")

    def test_cache_write_input_is_not_billed_twice(self):
        result = reprice_same_tokens({"input_tokens": 1000, "cached_input_tokens": 200,
                                      "cache_write_tokens": 600, "output_tokens": 100}, "deepseek-flash")
        self.assertAlmostEqual(result["peak_usd"], (800*.30+200*.006+100*1.2)/1e6)
        self.assertEqual(result["off_peak_usd"], result["peak_usd"]/2)


if __name__ == "__main__":
    unittest.main()
