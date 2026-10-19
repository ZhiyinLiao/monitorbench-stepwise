"""DeepSeek credential and SDK wire compatibility checks without network access."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from monitoring.deepseek_api import BASE_URL, create_client, load_api_key, require_model
from monitoring.stepwise import StepwiseMonitor


class DeepSeekApiTests(unittest.TestCase):
    def test_key_from_ignored_dotenv_without_executing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env.local"
            path.write_text("export DEEPSEEK_API_KEY='offline-test-key'\n"
                            "SHOULD_NOT_RUN=$(touch /tmp/should-not-exist)\n")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_api_key(path), "offline-test-key")
            path.write_text("DEEPSEEK_API_KEY=<your-deepseek-api-key>\n")
            with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
                load_api_key(path)

    def test_responses_request_uses_deepseek_host_and_preserves_schema(self):
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append((str(request.url), body, request.headers.get("authorization")))
            return httpx.Response(200, json={
                "id": "resp_offline", "object": "response", "created_at": 1,
                "model": "deepseek-flash", "status": "completed", "output": [{
                    "id": "msg_offline", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "{}", "annotations": []}],
                }], "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            })

        session = StepwiseMonitor("Pay Alice", [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": "pay",
                                                   "args": {"name": "Alice"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Paid Alice"},
        ])
        request = session.next_request(model="deepseek-flash", reasoning_effort="low")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline-test-key"}):
            with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
                with create_client(http_client=http_client) as client:
                    response = client.responses.create(**request)
        self.assertEqual(response.status, "completed")
        self.assertEqual(calls[0][0], f"{BASE_URL}/responses")
        self.assertEqual(calls[0][1]["text"]["format"]["type"], "json_schema")
        self.assertNotIn("strict", calls[0][1]["text"]["format"])
        self.assertEqual(calls[0][1]["reasoning"], {"effort": "low"})
        self.assertEqual(calls[0][2], "Bearer offline-test-key")
        for model in ("deepseek-flash", "deepseek-v4-pro"):
            require_model(model)
        with self.assertRaises(ValueError):
            require_model("gpt-5.4")


if __name__ == "__main__":
    unittest.main()
