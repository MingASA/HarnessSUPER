import json
import unittest
from unittest.mock import patch

from harness_super.local_model import LocalModel, ModelConfig


def packet(content='{"next":4}', usage=None):
    return json.dumps(
        {
            "choices": [{"message": {"content": content}}],
            "usage": usage,
        }
    ).encode()


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        self.client = LocalModel(ModelConfig("test", 9000, 32, 2, 3, 5))
        self.instruction = "输出 JSON 对象"
        self.context = {"text": "私有数据"}
        patcher = patch("harness_super.local_model.http.client.HTTPConnection")
        self.connection = patcher.start()
        self.addCleanup(patcher.stop)
        self.http = self.connection.return_value
        self.response = self.http.getresponse.return_value
        self.response.status = 200

    def ask(self):
        return self.client.ask(self.instruction, self.context, seed=123)

    def assert_reserved(self, reply):
        tokens, dollars = self.client.reserve(self.instruction, self.context)
        self.assertTrue(reply.estimated)
        self.assertEqual(reply.input_tokens + reply.output_tokens, tokens)
        self.assertEqual(reply.output_tokens, 32)
        self.assertAlmostEqual(reply.dollars, dollars)
        self.assertGreaterEqual(
            reply.input_tokens, len(self.instruction.encode()) + len("私有数据".encode())
        )

    def test_direct_request_and_reported_cost(self):
        self.response.read.return_value = packet(
            usage={"prompt_tokens": 17, "completion_tokens": 3}
        )
        with patch.dict(
            "os.environ", {"HTTP_PROXY": "http://invalid", "OPENAI_API_KEY": "ignored"}
        ):
            reply = self.ask()
        self.connection.assert_called_once_with("127.0.0.1", 9000, timeout=5)
        method, path, body, headers = self.http.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(headers, {"Content-Type": "application/json"})
        params = json.loads(body)
        self.assertEqual(params["seed"], 123)
        self.assertEqual(params["max_tokens"], 32)
        self.assertEqual(params["model"], "test")
        self.assertEqual(json.loads(params["messages"][1]["content"]), self.context)
        self.http.close.assert_called_once()
        self.assertFalse(reply.estimated)
        self.assertEqual(reply.error, "")
        self.assertEqual(reply.value, {"next": 4})
        self.assertAlmostEqual(reply.dollars, 43 / 1_000_000)

    def test_charge_failure_without_retry_or_redirect(self):
        self.response.status = 307
        self.response.headers = {"Location": "https://invalid"}
        reply = self.ask()
        self.assertEqual(reply.error, "HTTP 307")
        self.assert_reserved(reply)
        self.http.request.assert_called_once()
        self.http.getresponse.side_effect = TimeoutError("private error")
        reply = self.ask()
        self.assert_reserved(reply)
        self.assertIsNone(reply.value)
        self.assertNotIn("private error", reply.error)
        self.assertEqual(self.http.request.call_count, 2)

    def test_missing_or_impossible_usage(self):
        for usage in (None, {}, {"prompt_tokens": -1, "completion_tokens": 1}):
            self.response.read.return_value = packet(usage=usage)
            reply = self.ask()
            self.assert_reserved(reply)
            self.assertEqual(reply.value, {"next": 4})

    def test_malformed_content_still_counts_reported_tokens(self):
        for content in ("私有数据", "[]", '{"value":NaN}', '{"value":1e999}'):
            self.response.read.return_value = packet(
                content, {"prompt_tokens": 2048, "completion_tokens": 10}
            )
            reply = self.ask()
            self.assertEqual(reply.input_tokens, 2048)
            self.assertFalse(reply.estimated)
            self.assertIsNone(reply.value)
            self.assertEqual(reply.error, "invalid JSON reply")

    def test_bad_envelope_and_large_body(self):
        for body in (b"bad data", b"x" * 1_048_577):
            self.response.read.return_value = body
            reply = self.ask()
            self.assertIsNone(reply.value)
            self.assert_reserved(reply)

    def test_validate_before_post(self):
        for kwargs in (
            {"port": 0},
            {"timeout": float("nan")},
            {"max_tokens": True},
            {"input_per_million": -1},
            {"output_per_million": float("inf")},
        ):
            with self.assertRaises(ValueError):
                ModelConfig("local", **kwargs)
        reply = self.client.ask("plan", {"bad": float("nan")}, 12)
        self.assertEqual(reply.error, "invalid request")
        self.assertEqual(reply.dollars, 0)
        self.connection.assert_not_called()
