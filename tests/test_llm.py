import json
import os
import unittest
from unittest.mock import patch

import httpx
from groq import Groq

from agents.content_agent.llm import GroqModel, OllamaModel, get_model, strict_schema
from agents.content_agent.state import DecisionBatch, Extraction


def completion(content='{"tasks":[]}', finish_reason="stop"):
    return {"id": "test", "object": "chat.completion", "created": 0,
            "model": "openai/gpt-oss-120b", "choices": [{"index": 0,
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": content}}]}


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"LLM_PROVIDER": "groq",
            "LLM_API_KEY": "test-key-not-real",
            "LLM_BASE_URL": "https://api.groq.com/openai/v1"}, clear=True)
        dotenv = patch("agents.content_agent.llm.load_dotenv")
        env.start()
        dotenv.start()
        self.addCleanup(env.stop)
        self.addCleanup(dotenv.stop)

    def model_with_transport(self, handler):
        model = get_model()
        model.client.close()
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        model.client = Groq(api_key=model.api_key, base_url=model.url,
                            max_retries=0, http_client=http_client)
        self.addCleanup(model.client.close)
        return model

    def test_strict_schema_required_fields(self):
        schema = strict_schema(DecisionBatch)
        action = schema["properties"]["actions"]["items"]
        self.assertFalse(schema["additionalProperties"])
        self.assertFalse(action["additionalProperties"])
        self.assertEqual(set(action["required"]), set(action["properties"]))
        self.assertNotIn("$defs", schema)
        self.assertNotIn("default", action["properties"]["status"])

    def test_provider_selection(self):
        model = get_model()
        self.assertIsInstance(model, GroqModel)
        model.client.close()
        os.environ["LLM_PROVIDER"] = "ollama"
        self.assertIsInstance(get_model(), OllamaModel)

    def test_missing_key(self):
        os.environ.pop("LLM_API_KEY")
        with self.assertRaisesRegex(ValueError, "LLM_API_KEY"):
            get_model()

    def test_groq_structured_request(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(200, json=completion('{"tasks":[{"source":"s1","task":"Check"}]}'))
        model = self.model_with_transport(handler)
        result = model.generate("system", "user", Extraction, 128)
        self.assertEqual(result.tasks[0].source, "s1")
        req = requests[0]
        self.assertEqual(str(req.url), "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(req.headers["Authorization"], "Bearer test-key-not-real")
        body = json.loads(req.content)
        self.assertEqual(body["model"], "openai/gpt-oss-120b")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertFalse(body["include_reasoning"])
        self.assertEqual(model.request_count, 1)

    @patch("agents.content_agent.llm.sleep")
    def test_retry_after_429(self, wait):
        responses = iter([httpx.Response(429, headers={"Retry-After": "3"}, text="rate limit"),
                          httpx.Response(200, json=completion())])
        model = self.model_with_transport(lambda request: next(responses))
        self.assertEqual(model.generate("system", "user", Extraction).tasks, [])
        self.assertEqual(model.request_count, 2)
        wait.assert_called_once_with(3.0)

    def test_retry_output_parse_failed(self):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return httpx.Response(400, json={"error": {
                    "code": "output_parse_failed", "failed_generation": "not JSON"}})
            return httpx.Response(200, json=completion())
        model = self.model_with_transport(handler)
        self.assertEqual(model.generate("system", "user", Extraction).tasks, [])
        self.assertEqual(model.request_count, 2)
        self.assertIn("только валидный JSON", requests[1]["messages"][0]["content"])

    def test_parse_failure_after_retries_is_sanitized(self):
        model = self.model_with_transport(lambda request: httpx.Response(
            400, json={"error": {"code": "output_parse_failed", "failed_generation": "PRIVATE TEXT"}}))
        with self.assertRaisesRegex(RuntimeError, "output_parse_failed") as cm:
            model.generate("system", "user", Extraction)
        self.assertEqual(model.request_count, model.max_retries + 1)
        self.assertNotIn("PRIVATE TEXT", str(cm.exception))

    def test_other_bad_request_is_not_retried(self):
        model = self.model_with_transport(lambda request: httpx.Response(
            400, json={"error": {"code": "invalid_request_error"}}))
        with self.assertRaisesRegex(RuntimeError, "400"):
            model.generate("system", "user", Extraction)
        self.assertEqual(model.request_count, 1)

    @patch("agents.content_agent.llm.sleep")
    def test_large_retry_after_fails_without_wait(self, wait):
        model = self.model_with_transport(lambda request: httpx.Response(
            429, headers={"Retry-After": "3600"}, text="quota"))
        with self.assertRaisesRegex(RuntimeError, "429"):
            model.generate("system", "user", Extraction)
        wait.assert_not_called()

    def test_auth_failure_does_not_leak_key(self):
        model = self.model_with_transport(lambda request: httpx.Response(
            401, text="bad test-key-not-real"))
        with self.assertRaisesRegex(RuntimeError, "401") as cm:
            model.generate("system", "user", Extraction)
        self.assertNotIn("test-key-not-real", str(cm.exception))

    def test_unfinished_response_rejected(self):
        model = self.model_with_transport(lambda request: httpx.Response(
            200, json=completion(finish_reason="length")))
        with self.assertRaisesRegex(ValueError, "length"):
            model.generate("system", "user", Extraction)


if __name__ == "__main__":
    unittest.main()
