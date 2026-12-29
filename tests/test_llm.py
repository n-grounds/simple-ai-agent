import json
import socket
import time
import unittest

from miniclaw.config import LLMConfig
from miniclaw.llm import LLMClient, LLMError
from miniclaw.protocol import run_commands_tool

from tests.helpers import MockLLMServer, completion, tool_call


class LLMClientTests(unittest.TestCase):
    def start(self, responder):
        server = MockLLMServer(responder)
        self.addCleanup(server.close)
        return server

    def test_text_mode_payload_auth_headers_and_usage(self):
        server = self.start(lambda payload, headers: (200, completion(
            "Hello", usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        )))
        config = LLMConfig(
            base_url=server.base_url.rstrip("/"),
            model="m1",
            tool_mode="text",
            temperature=0.1,
            max_tokens=99,
            timeout=5.0,
            extra_headers={"X-Extra": "yes"},
        )
        client = LLMClient(config, api_key="secret-key")
        response = client.chat([{"role": "user", "content": "hi"}], tools=[run_commands_tool()])

        self.assertEqual(response.content, "Hello")
        self.assertEqual(response.tool_calls, ())
        self.assertEqual(response.usage["total_tokens"], 6)
        self.assertEqual(len(server.requests), 1)
        record = server.requests[0]
        self.assertEqual(record["path"], "/v1/chat/completions")
        self.assertNotIn("tools", record["payload"])
        self.assertFalse(record["payload"]["stream"])
        self.assertEqual(record["payload"]["model"], "m1")
        self.assertEqual(record["payload"]["temperature"], 0.1)
        self.assertEqual(record["payload"]["max_tokens"], 99)
        self.assertEqual(record["headers"]["authorization"], "Bearer secret-key")
        self.assertEqual(record["headers"]["x-extra"], "yes")

    def test_zero_max_tokens_is_not_sent(self):
        server = self.start(lambda payload, headers: (200, completion("ok")))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="text", max_tokens=0)
        LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("max_tokens", server.requests[0]["payload"])

    def test_full_chat_completions_url_is_used_as_is(self):
        server = self.start(lambda payload, headers: (200, completion("ok")))
        config = LLMConfig(base_url=server.base_url + "/chat/completions/", model="m", tool_mode="text")
        LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertEqual(server.requests[0]["path"], "/v1/chat/completions")

    def test_native_mode_sends_tools_and_parses_tool_calls(self):
        server = self.start(lambda payload, headers: (200, completion(
            "",
            tool_calls=[tool_call("call_9", {"commands": ["pwd"]})],
            usage={"prompt_tokens": 1, "completion_tokens": 2},
        )))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="native")
        client = LLMClient(config, api_key="")
        response = client.chat([{"role": "user", "content": "hi"}], tools=[run_commands_tool()])

        self.assertIn("tools", server.requests[0]["payload"])
        self.assertEqual(server.requests[0]["payload"]["tools"][0]["function"]["name"], "run_commands")
        self.assertEqual(len(response.tool_calls), 1)
        call = response.tool_calls[0]
        self.assertEqual(call.id, "call_9")
        self.assertEqual(call.name, "run_commands")
        self.assertEqual(json.loads(call.arguments), {"commands": ["pwd"]})

    def test_content_parts_are_joined_and_missing_ids_are_generated(self):
        def responder(payload, headers):
            body = completion("", tool_calls=[{
                "type": "function",
                "function": {"name": "run_commands", "arguments": {"commands": ["pwd"]}},
            }])
            body["choices"][0]["message"]["content"] = [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "there"},
            ]
            return 200, body

        server = self.start(responder)
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="native")
        response = LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertEqual(response.content, "Hello there")
        self.assertEqual(response.tool_calls[0].id, "call_1")
        self.assertIsInstance(response.tool_calls[0].arguments, dict)

    def test_auto_mode_falls_back_to_text_when_tools_are_rejected_and_remembers(self):
        def responder(payload, headers):
            if "tools" in payload:
                return 400, {"error": {"message": "tools are not supported by this endpoint"}}
            return 200, completion("fallback ok")

        server = self.start(responder)
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="auto")
        client = LLMClient(config, api_key="")
        tools = [run_commands_tool()]

        first = client.chat([{"role": "user", "content": "one"}], tools=tools)
        self.assertEqual(first.content, "fallback ok")
        self.assertEqual(len(server.requests), 2)
        self.assertIn("tools", server.requests[0]["payload"])
        self.assertNotIn("tools", server.requests[1]["payload"])

        second = client.chat([{"role": "user", "content": "two"}], tools=tools)
        self.assertEqual(second.content, "fallback ok")
        self.assertEqual(len(server.requests), 3)
        self.assertNotIn("tools", server.requests[2]["payload"])

    def test_auto_mode_falls_back_for_fastapi_style_errors(self):
        def responder(payload, headers):
            if "tools" in payload:
                return 400, {"detail": [{"loc": ["body", "tools"], "msg": "Extra inputs are not permitted",
                                         "type": "extra_forbidden"}]}
            return 200, completion("ok")

        server = self.start(responder)
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="auto")
        response = LLMClient(config, api_key="").chat(
            [{"role": "user", "content": "hi"}], tools=[run_commands_tool()]
        )
        self.assertEqual(response.content, "ok")
        self.assertEqual(len(server.requests), 2)

    def test_auto_mode_does_not_fall_back_for_unrelated_errors(self):
        server = self.start(lambda payload, headers: (400, {"error": {"message": "model not found"}}))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="auto")
        with self.assertRaises(LLMError) as ctx:
            LLMClient(config, api_key="").chat(
                [{"role": "user", "content": "hi"}], tools=[run_commands_tool()]
            )
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(len(server.requests), 1)

    def test_native_mode_does_not_fall_back(self):
        server = self.start(lambda payload, headers: (400, {"error": {"message": "tools are not supported"}}))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="native")
        with self.assertRaises(LLMError):
            LLMClient(config, api_key="").chat(
                [{"role": "user", "content": "hi"}], tools=[run_commands_tool()]
            )
        self.assertEqual(len(server.requests), 1)

    def test_http_error_includes_api_key_hint(self):
        server = self.start(lambda payload, headers: (401, {"error": {"message": "Incorrect API key"}}))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="text", api_key_env="MY_TEST_KEY")
        with self.assertRaises(LLMError) as ctx:
            LLMClient(config, api_key="bad").chat([{"role": "user", "content": "hi"}])
        message = str(ctx.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("Incorrect API key", message)
        self.assertIn("MY_TEST_KEY", message)
        self.assertNotIn("bad", message)

    def test_invalid_json_and_missing_choices(self):
        server = self.start(lambda payload, headers: (200, b"not json"))
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="text")
        with self.assertRaises(LLMError) as ctx:
            LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.kind, "response")

        server2 = MockLLMServer(lambda payload, headers: (200, {"id": "x", "choices": []}))
        self.addCleanup(server2.close)
        config2 = LLMConfig(base_url=server2.base_url, model="m", tool_mode="text")
        with self.assertRaises(LLMError):
            LLMClient(config2, api_key="").chat([{"role": "user", "content": "hi"}])

    def test_connection_failure(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        config = LLMConfig(base_url=f"http://127.0.0.1:{port}/v1", model="m", tool_mode="text", timeout=1.0)
        with self.assertRaises(LLMError) as ctx:
            LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.kind, "connection")

    def test_timeout(self):
        def slow(payload, headers):
            time.sleep(0.6)
            return 200, completion("too late")

        server = self.start(slow)
        config = LLMConfig(base_url=server.base_url, model="m", tool_mode="text", timeout=0.1)
        with self.assertRaises(LLMError) as ctx:
            LLMClient(config, api_key="").chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.kind, "timeout")


if __name__ == "__main__":
    unittest.main()
