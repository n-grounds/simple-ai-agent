import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from miniclaw.config import AgentConfig, Config, ConfigError, LLMConfig, ServerConfig
from miniclaw.frontends.server import create_server, validate_server_binding
from miniclaw.llm import LLMError, LLMResponse

from tests.helpers import FakeLLM


def action_block(obj) -> str:
    return "```action\n" + json.dumps(obj) + "\n```"


class ServerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.base = ""

    def make_config(self, *, approval="allow", host="127.0.0.1", port=0, api_key_env="",
                    public_model="miniclaw-test") -> Config:
        return Config(
            llm=LLMConfig(base_url="http://127.0.0.1:1/v1", model="mock", tool_mode="text", api_key_env=""),
            agent=AgentConfig(
                workspace=self.workspace,
                approval=approval,
                max_steps=8,
                command_timeout=5.0,
                max_output_chars=4000,
                max_commands_per_turn=4,
            ),
            server=ServerConfig(host=host, port=port, public_model=public_model, api_key_env=api_key_env),
        )

    def start_server(self, responses, *, tool_mode="text", **config_kwargs):
        config = self.make_config(**config_kwargs)
        llm = FakeLLM(responses, tool_mode=tool_mode)
        httpd = create_server(config, llm=llm, port=0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        def stop():
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

        self.addCleanup(stop)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return llm, httpd

    def request(self, method, path, body=None, *, raw=None, headers=None):
        header_map = dict(headers or {})
        data = raw
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            header_map.setdefault("Content-Type", "application/json")
        if method == "POST" and data is None:
            data = b""
        req = Request(self.base + path, data=data, headers=header_map, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8")
        except HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read().decode("utf-8")

    def post_chat(self, body, **kwargs):
        status, headers, text = self.request("POST", "/v1/chat/completions", body, **kwargs)
        return status, headers, json.loads(text)

    def test_health_and_models(self):
        llm, _ = self.start_server([])
        status, _, text = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(text)["status"], "ok")
        self.assertEqual(json.loads(text)["model"], "miniclaw-test")

        status, _, text = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        payload = json.loads(text)
        self.assertEqual(payload["object"], "list")
        self.assertEqual(payload["data"][0]["id"], "miniclaw-test")
        self.assertEqual(payload["data"][0]["object"], "model")
        self.assertEqual(llm.calls, [])

    def test_chat_completion_runs_agent_and_returns_openai_shape(self):
        llm, _ = self.start_server([
            LLMResponse(content=action_block({"commands": ["printf 'server-ok'"]}),
                        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
            LLMResponse(content="Server answer.",
                        usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}),
        ])
        status, _, payload = self.post_chat({
            "model": "anything-the-client-sends",
            "messages": [{"role": "user", "content": "Run it"}],
            "temperature": 0.9,
        })
        self.assertEqual(status, 200)
        self.assertEqual(payload["object"], "chat.completion")
        self.assertTrue(payload["id"].startswith("chatcmpl-"))
        self.assertEqual(payload["model"], "miniclaw-test")
        self.assertEqual(payload["choices"][0]["message"], {"role": "assistant", "content": "Server answer."})
        self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
        self.assertEqual(payload["usage"], {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40})
        self.assertEqual(len(llm.calls), 2)
        last_user = llm.calls[1]["messages"][-1]["content"]
        self.assertIn("$ printf 'server-ok'", last_user)
        self.assertIn("server-ok", last_user)

    def test_streaming_sends_sse_chunks_and_done_marker(self):
        self.start_server([
            LLMResponse(content=action_block({"commands": ["true"]})),
            LLMResponse(content="Streamed answer.", usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}),
        ])
        status, headers, text = self.request("POST", "/v1/chat/completions", {
            "model": "miniclaw-test",
            "messages": [{"role": "user", "content": "Stream please"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/event-stream"))
        data_lines = [line[len("data: "):] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual(data_lines[-1], "[DONE]")
        chunks = [json.loads(line) for line in data_lines[:-1]]
        self.assertTrue(all(chunk["object"] == "chat.completion.chunk" for chunk in chunks))
        self.assertEqual(len({chunk["id"] for chunk in chunks}), 1)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        content = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chunks
            if chunk["choices"]
        )
        self.assertEqual(content, "Streamed answer.")
        finish_chunks = [chunk for chunk in chunks if chunk["choices"] and chunk["choices"][0]["finish_reason"]]
        self.assertEqual(finish_chunks[-1]["choices"][0]["finish_reason"], "stop")
        usage_chunks = [chunk for chunk in chunks if "usage" in chunk]
        self.assertEqual(usage_chunks[-1]["usage"]["total_tokens"], 7)
        self.assertEqual(usage_chunks[-1]["choices"], [])

    def test_api_key_authentication(self):
        with mock.patch.dict(os.environ, {"MINICLAW_SERVER_TEST_KEY": "s3cret"}, clear=False):
            llm, _ = self.start_server([LLMResponse(content="Authorized.")], api_key_env="MINICLAW_SERVER_TEST_KEY")
            status, _, _ = self.request("GET", "/health")
            self.assertEqual(status, 200)

            status, _, _ = self.request("GET", "/v1/models")
            self.assertEqual(status, 401)
            status, headers, text = self.request("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(status, 401)
            self.assertEqual(json.loads(text)["error"]["type"], "authentication_error")
            self.assertIn("bearer", headers.get("www-authenticate", "").lower())

            status, _, _ = self.request("POST", "/v1/chat/completions", {
                "model": "miniclaw-test",
                "messages": [{"role": "user", "content": "Hi"}],
            })
            self.assertEqual(status, 401)
            self.assertEqual(llm.calls, [])

            status, _, payload = self.post_chat(
                {"model": "miniclaw-test", "messages": [{"role": "user", "content": "Hi"}]},
                headers={"Authorization": "Bearer s3cret"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(payload["choices"][0]["message"]["content"], "Authorized.")

        status, _, _ = self.request("GET", "/v1/models")
        self.assertEqual(status, 401)
        status, _, _ = self.request("GET", "/health")
        self.assertEqual(status, 200)

    def test_request_validation_errors(self):
        llm, _ = self.start_server([])
        cases = []

        def add(name, body=None, raw=None, expect="", headers=None):
            cases.append((name, body, raw, expect, headers))

        add("invalid json", raw=b"{bad", expect="valid UTF-8 JSON")
        add("non object", body=[], expect="JSON object")
        add("missing messages", body={}, expect="'messages'")
        add("empty messages", body={"messages": []}, expect="non-empty list")
        add("message not object", body={"messages": ["hi"]}, expect="must be an object")
        add("bad role", body={"messages": [{"role": "tool", "content": "x"}]}, expect="role must be")
        add("last is assistant", body={"messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        ]}, expect="last non-system message")
        add("only system", body={"messages": [{"role": "system", "content": "be nice"}]},
            expect="last non-system message")
        add("empty user", body={"messages": [{"role": "user", "content": "   "}]}, expect="must not be empty")
        add("image content", body={"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}]}, expect="text only")
        add("client tools", body={"messages": [{"role": "user", "content": "hi"}], "tools": []},
            expect="Client-supplied tools")
        add("client functions", body={"messages": [{"role": "user", "content": "hi"}], "functions": []},
            expect="Client-supplied tools")
        add("bad stream flag", body={"messages": [{"role": "user", "content": "hi"}], "stream": "yes"},
            expect="'stream'")

        for name, body, raw, expect, headers in cases:
            with self.subTest(name=name):
                status, _, text = self.request("POST", "/v1/chat/completions", body, raw=raw, headers=headers)
                payload = json.loads(text)
                self.assertEqual(status, 400, text)
                self.assertEqual(payload["error"]["type"], "invalid_request_error")
                self.assertIn(expect, payload["error"]["message"])
        self.assertEqual(llm.calls, [])

    def test_unknown_paths_return_404(self):
        self.start_server([])
        status, _, text = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(text)["error"]["code"], "not_found")
        status, _, _ = self.request("POST", "/v1/nope", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 404)

    def test_upstream_errors_become_502_and_504(self):
        self.start_server([LLMError("upstream exploded", kind="http")])
        status, _, payload = self.post_chat({
            "model": "miniclaw-test", "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(status, 502)
        self.assertEqual(payload["error"]["type"], "upstream_error")
        self.assertIn("upstream exploded", payload["error"]["message"])

        self.start_server([LLMError("too slow", kind="timeout")])
        status, _, payload = self.post_chat({
            "model": "miniclaw-test", "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(status, 504)
        self.assertEqual(payload["error"]["type"], "upstream_error")

    def test_history_system_messages_and_content_parts(self):
        llm, _ = self.start_server([LLMResponse(content="Reponse.")])
        status, _, payload = self.post_chat({
            "model": "miniclaw-test",
            "messages": [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "My name is Ada."},
                {"role": "assistant", "content": "Bonjour Ada."},
                {"role": "user", "content": [{"type": "text", "text": "What is my name?"}]},
            ],
        })
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["message"]["content"], "Reponse.")
        messages = llm.calls[0]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertIn("Answer in French.", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "My name is Ada.")
        self.assertEqual(messages[2]["content"], "Bonjour Ada.")
        self.assertEqual(messages[3]["content"], "What is my name?")

    def test_http_with_approval_ask_denies_commands(self):
        llm, _ = self.start_server(
            [
                LLMResponse(content=action_block({"commands": ["touch blocked.txt"]})),
                LLMResponse(content="Denied."),
            ],
            approval="ask",
        )
        status, _, payload = self.post_chat({
            "model": "miniclaw-test", "messages": [{"role": "user", "content": "Create a file"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["message"]["content"], "Denied.")
        self.assertFalse((self.workspace / "blocked.txt").exists())
        self.assertIn("status: denied", llm.calls[1]["messages"][-1]["content"])

    def test_binding_safety_rules(self):
        config = self.make_config(approval="allow")
        validate_server_binding(config, "127.0.0.1", 8000)
        validate_server_binding(config, "localhost", 8000)
        validate_server_binding(config, "::1", 8000)
        with self.assertRaises(ConfigError):
            validate_server_binding(config, "0.0.0.0", 8000)
        with self.assertRaises(ConfigError):
            validate_server_binding(config, "127.0.0.1", 70000)

        ask_config = self.make_config(approval="ask")
        validate_server_binding(ask_config, "0.0.0.0", 8000)

        with mock.patch.dict(os.environ, {"MINICLAW_BIND_TEST_KEY": "k"}, clear=False):
            keyed = replace(config, server=replace(config.server, api_key_env="MINICLAW_BIND_TEST_KEY"))
            validate_server_binding(keyed, "0.0.0.0", 8000)

        missing_env = replace(
            config, server=replace(config.server, api_key_env="MINICLAW_BIND_MISSING_KEY_XYZ")
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MINICLAW_BIND_MISSING_KEY_XYZ", None)
            with self.assertRaises(ConfigError):
                validate_server_binding(missing_env, "0.0.0.0", 8000)

    def test_create_server_refuses_unsafe_binding(self):
        config = self.make_config(approval="allow", host="0.0.0.0")
        with self.assertRaises(ConfigError):
            create_server(config, llm=FakeLLM([]), port=0)


if __name__ == "__main__":
    unittest.main()
