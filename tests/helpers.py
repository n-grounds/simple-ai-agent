"""Shared test helpers: a fake LLM and a mock OpenAI-compatible HTTP server."""

from __future__ import annotations

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Callable


class FakeLLM:
    """Scripted LLM client with the same surface the Agent uses."""

    def __init__(self, responses: list[Any], tool_mode: str = "auto") -> None:
        self.config = SimpleNamespace(tool_mode=tool_mode)
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]] | None = None) -> Any:
        self.calls.append({
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
        })
        if not self._responses:
            raise AssertionError("FakeLLM received an unexpected extra call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(self.calls[-1])
        return item


class MockLLMServer:
    """A tiny threaded HTTP server that mimics an OpenAI-compatible endpoint."""

    def __init__(self, responder: Callable[[dict[str, Any], dict[str, str]], tuple[int, Any]]) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError:
                    payload = None
                record = {
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "payload": payload,
                }
                outer.requests.append(record)
                try:
                    status, body = outer.responder(payload, record["headers"])
                except Exception as exc:  # noqa: BLE001 - surface mock failures in tests
                    status, body = 500, {"error": {"message": f"mock responder failed: {exc}"}}
                if isinstance(body, bytes):
                    raw_out = body
                elif isinstance(body, str):
                    raw_out = body.encode("utf-8")
                else:
                    raw_out = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                try:
                    self.wfile.write(raw_out)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def completion(content: str = "", *, tool_calls: list[dict[str, Any]] | None = None,
               usage: dict[str, int] | None = None, finish_reason: str = "stop") -> dict[str, Any]:
    """Build an OpenAI-style chat completion response body."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def tool_call(call_id: str, arguments: Any, name: str = "run_commands") -> dict[str, Any]:
    """Build an OpenAI-style tool call entry."""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
