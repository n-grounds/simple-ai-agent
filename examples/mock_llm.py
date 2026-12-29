#!/usr/bin/env python3
"""A scripted OpenAI-compatible endpoint for trying MiniClaw without a real model.

It ignores the task text and always demonstrates the same round trip: create
hello.txt, then read it back. Use --no-tools to simulate an endpoint that does
not support tool calling (it returns HTTP 400 when the request has `tools`).
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

COMMANDS = ["printf 'hello from MiniClaw\\n' > hello.txt", "cat hello.txt"]


def _last_user_message(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content", "")
            return content if isinstance(content, str) else ""
    return ""


def _tool_results(messages: list[dict[str, Any]]) -> list[str]:
    return [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]


def _summarize(text: str) -> str:
    outputs: list[str] = []
    in_stdout = False
    for line in text.splitlines():
        if line == "stdout:":
            in_stdout = True
            continue
        if not in_stdout:
            continue
        if not line.strip() or line.startswith("$ ") or line.startswith("stderr:") or line.startswith("exit_code:"):
            in_stdout = False
        else:
            outputs.append(line.strip())
    if outputs:
        return "Done. I created hello.txt and read it back. Output: " + " | ".join(outputs[:3])
    return "I ran the commands, but they produced no stdout. Check the result above."


def _block(obj: dict[str, Any]) -> str:
    return "```action\n" + json.dumps(obj) + "\n```"


def _completion(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "scripted-demo",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def make_handler(no_tools: bool):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send(400, {"error": {"message": "Request body must be JSON."}})
                return

            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return

            messages = payload.get("messages") if isinstance(payload, dict) else None
            if not isinstance(messages, list):
                self._send(400, {"error": {"message": "'messages' must be a list."}})
                return
            tools = payload.get("tools")

            if tools and no_tools:
                self._send(400, {"error": {
                    "message": "tools are not supported by this endpoint",
                    "type": "invalid_request_error",
                }})
                return

            if tools:
                tool_messages = _tool_results(messages)
                if tool_messages:
                    self._send(200, _completion(_summarize(tool_messages[-1])))
                else:
                    self._send(200, _completion(tool_calls=[{
                        "id": "call_demo_1",
                        "type": "function",
                        "function": {"name": "run_commands", "arguments": json.dumps({"commands": COMMANDS})},
                    }]))
                return

            last = _last_user_message(messages)
            if last.startswith("Command results:"):
                self._send(200, _completion(_block({"done": True, "answer": _summarize(last)})))
            else:
                self._send(200, _completion(
                    "The task is scripted. I will create hello.txt and show it.\n\n"
                    + _block({"commands": COMMANDS})
                ))

        def _send(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9099)
    parser.add_argument("--no-tools", action="store_true",
                        help="Reject requests that include tools, to demonstrate text-mode fallback.")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(args.no_tools))
    print(f"Mock LLM listening on http://{args.host}:{args.port}/v1 (tools: {'off' if args.no_tools else 'on'})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
