"""OpenAI-compatible HTTP frontend for the MiniClaw agent.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=false or stream=true)

Each chat completion runs one agent task. Prior user/assistant messages become
conversation history. System messages become extra instructions for the agent.
Streaming responses are sent after the agent finishes, in OpenAI SSE chunks.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import time
import uuid
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib.parse import urlsplit

from ..agent import AgentResult
from ..config import Config, ConfigError, resolve_api_key
from ..llm import LLMError, make_client
from ..mcp import MCPError
from ..runtime import build_agent

log = logging.getLogger("miniclaw.server")

MAX_BODY_BYTES = 1_000_000
_STREAM_PIECE = 48


class RequestError(ValueError):
    """The HTTP request body is not a valid chat completions request."""


@dataclass(frozen=True)
class ChatRequest:
    task: str
    history: list[dict[str, str]]
    extra_instructions: str
    stream: bool = False
    include_usage: bool = False


def is_loopback(host: str) -> bool:
    """Return True for localhost and loopback IP addresses."""
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


def validate_server_binding(config: Config, host: str, port: int | None = None) -> None:
    """Refuse to expose unattended command execution without an API key."""
    if port is not None and not (0 <= port <= 65535):
        raise ConfigError("Server port must be between 0 and 65535.")
    if not host.strip():
        raise ConfigError("Server host must not be empty.")
    api_key = resolve_api_key(config.server.api_key_env) if config.server.api_key_env else ""
    if config.agent.approval == "allow" and not is_loopback(host) and not api_key:
        raise ConfigError(
            "Refusing to bind unattended command execution to a non-loopback address without an API key. "
            "Set [server].api_key_env and export the key, bind to 127.0.0.1, or use --allow-commands "
            "only on a trusted network."
        )


def _message_text(content: Any) -> str | None:
    """Return text from OpenAI message content, or None for non-text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                part_type = part.get("type")
                text = part.get("text")
                if isinstance(text, str) and (part_type in (None, "text", "input_text", "output_text")):
                    parts.append(text)
                else:
                    return None
            else:
                return None
        return "\n".join(parts)
    return None


def _parse_chat_request(body: Any) -> ChatRequest:
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object.")
    if "tools" in body or "functions" in body:
        raise RequestError("Client-supplied tools are not supported by this endpoint.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list.")

    conversation: list[tuple[str, str]] = []
    system_parts: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RequestError(f"messages[{index}] must be an object.")
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise RequestError(
                f"messages[{index}].role must be 'system', 'user', or 'assistant'; got {role!r}."
            )
        text = _message_text(message.get("content"))
        if text is None:
            raise RequestError(f"messages[{index}].content must contain text only.")
        if role == "system":
            if text.strip():
                system_parts.append(text.strip())
        else:
            conversation.append((role, text))

    if not conversation or conversation[-1][0] != "user":
        raise RequestError("The last non-system message must have role 'user'.")
    task = conversation[-1][1].strip()
    if not task:
        raise RequestError("The last user message must not be empty.")
    history = [
        {"role": role, "content": text}
        for role, text in conversation[:-1]
        if text.strip()
    ]

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("'stream' must be true or false.")
    include_usage = False
    stream_options = body.get("stream_options")
    if isinstance(stream_options, dict):
        include_usage = stream_options.get("include_usage") is True

    return ChatRequest(
        task=task,
        history=history,
        extra_instructions="\n\n".join(system_parts),
        stream=stream,
        include_usage=include_usage,
    )


class OpenAIApp:
    """State shared by HTTP handler threads."""

    def __init__(self, config: Config, *, llm: Any | None = None) -> None:
        self.config = config
        self.public_model = config.server.public_model
        self.llm = llm if llm is not None else make_client(config.llm)
        self.api_key = resolve_api_key(config.server.api_key_env) if config.server.api_key_env else ""

    def run(self, request: ChatRequest) -> AgentResult:
        # HTTP requests cannot answer an interactive prompt. With approval =
        # "ask", the executor denies commands. Use "allow" and an API key for
        # unattended operation.
        agent = build_agent(
            self.config,
            llm=self.llm,
            approver=None,
            extra_instructions=request.extra_instructions,
        )
        return agent.run(request.task, history=request.history)


def _error_body(message: str, error_type: str = "invalid_request_error",
                code: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"message": message, "type": error_type, "param": None}
    if code is not None:
        error["code"] = code
    return {"error": error}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MiniClaw/0.1"

    def __init__(self, *args: Any, app: OpenAIApp, **kwargs: Any) -> None:
        self.app = app
        super().__init__(*args, **kwargs)

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s - %s", self.address_string(), fmt % args)

    # -- response helpers -------------------------------------------------

    def _send_json(self, status: int, payload: Any, *, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, status: int, message: str, *,
                         error_type: str = "invalid_request_error", code: str | None = None,
                         headers: dict[str, str] | None = None) -> None:
        self._send_json(status, _error_body(message, error_type, code), headers=headers)

    def _authorized(self) -> bool:
        if not self.app.api_key:
            return True
        header = self.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(token.strip(), self.app.api_key):
            return True
        self._send_error_json(
            401,
            "Invalid or missing API key.",
            error_type="authentication_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
        return False

    # -- routes -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": self.app.public_model,
                "command_approval": self.app.config.agent.approval,
            })
            return
        if path.startswith("/v1/") and not self._authorized():
            return
        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": self.app.public_model,
                    "object": "model",
                    "created": 0,
                    "owned_by": "miniclaw",
                }],
            })
            return
        self._send_error_json(404, f"Unknown path: {path}", code="not_found")

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        path = urlsplit(self.path).path
        if path != "/v1/chat/completions":
            self._send_error_json(404, f"Unknown path: {path}", code="not_found")
            return
        if not self._authorized():
            return

        length_header = self.headers.get("Content-Length")
        if length_header is None:
            self._send_error_json(411, "Content-Length header is required.", code="length_required")
            return
        try:
            length = int(length_header)
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header.")
            return
        if length < 0:
            self._send_error_json(400, "Invalid Content-Length header.")
            return
        if length > MAX_BODY_BYTES:
            self._send_error_json(413, f"Request body is larger than {MAX_BODY_BYTES} bytes.", code="request_too_large")
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_error_json(400, "Request body must be valid UTF-8 JSON.")
            return
        try:
            request = _parse_chat_request(body)
        except RequestError as exc:
            self._send_error_json(400, str(exc))
            return

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        try:
            result = self.app.run(request)
        except LLMError as exc:
            log.warning("Upstream LLM error: %s", exc)
            status = 504 if exc.kind == "timeout" else 502
            self._send_error_json(status, str(exc), error_type="upstream_error", code="upstream_error")
            return
        except MCPError as exc:
            log.warning("MCP error: %s", exc)
            self._send_error_json(502, str(exc), error_type="upstream_error", code="mcp_error")
            return
        except Exception:  # noqa: BLE001 - keep the server alive
            log.exception("Unhandled error while running the agent")
            self._send_error_json(500, "Internal server error.", error_type="server_error", code="internal_error")
            return

        usage = result.usage.as_dict()
        if request.stream:
            self._send_stream(completion_id, created, result, usage, request.include_usage)
            return
        self._send_json(200, {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": self.app.public_model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": "stop",
            }],
            "usage": usage,
        })

    def _send_stream(self, completion_id: str, created: int, result: AgentResult,
                     usage: dict[str, int], include_usage: bool) -> None:
        def chunk(delta: dict[str, Any] | None, finish_reason: str | None,
                  *, choices: list[dict[str, Any]] | None = None,
                  with_usage: bool = False) -> bytes:
            if choices is None:
                choices = [{
                    "index": 0,
                    "delta": delta or {},
                    "finish_reason": finish_reason,
                }]
            payload: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.app.public_model,
                "choices": choices,
            }
            if with_usage:
                payload["usage"] = usage
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            self.wfile.write(chunk({"role": "assistant", "content": ""}, None))
            text = result.text
            for start in range(0, len(text), _STREAM_PIECE):
                self.wfile.write(chunk({"content": text[start:start + _STREAM_PIECE]}, None))
            self.wfile.write(chunk({}, "stop"))
            if include_usage:
                self.wfile.write(chunk(None, None, choices=[], with_usage=True))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(config: Config, *, llm: Any | None = None, host: str | None = None,
                  port: int | None = None) -> ThreadingHTTPServer:
    """Create (but do not start) the HTTP server."""
    effective_host = host if host is not None else config.server.host
    effective_port = port if port is not None else config.server.port
    validate_server_binding(config, effective_host, effective_port)
    app = OpenAIApp(config, llm=llm)
    server = _Server((effective_host, effective_port), partial(_Handler, app=app))
    server.app = app  # type: ignore[attr-defined]
    return server
