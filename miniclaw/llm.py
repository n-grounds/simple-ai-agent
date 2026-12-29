"""Client for OpenAI-compatible chat completions endpoints.

Uses only the Python standard library. Supports native tool calls, forced text
mode, and an automatic fallback to text mode when an endpoint rejects tools.
"""

from __future__ import annotations

import http.client
import json
import socket
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import LLMConfig, resolve_api_key

_USER_AGENT = "miniclaw/0.1"

_TOOL_UNSUPPORTED_STATUSES = frozenset({400, 404, 422, 501})
_TOOL_WORDS = ("tool", "function")
_UNSUPPORTED_PHRASES = (
    "not support",
    "unsupported",
    "does not support",
    "doesn't support",
    "not available",
    "not allowed",
    "not permitted",
    "no endpoints found",
    "extra inputs are not permitted",
    "extra_forbidden",
    "invalid value",
    "unexpected keyword",
    "unrecognized",
    "unrecognised",
    "not enabled",
    "disabled",
    "not implemented",
)


class LLMError(RuntimeError):
    """A request to the LLM endpoint failed."""

    def __init__(self, message: str, *, status: int | None = None, body: str = "",
                 kind: str = "http") -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.kind = kind


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str | dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    if isinstance(content, (int, float)):
        return str(content)
    return ""


def _tool_calls_from_message(message: Mapping[str, Any]) -> tuple[ToolCall, ...]:
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return ()
    calls: list[ToolCall] = []
    for index, raw in enumerate(raw_calls, start=1):
        if not isinstance(raw, Mapping):
            continue
        function = raw.get("function")
        if not isinstance(function, Mapping):
            function = {}
        name = function.get("name")
        arguments = function.get("arguments", "")
        if isinstance(arguments, (dict, list)):
            args: str | dict[str, Any] = arguments
        elif arguments is None:
            args = ""
        elif isinstance(arguments, str):
            args = arguments
        else:
            args = str(arguments)
        call_id = raw.get("id")
        calls.append(ToolCall(
            id=call_id if isinstance(call_id, str) and call_id else f"call_{index}",
            name=name if isinstance(name, str) else "",
            arguments=args,
        ))
    return tuple(calls)


def _error_message_from_body(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        return "no error details"
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return text[:2000]
    if isinstance(data, dict):
        error = data.get("error", data)
        if isinstance(error, dict):
            for key in ("message", "detail", "error"):
                value = error.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()[:2000]
                if isinstance(value, (list, dict)):
                    return json.dumps(value, ensure_ascii=False)[:2000]
            return json.dumps(error, ensure_ascii=False)[:2000]
        if isinstance(error, str) and error.strip():
            return error.strip()[:2000]
        if isinstance(data.get("detail"), str):
            return data["detail"].strip()[:2000]
    return text[:2000]


def _looks_like_tool_unsupported(exc: LLMError) -> bool:
    if exc.kind != "http" or exc.status not in _TOOL_UNSUPPORTED_STATUSES:
        return False
    text = f"{exc} {exc.body}".lower()
    mentions_tool = any(word in text for word in _TOOL_WORDS)
    unsupported = any(phrase in text for phrase in _UNSUPPORTED_PHRASES)
    return mentions_tool and unsupported


class LLMClient:
    """Minimal OpenAI-compatible chat completions client."""

    def __init__(self, config: LLMConfig, api_key: str | None = None) -> None:
        self.config = config
        self._api_key = api_key if api_key is not None else resolve_api_key(config.api_key_env)
        base = config.base_url.rstrip("/")
        self.endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self._tools_supported: bool | None = {"text": False, "native": True, "auto": None}[config.tool_mode]

    def chat(self, messages: Sequence[Mapping[str, Any]],
             tools: Sequence[Mapping[str, Any]] | None = None) -> LLMResponse:
        """Send one chat completion request and return the normalized reply."""
        mode = self.config.tool_mode
        use_tools = bool(tools) and mode != "text" and self._tools_supported is not False
        if not use_tools:
            return self._complete(messages, None)
        if mode == "native":
            return self._complete(messages, tools)
        try:
            response = self._complete(messages, tools)
        except LLMError as exc:
            if not _looks_like_tool_unsupported(exc):
                raise
            self._tools_supported = False
            return self._complete(messages, None)
        self._tools_supported = True
        return response

    def _complete(self, messages: Sequence[Mapping[str, Any]],
                  tools: Sequence[Mapping[str, Any]] | None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
            "stream": False,
            "temperature": self.config.temperature,
        }
        if self.config.max_tokens > 0:
            payload["max_tokens"] = self.config.max_tokens
        if tools:
            payload["tools"] = list(tools)

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        headers.update(self.config.extra_headers)

        request = Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw_bytes = response.read()
        except HTTPError as exc:
            try:
                raw_text = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - error bodies must never mask the HTTP error
                raw_text = ""
            detail = _error_message_from_body(raw_text) or str(exc.reason)
            message = f"LLM endpoint returned HTTP {exc.code}: {detail}"
            if exc.code in (401, 403) and self.config.api_key_env:
                message += f" (check the environment variable {self.config.api_key_env})"
            raise LLMError(message, status=exc.code, body=raw_text, kind="http") from None
        except (TimeoutError, socket.timeout):
            raise LLMError(
                f"LLM request timed out after {self.config.timeout:g} seconds ({self.endpoint}).",
                kind="timeout",
            ) from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMError(
                    f"LLM request timed out after {self.config.timeout:g} seconds ({self.endpoint}).",
                    kind="timeout",
                ) from None
            raise LLMError(
                f"Could not reach LLM endpoint {self.endpoint}: {exc.reason}",
                kind="connection",
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise LLMError(
                f"Could not read the LLM response from {self.endpoint}: {exc}",
                kind="connection",
            ) from None

        raw_text = raw_bytes.decode("utf-8", errors="replace")
        try:
            data_obj = json.loads(raw_text)
        except ValueError as exc:
            raise LLMError(
                f"LLM endpoint returned invalid JSON: {exc}",
                body=raw_text,
                kind="response",
            ) from None
        if not isinstance(data_obj, dict):
            raise LLMError("LLM endpoint returned a non-object JSON response.", body=raw_text, kind="response")

        choices = data_obj.get("choices")
        if not isinstance(choices, list) or not choices:
            if data_obj.get("error") is not None:
                raise LLMError(
                    f"LLM endpoint returned an error: {_error_message_from_body(raw_text)}",
                    body=raw_text,
                    kind="response",
                )
            raise LLMError("LLM endpoint returned no choices.", body=raw_text, kind="response")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise LLMError("LLM endpoint returned a malformed choice.", body=raw_text, kind="response")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMError("LLM endpoint returned a choice without a message.", body=raw_text, kind="response")

        usage = data_obj.get("usage")
        finish_reason = choice.get("finish_reason")
        return LLMResponse(
            content=_content_to_text(message.get("content")),
            tool_calls=_tool_calls_from_message(message),
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            usage=dict(usage) if isinstance(usage, dict) else {},
        )


def make_client(config: LLMConfig) -> LLMClient:
    """Create a client and resolve its API key from the environment."""
    return LLMClient(config, api_key=resolve_api_key(config.api_key_env))
