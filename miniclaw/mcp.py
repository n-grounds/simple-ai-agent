"""Client for local MCP (Model Context Protocol) tool servers over stdio.

Each configured server is started as a child process. MiniClaw talks to it
with JSON-RPC 2.0 messages, one JSON object per line, using stdin and stdout.
A server is started only when its keywords match the user request.
"""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import MCPServerConfig
from .protocol import RUN_TOOL_NAME

PROTOCOL_VERSION = "2025-06-18"
_CLIENT_INFO = {"name": "miniclaw", "version": "0.1.0"}
_ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TMP", "TEMP")
_RESERVED_TOOL_NAMES = frozenset({RUN_TOOL_NAME})
_WORD_CHAR = re.compile(r"\w")


class MCPError(RuntimeError):
    """An MCP server failed to start, or an MCP request failed."""


@dataclass(frozen=True)
class MCPTool:
    """One tool from an MCP server, in the form the agent uses."""

    server: str
    name: str          # tool name on the MCP server
    exposed_name: str  # tool name shown to the model
    description: str
    input_schema: dict[str, Any]

    def tool_schema(self) -> dict[str, Any]:
        """Return an OpenAI-compatible function tool definition."""
        description = self.description.strip() or f"MCP tool '{self.name}' on server '{self.server}'."
        return {
            "type": "function",
            "function": {
                "name": self.exposed_name,
                "description": description,
                "parameters": self.input_schema,
            },
        }


def keyword_matches(keywords: Sequence[str], text: str) -> bool:
    """Return True when text contains a keyword as a whole word or phrase."""
    haystack = (text or "").lower()
    for keyword in keywords:
        needle = keyword.strip().lower()
        if not needle:
            continue
        pattern = re.escape(needle)
        if _WORD_CHAR.match(needle[0]):
            pattern = r"(?<!\w)" + pattern
        if _WORD_CHAR.match(needle[-1]):
            pattern = pattern + r"(?!\w)"
        if re.search(pattern, haystack):
            return True
    return False


def select_servers(servers: Sequence[MCPServerConfig], task: str) -> list[MCPServerConfig]:
    """Return the servers that should run for one task.

    A server with no keywords is always selected. A server with keywords is
    selected only when the task contains one of them.
    """
    selected: list[MCPServerConfig] = []
    for server in servers:
        if not server.keywords or keyword_matches(server.keywords, task):
            selected.append(server)
    return selected


def _server_env(server: MCPServerConfig) -> dict[str, str]:
    """Build a clean environment for one MCP server process."""
    env = {name: os.environ[name] for name in _ENV_PASSTHROUGH if name in os.environ}
    env.update(server.env)
    for child_name, host_name in server.env_secrets.items():
        value = os.environ.get(host_name, "")
        if not value.strip():
            raise MCPError(
                f"MCP server '{server.name}': environment variable '{host_name}' "
                f"(for '{child_name}') is not set."
            )
        env[child_name] = value
    return env


def _format_call_result(result: Any, output_limit: int) -> str:
    is_error = False
    parts: list[str] = []
    if isinstance(result, Mapping):
        is_error = bool(result.get("isError"))
        content = result.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, Mapping):
                    parts.append(str(item))
                    continue
                kind = item.get("type")
                if kind == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif kind == "resource" and isinstance(item.get("resource"), Mapping):
                    resource = item["resource"]
                    if isinstance(resource.get("text"), str):
                        parts.append(resource["text"])
                    else:
                        parts.append(f"[{kind} content omitted]")
                elif kind == "resource_link" and isinstance(item.get("uri"), str):
                    parts.append(f"[resource link: {item['uri']}]")
                else:
                    parts.append(f"[{kind or 'unknown'} content omitted]")
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False))
        if not parts and "structuredContent" in result:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    else:
        parts.append(json.dumps(result, ensure_ascii=False))
    text = "\n".join(parts) if parts else "(no output)"
    if is_error:
        text = f"Error: {text}"
    if len(text) > output_limit:
        text = text[:output_limit] + f"\n... [truncated to {output_limit} characters]"
    return text


class _StdioClient:
    """One running MCP server process and its JSON-RPC connection."""

    def __init__(self, server: MCPServerConfig, env: dict[str, str], cwd: Path | None = None) -> None:
        self.server = server
        self._next_id = 0
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._write_lock = threading.Lock()
        try:
            self.process = subprocess.Popen(
                [server.command, *server.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                cwd=str(cwd) if cwd is not None else None,
                start_new_session=True,
            )
        except OSError as exc:
            raise MCPError(
                f"MCP server '{server.name}': could not start {server.command!r}: {exc}"
            ) from None
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        stream = self.process.stdout
        if stream is None:
            self._lines.put(None)
            return
        try:
            for line in stream:
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)

    def _read_stderr(self) -> None:
        stream = self.process.stderr
        if stream is None:
            return
        try:
            for line in stream:
                text = line.strip()
                if text:
                    self._stderr_tail.append(text)
        except (OSError, ValueError):
            pass

    def _stderr_text(self) -> str:
        return " ".join(self._stderr_tail)[-1500:]

    def _status_detail(self) -> str:
        stderr = self._stderr_text()
        detail = f" Exit code: {self.process.returncode}."
        if stderr:
            detail += f" stderr: {stderr}"
        return detail

    def _send(self, message: Mapping[str, Any]) -> None:
        stdin = self.process.stdin
        if stdin is None:
            raise MCPError(f"MCP server '{self.server.name}' has no input stream.")
        line = json.dumps(message, ensure_ascii=False) + "\n"
        try:
            with self._write_lock:
                stdin.write(line)
                stdin.flush()
        except (OSError, ValueError):
            raise MCPError(
                f"MCP server '{self.server.name}' closed its input stream.{self._status_detail()}"
            ) from None

    def _reply_to_server(self, message: Mapping[str, Any]) -> None:
        if message.get("method") == "ping":
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": "Method not found"},
            }
        try:
            self._send(reply)
        except MCPError:
            pass

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = dict(params)
        self._send(message)

    def request(self, method: str, params: Mapping[str, Any]) -> Any:
        if self.process.poll() is not None:
            raise MCPError(
                f"MCP server '{self.server.name}' is not running.{self._status_detail()}"
            )
        self._next_id += 1
        request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params)})
        deadline = time.monotonic() + self.server.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MCPError(
                    f"MCP server '{self.server.name}' did not answer {method} "
                    f"within {self.server.timeout:g} seconds."
                )
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise MCPError(
                    f"MCP server '{self.server.name}' closed its output while waiting for {method}."
                    f"{self._status_detail()}"
                )
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if message.get("id") == request_id and ("result" in message or "error" in message):
                if "error" in message:
                    error = message["error"]
                    if isinstance(error, Mapping):
                        detail = error.get("message") or json.dumps(error, ensure_ascii=False)
                    else:
                        detail = str(error)
                    raise MCPError(
                        f"MCP server '{self.server.name}' returned an error for {method}: {detail}"
                    )
                return message.get("result")
            if "method" in message and "id" in message:
                self._reply_to_server(message)

    def close(self) -> None:
        process = self.process
        stdin = process.stdin
        if stdin is not None:
            try:
                stdin.close()
            except (OSError, ValueError):
                pass
        if process.poll() is None:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._signal(process, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._signal(process, signal.SIGKILL)
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

    @staticmethod
    def _signal(process: subprocess.Popen[str], sig: signal.Signals) -> None:
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.send_signal(sig)
            except (ProcessLookupError, OSError):
                pass


class MCPSession:
    """The MCP servers and tools that are open for one agent run."""

    def __init__(self, tools: Sequence[MCPTool] = (), clients: Mapping[str, _StdioClient] | None = None,
                 *, output_limit: int = 6000) -> None:
        self.tools = list(tools)
        self._clients = dict(clients or {})
        self._by_exposed = {tool.exposed_name: tool for tool in self.tools}
        self._output_limit = output_limit

    def call(self, exposed_name: str, arguments: Mapping[str, Any] | None = None) -> str:
        """Call one MCP tool and return its text result."""
        tool = self._by_exposed.get(exposed_name)
        if tool is None or tool.server not in self._clients:
            raise MCPError(f"MCP tool '{exposed_name}' is not available.")
        client = self._clients[tool.server]
        result = client.request("tools/call", {
            "name": tool.name,
            "arguments": dict(arguments or {}),
        })
        return _format_call_result(result, self._output_limit)

    def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            client.close()

    def __enter__(self) -> "MCPSession":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _handshake(client: _StdioClient) -> None:
    result = client.request("initialize", {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": _CLIENT_INFO,
    })
    if not isinstance(result, Mapping):
        raise MCPError(f"MCP server '{client.server.name}' returned an invalid initialize result.")
    client.notify("notifications/initialized")


def _list_tools(client: _StdioClient) -> list[Mapping[str, Any]]:
    tools: list[Mapping[str, Any]] = []
    cursor: str | None = None
    seen: set[str] = set()
    while True:
        params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
        result = client.request("tools/list", params)
        if not isinstance(result, Mapping) or not isinstance(result.get("tools"), list):
            raise MCPError(f"MCP server '{client.server.name}' returned an invalid tools/list result.")
        tools.extend(item for item in result["tools"] if isinstance(item, Mapping))
        next_cursor = result.get("nextCursor")
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen:
            break
        seen.add(next_cursor)
        cursor = next_cursor
    return tools


def open_session(
    servers: Sequence[MCPServerConfig],
    task: str,
    *,
    workspace: Path | None = None,
    output_limit: int = 6000,
) -> MCPSession:
    """Start the MCP servers selected for this task and list their tools.

    Servers that do not match the task keywords are not started. If any
    selected server fails, all started servers are stopped and MCPError is
    raised.
    """
    selected = select_servers(servers, task)
    clients: dict[str, _StdioClient] = {}
    tools: list[MCPTool] = []
    taken: set[str] = set(_RESERVED_TOOL_NAMES)
    try:
        for server in selected:
            client = _StdioClient(server, _server_env(server), workspace)
            clients[server.name] = client
            _handshake(client)
            listed = _list_tools(client)
            by_name: dict[str, Mapping[str, Any]] = {}
            for raw in listed:
                raw_name = raw.get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    by_name[raw_name.strip()] = raw
            for wanted in server.allowed_tools:
                if wanted not in by_name:
                    known = ", ".join(sorted(by_name)) or "(none)"
                    raise MCPError(
                        f"MCP server '{server.name}' has no tool '{wanted}'. "
                        f"Available tools: {known}."
                    )
            for name, raw in by_name.items():
                if server.allowed_tools and name not in server.allowed_tools:
                    continue
                exposed = name
                if exposed in taken:
                    exposed = f"{server.name}__{name}"
                    if exposed in taken:
                        raise MCPError(
                            f"Tool name '{name}' from MCP server '{server.name}' conflicts with another tool."
                        )
                taken.add(exposed)
                description = raw.get("description")
                schema = raw.get("inputSchema")
                tools.append(MCPTool(
                    server=server.name,
                    name=name,
                    exposed_name=exposed,
                    description=description if isinstance(description, str) else "",
                    input_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
                ))
        return MCPSession(tools, clients, output_limit=output_limit)
    except BaseException:
        for client in clients.values():
            client.close()
        raise
