"""A tiny stdio MCP server used by the tests.

It speaks newline-delimited JSON-RPC on stdin/stdout and provides three tools:
echo, env_value, and fail. If FAKE_MCP_START_MARKER is set, it writes that file
when it starts, so tests can see which servers were started.
"""

import json
import os
import sys

MARKER = os.environ.get("FAKE_MCP_START_MARKER")
if MARKER:
    with open(MARKER, "w", encoding="utf-8") as handle:
        handle.write("started")

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the arguments back as JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    },
    {
        "name": "env_value",
        "description": "Return an environment variable value, or 'unset'.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        },
    },
    {
        "name": "fail",
        "description": "Always returns a tool error.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def result(request_id, payload):
    send({"jsonrpc": "2.0", "id": request_id, "result": payload})


for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    try:
        message = json.loads(line)
    except ValueError:
        continue
    method = message.get("method")
    message_id = message.get("id")
    if method is None:
        continue

    if method == "initialize":
        # A server may send notifications and requests before the response.
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "hello"}})
        send({"jsonrpc": "2.0", "id": "server-ping", "method": "ping"})
        result(message_id, {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake-mcp", "version": "1.0"},
        })
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        result(message_id, {"tools": TOOLS})
    elif method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name == "echo":
            result(message_id, {"content": [{"type": "text", "text": json.dumps(arguments, sort_keys=True)}]})
        elif name == "env_value":
            var = arguments.get("name")
            value = os.environ.get(var) if isinstance(var, str) else None
            result(message_id, {"content": [{"type": "text", "text": value if value is not None else "unset"}]})
        elif name == "fail":
            result(message_id, {"content": [{"type": "text", "text": "it broke"}], "isError": True})
        else:
            send({"jsonrpc": "2.0", "id": message_id, "error": {"code": -32602, "message": f"unknown tool {name}"}})
    elif method == "ping":
        result(message_id, {})
    else:
        if message_id is not None:
            send({"jsonrpc": "2.0", "id": message_id, "error": {"code": -32601, "message": "method not found"}})
