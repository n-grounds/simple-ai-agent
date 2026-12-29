# MiniClaw

MiniClaw is a small AI agent framework. It runs a loop on your Linux machine:

1. Send the task to an OpenAI-compatible model endpoint.
2. Get shell commands back, either as native `tool_calls` or as JSON in a fenced text block.
3. Check the commands, run them locally, and send the results back to the model.
4. Repeat until the model gives a final answer.

The core uses only the Python standard library. The same agent is exposed through a CLI and an OpenAI-compatible HTTP endpoint. More frontends can be added without changing the core.

## Quick start

Requires Python 3.11+ and `bash` (or `/bin/sh`).

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
miniclaw init                 # writes miniclaw.toml
```

Edit `miniclaw.toml`. Point `[llm].base_url` at your endpoint (for example Ollama, vLLM, LM Studio, llama.cpp, OpenRouter, or OpenAI), set `model`, and export the API key named by `api_key_env`:

```bash
export OPENAI_API_KEY="..."
```

Then use it:

```bash
miniclaw run --yes "List the files in the workspace and create a short README.md"
miniclaw                      # interactive chat: /new, /help, /exit
miniclaw serve                # OpenAI-compatible endpoint on http://127.0.0.1:8000/v1
```

`miniclaw run` asks for approval before each command batch. `--yes` approves all commands. Without a terminal, unanswered approvals are denied.

### Try it without a real model

`examples/mock_llm.py` is a scripted OpenAI-compatible endpoint. It shows the full loop, including the text protocol and the native-tool fallback.

```bash
# Terminal 1: mock model that rejects tools (simulates a text-only endpoint)
python3 examples/mock_llm.py --no-tools

# Terminal 2
miniclaw --config examples/config.toml run --yes "Create hello.txt and show its contents"
```

Remove `--no-tools` to see native tool calls. Start `miniclaw --config examples/config.toml serve --allow-commands --port 8010` to call the same agent over HTTP.

## How it works

```text
CLI / HTTP / future frontend
             |
             v
       Agent.run(task, history)
             |
             v
      LLMClient (OpenAI-compatible /chat/completions)
             |
             v
  native tool_calls  OR  ```action text blocks
             |
             v
  CommandExecutor: policy -> approval -> run -> result
             |
             v
  results returned to the model, next step
```

- `miniclaw/agent.py` is the model-independent loop. `Agent.run()` needs only an object with `.config.tool_mode` and `.chat(messages, tools=...)`.
- `miniclaw/llm.py` is the HTTP client. It uses `urllib`, so there are no runtime dependencies.
- `miniclaw/mcp.py` is a small MCP (Model Context Protocol) client for local stdio tool servers.
- `miniclaw/protocol.py` holds the prompts, text parser, and tool schema.
- `miniclaw/executor.py` and `miniclaw/policy.py` handle local execution and safety checks.
- `miniclaw/runtime.py` builds an agent from config for any frontend.
- `miniclaw/frontends/` holds the CLI and HTTP server.

## Command protocol

The model is told it is MiniClaw, that its workspace is a given directory, and that the command protocol is mandatory.

### Text action protocol

In `text` mode, or after an `auto` fallback, the model runs commands like this:

````text
I will check the files first.

```action
{"commands": ["pwd", "ls -la"]}
```
````

MiniClaw parses the block, runs the commands, and sends back a message headed `Command results:` with each command, exit code, stdout, and stderr. The model can then send another batch or finish:

````text
```action
{"done": true, "answer": "The workspace contains two files."}
```
````

Rules enforced by the parser:

- Each `action` block contains one JSON object.
- Use either a non-empty `commands` list or `done: true` with an optional `answer`. Do not mix them in one reply.
- To call an MCP tool, use `{"tool": "<name>", "arguments": {...}}`. You may use several tool blocks in one reply, but do not mix tool blocks with command blocks or a done block.
- A reply without action blocks is a final answer (plain text).
- If a block is malformed, nothing in that reply runs. MiniClaw sends the errors back and lets the model correct itself, up to `max_steps`.
- Explanations go outside the block. Text outside a `done` block becomes the answer when `answer` is missing.
- For robustness, untagged or `json`-tagged fenced blocks are also treated as actions when the JSON object has `commands` or `done`.

Each command runs in its own shell process (`bash -c` when available). Shell state such as `cd` and non-exported variables does not carry from one command to the next. Use `&&` or a single command when state must be shared.

### Native tool calling

In `native` and `auto` modes, MiniClaw offers one function, `run_commands`, with the same `commands` / `done` / `answer` fields. Tool results go back as standard `role: "tool"` messages with the matching `tool_call_id`. Bad tool calls become tool error messages, so the model can retry.

### `tool_mode`

| Value | Behavior |
| --- | --- |
| `auto` (default) | Send `tools` first. If the endpoint rejects them with a 400/404/422/501 error that mentions tools/functions, retry the same request without `tools` and remember that the endpoint is text-only. The prompt includes both protocols. |
| `text` | Never send `tools`. Always use the `action` block protocol. Best for endpoints or models with weak tool support. |
| `native` | Always send `tools` and do not fall back. |

An endpoint can also ignore `tools` and return normal text. `auto` still works when that text follows the action protocol, or is a plain final answer.

## Configuration

`miniclaw init` writes a commented file. Relative `workspace` paths are relative to the config file. Unknown keys and invalid values are rejected on startup.

```toml
[llm]
base_url = "http://127.0.0.1:11434/v1"  # base URL or full .../chat/completions URL
model = "qwen2.5:7b"
api_key_env = "OPENAI_API_KEY"         # "" if the endpoint needs no key
tool_mode = "auto"                     # auto | text | native
temperature = 0.2
max_tokens = 2048                      # 0 = do not send max_tokens
timeout = 120.0

[agent]
workspace = "./workspace"
approval = "ask"                       # ask | allow | deny
max_steps = 12                         # maximum model calls per task
command_timeout = 30.0                 # seconds per command
max_output_chars = 6000                # stdout/stderr limit per command
max_commands_per_turn = 8
extra_instructions = ""                # appended to the system prompt

[server]
host = "127.0.0.1"
port = 8000
public_model = "miniclaw"
api_key_env = ""                       # optional bearer token for /v1/*
```

Optional tables: `[llm.extra_headers]` for headers such as `HTTP-Referer`, `[agent.env]` for extra environment variables in commands, and `[[mcp.servers]]` for local MCP tool servers (see below).

The API key is read from the named environment variable. It never goes into status messages or command environments.

## MCP tools

MiniClaw can use local MCP (Model Context Protocol) tool servers. It starts each selected server with `command` and `args`, speaks JSON-RPC 2.0 over standard input and output, lists the server tools, and gives them to the model. This works with any local stdio server, for example `@vortitron/home-assistant-mcp` and `plex-mcp`.

```toml
[[mcp.servers]]
name = "home_assistant"
command = "npx"
args = ["-y", "@vortitron/home-assistant-mcp"]
timeout = 60.0
keywords = ["home assistant", "hass", "light", "thermostat"]
allowed_tools = ["ha_get_state", "ha_list_entities", "ha_call_service"]
[mcp.servers.env]
HA_URL = "http://homeassistant.local:8123"
HA_ALLOW_WRITE = "false"
[mcp.servers.env_secrets]
HA_TOKEN = "HA_TOKEN"

[[mcp.servers]]
name = "plex"
command = "npx"
args = ["-y", "plex-mcp"]
keywords = ["plex", "movie", "movies", "show", "shows", "music"]
[mcp.servers.env]
PLEX_URL = "http://plex.local:32400"
PLEX_READ_ONLY = "1"
[mcp.servers.env_secrets]
PLEX_TOKEN = "PLEX_TOKEN"
```

- **Keywords.** A server with `keywords` starts, and its tools go to the model, only when the user request contains one of the keywords. Matching is case-insensitive and whole-word: `plex` matches "my Plex server" but not "complex". A keyword can be a phrase, such as `home assistant`. A server with no keywords is always used. Servers that do not match are not started.
- **Allowlist.** When `allowed_tools` is not empty, only those tools are given to the model. A name that the server does not have is an error. Tool names are not changed by default. If two servers have a tool with the same name, or a tool is named `run_commands`, the later tool gets the prefix `<server>__<tool>`.
- **Env and secrets.** `env` holds plain values for the server process. `env_secrets` maps a server environment variable name to the name of an environment variable on your machine, for example `HA_TOKEN = "HA_TOKEN"`. The secret is read at run time and never goes into the config file or the prompt. A missing secret stops the run with an error. The server gets a clean environment: `PATH`, `HOME`, locale and temp variables, plus the configured values. Other parent variables are not passed.
- **Native and text mode.** In `auto` and `native` modes each MCP tool is sent as a native tool next to `run_commands`. In `text` mode, or after an `auto` fallback, the model calls a tool with `{"tool": "ha_get_state", "arguments": {"entity_id": "light.kitchen"}}`. Results go back to the model as `Tool results:` messages in text mode, and as `role: "tool"` messages for native calls. The model can run several tool calls in one reply. Tool blocks cannot be mixed with command blocks or a done block.
- **Errors.** If a tool returns an error or fails, the model gets an `Error: ...` result and the run continues. If a server cannot start, fails the handshake, or misses the timeout, the run stops with an error: `miniclaw run` exits with code 1, and the HTTP endpoint returns HTTP 502. `timeout` is the limit in seconds for each request to a server.
- **Lifetime.** Selected servers start when a task starts and stop when the task ends. Each new task starts them again.
- **Safety.** `agent.approval` and the command policy apply to shell commands, not to MCP tools. Use the server's own limits (`HA_ALLOW_WRITE = "false"`, `PLEX_READ_ONLY = "1"`) and `allowed_tools` to limit writes. Leave write tools out of `allowed_tools` when the model should only read.

## CLI

```text
miniclaw [--config PATH] init [PATH] [--force]
miniclaw [--config PATH] run [PROMPT...] [--yes]
miniclaw [--config PATH] serve [--host HOST] [--port PORT] [--allow-commands]
miniclaw                      # shorthand for an interactive run
```

- Config lookup order: `--config`, `MINICLAW_CONFIG`, `./miniclaw.toml`, `./.miniclaw.toml`.
- `run` without a prompt starts interactive chat when stdin is a terminal. Chat history keeps prior user and final answers, up to the last 40 messages.
- `--yes` overrides `approval = "ask"` or `"deny"` for that run.
- `serve --allow-commands` overrides `approval` for the server process.
- Exit codes: `0` success, `1` upstream/IO failure, `2` usage or config error, `130` interrupted.

## OpenAI-compatible endpoint

```bash
miniclaw serve --allow-commands
```

HTTP is served on `127.0.0.1:8000` by default.

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/health` | No auth. Returns status, public model name, and approval mode. |
| `GET` | `/v1/models` | Lists the one public model. |
| `POST` | `/v1/chat/completions` | OpenAI chat completions shape. Supports `stream: false` and `stream: true`. |

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"miniclaw","messages":[{"role":"user","content":"List the files and summarize them"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="miniclaw",
    messages=[{"role": "user", "content": "Create notes.txt with three ideas"}],
)
print(reply.choices[0].message.content)
```

Behavior and limits:

- Each request runs one task. Prior `user` and `assistant` messages become history. `system` messages become extra instructions. The last non-system message must be `user`. Only text content is supported.
- The request `model` field is ignored; the configured `public_model` is returned. Sampling fields from the request are also ignored; they come from config.
- Client-supplied `tools` or `functions` are rejected with HTTP 400, because the agent owns its tool loop.
- **`approval = "ask"` denies commands over HTTP** because nobody can answer a prompt. Use `approval = "allow"` or `serve --allow-commands` to run commands unattended.
- `stream: true` returns standard `chat.completion.chunk` SSE events ending in `data: [DONE]`. The run finishes before chunks are sent, since command blocks must be parsed first. `stream_options.include_usage` adds a usage chunk.
- Usage is the sum of all upstream model calls for that request.
- Auth: when `[server].api_key_env` names an environment variable, `/v1/*` requires `Authorization: Bearer <key>`. `/health` stays open.
- If `approval = "allow"` is combined with a non-loopback bind address and no server API key, `serve` refuses to start.
- Request bodies must be valid JSON of at most 1,000,000 bytes. HTTP/1.1 keep-alive is not used; each response closes the connection.
- Upstream LLM failures return HTTP 502 (`504` for timeouts) with an OpenAI-style `error` object. A selected MCP server that fails returns HTTP 502 with code `mcp_error`.

## Safety

MiniClaw runs model-written shell commands. Treat it as a useful assistant, not a security boundary.

- **Approval modes.** `ask` shows each batch in the terminal and requires `y`/`yes`. No approver, a `no`, or a broken approver denies the commands. `allow` runs them unattended. `deny` never runs them.
- **Hard-deny rules.** A small pattern list refuses common catastrophes in every mode: recursive removal of `/`, `/etc`, `~`, `$HOME`, and similar critical paths; formatting or raw writes to block devices; shutdown/reboot; fork bombs; piping downloads into a shell; recursive `chmod`/`chown` on `/`; `kill -9 -1`.
- **Static patterns are incomplete.** Obfuscation, scripts, aliases, and interpreter one-liners can get around them. They are a guardrail against obvious mistakes, not a sandbox.
- **Workspace is not a jail.** Commands start in `workspace` with `HOME` set to it, but they can still access anything your user account can access.
- **Clean command environment.** Commands get a rebuilt environment (`PATH`, `HOME`, `LANG`, `TERM`, `PYTHONIOENCODING`, `MINICLAW`, and configured `[agent.env]`). Provider keys from the parent environment are not included. This is not an isolation boundary.
- **Limits.** Per-command timeout kills the process group. stdout and stderr are truncated to `max_output_chars`. Step and command counts are bounded.
- **Unattended HTTP.** Keep the default loopback bind. If you must listen on another interface, set a server API key and put the service behind TLS and network controls. For untrusted tasks, run MiniClaw in a container or VM with only the files and network access it needs.

## Extending

Add a frontend under `miniclaw/frontends/` or import the core directly:

```python
from miniclaw.config import load_config
from miniclaw.runtime import build_agent

config = load_config("miniclaw.toml")
agent = build_agent(config, approval="deny")       # or pass an approver callback
result = agent.run("Summarize the files in the workspace")
print(result.text)
```

`build_agent` accepts an `approver(commands) -> bool` callback, an optional shared LLM client, and extra instructions. `Agent.run` returns text, status, step count, usage, and each command result. This is the extension point for chat bots, schedulers, webhooks, or new APIs.

## Current limits

- One agent, one workspace, no built-in long-term memory or multi-agent support. MCP support covers local stdio servers only (no HTTP or SSE MCP servers), and servers start again for each task.
- No retry logic for transient upstream errors (429/5xx); the error is returned to the caller.
- Text-mode reliability depends on the model following the action protocol. MiniClaw feeds parse errors back, but a weak model can still fail until `max_steps`.
- Requires a POSIX system (Linux or macOS) because timeouts use process groups.
- The HTTP API accepts only text chat messages and does not expose incoming tools.

## Development

```bash
python3 -m unittest discover -s tests -t . -v
```

Tests use only the standard library and local loopback mock servers. They cover the text parser, policy, executor, config validation, agent loop, LLM client fallback, HTTP API, and CLI wiring.

```text
miniclaw/
  agent.py          agent loop
  config.py         TOML config and validation
  executor.py       command execution, approval, limits, env
  policy.py         catastrophic-command guardrail
  protocol.py       prompts, text parser, tool schema
  llm.py            OpenAI-compatible HTTP client and tool fallback
  mcp.py            MCP stdio client, keyword selection, tool allowlist
  runtime.py        build_agent factory
  frontends/
    cli.py          init, run, interactive chat, serve
    server.py       OpenAI-compatible HTTP endpoint
examples/
  mock_llm.py       scripted model endpoint for demos and manual tests
  config.toml       demo config for mock_llm.py
tests/              unittest suite
```
