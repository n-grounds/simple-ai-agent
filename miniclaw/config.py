"""Configuration loading and validation for MiniClaw."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

TOOL_MODES = ("auto", "text", "native")
APPROVAL_MODES = ("ask", "allow", "deny")
_MCP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    tool_mode: str = "auto"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout: float = 120.0
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentConfig:
    workspace: Path = field(default_factory=lambda: Path.cwd())
    approval: str = "ask"
    max_steps: int = 12
    command_timeout: float = 30.0
    max_output_chars: int = 6000
    max_commands_per_turn: int = 8
    env: dict[str, str] = field(default_factory=dict)
    extra_instructions: str = ""


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    env_secrets: dict[str, str] = field(default_factory=dict)
    allowed_tools: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    timeout: float = 60.0


@dataclass(frozen=True)
class MCPConfig:
    servers: tuple[MCPServerConfig, ...] = ()


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    public_model: str = "miniclaw"
    api_key_env: str = ""


@dataclass(frozen=True)
class Config:
    llm: LLMConfig
    agent: AgentConfig = field(default_factory=AgentConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    source_path: Path | None = None


def resolve_api_key(env_name: str) -> str:
    """Read an API key from the environment. An empty name means no key."""
    if not env_name:
        return ""
    return os.environ.get(env_name, "").strip()


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        names = ", ".join(f"{where}.{name}" for name in unknown)
        raise ConfigError(f"Unknown configuration option(s): {names}")


def _table(data: dict[str, Any], name: str, allowed: set[str], *, required: bool) -> dict[str, Any]:
    if name not in data:
        if required:
            raise ConfigError(f"Missing [{name}] section.")
        return {}
    table = data[name]
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table.")
    _check_keys(table, allowed, name)
    return table


def _string(table: dict[str, Any], key: str, where: str, *, default: str | None = None,
            allow_empty: bool = False) -> str:
    if key not in table:
        if default is None:
            raise ConfigError(f"Missing required option '{where}.{key}'.")
        value = default
    else:
        value = table[key]
    if not isinstance(value, str):
        raise ConfigError(f"'{where}.{key}' must be a string.")
    value = value.strip()
    if not allow_empty and not value:
        raise ConfigError(f"'{where}.{key}' must not be empty.")
    return value


def _number(table: dict[str, Any], key: str, where: str, default: float, *,
            minimum: float | None = None, maximum: float | None = None, integer: bool = False) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        kind = "an integer" if integer else "a number"
        raise ConfigError(f"'{where}.{key}' must be {kind}.")
    if integer and not isinstance(value, int):
        raise ConfigError(f"'{where}.{key}' must be an integer.")
    if minimum is not None and value < minimum:
        raise ConfigError(f"'{where}.{key}' must be at least {minimum:g}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"'{where}.{key}' must be at most {maximum:g}.")
    return value


def _string_map(table: dict[str, Any], key: str, where: str) -> dict[str, str]:
    value = table.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f"'{where}.{key}' must be a table of strings.")
    result: dict[str, str] = {}
    for name, item in value.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(item, str):
            raise ConfigError(f"'{where}.{key}' must contain only non-empty names with string values.")
        result[name] = item
    return result


def _string_list(table: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = table.get(key, [])
    if not isinstance(value, list):
        raise ConfigError(f"'{where}.{key}' must be a list of strings.")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"'{where}.{key}' must contain only non-empty strings.")
        result.append(item.strip())
    return tuple(result)


def _mcp_servers(data: dict[str, Any]) -> MCPConfig:
    mcp_raw = _table(data, "mcp", {"servers"}, required=False)
    raw_servers = mcp_raw.get("servers", [])
    if not isinstance(raw_servers, list):
        raise ConfigError("'mcp.servers' must be an array of tables ([[mcp.servers]]).")
    servers: list[MCPServerConfig] = []
    names: set[str] = set()
    for index, raw in enumerate(raw_servers):
        where = f"mcp.servers[{index}]"
        if not isinstance(raw, dict):
            raise ConfigError(f"'{where}' must be a table.")
        _check_keys(raw, {
            "name", "command", "args", "env", "env_secrets", "allowed_tools",
            "keywords", "timeout",
        }, where)
        name = _string(raw, "name", where)
        if not _MCP_NAME_RE.fullmatch(name):
            raise ConfigError(
                f"'{where}.name' must use only letters, digits, '_' and '-', and start with a letter or digit."
            )
        if name in names:
            raise ConfigError(f"Duplicate MCP server name '{name}'.")
        names.add(name)
        command = _string(raw, "command", where)
        args = _string_list(raw, "args", where)
        env = _string_map(raw, "env", where)
        env_secrets = _string_map(raw, "env_secrets", where)
        for child_name, host_name in env_secrets.items():
            if not host_name.strip():
                raise ConfigError(
                    f"'{where}.env_secrets.{child_name}' must name an environment variable."
                )
        allowed_tools = _string_list(raw, "allowed_tools", where)
        keywords = _string_list(raw, "keywords", where)
        timeout = float(_number(raw, "timeout", where, 60.0, minimum=0.1, maximum=3600.0))
        servers.append(MCPServerConfig(
            name=name,
            command=command,
            args=args,
            env=env,
            env_secrets={child: host.strip() for child, host in env_secrets.items()},
            allowed_tools=allowed_tools,
            keywords=keywords,
            timeout=timeout,
        ))
    return MCPConfig(servers=tuple(servers))


def load_config(path: str | os.PathLike[str]) -> Config:
    """Load and validate a TOML configuration file."""
    config_path = Path(path).expanduser()
    try:
        config_path = config_path.resolve(strict=True)
    except FileNotFoundError:
        raise ConfigError(f"Config file not found: {config_path}") from None
    if not config_path.is_file():
        raise ConfigError(f"Config path is not a file: {config_path}")
    try:
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from None

    _check_keys(data, {"llm", "agent", "server", "mcp"}, "config")
    base = config_path.parent

    llm_raw = _table(data, "llm", {
        "base_url", "model", "api_key_env", "tool_mode", "temperature",
        "max_tokens", "timeout", "extra_headers",
    }, required=True)
    base_url = _string(llm_raw, "base_url", "llm").rstrip("/")
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ConfigError("'llm.base_url' must be an http:// or https:// URL.")
    model = _string(llm_raw, "model", "llm")
    api_key_env = _string(llm_raw, "api_key_env", "llm", default="OPENAI_API_KEY", allow_empty=True)
    tool_mode = _string(llm_raw, "tool_mode", "llm", default="auto").lower()
    if tool_mode not in TOOL_MODES:
        raise ConfigError(f"'llm.tool_mode' must be one of: {', '.join(TOOL_MODES)}.")
    temperature = float(_number(llm_raw, "temperature", "llm", 0.2, minimum=0.0, maximum=2.0))
    max_tokens = int(_number(llm_raw, "max_tokens", "llm", 2048, minimum=0, integer=True))
    timeout = float(_number(llm_raw, "timeout", "llm", 120.0, minimum=0.1))
    extra_headers = _string_map(llm_raw, "extra_headers", "llm")

    agent_raw = _table(data, "agent", {
        "workspace", "approval", "max_steps", "command_timeout", "max_output_chars",
        "max_commands_per_turn", "env", "extra_instructions",
    }, required=False)
    workspace_text = _string(agent_raw, "workspace", "agent", default="./workspace")
    workspace = Path(workspace_text).expanduser()
    if not workspace.is_absolute():
        workspace = base / workspace
    workspace = workspace.resolve()
    approval = _string(agent_raw, "approval", "agent", default="ask").lower()
    if approval not in APPROVAL_MODES:
        raise ConfigError(f"'agent.approval' must be one of: {', '.join(APPROVAL_MODES)}.")
    max_steps = int(_number(agent_raw, "max_steps", "agent", 12, minimum=1, maximum=100, integer=True))
    command_timeout = float(_number(agent_raw, "command_timeout", "agent", 30.0, minimum=0.1, maximum=3600.0))
    max_output_chars = int(_number(agent_raw, "max_output_chars", "agent", 6000, minimum=100, integer=True))
    max_commands = int(_number(agent_raw, "max_commands_per_turn", "agent", 8, minimum=1, maximum=50,
                               integer=True))
    env = _string_map(agent_raw, "env", "agent")
    extra_instructions = _string(agent_raw, "extra_instructions", "agent", default="", allow_empty=True)

    server_raw = _table(data, "server", {"host", "port", "public_model", "api_key_env"}, required=False)
    host = _string(server_raw, "host", "server", default="127.0.0.1")
    port = int(_number(server_raw, "port", "server", 8000, minimum=1, maximum=65535, integer=True))
    public_model = _string(server_raw, "public_model", "server", default="miniclaw")
    server_key_env = _string(server_raw, "api_key_env", "server", default="", allow_empty=True)

    mcp = _mcp_servers(data)

    return Config(
        llm=LLMConfig(
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            tool_mode=tool_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_headers=extra_headers,
        ),
        agent=AgentConfig(
            workspace=workspace,
            approval=approval,
            max_steps=max_steps,
            command_timeout=command_timeout,
            max_output_chars=max_output_chars,
            max_commands_per_turn=max_commands,
            env=env,
            extra_instructions=extra_instructions,
        ),
        server=ServerConfig(
            host=host,
            port=port,
            public_model=public_model,
            api_key_env=server_key_env,
        ),
        mcp=mcp,
        source_path=config_path,
    )


DEFAULT_CONFIG_TEMPLATE = '''# MiniClaw configuration. Values in this file are validated on startup.

[llm]
# Any OpenAI-compatible chat completions endpoint. You may give the base URL
# (ending in /v1) or the full URL (ending in /chat/completions).
base_url = "http://127.0.0.1:11434/v1"
model = "qwen2.5:7b"
# Name of the environment variable that holds the API key.
# Set to "" if the endpoint needs no key.
api_key_env = "OPENAI_API_KEY"
# auto: try native tool calling, fall back to the text action protocol on error.
# text: never send tools; always use the text action protocol.
# native: send tools; do not fall back.
tool_mode = "auto"
temperature = 0.2
# 0 means do not send max_tokens.
max_tokens = 2048
timeout = 120.0

[agent]
# Commands start in this directory. Relative paths are relative to this file.
workspace = "./workspace"
# ask: confirm every command (non-interactive callers deny the command).
# allow: run commands without asking (dangerous patterns are still refused).
# deny: never run commands.
approval = "ask"
max_steps = 12
command_timeout = 30.0
max_output_chars = 6000
max_commands_per_turn = 8
extra_instructions = ""

[server]
host = "127.0.0.1"
port = 8000
public_model = "miniclaw"
# Optional environment variable that holds a bearer token for /v1/* requests.
# Set to "" to disable API authentication.
api_key_env = ""

# Optional extra HTTP headers for the LLM endpoint, for example:
# [llm.extra_headers]
# HTTP-Referer = "https://example.com"

# Optional extra environment variables for commands, for example:
# [agent.env]
# GIT_AUTHOR_NAME = "MiniClaw"

# Optional local MCP (Model Context Protocol) tool servers. Each entry starts a
# stdio server process. Tools are offered to the model only when the user
# request contains one of the server's keywords (any keyword if the list is
# empty). Secrets come from environment variables named in env_secrets.
# [[mcp.servers]]
# name = "home_assistant"
# command = "npx"
# args = ["-y", "@vortitron/home-assistant-mcp"]
# timeout = 60.0
# keywords = ["home assistant", "hass", "light", "thermostat"]
# allowed_tools = ["ha_get_state", "ha_list_entities", "ha_call_service"]
# [mcp.servers.env]
# HA_URL = "http://homeassistant.local:8123"
# HA_ALLOW_WRITE = "false"
# [mcp.servers.env_secrets]
# HA_TOKEN = "HA_TOKEN"
#
# [[mcp.servers]]
# name = "plex"
# command = "npx"
# args = ["-y", "plex-mcp"]
# keywords = ["plex", "movie", "movies", "show", "shows", "music"]
# [mcp.servers.env]
# PLEX_URL = "http://plex.local:32400"
# PLEX_READ_ONLY = "1"
# [mcp.servers.env_secrets]
# PLEX_TOKEN = "PLEX_TOKEN"
'''
