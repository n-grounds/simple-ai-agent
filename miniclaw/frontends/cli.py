"""Command-line frontend: init, one-shot run, interactive chat, and serve."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from ..config import (
    DEFAULT_CONFIG_TEMPLATE,
    Config,
    ConfigError,
    load_config,
)
from ..llm import LLMError
from ..mcp import MCPError
from ..runtime import build_agent
from .server import create_server

_HISTORY_LIMIT = 40


def _find_config(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    from_env = os.environ.get("MINICLAW_CONFIG")
    if from_env:
        return Path(from_env).expanduser()
    for name in ("miniclaw.toml", ".miniclaw.toml"):
        candidate = Path(name)
        if candidate.is_file():
            return candidate
    raise ConfigError(
        "No config file found. Run 'miniclaw init' to create miniclaw.toml, "
        "or pass --config PATH (or set MINICLAW_CONFIG)."
    )


def _approve_in_terminal(commands: list[str]) -> bool:
    print("\nThe agent wants to run these commands:", file=sys.stderr)
    for index, command in enumerate(commands, start=1):
        print(f"  {index}. {command}", file=sys.stderr)
    sys.stderr.write("Run them? [y/N] ")
    sys.stderr.flush()
    answer = sys.stdin.readline()
    return answer.strip().lower() in ("y", "yes")


def _handle_init(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if target.exists() and not args.force:
        print(f"error: {target} already exists. Use --force to overwrite it.", file=sys.stderr)
        return 1
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_TEMPLATE, encoding="utf-8")
    print(f"Wrote {target}")
    print("Next: edit the [llm] section, then run:")
    print(f"  miniclaw --config {target} run \"List the files in the workspace\"")
    return 0


def _run_task(config: Config, prompt: str, *, yes: bool, interactive: bool) -> int:
    approval = "allow" if yes else None
    approver = None if yes or not interactive else _approve_in_terminal
    agent = build_agent(config, approver=approver, approval=approval)
    try:
        result = agent.run(prompt)
    except (LLMError, MCPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n(cancelled)", file=sys.stderr)
        return 130
    if result.text:
        print(result.text)
    if result.status == "max_steps":
        print("warning: the step limit was reached; the task may be incomplete.", file=sys.stderr)
    elif any(item.denied for item in result.command_results):
        hint = "Use --yes to approve commands automatically, or approve them when asked."
        print(f"note: at least one command was denied. {hint}", file=sys.stderr)
    return 0


def _handle_chat(config: Config, args: argparse.Namespace) -> int:
    if args.prompt:
        interactive = sys.stdin.isatty()
        return _run_task(config, " ".join(args.prompt).strip(), yes=args.yes, interactive=interactive)
    if not sys.stdin.isatty():
        print("error: no prompt given. Use: miniclaw run \"your task\"", file=sys.stderr)
        return 2

    print("MiniClaw interactive chat. Commands: /new (clear history), /help, /exit")
    history: list[dict[str, str]] = []
    yes = bool(args.yes)
    while True:
        try:
            line = input("you> ")
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130
        prompt = line.strip()
        if not prompt:
            continue
        if prompt in ("/exit", "/quit"):
            return 0
        if prompt == "/help":
            print("  /new   clear the conversation history")
            print("  /help  show this help")
            print("  /exit  quit")
            continue
        if prompt == "/new":
            history.clear()
            print("(history cleared)")
            continue

        approver = None if yes else _approve_in_terminal
        agent = build_agent(config, approver=approver, approval="allow" if yes else None)
        try:
            result = agent.run(prompt, history=history)
        except (LLMError, MCPError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            continue
        except KeyboardInterrupt:
            print("\n(cancelled)", file=sys.stderr)
            continue
        print(f"\n{result.text}\n")
        if result.status == "max_steps":
            print("warning: the step limit was reached; the task may be incomplete.", file=sys.stderr)
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": result.text})
        if len(history) > _HISTORY_LIMIT:
            del history[:-_HISTORY_LIMIT]


def _handle_serve(config: Config, args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    host = args.host if args.host is not None else config.server.host
    port = args.port if args.port is not None else config.server.port
    approval = "allow" if args.allow_commands else config.agent.approval
    effective = replace(config, agent=replace(config.agent, approval=approval))
    try:
        httpd = create_server(effective, host=host, port=port)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: could not bind {host}:{port}: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = httpd.server_address[:2]
    print(f"MiniClaw is listening on http://{bound_host}:{bound_port}/v1 (model: {effective.server.public_model})")
    print(f"Command approval mode: {effective.agent.approval}")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", file=sys.stderr)
    finally:
        httpd.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", "-c", default=argparse.SUPPRESS,
                        help="Path to the TOML config file.")

    parser = argparse.ArgumentParser(
        prog="miniclaw",
        description="MiniClaw: a small AI agent that runs shell commands from an OpenAI-compatible model.",
    )
    parser.add_argument("--config", "-c", default=None, help="Path to the TOML config file.")
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser(
        "run", parents=[common],
        help="Run one task, or start interactive chat when no prompt is given.",
    )
    run_parser.add_argument("prompt", nargs="*", help="The task for the agent. Omit for interactive chat.")
    run_parser.add_argument("--yes", "-y", action="store_true",
                            help="Approve all commands without asking (overrides approval = 'ask'/'deny').")

    serve_parser = sub.add_parser("serve", parents=[common], help="Serve an OpenAI-compatible HTTP endpoint.")
    serve_parser.add_argument("--host", default=None, help="Bind address (default: server.host).")
    serve_parser.add_argument("--port", type=int, default=None, help="Bind port (default: server.port).")
    serve_parser.add_argument("--allow-commands", action="store_true",
                              help="Let HTTP requests run commands without approval (overrides agent.approval).")

    init_parser = sub.add_parser("init", help="Write a starter miniclaw.toml.")
    init_parser.add_argument("path", nargs="?", default="miniclaw.toml", help="Where to write the config.")
    init_parser.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        return _handle_init(args)

    if args.command == "serve":
        try:
            config = load_config(_find_config(args.config))
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return _handle_serve(config, args)

    if args.command in (None, "run"):
        if args.command is None:
            args.prompt = []
            args.yes = False
        try:
            config = load_config(_find_config(args.config))
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return _handle_chat(config, args)

    parser.print_help()
    return 2
