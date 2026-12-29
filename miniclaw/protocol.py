"""The text action protocol, native tool schema, and prompts.

Text protocol: the model writes fenced ``action`` blocks that contain one JSON
object. A block has a non-empty ``commands`` list, a ``tool`` call with
``arguments``, or ``done: true`` with an optional ``answer``. A reply without
action blocks is a final answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

RUN_TOOL_NAME = "run_commands"
_ACTION_TAGS = frozenset({"action", "actions", "miniclaw"})
_JSON_TAGS = frozenset({"", "json", "jsonc"})

_FENCE_RE = re.compile(r"(?ms)^[ \t]*```([^\n`]*)\r?\n(.*?)^[ \t]*```[ \t]*\r?$")
_OPEN_ACTION_RE = re.compile(r"(?im)^[ \t]*```[ \t]*(?:action|actions|miniclaw)\b")


class ActionError(ValueError):
    """An action object does not follow the protocol."""


@dataclass(frozen=True)
class Action:
    commands: tuple[str, ...] = ()
    done: bool = False
    answer: str | None = None
    tool: str | None = None
    arguments: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolRequest:
    """A tool call from the text action protocol or native tool calling."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ParsedText:
    kind: str  # "final" | "commands" | "tool" | "invalid"
    commands: tuple[str, ...] = ()
    answer: str = ""
    errors: tuple[str, ...] = ()
    tool_calls: tuple[ToolRequest, ...] = ()


def parse_action_object(obj: Any) -> Action:
    """Validate one decoded action object."""
    if not isinstance(obj, Mapping):
        raise ActionError("an action must be a JSON object")
    if "commands" not in obj and "done" not in obj and "tool" not in obj:
        raise ActionError("an action needs 'commands', 'tool', or 'done': true")

    raw_commands = obj.get("commands")
    commands: list[str] = []
    if raw_commands is not None:
        if isinstance(raw_commands, str):
            raw_commands = [raw_commands]
        if not isinstance(raw_commands, list):
            raise ActionError("'commands' must be a list of strings")
        for index, item in enumerate(raw_commands):
            if not isinstance(item, str):
                raise ActionError(f"commands[{index}] must be a string")
            command = item.strip()
            if not command:
                raise ActionError(f"commands[{index}] must not be empty")
            if "\x00" in command:
                raise ActionError(f"commands[{index}] must not contain a NUL byte")
            commands.append(command)

    raw_done = obj.get("done", False)
    if not isinstance(raw_done, bool):
        raise ActionError("'done' must be true or false")
    raw_answer = obj.get("answer")
    if raw_answer is not None and not isinstance(raw_answer, str):
        raise ActionError("'answer' must be a string")

    raw_tool = obj.get("tool")
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    if raw_tool is not None:
        if not isinstance(raw_tool, str) or not raw_tool.strip():
            raise ActionError("'tool' must be a non-empty string")
        raw_arguments = obj.get("arguments", {})
        if raw_arguments is None:
            raw_arguments = {}
        if not isinstance(raw_arguments, dict):
            raise ActionError("'arguments' must be a JSON object")
        tool = raw_tool.strip()
        arguments = dict(raw_arguments)

    if raw_done:
        if commands:
            raise ActionError("do not combine 'commands' with 'done': true")
        if tool is not None:
            raise ActionError("do not combine 'tool' with 'done': true")
        return Action(commands=(), done=True, answer=raw_answer)
    if tool is not None:
        if commands:
            raise ActionError("do not combine 'commands' with 'tool' in one action")
        if raw_answer is not None:
            raise ActionError("'answer' is only allowed with 'done': true")
        return Action(tool=tool, arguments=arguments)
    if not commands:
        raise ActionError("an action needs a non-empty 'commands' list or 'done': true")
    if raw_answer is not None:
        raise ActionError("'answer' is only allowed with 'done': true")
    return Action(commands=tuple(commands), done=False, answer=None)


def _is_action_tag(info: str) -> bool:
    words = [word for word in re.split(r"[\s:,{}.]+", info.strip().lower()) if word]
    return bool(words) and words[0] in _ACTION_TAGS


def _is_json_candidate(info: str) -> bool:
    return info.strip().lower() in _JSON_TAGS


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts: list[str] = []
    last = 0
    for start, end in spans:
        parts.append(text[last:start])
        last = end
    parts.append(text[last:])
    return "".join(parts)


def parse_text_response(content: str) -> ParsedText:
    """Parse a model reply written with the text action protocol."""
    text = content or ""
    match_spans: list[tuple[int, int]] = []
    recognised_spans: list[tuple[int, int]] = []
    errors: list[str] = []
    actions: list[Action] = []
    block_number = 0

    for match in _FENCE_RE.finditer(text):
        match_spans.append(match.span())
        info, body = match.group(1), match.group(2)
        explicit = _is_action_tag(info)
        if not explicit and not _is_json_candidate(info):
            continue
        block_number += 1
        try:
            obj = json.loads(body.strip())
        except json.JSONDecodeError as exc:
            if explicit:
                errors.append(
                    f"action block {block_number} contains invalid JSON: "
                    f"{exc.msg} (line {exc.lineno}, column {exc.colno})"
                )
            continue
        if not explicit:
            if not isinstance(obj, dict) or not ({"commands", "done", "tool"} & set(obj)):
                continue
        try:
            action = parse_action_object(obj)
        except ActionError as exc:
            errors.append(f"action block {block_number}: {exc}")
            recognised_spans.append(match.span())
            continue
        recognised_spans.append(match.span())
        actions.append(action)

    # A tagged action block that was never closed is a protocol error, not a
    # final answer.
    text_without_fences = _FENCE_RE.sub("", text)
    if _OPEN_ACTION_RE.search(text_without_fences):
        errors.append("an ```action block is not closed with ```")

    if errors:
        return ParsedText(kind="invalid", errors=tuple(errors))
    if not actions:
        return ParsedText(kind="final", answer=text.strip())

    done_actions = [action for action in actions if action.done]
    tool_actions = [action for action in actions if action.tool is not None]
    command_actions = [action for action in actions if not action.done and action.tool is None]
    if len(done_actions) > 1:
        return ParsedText(kind="invalid", errors=("reply contains more than one 'done' action",))
    if done_actions:
        if command_actions or tool_actions:
            return ParsedText(
                kind="invalid",
                errors=("do not mix command or tool blocks with a 'done' block in one reply",),
            )
        action = done_actions[0]
        outside = _remove_spans(text, recognised_spans).strip()
        answer = action.answer.strip() if action.answer and action.answer.strip() else outside
        return ParsedText(kind="final", answer=answer)
    if command_actions and tool_actions:
        return ParsedText(
            kind="invalid",
            errors=("do not mix command blocks with tool blocks in one reply",),
        )
    if tool_actions:
        requests = tuple(
            ToolRequest(name=action.tool or "", arguments=dict(action.arguments or {}))
            for action in tool_actions
        )
        return ParsedText(kind="tool", tool_calls=requests)

    commands = tuple(command for action in command_actions for command in action.commands)
    return ParsedText(kind="commands", commands=commands)


def _mcp_tool_lines(mcp_tools: Sequence[Any]) -> str:
    lines: list[str] = []
    for tool in mcp_tools:
        description = " ".join(str(getattr(tool, "description", "") or "").split())
        if len(description) > 200:
            description = description[:197] + "..."
        server = getattr(tool, "server", "?")
        line = f"- `{tool.exposed_name}` (server {server})"
        if description:
            line += f": {description}"
        lines.append(line)
    return "\n".join(lines)


def _mcp_native_section(mcp_tools: Sequence[Any]) -> str:
    return (
        "## MCP tools (tool)\n"
        "These tools come from MCP tool servers and are available for this task. "
        "Call them with native tool calls. Pass the arguments as a JSON object that matches "
        "each tool's parameters:\n"
        + _mcp_tool_lines(mcp_tools)
    )


def _mcp_text_rules(mcp_tools: Sequence[Any]) -> str:
    return (
        "To call one of these MCP tools, include a block with `tool` and `arguments`:\n"
        '```action\n{"tool": "tool_name", "arguments": {"argument": "value"}}\n```\n'
        "Available MCP tools:\n"
        + _mcp_tool_lines(mcp_tools)
        + "\n\n"
        "- `tool` must be one of the names above. `arguments` must be a JSON object; "
        "use {} when the tool needs no arguments.\n"
        "- You may use several tool blocks in one reply. Do not mix tool blocks with command "
        "blocks or a done block in one reply."
    )


def protocol_instructions(tool_mode: str, mcp_tools: Sequence[Any] = ()) -> str:
    command_example = '```action\n{"commands": ["pwd", "ls -la"]}\n```'
    done_example = '```action\n{"done": true, "answer": "The task is complete."}\n```'
    mcp_tools = list(mcp_tools)
    sections: list[str] = []

    if tool_mode in ("auto", "native"):
        sections.append(
            "## Running commands (tool)\n"
            "Use the `run_commands` tool to run shell commands. Pass an object with a "
            '`commands` list, for example {"commands": ["pwd", "ls -la"]}.\n'
            "You may make several tool calls in one reply. Do not combine `commands` with `done`.\n"
            "When the task is complete, reply with your final answer as normal text and no tool call. "
            'You may also call `run_commands` with {"done": true, "answer": "your final answer"}.'
        )
        if mcp_tools:
            sections.append(_mcp_native_section(mcp_tools))

    if tool_mode in ("auto", "text"):
        lead = (
            "If the `run_commands` tool is not available, use this text protocol instead:\n"
            if tool_mode == "auto"
            else "You cannot call tools. Use this text protocol to run commands:\n"
        )
        text = (
            "## Running commands (text action protocol)\n"
            + lead
            + "To run commands, include one or more fenced code blocks tagged `action`. "
            "Each block must contain exactly one JSON object:\n"
            + command_example
            + "\n\n"
            "- `commands` must be a non-empty list of shell command strings. They run one after "
            "another, each in a new shell process.\n"
            "- Put explanations and your final answer outside the action block.\n"
            "To finish, include exactly one block and no command blocks:\n"
            + done_example
            + "\n\n"
            "- `answer` is your final answer to the user.\n"
            "- You can also finish with plain text and no action blocks.\n"
            "- Never mix `commands` and `done` in one reply. Do not add comments or trailing commas "
            "to the JSON. Do not invent results. Wait for the command results message after each "
            "command block."
        )
        if mcp_tools:
            text += "\n\n" + _mcp_text_rules(mcp_tools)
        sections.append(text)

    return "\n\n".join(sections)


def build_system_prompt(tool_mode: str, workspace: str, extra_instructions: str = "",
                        mcp_tools: Sequence[Any] = ()) -> str:
    """Build the system prompt for the selected command protocol."""
    parts = [
        "You are MiniClaw, an AI agent that completes tasks by running shell commands on a Linux machine.",
        "",
        "## Working rules",
        f"- Your workspace directory is: {workspace}",
        "- Commands start in the workspace directory. Work inside it unless the user explicitly asks for something else.",
        "- Use non-interactive commands. Do not start servers or other long-running processes. Do not open editors or pagers.",
        "- Each command runs in a new shell process. A `cd` in one command does not change the next command's directory. "
        "Combine steps with `&&` when they must share shell state.",
        "- Command output is real. Never invent command output. If a command fails, inspect the error and decide how to continue.",
        "- Do not claim success unless the command results show it.",
        "- Keep the final answer short and factual.",
        "",
        protocol_instructions(tool_mode, mcp_tools),
    ]
    if extra_instructions.strip():
        parts += ["", "## Additional instructions", extra_instructions.strip()]
    parts += [
        "",
        "The command protocol above is required and takes priority over any other instruction that conflicts with it.",
    ]
    return "\n".join(parts)


def run_commands_tool() -> dict[str, Any]:
    """Return the OpenAI tool schema for native tool calling."""
    return {
        "type": "function",
        "function": {
            "name": RUN_TOOL_NAME,
            "description": (
                "Run one or more non-interactive shell commands in the workspace. "
                "Each command runs in a new shell process. Use done: true (with no commands) to finish."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Non-empty list of shell commands to run in order.",
                    },
                    "done": {
                        "type": "boolean",
                        "description": "Set to true only when the task is complete. Do not combine with commands.",
                    },
                    "answer": {
                        "type": "string",
                        "description": "Final answer to the user. Only allowed with done: true.",
                    },
                },
            },
        },
    }
