"""The agent loop: model reply -> parse -> execute -> feed results back."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .config import AgentConfig
from .executor import CommandExecutor, CommandResult, format_results
from .llm import LLMClient, LLMResponse, ToolCall
from .protocol import (
    RUN_TOOL_NAME,
    Action,
    ActionError,
    build_system_prompt,
    parse_action_object,
    parse_text_response,
    run_commands_tool,
)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add(self, raw: Mapping[str, Any] | None) -> None:
        self.llm_calls += 1
        if not isinstance(raw, Mapping):
            return
        prompt = _as_int(raw.get("prompt_tokens"))
        completion = _as_int(raw.get("completion_tokens"))
        total = _as_int(raw.get("total_tokens"))
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total if total > 0 else prompt + completion

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


@dataclass
class AgentResult:
    text: str
    status: str = "completed"  # "completed" | "max_steps"
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    command_results: list[CommandResult] = field(default_factory=list)


def _decode_tool_arguments(raw: str | Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, Mapping):
        return dict(raw), None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, 'Tool call has empty arguments. Pass a JSON object such as {"commands": ["pwd"]}.'
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"Tool arguments are not valid JSON: {exc.msg}."
        if not isinstance(obj, dict):
            return None, "Tool arguments must be a JSON object."
        return obj, None
    return None, "Tool arguments must be a JSON object."


def _tool_call_history(tool_call: ToolCall) -> dict[str, Any]:
    if isinstance(tool_call.arguments, str):
        arguments = tool_call.arguments
    else:
        arguments = json.dumps(tool_call.arguments, ensure_ascii=False)
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {"name": tool_call.name, "arguments": arguments},
    }


def _protocol_feedback(errors: Sequence[str], has_tools: bool = False) -> str:
    bullets = "\n".join(f"- {error}" for error in errors)
    tool_line = (
        "To call an MCP tool, include a block like:\n"
        '```action\n{"tool": "tool_name", "arguments": {}}\n```\n'
        "Do not mix tool blocks with command blocks or a done block.\n"
        if has_tools else ""
    )
    return (
        "Your last reply was not a valid action. Errors:\n"
        f"{bullets}\n\n"
        "Reply again. To run commands, include one or more fenced blocks like:\n"
        '```action\n{"commands": ["pwd", "ls -la"]}\n```\n'
        + tool_line +
        "To finish, include exactly one block and no command blocks:\n"
        '```action\n{"done": true, "answer": "your final answer"}\n```\n'
        "Do not combine 'commands' or 'tool' with 'done'. The block must contain valid JSON."
    )


def _call_mcp_tool(session: Any, tool: Any, arguments: Mapping[str, Any]) -> str:
    try:
        return session.call(tool.exposed_name, dict(arguments))
    except Exception as exc:  # noqa: BLE001 - report the failure to the model and keep going
        return f"Error: MCP tool '{tool.exposed_name}' failed: {exc}"


_FOLLOW_UP = (
    "Inspect the results above. If the task is complete, give your final answer. "
    "Otherwise, request the next commands using the protocol available to you."
)


class Agent:
    """A task-running agent. Frontends (CLI, HTTP) wrap this loop."""

    def __init__(
        self,
        llm: LLMClient,
        executor: CommandExecutor,
        settings: AgentConfig,
        extra_instructions: str = "",
        mcp_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.llm = llm
        self.executor = executor
        self.settings = settings
        self.extra_instructions = extra_instructions
        self.mcp_factory = mcp_factory

    @property
    def tool_mode(self) -> str:
        return self.llm.config.tool_mode

    def run(
        self,
        task: str,
        history: Sequence[Mapping[str, str]] | None = None,
        *,
        extra_instructions: str = "",
    ) -> AgentResult:
        """Run one task to completion. History holds prior user/assistant turns."""
        task_text = (task or "").strip()
        if not task_text:
            raise ValueError("Task must not be empty.")

        instructions = "\n\n".join(
            part.strip()
            for part in (self.extra_instructions, extra_instructions)
            if part and part.strip()
        )
        session = self.mcp_factory(task_text) if self.mcp_factory is not None else None
        try:
            return self._loop(task_text, history, instructions, session)
        finally:
            if session is not None:
                session.close()

    def _loop(
        self,
        task_text: str,
        history: Sequence[Mapping[str, str]] | None,
        instructions: str,
        session: Any,
    ) -> AgentResult:
        mcp_tools = list(session.tools) if session is not None else []
        mcp_by_name = {tool.exposed_name: tool for tool in mcp_tools}
        messages: list[dict[str, Any]] = [{
            "role": "system",
            "content": build_system_prompt(
                self.tool_mode, str(self.executor.workspace), instructions, mcp_tools
            ),
        }]
        for item in history or ():
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": task_text})

        tools = None
        if self.tool_mode != "text":
            tools = [run_commands_tool()] + [tool.tool_schema() for tool in mcp_tools]
        usage = Usage()
        all_results: list[CommandResult] = []
        max_steps = self.settings.max_steps
        max_commands = self.settings.max_commands_per_turn

        for step in range(1, max_steps + 1):
            response: LLMResponse = self.llm.chat(messages, tools=tools)
            usage.add(response.usage)

            if response.tool_calls:
                finished = self._handle_native(
                    response, messages, usage, all_results, step, max_commands,
                    session, mcp_tools,
                )
                if finished is not None:
                    return finished
                continue

            content = response.content or ""
            parsed = parse_text_response(content)

            if parsed.kind == "invalid":
                messages.append({"role": "assistant", "content": content})
                messages.append({
                    "role": "user",
                    "content": _protocol_feedback(parsed.errors, bool(mcp_tools)),
                })
                continue

            if parsed.kind == "final":
                return AgentResult(
                    text=parsed.answer,
                    status="completed",
                    steps=step,
                    usage=usage,
                    command_results=all_results,
                )

            if parsed.kind == "tool":
                available = ", ".join(sorted(mcp_by_name)) or "(none)"
                missing = [
                    request.name for request in parsed.tool_calls
                    if session is None or request.name not in mcp_by_name
                ]
                messages.append({"role": "assistant", "content": content})
                if missing:
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your last reply was not a valid action. Errors:\n"
                            f"- unknown MCP tool(s): {', '.join(missing)}. "
                            f"Available MCP tools: {available}.\n\n"
                            "Reply again with a valid tool call whose `tool` is one of the available "
                            "MCP tools, a command block, or a done block."
                        ),
                    })
                    continue
                tool_texts: list[str] = []
                for request in parsed.tool_calls:
                    tool = mcp_by_name[request.name]
                    tool_texts.append(
                        f"[{tool.exposed_name}]\n" + _call_mcp_tool(session, tool, request.arguments)
                    )
                messages.append({
                    "role": "user",
                    "content": "Tool results:\n\n" + "\n\n".join(tool_texts) + f"\n\n{_FOLLOW_UP}",
                })
                continue

            commands = list(parsed.commands)
            if len(commands) > max_commands:
                messages.append({"role": "assistant", "content": content})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Error: you requested {len(commands)} commands, but the limit for one reply is "
                        f"{max_commands}. Reply again with at most {max_commands} commands."
                    ),
                })
                continue

            messages.append({"role": "assistant", "content": content})
            results = self.executor.run(commands)
            all_results.extend(results)
            messages.append({
                "role": "user",
                "content": f"Command results:\n\n{format_results(results)}\n\n{_FOLLOW_UP}",
            })

        return AgentResult(
            text=f"Stopped after {max_steps} steps without a final answer. The task may be incomplete.",
            status="max_steps",
            steps=max_steps,
            usage=usage,
            command_results=all_results,
        )

    def _handle_native(
        self,
        response: LLMResponse,
        messages: list[dict[str, Any]],
        usage: Usage,
        all_results: list[CommandResult],
        step: int,
        max_commands: int,
        session: Any,
        mcp_tools: Sequence[Any],
    ) -> AgentResult | None:
        """Process one reply that contains native tool calls."""
        tool_calls = list(response.tool_calls)
        mcp_by_name = {tool.exposed_name: tool for tool in mcp_tools}
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": response.content or None,
            "tool_calls": [_tool_call_history(call) for call in tool_calls],
        }

        # Each entry is (call, kind, payload, error). kind is "command", "mcp", or "error".
        entries: list[tuple[ToolCall, str, Any, str | None]] = []
        for call in tool_calls:
            if call.name == RUN_TOOL_NAME:
                obj, error = _decode_tool_arguments(call.arguments)
                if error:
                    entries.append((call, "error", None, error))
                    continue
                assert obj is not None
                try:
                    action = parse_action_object(obj)
                except ActionError as exc:
                    entries.append((call, "error", None, str(exc)))
                    continue
                entries.append((call, "command", action, None))
            elif call.name in mcp_by_name:
                obj, error = _decode_tool_arguments(call.arguments)
                if error:
                    entries.append((call, "error", None, error))
                    continue
                entries.append((call, "mcp", (mcp_by_name[call.name], obj or {}), None))
            else:
                entries.append((
                    call, "error", None,
                    f"Unknown tool '{call.name}'. Use '{RUN_TOOL_NAME}' or an available MCP tool.",
                ))

        call_errors = {index: error for index, (_, _, _, error) in enumerate(entries) if error}
        done_actions = [
            payload for _, kind, payload, _ in entries
            if kind == "command" and payload is not None and payload.done
        ]
        command_actions = [
            payload for _, kind, payload, _ in entries
            if kind == "command" and payload is not None and not payload.done
        ]
        mcp_entries = [
            (call, payload) for call, kind, payload, _ in entries
            if kind == "mcp" and payload is not None
        ]
        total_commands = sum(len(action.commands) for action in command_actions)

        global_error = ""
        if total_commands > max_commands:
            global_error = (
                f"Too many commands in one turn ({total_commands} > {max_commands}). "
                "Send fewer commands."
            )
        elif done_actions and (command_actions or mcp_entries):
            global_error = "Do not combine a done call with command or tool calls in one reply."
        elif len(done_actions) > 1:
            global_error = "Only one done call is allowed in one reply."

        if call_errors or global_error:
            messages.append(assistant_message)
            for index, call in enumerate(tool_calls):
                error = call_errors.get(index) or global_error or (
                    "This tool call was not executed because another tool call in the same reply was invalid."
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": f"Error: {error}",
                })
            return None

        if done_actions:
            action = done_actions[0]
            answer = (action.answer or "").strip() or (response.content or "").strip()
            return AgentResult(
                text=answer,
                status="completed",
                steps=step,
                usage=usage,
                command_results=all_results,
            )

        messages.append(assistant_message)
        for call, kind, payload, _ in entries:
            if kind == "command":
                results = self.executor.run(list(payload.commands))
                all_results.extend(results)
                content = format_results(results)
            else:
                tool, arguments = payload
                content = _call_mcp_tool(session, tool, arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": content,
            })
        return None
