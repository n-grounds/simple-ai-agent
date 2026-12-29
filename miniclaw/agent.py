"""The agent loop: model reply -> parse -> execute -> feed results back."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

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


def _protocol_feedback(errors: Sequence[str]) -> str:
    bullets = "\n".join(f"- {error}" for error in errors)
    return (
        "Your last reply was not a valid action. Errors:\n"
        f"{bullets}\n\n"
        "Reply again. To run commands, include one or more fenced blocks like:\n"
        '```action\n{"commands": ["pwd", "ls -la"]}\n```\n'
        "To finish, include exactly one block and no command blocks:\n"
        '```action\n{"done": true, "answer": "your final answer"}\n```\n'
        "Do not combine 'commands' with 'done'. The block must contain valid JSON."
    )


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
    ) -> None:
        self.llm = llm
        self.executor = executor
        self.settings = settings
        self.extra_instructions = extra_instructions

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
        messages: list[dict[str, Any]] = [{
            "role": "system",
            "content": build_system_prompt(self.tool_mode, str(self.executor.workspace), instructions),
        }]
        for item in history or ():
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": task_text})

        tools = [run_commands_tool()] if self.tool_mode != "text" else None
        usage = Usage()
        all_results: list[CommandResult] = []
        max_steps = self.settings.max_steps
        max_commands = self.settings.max_commands_per_turn

        for step in range(1, max_steps + 1):
            response: LLMResponse = self.llm.chat(messages, tools=tools)
            usage.add(response.usage)

            if response.tool_calls:
                finished = self._handle_native(
                    response, messages, usage, all_results, step, max_commands
                )
                if finished is not None:
                    return finished
                continue

            content = response.content or ""
            parsed = parse_text_response(content)

            if parsed.kind == "invalid":
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": _protocol_feedback(parsed.errors)})
                continue

            if parsed.kind == "final":
                return AgentResult(
                    text=parsed.answer,
                    status="completed",
                    steps=step,
                    usage=usage,
                    command_results=all_results,
                )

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
    ) -> AgentResult | None:
        """Process one reply that contains native tool calls."""
        tool_calls = list(response.tool_calls)
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": response.content or None,
            "tool_calls": [_tool_call_history(call) for call in tool_calls],
        }

        entries: list[tuple[ToolCall, Action | None, str | None]] = []
        for call in tool_calls:
            if call.name != RUN_TOOL_NAME:
                entries.append((call, None, f"Unknown tool '{call.name}'. Use '{RUN_TOOL_NAME}'."))
                continue
            obj, error = _decode_tool_arguments(call.arguments)
            if error:
                entries.append((call, None, error))
                continue
            assert obj is not None
            try:
                action = parse_action_object(obj)
            except ActionError as exc:
                entries.append((call, None, str(exc)))
                continue
            entries.append((call, action, None))

        call_errors = {index: error for index, (_, _, error) in enumerate(entries) if error}
        valid = [action for _, action, _ in entries if action is not None]
        done_actions = [action for action in valid if action.done]
        command_actions = [action for action in valid if not action.done]
        total_commands = sum(len(action.commands) for action in command_actions)

        global_error = ""
        if total_commands > max_commands:
            global_error = (
                f"Too many commands in one turn ({total_commands} > {max_commands}). "
                "Send fewer commands."
            )
        elif done_actions and command_actions:
            global_error = "Do not combine a done call with command calls in one reply."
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
        for call, action, _ in entries:
            assert action is not None
            results = self.executor.run(list(action.commands))
            all_results.extend(results)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": format_results(results),
            })
        return None
