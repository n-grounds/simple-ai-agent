import json
import tempfile
import unittest
from pathlib import Path

from miniclaw.agent import Agent
from miniclaw.config import AgentConfig
from miniclaw.executor import CommandExecutor
from miniclaw.llm import LLMResponse, ToolCall

from tests.helpers import FakeLLM


def text_reply(content: str, usage=None) -> LLMResponse:
    return LLMResponse(content=content, usage=usage or {})


def action_block(obj) -> str:
    return "```action\n" + json.dumps(obj) + "\n```"


def native_reply(*calls: ToolCall, content: str = "", usage=None) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=tuple(calls), usage=usage or {})


class AgentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def make_agent(self, responses, *, tool_mode="text", approval="allow", approver=None, **settings):
        options = {
            "workspace": self.workspace,
            "approval": approval,
            "max_steps": 8,
            "command_timeout": 5.0,
            "max_commands_per_turn": 8,
        }
        options.update(settings)
        fake = FakeLLM(responses, tool_mode=tool_mode)
        executor = CommandExecutor(
            workspace=self.workspace,
            approval=options["approval"],
            approver=approver,
            timeout=options["command_timeout"],
        )
        agent = Agent(fake, executor, AgentConfig(**options))
        return agent, fake

    def test_text_protocol_loop_runs_commands_and_feeds_results_back(self):
        agent, fake = self.make_agent([
            text_reply(
                "Let me check.\n" + action_block({"commands": ["echo hello", "printf 'err' >&2"]}),
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
            text_reply(
                "Done\n" + action_block({"done": True, "answer": "Found hello."}),
                usage={"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            ),
        ])
        result = agent.run("Say hello")
        self.assertEqual(result.text, "Found hello.")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.usage.llm_calls, 2)
        self.assertEqual(result.usage.prompt_tokens, 30)
        self.assertEqual(result.usage.completion_tokens, 9)
        self.assertEqual(result.usage.total_tokens, 39)
        self.assertEqual([item.stdout for item in result.command_results], ["hello\n", ""])
        self.assertEqual(result.command_results[1].stderr, "err")

        self.assertEqual(len(fake.calls), 2)
        self.assertIsNone(fake.calls[0]["tools"])
        second_messages = fake.calls[1]["messages"]
        self.assertEqual(
            [message["role"] for message in second_messages],
            ["system", "user", "assistant", "user"],
        )
        feedback = second_messages[-1]["content"]
        self.assertIn("Command results:", feedback)
        self.assertIn("$ echo hello", feedback)
        self.assertIn("hello", feedback)
        self.assertIn("exit_code: 0", feedback)

    def test_plain_text_finishes_without_commands(self):
        agent, fake = self.make_agent([text_reply("Just an answer.")])
        result = agent.run("Hi")
        self.assertEqual(result.text, "Just an answer.")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.command_results, [])
        self.assertEqual(len(fake.calls), 1)

    def test_auto_mode_offers_native_tools(self):
        agent, fake = self.make_agent([text_reply("Hello.")], tool_mode="auto")
        result = agent.run("Hi")
        self.assertEqual(result.text, "Hello.")
        tools = fake.calls[0]["tools"]
        self.assertIsInstance(tools, list)
        self.assertEqual(tools[0]["function"]["name"], "run_commands")
        self.assertIn("run_commands", fake.calls[0]["messages"][0]["content"])
        self.assertIn("```action", fake.calls[0]["messages"][0]["content"])

    def test_invalid_action_gets_feedback_then_model_corrects(self):
        agent, fake = self.make_agent([
            text_reply("```action\n{this is not json}\n```"),
            text_reply(action_block({"done": True, "answer": "Corrected."})),
        ])
        result = agent.run("Do it")
        self.assertEqual(result.text, "Corrected.")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.command_results, [])
        self.assertEqual(len(fake.calls), 2)
        feedback = fake.calls[1]["messages"][-1]["content"]
        self.assertIn("not a valid action", feedback)
        self.assertIn("invalid JSON", feedback)

    def test_too_many_commands_get_feedback_and_do_not_run(self):
        agent, fake = self.make_agent(
            [
                text_reply(action_block({"commands": ["echo one", "echo two"]})),
                text_reply(action_block({"done": True, "answer": "Reduced."})),
            ],
            max_commands_per_turn=1,
        )
        result = agent.run("Do two things")
        self.assertEqual(result.text, "Reduced.")
        self.assertEqual(result.command_results, [])
        self.assertEqual(len(fake.calls), 2)
        self.assertIn("limit for one reply is 1", fake.calls[1]["messages"][-1]["content"])

    def test_step_limit_returns_max_steps_status(self):
        agent, fake = self.make_agent(
            [text_reply(action_block({"commands": ["echo once"]}))],
            max_steps=1,
        )
        result = agent.run("Keep going")
        self.assertEqual(result.status, "max_steps")
        self.assertEqual(result.steps, 1)
        self.assertIn("Stopped after 1 steps", result.text)
        self.assertEqual(len(result.command_results), 1)
        self.assertEqual(len(fake.calls), 1)

    def test_denied_command_result_is_reported_to_the_model(self):
        agent, fake = self.make_agent(
            [
                text_reply(action_block({"commands": ["touch blocked.txt"]})),
                text_reply(action_block({"done": True, "answer": "It was denied."})),
            ],
            approval="ask",
            approver=None,
        )
        result = agent.run("Create a file")
        self.assertEqual(result.text, "It was denied.")
        self.assertTrue(result.command_results[0].denied)
        self.assertFalse((self.workspace / "blocked.txt").exists())
        self.assertIn("status: denied", fake.calls[1]["messages"][-1]["content"])

    def test_native_tool_calls_run_commands_and_return_tool_messages(self):
        agent, fake = self.make_agent(
            [
                native_reply(
                    ToolCall("call_1", "run_commands", json.dumps({"commands": ["echo native"]})),
                    usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                ),
                text_reply("All done.", usage={"prompt_tokens": 1, "completion_tokens": 1}),
            ],
            tool_mode="native",
        )
        result = agent.run("Say native")
        self.assertEqual(result.text, "All done.")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.command_results[0].stdout, "native\n")
        self.assertEqual(result.usage.total_tokens, 7)
        self.assertIsInstance(fake.calls[0]["tools"], list)

        messages = fake.calls[1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "tool"])
        assistant = messages[2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "run_commands")
        tool_message = messages[3]
        self.assertEqual(tool_message["tool_call_id"], "call_1")
        self.assertIn("$ echo native", tool_message["content"])
        self.assertIn("native", tool_message["content"])

    def test_native_done_tool_call_finishes(self):
        agent, _ = self.make_agent(
            [native_reply(ToolCall("call_1", "run_commands", {"done": True, "answer": "Final via tool."}))],
            tool_mode="native",
        )
        result = agent.run("Finish")
        self.assertEqual(result.text, "Final via tool.")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.command_results, [])

    def test_native_errors_become_tool_messages(self):
        agent, fake = self.make_agent(
            [
                native_reply(
                    ToolCall("call_1", "other_tool", {"commands": ["echo never"]}),
                    ToolCall("call_2", "run_commands", "{bad json"),
                    ToolCall("call_3", "run_commands", {"commands": []}),
                ),
                text_reply("Recovered."),
            ],
            tool_mode="native",
        )
        result = agent.run("Do it")
        self.assertEqual(result.text, "Recovered.")
        self.assertEqual(result.command_results, [])
        messages = fake.calls[1]["messages"]
        tool_messages = [message for message in messages if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in tool_messages], ["call_1", "call_2", "call_3"])
        self.assertIn("Unknown tool 'other_tool'", tool_messages[0]["content"])
        self.assertIn("not valid JSON", tool_messages[1]["content"])
        self.assertIn("non-empty 'commands'", tool_messages[2]["content"])

    def test_native_done_and_commands_in_one_reply_are_rejected(self):
        agent, fake = self.make_agent(
            [
                native_reply(
                    ToolCall("call_1", "run_commands", {"done": True, "answer": "too early"}),
                    ToolCall("call_2", "run_commands", {"commands": ["touch nope.txt"]}),
                ),
                text_reply("Try again."),
            ],
            tool_mode="native",
        )
        result = agent.run("Do it")
        self.assertEqual(result.text, "Try again.")
        self.assertEqual(result.command_results, [])
        self.assertFalse((self.workspace / "nope.txt").exists())
        tool_messages = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
        self.assertTrue(all(message["content"].startswith("Error:") for message in tool_messages))
        self.assertIn("Do not combine", tool_messages[0]["content"])

    def test_history_and_extra_instructions_reach_the_model(self):
        agent, fake = self.make_agent([text_reply("Sure.")])
        history = [
            {"role": "user", "content": "My name is Ada."},
            {"role": "assistant", "content": "Hello Ada."},
            {"role": "system", "content": "This role is ignored in history."},
            {"role": "tool", "content": "This role is ignored in history."},
        ]
        agent.run("What is my name?", history=history, extra_instructions="Answer in French.")
        messages = fake.calls[0]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertIn("Answer in French.", messages[0]["content"])
        self.assertEqual(messages[-1]["content"], "What is my name?")

    def test_empty_task_is_rejected(self):
        agent, fake = self.make_agent([])
        with self.assertRaises(ValueError):
            agent.run("   ")
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
