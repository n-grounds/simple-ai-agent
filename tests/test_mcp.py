import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from miniclaw.agent import Agent
from miniclaw.config import AgentConfig, MCPServerConfig
from miniclaw.executor import CommandExecutor
from miniclaw.llm import LLMResponse, ToolCall
from miniclaw.mcp import MCPError, MCPTool, keyword_matches, open_session, select_servers
from tests.helpers import FakeLLM

FAKE_SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


def make_server(name="fake", **kwargs):
    kwargs.setdefault("command", sys.executable)
    kwargs["args"] = (FAKE_SERVER,)
    return MCPServerConfig(name=name, **kwargs)


def action_block(obj):
    return "```action\n" + json.dumps(obj) + "\n```"


def text_reply(content):
    return LLMResponse(content=content)


def native_reply(*calls, content=""):
    return LLMResponse(content=content, tool_calls=tuple(calls))


ECHO = MCPTool(
    server="fake",
    name="echo",
    exposed_name="echo",
    description="Echo the arguments back.",
    input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
)


class FakeMCPSession:
    def __init__(self, tools, fail_with=None):
        self.tools = list(tools)
        self.calls = []
        self.closed = False
        self.fail_with = fail_with

    def call(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if self.fail_with is not None:
            raise self.fail_with
        return "result:" + name + ":" + json.dumps(arguments, sort_keys=True)

    def close(self):
        self.closed = True


class KeywordTests(unittest.TestCase):
    def test_keywords_match_whole_words_and_phrases(self):
        self.assertTrue(keyword_matches(["plex"], "What is new on my PLEX server?"))
        self.assertFalse(keyword_matches(["plex"], "This is a complex task"))
        self.assertTrue(keyword_matches(["home assistant", "hass"], "Turn on Home Assistant lights"))
        self.assertTrue(keyword_matches(["light"], "turn on the light"))
        self.assertFalse(keyword_matches(["light"], "I like lightning"))
        self.assertFalse(keyword_matches([], "plex"))

    def test_select_servers(self):
        always = make_server("always")
        ha = make_server("ha", keywords=("home assistant", "light"))
        plex = make_server("plex", keywords=("plex",))
        servers = [always, ha, plex]
        self.assertEqual([s.name for s in select_servers(servers, "hello")], ["always"])
        self.assertEqual([s.name for s in select_servers(servers, "Play a movie on Plex")], ["always", "plex"])
        self.assertEqual(
            [s.name for s in select_servers(servers, "cool the light in the kitchen")],
            ["always", "ha"],
        )


class MCPSessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)
        patcher = mock.patch.dict(os.environ, {
            "FAKE_MCP_TOKEN": "s3cret",
            "OPENAI_API_KEY": "leak-me",
        }, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lists_tools_and_calls_them(self):
        server = make_server(
            env={"HA_URL": "http://ha.local:8123"},
            env_secrets={"HA_TOKEN": "FAKE_MCP_TOKEN"},
        )
        with open_session([server], "anything", workspace=self.workspace) as session:
            self.assertEqual([tool.exposed_name for tool in session.tools], ["echo", "env_value", "fail"])
            self.assertEqual(session.tools[0].server, "fake")
            self.assertEqual(session.tools[0].tool_schema()["function"]["name"], "echo")
            self.assertEqual(session.call("echo", {"text": "hi"}), '{"text": "hi"}')
            self.assertEqual(session.call("echo", {}), "{}")
            self.assertEqual(session.call("env_value", {"name": "HA_TOKEN"}), "s3cret")
            self.assertEqual(session.call("env_value", {"name": "HA_URL"}), "http://ha.local:8123")
            self.assertEqual(session.call("env_value", {"name": "OPENAI_API_KEY"}), "unset")
            self.assertNotEqual(session.call("env_value", {"name": "PATH"}), "unset")
            self.assertEqual(session.call("fail", {}), "Error: it broke")
            with self.assertRaises(MCPError):
                session.call("missing", {})

    def test_missing_secret_is_reported(self):
        server = make_server(env_secrets={"HA_TOKEN": "FAKE_MCP_MISSING_SECRET_XYZ"})
        with self.assertRaises(MCPError) as ctx:
            open_session([server], "anything", workspace=self.workspace)
        self.assertIn("FAKE_MCP_MISSING_SECRET_XYZ", str(ctx.exception))
        self.assertIn("HA_TOKEN", str(ctx.exception))

    def test_allowlist_filters_and_validates(self):
        server = make_server(allowed_tools=("echo", "fail"))
        with open_session([server], "anything") as session:
            self.assertEqual([tool.exposed_name for tool in session.tools], ["echo", "fail"])
        bad = make_server(allowed_tools=("nope",))
        with self.assertRaises(MCPError) as ctx:
            open_session([bad], "anything")
        self.assertIn("has no tool 'nope'", str(ctx.exception))

    def test_keywords_control_which_servers_are_started(self):
        marker_a = self.workspace / "ha.started"
        marker_b = self.workspace / "plex.started"
        ha = make_server("ha", keywords=("home assistant", "hass"),
                         env={"FAKE_MCP_START_MARKER": str(marker_a)})
        plex = make_server("plex", keywords=("plex",),
                           env={"FAKE_MCP_START_MARKER": str(marker_b)})

        with open_session([ha, plex], "This is a complex task") as session:
            self.assertEqual(session.tools, [])
        self.assertFalse(marker_a.exists())
        self.assertFalse(marker_b.exists())

        with open_session([ha, plex], "What is on my Plex server?") as session:
            self.assertIn("echo", [tool.exposed_name for tool in session.tools])
        self.assertFalse(marker_a.exists())
        self.assertTrue(marker_b.exists())

        marker_b.unlink()
        with open_session([ha, plex], "Turn on the light in Home Assistant") as session:
            self.assertIn("echo", [tool.exposed_name for tool in session.tools])
        self.assertTrue(marker_a.exists())
        self.assertFalse(marker_b.exists())

    def test_tool_name_conflicts_get_a_server_prefix(self):
        first = make_server("first")
        second = make_server("second")
        with open_session([first, second], "anything") as session:
            names = [tool.exposed_name for tool in session.tools]
        self.assertEqual(names, ["echo", "env_value", "fail", "second__echo", "second__env_value", "second__fail"])

    def test_start_failure_is_reported(self):
        server = MCPServerConfig(name="bad", command="/nonexistent/miniclaw-mcp-binary")
        with self.assertRaises(MCPError) as ctx:
            open_session([server], "anything")
        self.assertIn("could not start", str(ctx.exception))
        self.assertIn("bad", str(ctx.exception))

    def test_server_that_exits_early_is_reported(self):
        server = MCPServerConfig(
            name="crashy",
            command=sys.executable,
            args=("-c", "import sys; sys.stderr.write('startup boom\\n'); sys.exit(3)"),
        )
        with self.assertRaises(MCPError) as ctx:
            open_session([server], "anything")
        self.assertIn("crashy", str(ctx.exception))
        self.assertIn("closed its output", str(ctx.exception))


class AgentMCPTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def make_agent(self, responses, session, *, tool_mode="native"):
        fake = FakeLLM(responses, tool_mode=tool_mode)
        executor = CommandExecutor(workspace=self.workspace, approval="allow", timeout=5.0)
        tasks = []

        def factory(task):
            tasks.append(task)
            return session

        agent = Agent(
            fake,
            executor,
            AgentConfig(workspace=self.workspace, approval="allow", max_steps=8, command_timeout=5.0),
            mcp_factory=factory,
        )
        return agent, fake, tasks

    def test_native_mcp_tool_call(self):
        session = FakeMCPSession([ECHO])
        agent, fake, tasks = self.make_agent([
            native_reply(ToolCall("call_1", "echo", {"text": "hi"})),
            text_reply("Done."),
        ], session)
        result = agent.run("Say hi")
        self.assertEqual(result.text, "Done.")
        self.assertEqual(tasks, ["Say hi"])
        self.assertEqual(session.calls, [("echo", {"text": "hi"})])
        self.assertTrue(session.closed)
        self.assertEqual(
            [tool["function"]["name"] for tool in fake.calls[0]["tools"]],
            ["run_commands", "echo"],
        )
        system_prompt = fake.calls[0]["messages"][0]["content"]
        self.assertIn("MCP tools (tool)", system_prompt)
        self.assertIn("`echo` (server fake)", system_prompt)
        messages = fake.calls[1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "tool"])
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["name"], "echo")
        self.assertEqual(messages[3]["tool_call_id"], "call_1")
        self.assertEqual(messages[3]["content"], 'result:echo:{"text": "hi"}')

    def test_text_fallback_mcp_tool_call(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            text_reply("Let me call the tool.\n" + action_block({"tool": "echo", "arguments": {"text": "hi"}})),
            text_reply("All done."),
        ], session, tool_mode="text")
        result = agent.run("Say hi")
        self.assertEqual(result.text, "All done.")
        self.assertEqual(session.calls, [("echo", {"text": "hi"})])
        self.assertTrue(session.closed)
        self.assertIsNone(fake.calls[0]["tools"])
        system_prompt = fake.calls[0]["messages"][0]["content"]
        self.assertIn("`echo` (server fake)", system_prompt)
        self.assertIn('{"tool": "tool_name"', system_prompt)
        feedback = fake.calls[1]["messages"][-1]["content"]
        self.assertIn("Tool results:", feedback)
        self.assertIn("result:echo:", feedback)

    def test_text_unknown_tool_gets_feedback_and_nothing_runs(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            text_reply(action_block({"tool": "nope", "arguments": {}})),
            text_reply(action_block({"done": True, "answer": "Fixed."})),
        ], session, tool_mode="text")
        result = agent.run("Do it")
        self.assertEqual(result.text, "Fixed.")
        self.assertEqual(session.calls, [])
        feedback = fake.calls[1]["messages"][-1]["content"]
        self.assertIn("unknown MCP tool(s): nope", feedback)
        self.assertIn("Available MCP tools: echo", feedback)

    def test_text_mixing_command_and_tool_blocks_is_rejected(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            text_reply(
                action_block({"commands": ["touch mixed.txt"]}) + "\n"
                + action_block({"tool": "echo", "arguments": {}})
            ),
            text_reply("Recovered."),
        ], session, tool_mode="text")
        result = agent.run("Do it")
        self.assertEqual(result.text, "Recovered.")
        self.assertEqual(session.calls, [])
        self.assertEqual(result.command_results, [])
        self.assertFalse((self.workspace / "mixed.txt").exists())
        self.assertIn("do not mix command blocks with tool blocks", fake.calls[1]["messages"][-1]["content"])

    def test_native_unknown_mcp_tool_becomes_tool_error(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            native_reply(ToolCall("call_1", "nope", {})),
            text_reply("Recovered."),
        ], session)
        result = agent.run("Do it")
        self.assertEqual(result.text, "Recovered.")
        self.assertEqual(session.calls, [])
        tool_message = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("Unknown tool 'nope'", tool_message["content"])

    def test_native_mcp_failure_is_reported_to_the_model(self):
        session = FakeMCPSession([ECHO], fail_with=MCPError("boom"))
        agent, fake, _ = self.make_agent([
            native_reply(ToolCall("call_1", "echo", {"text": "hi"})),
            text_reply("Handled."),
        ], session)
        result = agent.run("Do it")
        self.assertEqual(result.text, "Handled.")
        self.assertTrue(session.closed)
        tool_message = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("Error: MCP tool 'echo' failed: boom", tool_message["content"])

    def test_native_commands_and_mcp_tools_in_one_reply(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            native_reply(
                ToolCall("call_1", "run_commands", {"commands": ["printf shell-ok"]}),
                ToolCall("call_2", "echo", {"text": "hi"}),
            ),
            text_reply("Both ran."),
        ], session)
        result = agent.run("Do both")
        self.assertEqual(result.text, "Both ran.")
        self.assertEqual(session.calls, [("echo", {"text": "hi"})])
        self.assertEqual([item.stdout for item in result.command_results], ["shell-ok"])
        tool_messages = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], ["call_1", "call_2"])
        self.assertIn("shell-ok", tool_messages[0]["content"])
        self.assertEqual(tool_messages[1]["content"], 'result:echo:{"text": "hi"}')

    def test_native_done_with_mcp_call_is_rejected(self):
        session = FakeMCPSession([ECHO])
        agent, fake, _ = self.make_agent([
            native_reply(
                ToolCall("call_1", "run_commands", {"done": True, "answer": "too early"}),
                ToolCall("call_2", "echo", {}),
            ),
            text_reply("Try again."),
        ], session)
        result = agent.run("Do it")
        self.assertEqual(result.text, "Try again.")
        self.assertEqual(session.calls, [])
        tool_messages = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
        self.assertTrue(all(message["content"].startswith("Error:") for message in tool_messages))
        self.assertIn("Do not combine", tool_messages[0]["content"])

    def test_session_is_closed_when_the_run_fails(self):
        session = FakeMCPSession([ECHO])
        agent, _, _ = self.make_agent([RuntimeError("model down")], session)
        with self.assertRaises(RuntimeError):
            agent.run("Do it")
        self.assertTrue(session.closed)

    def test_keywords_gate_tools_sent_to_the_model(self):
        marker = self.workspace / "plex.started"
        server = make_server(
            "plex", keywords=("plex",), allowed_tools=("echo",),
            env={"FAKE_MCP_START_MARKER": str(marker)},
        )

        def factory(task):
            return open_session([server], task, workspace=self.workspace)

        def build(responses):
            fake = FakeLLM(responses, tool_mode="native")
            executor = CommandExecutor(workspace=self.workspace, approval="allow", timeout=5.0)
            agent = Agent(
                fake,
                executor,
                AgentConfig(workspace=self.workspace, approval="allow", max_steps=8),
                mcp_factory=factory,
            )
            return agent, fake

        agent, fake = build([text_reply("Hello.")])
        agent.run("What is the weather?")
        self.assertFalse(marker.exists())
        self.assertEqual([tool["function"]["name"] for tool in fake.calls[0]["tools"]], ["run_commands"])
        self.assertNotIn("MCP tools", fake.calls[0]["messages"][0]["content"])

        agent, fake = build([native_reply(ToolCall("call_1", "echo", {"text": "hi"})), text_reply("Done.")])
        agent.run("What is on my Plex server?")
        self.assertTrue(marker.exists())
        self.assertEqual([tool["function"]["name"] for tool in fake.calls[0]["tools"]], ["run_commands", "echo"])
        self.assertIn("MCP tools (tool)", fake.calls[0]["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
