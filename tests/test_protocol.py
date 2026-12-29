import json
import unittest

from types import SimpleNamespace

from miniclaw.protocol import (
    ToolRequest,
    build_system_prompt,
    parse_action_object,
    parse_text_response,
    protocol_instructions,
)


def block(obj, tag="action"):
    return f"```{tag}\n{json.dumps(obj)}\n```"


class ActionObjectTests(unittest.TestCase):
    def test_commands_list(self):
        action = parse_action_object({"commands": ["pwd", "ls -la"]})
        self.assertEqual(action.commands, ("pwd", "ls -la"))
        self.assertFalse(action.done)

    def test_single_string_command_is_accepted(self):
        action = parse_action_object({"commands": "pwd"})
        self.assertEqual(action.commands, ("pwd",))

    def test_done_with_answer(self):
        action = parse_action_object({"done": True, "answer": "All done."})
        self.assertTrue(action.done)
        self.assertEqual(action.answer, "All done.")

    def test_tool_call(self):
        action = parse_action_object({"tool": "echo", "arguments": {"text": "hi"}})
        self.assertEqual(action.tool, "echo")
        self.assertEqual(action.arguments, {"text": "hi"})
        self.assertEqual(action.commands, ())
        self.assertFalse(action.done)
        self.assertEqual(parse_action_object({"tool": "echo"}).arguments, {})
        self.assertEqual(parse_action_object({"tool": " echo ", "arguments": None}).arguments, {})

    def test_errors(self):
        cases = [
            [],
            {},
            {"commands": []},
            {"commands": [""]},
            {"commands": [1]},
            {"commands": "pwd", "done": True},
            {"commands": ["pwd"], "answer": "done"},
            {"done": "yes"},
            {"done": True, "answer": 5},
            {"done": False},
            {"commands": ["pwd\u0000"]},
            {"tool": ""},
            {"tool": 5},
            {"tool": "echo", "arguments": []},
            {"tool": "echo", "commands": ["pwd"]},
            {"tool": "echo", "done": True},
            {"tool": "echo", "answer": "x"},
            {"tool": None},
        ]
        for obj in cases:
            with self.subTest(obj=obj):
                with self.assertRaises(ValueError):
                    parse_action_object(obj)


class TextProtocolTests(unittest.TestCase):
    def test_plain_text_is_a_final_answer(self):
        parsed = parse_text_response("  The answer is 4.  ")
        self.assertEqual(parsed.kind, "final")
        self.assertEqual(parsed.answer, "The answer is 4.")

    def test_single_command_block(self):
        parsed = parse_text_response("I will look around.\n\n" + block({"commands": ["pwd", "ls"]}))
        self.assertEqual(parsed.kind, "commands")
        self.assertEqual(parsed.commands, ("pwd", "ls"))

    def test_multiple_command_blocks_are_merged(self):
        text = block({"commands": ["pwd"]}) + "\nthen\n" + block({"commands": ["ls"]})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "commands")
        self.assertEqual(parsed.commands, ("pwd", "ls"))

    def test_done_block_returns_answer(self):
        parsed = parse_text_response("Some preamble\n" + block({"done": True, "answer": "Finished."}))
        self.assertEqual(parsed.kind, "final")
        self.assertEqual(parsed.answer, "Finished.")

    def test_done_without_answer_uses_text_outside_block(self):
        parsed = parse_text_response("Here is my report.\n" + block({"done": True}))
        self.assertEqual(parsed.kind, "final")
        self.assertEqual(parsed.answer, "Here is my report.")

    def test_untagged_json_action_is_accepted(self):
        parsed = parse_text_response(block({"commands": ["pwd"]}, tag="json"))
        self.assertEqual(parsed.kind, "commands")
        self.assertEqual(parsed.commands, ("pwd",))
        parsed = parse_text_response(block({"commands": ["pwd"]}, tag=""))
        self.assertEqual(parsed.commands, ("pwd",))

    def test_other_code_fences_are_left_alone(self):
        text = "Example:\n```python\nprint('hi')\n```"
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "final")
        self.assertIn("print('hi')", parsed.answer)

    def test_untagged_json_without_action_keys_is_ignored(self):
        parsed = parse_text_response(block({"name": "value"}, tag="json"))
        self.assertEqual(parsed.kind, "final")

    def test_invalid_json_is_a_protocol_error(self):
        parsed = parse_text_response("```action\n{not json}\n```")
        self.assertEqual(parsed.kind, "invalid")
        self.assertFalse(parsed.commands)
        self.assertIn("invalid JSON", parsed.errors[0])

    def test_action_without_commands_or_done_is_invalid(self):
        parsed = parse_text_response(block({"cmd": "pwd"}))
        self.assertEqual(parsed.kind, "invalid")

    def test_done_and_commands_in_one_block_are_invalid(self):
        parsed = parse_text_response(block({"commands": ["pwd"], "done": True, "answer": "x"}))
        self.assertEqual(parsed.kind, "invalid")

    def test_mixing_command_and_done_blocks_is_invalid(self):
        text = block({"commands": ["pwd"]}) + "\n" + block({"done": True, "answer": "x"})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "invalid")
        self.assertFalse(parsed.commands)

    def test_two_done_blocks_are_invalid(self):
        text = block({"done": True, "answer": "a"}) + "\n" + block({"done": True, "answer": "b"})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "invalid")

    def test_unclosed_action_block_is_invalid(self):
        parsed = parse_text_response('```action\n{"commands": ["pwd"]}\n')
        self.assertEqual(parsed.kind, "invalid")
        self.assertIn("not closed", parsed.errors[0])

    def test_bad_block_blocks_all_commands_in_the_reply(self):
        text = block({"commands": ["pwd"]}) + "\n```action\n{oops}\n```"
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "invalid")
        self.assertEqual(parsed.commands, ())

    def test_tool_block(self):
        parsed = parse_text_response(block({"tool": "echo", "arguments": {"text": "hi"}}))
        self.assertEqual(parsed.kind, "tool")
        self.assertEqual(parsed.tool_calls, (ToolRequest("echo", {"text": "hi"}),))
        self.assertEqual(parsed.commands, ())

    def test_multiple_tool_blocks_are_merged(self):
        text = block({"tool": "a"}) + "\nthen\n" + block({"tool": "b", "arguments": {"x": 1}})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "tool")
        self.assertEqual(parsed.tool_calls, (ToolRequest("a", {}), ToolRequest("b", {"x": 1})))

    def test_untagged_json_tool_block_is_accepted(self):
        parsed = parse_text_response(block({"tool": "echo"}, tag="json"))
        self.assertEqual(parsed.kind, "tool")
        self.assertEqual(parsed.tool_calls, (ToolRequest("echo", {}),))

    def test_mixing_command_and_tool_blocks_is_invalid(self):
        text = block({"commands": ["pwd"]}) + "\n" + block({"tool": "echo"})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "invalid")
        self.assertEqual(parsed.commands, ())
        self.assertEqual(parsed.tool_calls, ())
        self.assertIn("do not mix command blocks with tool blocks", parsed.errors[0])

    def test_mixing_tool_and_done_blocks_is_invalid(self):
        text = block({"tool": "echo"}) + "\n" + block({"done": True, "answer": "x"})
        parsed = parse_text_response(text)
        self.assertEqual(parsed.kind, "invalid")
        self.assertEqual(parsed.tool_calls, ())

    def test_action_tag_variants(self):
        for tag in ("action", "ACTION", "action json", "action:json", "actions"):
            with self.subTest(tag=tag):
                parsed = parse_text_response(block({"commands": ["pwd"]}, tag=tag))
                self.assertEqual(parsed.kind, "commands")


class PromptTests(unittest.TestCase):
    def test_text_prompt_has_no_native_tool_direction(self):
        instructions = protocol_instructions("text")
        self.assertIn("```action", instructions)
        self.assertNotIn("Use the `run_commands` tool", instructions)

    def test_auto_prompt_has_both_protocols(self):
        instructions = protocol_instructions("auto")
        self.assertIn("Use the `run_commands` tool", instructions)
        self.assertIn("```action", instructions)

    def test_native_prompt_has_no_text_block_example(self):
        instructions = protocol_instructions("native")
        self.assertIn("Use the `run_commands` tool", instructions)
        self.assertNotIn("```action", instructions)

    def test_mcp_tools_in_text_prompt(self):
        tool = SimpleNamespace(exposed_name="echo", description="Echo the arguments.", server="fake")
        instructions = protocol_instructions("text", [tool])
        self.assertIn("`echo` (server fake): Echo the arguments.", instructions)
        self.assertIn('{"tool": "tool_name", "arguments": {"argument": "value"}}', instructions)

    def test_mcp_tools_in_native_prompt(self):
        tool = SimpleNamespace(exposed_name="echo", description="Echo the arguments.", server="fake")
        instructions = protocol_instructions("native", [tool])
        self.assertIn("MCP tools (tool)", instructions)
        self.assertIn("`echo` (server fake)", instructions)
        self.assertNotIn("```action", instructions)

    def test_mcp_tools_in_auto_prompt(self):
        tool = SimpleNamespace(exposed_name="echo", description="Echo the arguments.", server="fake")
        instructions = protocol_instructions("auto", [tool])
        self.assertIn("MCP tools (tool)", instructions)
        self.assertIn('{"tool": "tool_name"', instructions)

    def test_no_mcp_tools_means_no_mcp_section(self):
        for mode in ("auto", "text", "native"):
            with self.subTest(mode=mode):
                self.assertNotIn("MCP", protocol_instructions(mode))

    def test_system_prompt_contains_workspace_and_extra(self):
        prompt = build_system_prompt("native", "/tmp/work", "Answer in French.")
        self.assertIn("/tmp/work", prompt)
        self.assertIn("Answer in French.", prompt)
        self.assertIn("takes priority", prompt)


if __name__ == "__main__":
    unittest.main()
