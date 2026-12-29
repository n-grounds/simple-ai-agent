import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from miniclaw.frontends.cli import main

from tests.helpers import MockLLMServer, completion


def action_block(obj) -> str:
    return "```action\n" + json.dumps(obj) + "\n```"


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_init_writes_template_and_refuses_to_overwrite(self):
        target = self.root / "nested" / "miniclaw.toml"
        code, out, err = self.run_cli(["init", str(target)])
        self.assertEqual(code, 0, err)
        self.assertTrue(target.exists())
        self.assertIn("[llm]", target.read_text(encoding="utf-8"))
        self.assertIn("Wrote", out)

        code, _, err = self.run_cli(["init", str(target)])
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)

        code, _, err = self.run_cli(["init", str(target), "--force"])
        self.assertEqual(code, 0, err)

    def test_missing_config_returns_error(self):
        code, _, err = self.run_cli(["--config", str(self.root / "missing.toml"), "run", "hi"])
        self.assertEqual(code, 2)
        self.assertIn("Config file not found", err)

    def test_bad_config_returns_error(self):
        path = self.root / "bad.toml"
        path.write_text("[llm]\nmodel = 5\n", encoding="utf-8")
        code, _, err = self.run_cli(["--config", str(path), "run", "hi"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_one_shot_run_uses_mock_llm_endpoint(self):
        def responder(payload, headers):
            last = payload["messages"][-1]["content"]
            if last.startswith("Command results:"):
                return 200, completion("CLI answer.")
            return 200, completion(action_block({"commands": ["printf cli-ok"]}))

        server = MockLLMServer(responder)
        self.addCleanup(server.close)
        workspace = self.root / "ws"
        config_path = self.root / "miniclaw.toml"
        config_path.write_text(f'''
[llm]
base_url = "{server.base_url}"
model = "mock-model"
tool_mode = "text"
api_key_env = ""

[agent]
workspace = "./ws"
approval = "allow"
''', encoding="utf-8")

        code, out, err = self.run_cli([
            "run", "--config", str(config_path), "Run the demo", "--yes",
        ])
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "CLI answer.")
        self.assertTrue(workspace.is_dir())
        self.assertEqual(len(server.requests), 2)
        self.assertNotIn("tools", server.requests[0]["payload"])
        self.assertEqual(server.requests[0]["payload"]["model"], "mock-model")
        self.assertIn("$ printf cli-ok", server.requests[1]["payload"]["messages"][-1]["content"])

    def test_global_config_flag_also_works(self):
        def responder(payload, headers):
            return 200, completion("Direct answer.")

        server = MockLLMServer(responder)
        self.addCleanup(server.close)
        config_path = self.root / "miniclaw.toml"
        config_path.write_text(f'''
[llm]
base_url = "{server.base_url}"
model = "mock-model"
tool_mode = "text"
api_key_env = ""

[agent]
approval = "allow"
''', encoding="utf-8")
        code, out, err = self.run_cli(["--config", str(config_path), "run", "Just answer"])
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "Direct answer.")


if __name__ == "__main__":
    unittest.main()
