import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from miniclaw.config import (
    DEFAULT_CONFIG_TEMPLATE,
    ConfigError,
    load_config,
    resolve_api_key,
)

MINIMAL = '''
[llm]
base_url = "http://127.0.0.1:11434/v1/"
model = "test-model"
'''


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, text, name="miniclaw.toml", subdir=None):
        folder = self.root / subdir if subdir else self.root
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_defaults_are_applied(self):
        path = self.write(MINIMAL)
        config = load_config(path)
        self.assertEqual(config.llm.base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(config.llm.model, "test-model")
        self.assertEqual(config.llm.api_key_env, "OPENAI_API_KEY")
        self.assertEqual(config.llm.tool_mode, "auto")
        self.assertEqual(config.llm.temperature, 0.2)
        self.assertEqual(config.llm.max_tokens, 2048)
        self.assertEqual(config.agent.workspace, self.root.resolve() / "workspace")
        self.assertEqual(config.agent.approval, "ask")
        self.assertEqual(config.agent.max_steps, 12)
        self.assertEqual(config.server.host, "127.0.0.1")
        self.assertEqual(config.server.port, 8000)
        self.assertEqual(config.server.public_model, "miniclaw")
        self.assertEqual(config.source_path, path.resolve())

    def test_relative_workspace_is_relative_to_config_file(self):
        path = self.write(MINIMAL + '\n[agent]\nworkspace = "./ws"\n', subdir="conf")
        config = load_config(path)
        self.assertEqual(config.agent.workspace, (self.root / "conf" / "ws").resolve())

    def test_all_sections_and_tables(self):
        text = '''
[llm]
base_url = "https://example.com/openai/v1/chat/completions"
model = "big-model"
api_key_env = "MY_KEY"
tool_mode = "text"
temperature = 0
max_tokens = 0
timeout = 5
[llm.extra_headers]
HTTP-Referer = "https://example.com"

[agent]
workspace = "~/somewhere"
approval = "allow"
max_steps = 3
command_timeout = 1.5
max_output_chars = 100
max_commands_per_turn = 2
extra_instructions = """Be careful."""
[agent.env]
FOO = "bar"

[server]
host = "0.0.0.0"
port = 9001
public_model = "agent"
api_key_env = "SERVER_KEY"
'''
        config = load_config(self.write(text))
        self.assertEqual(config.llm.base_url, "https://example.com/openai/v1/chat/completions")
        self.assertEqual(config.llm.api_key_env, "MY_KEY")
        self.assertEqual(config.llm.tool_mode, "text")
        self.assertEqual(config.llm.temperature, 0.0)
        self.assertEqual(config.llm.max_tokens, 0)
        self.assertEqual(config.llm.timeout, 5.0)
        self.assertEqual(config.llm.extra_headers, {"HTTP-Referer": "https://example.com"})
        self.assertEqual(config.agent.workspace, Path("~/somewhere").expanduser().resolve())
        self.assertEqual(config.agent.approval, "allow")
        self.assertEqual(config.agent.max_steps, 3)
        self.assertEqual(config.agent.command_timeout, 1.5)
        self.assertEqual(config.agent.max_output_chars, 100)
        self.assertEqual(config.agent.max_commands_per_turn, 2)
        self.assertEqual(config.agent.env, {"FOO": "bar"})
        self.assertEqual(config.agent.extra_instructions, "Be careful.")
        self.assertEqual(config.server.port, 9001)
        self.assertEqual(config.server.api_key_env, "SERVER_KEY")

    def test_mcp_servers(self):
        text = MINIMAL + '''
[[mcp.servers]]
name = "home_assistant"
command = "npx"
args = ["-y", "@vortitron/home-assistant-mcp"]
timeout = 90
allowed_tools = ["ha_get_state", " ha_call_service "]
keywords = ["home assistant", "hass"]
[mcp.servers.env]
HA_URL = "http://homeassistant.local:8123"
HA_ALLOW_WRITE = "false"
[mcp.servers.env_secrets]
HA_TOKEN = "HA_TOKEN"

[[mcp.servers]]
name = "plex"
command = "npx"
args = ["plex-mcp"]
keywords = ["plex"]
'''
        config = load_config(self.write(text))
        self.assertEqual(len(config.mcp.servers), 2)
        ha, plex = config.mcp.servers
        self.assertEqual(ha.name, "home_assistant")
        self.assertEqual(ha.command, "npx")
        self.assertEqual(ha.args, ("-y", "@vortitron/home-assistant-mcp"))
        self.assertEqual(ha.timeout, 90.0)
        self.assertEqual(ha.allowed_tools, ("ha_get_state", "ha_call_service"))
        self.assertEqual(ha.keywords, ("home assistant", "hass"))
        self.assertEqual(ha.env, {"HA_URL": "http://homeassistant.local:8123", "HA_ALLOW_WRITE": "false"})
        self.assertEqual(ha.env_secrets, {"HA_TOKEN": "HA_TOKEN"})
        self.assertEqual(plex.args, ("plex-mcp",))
        self.assertEqual(plex.timeout, 60.0)
        self.assertEqual(plex.allowed_tools, ())
        self.assertEqual(plex.env, {})
        self.assertEqual(plex.env_secrets, {})

    def test_invalid_mcp_config_is_rejected(self):
        cases = {
            "bad name": '[[mcp.servers]]\nname = "bad name"\ncommand = "npx"\n',
            "missing command": '[[mcp.servers]]\nname = "x"\n',
            "duplicate name": (
                '[[mcp.servers]]\nname = "x"\ncommand = "npx"\n'
                '[[mcp.servers]]\nname = "x"\ncommand = "npx"\n'
            ),
            "unknown server key": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\nfoo = 1\n',
            "bad args": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\nargs = "nope"\n',
            "bad args item": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\nargs = [1]\n',
            "bad allowed_tools": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\nallowed_tools = [""]\n',
            "bad keywords": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\nkeywords = "plex"\n',
            "bad env": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\n[mcp.servers.env]\nX = 1\n',
            "empty secret env": (
                '[[mcp.servers]]\nname = "x"\ncommand = "npx"\n'
                '[mcp.servers.env_secrets]\nHA_TOKEN = "  "\n'
            ),
            "bad timeout": '[[mcp.servers]]\nname = "x"\ncommand = "npx"\ntimeout = 0\n',
            "servers not list": '[mcp]\nservers = "nope"\n',
            "unknown mcp key": '[mcp]\nother = 1\n',
        }
        for name, case in cases.items():
            with self.subTest(name=name):
                path = self.write(MINIMAL + "\n" + case, name="mcp-case.toml")
                with self.assertRaises(ConfigError):
                    load_config(path)

    def test_template_is_valid(self):
        config = load_config(self.write(DEFAULT_CONFIG_TEMPLATE))
        self.assertEqual(config.llm.tool_mode, "auto")
        self.assertEqual(config.agent.approval, "ask")

    def test_missing_file_and_bad_toml(self):
        with self.assertRaises(ConfigError):
            load_config(self.root / "missing.toml")
        path = self.write("[llm\nbase_url = 1", name="bad.toml")
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_invalid_values_are_rejected(self):
        bad_configs = {
            "missing llm": "[agent]\napproval = 'allow'\n",
            "unknown top level": MINIMAL + "\n[other]\nx = 1\n",
            "unknown llm key": MINIMAL + "extra = 1\n",
            "bad url": MINIMAL.replace("http://127.0.0.1:11434/v1/", "ftp://host/v1"),
            "empty model": MINIMAL.replace("test-model", '""'),
            "bad tool mode": MINIMAL + 'tool_mode = "magic"\n',
            "temperature too high": MINIMAL + "temperature = 3\n",
            "temperature bool": MINIMAL + "temperature = true\n",
            "max_tokens float": MINIMAL + "max_tokens = 1.5\n",
            "max_tokens negative": MINIMAL + "max_tokens = -1\n",
            "timeout zero": MINIMAL + "timeout = 0\n",
            "bad approval": MINIMAL + "\n[agent]\napproval = 'maybe'\n",
            "max_steps zero": MINIMAL + "\n[agent]\nmax_steps = 0\n",
            "output chars small": MINIMAL + "\n[agent]\nmax_output_chars = 50\n",
            "bad env table": MINIMAL + "\n[agent.env]\nX = 1\n",
            "bad headers": MINIMAL + "\n[llm.extra_headers]\nX = 1\n",
            "bad port": MINIMAL + "\n[server]\nport = 70000\n",
            "bad server key": MINIMAL.replace("test-model", '""') + "\n[server]\nport = 1\n",
        }
        for name, text in bad_configs.items():
            with self.subTest(name=name):
                path = self.write(text, name="case.toml")
                with self.assertRaises(ConfigError):
                    load_config(path)

    def test_resolve_api_key(self):
        with mock.patch.dict(os.environ, {"MINICLAW_TEST_KEY": "  secret  "}, clear=False):
            self.assertEqual(resolve_api_key("MINICLAW_TEST_KEY"), "secret")
        self.assertEqual(resolve_api_key(""), "")
        self.assertEqual(resolve_api_key("MINICLAW_MISSING_KEY_XYZ"), "")


if __name__ == "__main__":
    unittest.main()
