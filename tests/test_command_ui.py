"""Simulate a Mac terminal without loading MLX or opening a port."""
import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

from lowen import benchmark, cli, command_ui, generate as g, http_server
from tests.test_community import REPORT


class Terminal(io.StringIO):
    def isatty(self):
        return True


class CommandUI(unittest.TestCase):
    def setUp(self):
        self.stdout, self.stderr = Terminal(), Terminal()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for ctx in (contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr),
                    patch.dict(os.environ, NO_COLOR="1", LOWEN_PROFILE="0"),
                    patch("sys.platform", "darwin"), patch.object(g, "torch_build", return_value=None),
                    patch.object(g, "probe_hw", return_value=dict(ram=dict(total_gb=8.59, avail_gb=2.55),
                                 gpu=dict(name="Apple Silicon", kind="mps"), cpu=dict(physical=8))),
                    patch.object(g, "check_platform", return_value=dict(engine="mlx", problems=[], notes=[], status="tested")),
                    patch.object(g, "check_model", return_value=dict(cfg=dict(num_hidden_layers=40, num_experts=256,
                                 hidden_size=2048), id="Example", problems=[], unpacked=None, gsq={"gguf": "/private"})),
                    patch("lowen.hardware.detect", return_value=dict(chip="M2", ram_gib=8, bandwidth_gbs=100))):
            stack.enter_context(ctx)

    def test_shortfall_all_commands(self):
        fail = (None, dict(shortfall=(2.55, 2.97)), None, "diagnostic only")
        server = MagicMock(local_only=True, service=None)
        with (patch.object(g, "configure", return_value=fail), patch.object(http_server, "Server", return_value=server),
              patch.object(Path, "is_file", return_value=True),
              patch("lowen.chat_sessions.admission", return_value=contextlib.nullcontext(True))):
            for cmd, code, stream in [("doctor", 1, self.stdout), ("benchmark", 2, self.stdout), ("serve", 2, self.stderr)]:
                with self.subTest(cmd=cmd):
                    start = stream.tell()
                    self.assertEqual(cli.main([cmd, "--model", "test"]), code)
                    text = stream.getvalue()[start:]
                    for token in ("420 MB", "2.55 GB", "2.97 GB", "Close unused apps"):
                        self.assertIn(token, text)
                    for token in ("diagnostic only", "no configuration", "torch", "\033"):
                        self.assertNotIn(token, text)
            server.server_close.assert_called_once()

    def test_doctor_and_json(self):
        settings = dict(cache_gb=1.5, max_ctx=16384, gsq={"gguf": "/private"})
        with patch.object(g, "configure", return_value=(settings, {}, None, None)):
            self.assertEqual(cli.main(["doctor", "--model", "test"]), 0)
            output = self.stdout.getvalue()
            for item in ("Ready to run", "1.50 GB", "16,384 tokens", "Apple M2"):
                self.assertIn(item, output)
            self.assertNotIn("/private", output)
            offset = self.stdout.tell()
            self.assertEqual(cli.main(["doctor", "--model", "test", "--json"]), 0)
            self.assertEqual(json.loads(self.stdout.getvalue()[offset:])["settings"], settings)

    def test_benchmark_output(self):
        with (patch.object(Path, "is_file", return_value=True), patch.object(benchmark, "measure", return_value=REPORT),
              patch("lowen.chat_sessions.admission", side_effect=lambda: contextlib.nullcontext(True))):
            for flags, dest in [([], self.stdout), (["--json"], Terminal()), ([], io.StringIO())]:
                with contextlib.redirect_stdout(dest):
                    self.assertEqual(cli.main(["benchmark", *flags]), 0)
                if dest is self.stdout:
                    self.assertIn("tokens/s", dest.getvalue())
                    self.assertIn("No data sent", dest.getvalue())
                else:
                    self.assertEqual(json.loads(dest.getvalue()), REPORT)

    def test_server_addresses_and_sanitized_narrow_output(self):
        with patch.object(command_ui.ui.Style, "width", return_value=35):
            panel = command_ui.Panel("serve", self.stderr)
            panel.server(SimpleNamespace(model_id="test\x1b[0m", max_ctx=4096), "http://127.0.0.1:8081", True)
        output = self.stderr.getvalue()
        self.assertIn("http://127.0.0.1:8081/v1", output)
        self.assertIn("API key required", output)
        self.assertIn("Control-C", output)
        self.assertNotIn("\033", output)
        self.assertLessEqual(max(map(len, output.splitlines())), 35)
