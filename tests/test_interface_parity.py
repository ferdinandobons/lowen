"""Protect desktop and terminal chat parity without a model download."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from lowen import cli
from tests.test_desktop import Stream, exchange, message


class ParityTest(unittest.TestCase):
    def test_chat_inputs(self):
        folder = Mock(root=Path("/example"))
        for web, files, commands in [(True, True, False), (True, True, True),
                                     (True, False, False), (False, True, False)]:
            flags = ([] if web else ["--no-web"]) + ([] if files else ["--no-files"])
            if commands:
                flags.append("--commands")
            args = cli.build_parser().parse_args(flags)
            args.search_provider = cli.DEFAULT_SEARCH_PROVIDER
            prompts = ["/thinking off", "/thinking on", "/thinking show", "/unknown", "Ciao!", "/new", "Hello!"]
            rows, app = exchange(list(map(message, prompts)), ["yes", "yes"], folder, web,
                                 files=files, commands=commands)
            self.assertFalse([r for r in rows if r["type"] == "error"])
            terminal = Stream(["yes", "yes"], "stop")
            with patch.object(cli.ui, "read_message", side_effect=prompts + ["/exit"]), \
                    redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                cli.chat_loop(terminal, args, folder)
            self.assertEqual(terminal.tools, app.tools)
            self.assertEqual(terminal.last, app.last)
            self.assertEqual(terminal.levels, app.levels)
            self.assertEqual(app.levels, ["low", "low"])

    def test_app_model(self):
        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch("subprocess.check_output", return_value=""):
            default = Path(home) / "models/Qwen4-35B-A3B-GSQ"
            managed = default.parent / "Lowen/Qwen4-GSQ"
            managed.mkdir(parents=True)
            (managed / ".managed").touch()
            self.assertEqual(cli.chat_model(), managed / default.name)
            default.mkdir()
            (default / "gsq.json").touch()
            self.assertEqual(cli.chat_model(), default)
            with patch("sys.platform", "darwin"), patch("subprocess.check_output", return_value="/chosen\n"):
                self.assertEqual(cli.chat_model(), Path("/chosen"))
