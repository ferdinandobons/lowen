"""Private, generated fixtures. No network request or real model required."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from lowen import local_commands as commands, standalone
from lowen.local_files import Workspace
from tests.test_standalone import Session, call


class Commands(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.base / "selected"
        self.path.mkdir()
        self.workspace = Workspace(self.path)
        self.approve = Mock(return_value=True)
        self.web = standalone.WebState()
        self.events = []
        self.messages = []

    def turn(self, *outputs, tools=None):
        return standalone.turn(Session(outputs, "stop"), self.messages, self.workspace,
                               SimpleNamespace(level="off"), None, 200, self.approve, lambda _: None,
                               web=self.web, event=lambda *event: self.events.append(event),
                               tools=tools if tools is not None else [standalone.COMMAND_TOOL, *standalone.TOOLS])

    @staticmethod
    def request(args):
        return call("run_command", (("argv", json.dumps(args)),))

    def test_disabled(self):
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.turn(self.request(["pwd"]), tools=standalone.TOOLS)
        self.approve.assert_not_called()

    def test_missing_sandbox(self):
        with patch.object(commands, "SANDBOX", str(self.base / "missing")):
            with self.assertRaisesRegex(ValueError, "sandbox"):
                self.turn(self.request(["echo", "x"]))
        self.approve.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_reject_ambiguous_commands(self):
        for argv in [[], ["sh","-c","echo"], ["python3","../x.py"], ["echo","escape\x1b"],
                     ["echo","line\nbreak"], ["echo","\u202e"], [1], ["./echo"], ["cat","A"*2049]]:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.turn(self.request(argv))
        self.approve.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_explicit_approval(self):
        with patch.object(commands.subprocess, "Popen") as start:
            for answer in (False, None, 1, "yes"):
                self.approve.return_value = answer
                with self.assertRaisesRegex(ValueError, "denied"):
                    self.turn(self.request(["echo","x"]))
                self.approve.assert_called_with(self.path, "run_command", {"argv":["/bin/echo","x"]}, "parallel")
            start.assert_not_called()
        self.assertFalse(self.web.private)

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_approval_is_bound_to_the_folder(self):
        def replace(*_):
            self.path.rename(self.base/"previous")
            self.path.mkdir()
            return True
        self.approve.side_effect = replace
        with self.assertRaisesRegex(ValueError, "dedicated"):
            self.turn(self.request(["pwd"]))

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_changed_script_and_hard_link(self):
        path = self.path / "example.py"
        path.write_text("print(1)")
        def edit(*_):
            path.write_text("print(2)")
            return True
        self.approve.side_effect = edit
        with self.assertRaisesRegex(ValueError, "changed"):
            self.turn(self.request(["python3", "example.py"]))
        self.approve.side_effect = None
        os.link(path, self.base/"other")
        with self.assertRaisesRegex(ValueError, "hard-linked"):
            self.turn(self.request(["pwd"]))

    def test_activity(self):
        with patch("lowen.web_search.web_search", return_value="result"):
            self.turn(call("web_search", (("query","coffee"),)), "answer")
        self.assertIn(("activity","Searching the web"), self.events)
        self.assertIn(("activity",""), self.events)

    @unittest.skipUnless(os.environ.get("LOWEN_TEST_SANDBOX") == "1" and sys.platform == "darwin",
                         "requires macOS outside a nested sandbox")
    def test_live_sandbox(self):
        self.turn(self.request(["echo","literal $HOME ; *"]), "ok")
        self.assertIn("Exit 0\nliteral $HOME ; *", self.messages[1]["content"])
        self.assertIn(("activity","Running local command"), self.events)
        self.assertIn(("activity",""), self.events)
        self.assertTrue(self.web.private)
        with self.assertRaisesRegex(ValueError,"paused"):
            self.turn(call("web_search", (("query","coffee"),)))
        self.approve.assert_called_once()

        def run(*argv):
            return commands.run(self.workspace, json.dumps(argv), self.approve, "bing")
        (self.base / "other").write_text("private text")
        (self.path / "link").symlink_to(self.base / "other")
        self.assertNotIn("private text", run("cat","link"))
        self.assertNotIn("private text", run("cat","../other"))
        (self.path / "ok.sh").write_text("echo hello")
        self.assertEqual(run("sh", "ok.sh"), "Exit 0\nhello\n")
        script = self.path / "example.py"
        script.write_text('open("test.txt","w").write("ok");print(42)')
        self.assertEqual(run("python3","example.py"), "Exit 0\n42\n")
        self.assertEqual((self.path / "test.txt").read_text(), "ok")
        script.write_text('open("../other","w").write("oops")')
        self.assertTrue(run("python3","example.py").startswith("Exit 1"))
        self.assertEqual((self.base / "other").read_text(), "private text")
        script.write_text("import os;os.fork()")
        self.assertIn("PermissionError", run("python3","example.py"))
        script.write_text('print("x"*9000)')
        self.assertIn("output limit", run("python3","example.py"))
        script.write_text("import time;time.sleep(30)")
        with patch.object(commands, "SECONDS", 0.2):
            self.assertIn("timed out", run("python3","example.py"))
