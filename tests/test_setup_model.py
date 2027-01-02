"""Guided setup without any real downloads or system changes."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import setup_model as sm


class GuidedSetup(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.home / "models"
        self.model = self.base / sm.MODEL
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.object(sm, "CLI", self.home / "lowen"))
        (self.home / "hf").touch()
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.display = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.output_tty = self.enterContext(patch.object(self.display, "isatty", return_value=True))
        self.tty = self.enterContext(patch.object(sm.sys.stdin, "isatty", return_value=True))
        self.answer = self.enterContext(patch("builtins.input", return_value="y"))
        self.disk = self.enterContext(patch.object(sm.shutil, "disk_usage"))
        self.disk.return_value.free = 40_000_000_000
        self.run = self.enterContext(patch.object(sm.subprocess, "run", side_effect=self.fake))

    def fake(self, cmd, check):
        self.assertTrue(check)
        if cmd[1] == "download":
            folder = Path(cmd[-1])
            folder.mkdir(parents=True, exist_ok=True)
            for name in cmd[3:cmd.index("--local-dir")]:
                if name in sm.METADATA_FILES:
                    data = {"config.json": {"model_type": "qwen4_moe"},
                            "tokenizer.json": {"model": {"type": "BPE"}}}.get(name, {"ok": True})
                    (folder / name).write_text(json.dumps(data))
        elif cmd[1].endswith("gguf_fetch.py"):
            target = Path(cmd[4]) / cmd[3]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
            Path(str(target) + ".ranges.json").write_text("[]")

    def test_confirm_once_then_reuse(self):
        sm.setup()
        self.answer.assert_called_once()
        commands = [c.args[0] for c in self.run.call_args_list]
        self.assertEqual(len(commands), 6)
        self.assertEqual([cmd[6] for cmd in commands[2:5]], [x[2] for x in sm.PARTS])
        self.assertTrue(all(c[-2:] == ["--reserve-gb", "3"] for c in commands[2:5]))
        self.assertEqual(commands[1][1:-2], ["download", sm.METADATA, "config.json", "tokenizer.json",
                                             "tokenizer_config.json", "chat_template.jinja",
                                             "generation_config.json", "merges.txt", "vocab.json"])
        self.assertEqual(commands[5][1:], ["doctor", "--model", str(self.model), "--disk-test"])
        manifest = json.loads((self.model / "gsq.json").read_text())
        for key, file in (("gguf", sm.WEIGHTS), ("ngram_gguf", sm.NGRAM)):
            self.assertTrue((self.model / manifest[key]).samefile(self.base / file))
        self.run.reset_mock()
        sm.setup()
        self.run.assert_called_once()
        self.answer.assert_called_once()

    def test_successful_hf_exit_with_incomplete_files(self):
        def partial(cmd, check):
            if cmd[1] == "download" and "--force-download" not in cmd:
                self.fake(cmd[:3] + cmd[4:], check)  # config.json silently omitted
                (Path(cmd[-1]) / "tokenizer.json").write_text('{"truncated"')
            else:
                self.fake(cmd, check)
        self.run.side_effect = partial
        sm.setup()
        retry = self.run.call_args_list[2].args[0]
        self.assertEqual(retry[3:-2], ["config.json", "tokenizer.json", "--force-download"])
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_invalid_metadata_never_starts_weights_or_publishes(self):
        def broken(cmd, check):
            self.fake(cmd, check)
            if cmd[1] == "download":
                (Path(cmd[-1]) / "chat_template.jinja").write_text(" ")
        self.run.side_effect = broken
        with self.assertRaisesRegex(OSError, "chat_template.jinja"):
            sm.setup()
        self.assertEqual(self.run.call_count, 3)
        self.assertFalse(self.model.exists())
        self.assertFalse((self.base / sm.WEIGHTS).exists())

    def test_transient_metadata_failure_and_resume(self):
        self.run.side_effect = [None, subprocess.CalledProcessError(1, ["hf"]),
                                subprocess.CalledProcessError(1, ["hf"])]
        with self.assertRaisesRegex(OSError, "Could not download"):
            sm.setup()
        self.assertEqual(self.run.call_count, 3)
        self.assertFalse(self.model.exists())
        self.run.side_effect = self.fake
        sm.setup()
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_cancelled_metadata_command_is_not_restarted(self):
        self.run.side_effect = [None, subprocess.CalledProcessError(130, ["hf"])]
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.assertEqual(self.run.call_count, 2)

    def test_retry_rechecks_free_space(self):
        def fail(cmd, check):
            if cmd[1] == "download":
                self.disk.return_value.free = 3_000_000_000
                raise subprocess.CalledProcessError(1, cmd)
        self.run.side_effect = fail
        with self.assertRaisesRegex(OSError, "3 GB reserve"):
            sm.setup()
        self.assertEqual(self.run.call_count, 2)

    def test_managed_download_uses_same_metadata_checks(self):
        base = self.base / "Lowen" / "Qwen4-GSQ"
        base.mkdir(parents=True)
        (base / ".managed").touch()
        with patch.object(sm, "verify_model") as verify, patch.dict("sys.modules", certifi=unittest.mock.Mock(where=lambda: "test")):
            sm.setup(approved=True, managed=True)
        verify.assert_called_once_with(base / sm.MODEL)
        self.assertTrue((base / sm.MODEL / "tokenizer.json").exists())
        self.answer.assert_not_called()

    def test_links_inside_staging_are_refused(self):
        staged = self.base / ("." + sm.MODEL + ".setup")
        staged.mkdir(parents=True)
        (staged / "config.json").symlink_to(self.home / "other")
        with self.assertRaisesRegex(OSError, "link"):
            sm.setup()
        self.run.assert_called_once()

    def test_no_consent(self):
        for value in ("", "n", "ok"):
            self.answer.return_value = value
            sm.setup()
        self.answer.side_effect = EOFError
        sm.setup()
        self.tty.return_value = False
        sm.setup()
        self.assertEqual(self.answer.call_count, 4)
        self.assertEqual(self.run.call_count, 5)
        self.assertFalse(self.base.exists())
        self.assertNotIn("Open a new Terminal", self.display.getvalue())

    def test_space(self):
        self.disk.return_value.free -= 1
        sm.setup()
        self.answer.assert_not_called()
        self.run.assert_called_once()
        self.assertFalse(self.base.exists())

    def test_custom_path(self):
        os.environ["LOWEN_MODEL"] = str(self.home)
        with self.assertRaises(OSError):
            sm.setup()
        (self.home / "config.json").touch()
        sm.setup()
        self.run.assert_called_once_with([str(sm.CLI), "doctor", "--model", str(self.home), "--disk-test"], check=True)
        self.answer.assert_not_called()

    def test_interruption_then_resume(self):
        def interrupt(cmd, check):
            if "per_layer_token_embd" in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            self.fake(cmd, check)
        self.run.side_effect = interrupt
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.assertFalse(self.model.exists())
        self.assertTrue((self.base / sm.WEIGHTS).exists())
        self.run.side_effect = self.fake
        sm.setup()
        self.assertTrue((self.model / "gsq.json").exists())
        self.assertEqual(self.answer.call_count, 2)

    def test_doctor_failure(self):
        self.run.side_effect = subprocess.CalledProcessError(1, ["doctor"])
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.answer.assert_not_called()

    def test_existing_unmanaged_weights_are_preserved(self):
        target = self.base / sm.WEIGHTS
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing")
        with self.assertRaisesRegex(OSError, "without a download manifest"):
            sm.setup()
        self.assertEqual(target.read_bytes(), b"existing")
        self.answer.assert_not_called()

    def test_model_check_failure_never_advertises_ready(self):
        self.model.mkdir(parents=True)
        (self.model / "config.json").touch()
        self.run.side_effect = subprocess.CalledProcessError(1, ["doctor"])
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.assertNotIn("Open a new Terminal", self.display.getvalue())
        self.answer.assert_not_called()

    def test_redirected_output(self):
        self.output_tty.return_value = False
        sm.setup()
        self.answer.assert_not_called()
        self.run.assert_called_once()

    def test_manifest_interruption(self):
        with patch.object(sm.json, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            sm.setup()
        self.assertFalse(self.model.exists())
        self.assertFalse((self.base / ("." + sm.MODEL + ".setup") / "gsq.json").exists())
        sm.setup()
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_confirmed_assistant_download(self):
        self.tty.return_value = False
        self.output_tty.return_value = False
        sm.setup(approved=True)
        self.answer.assert_not_called()
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_explicit_download_cannot_bypass_disk_check(self):
        self.disk.return_value.free = 20_000_000_000
        with self.assertRaisesRegex(OSError, "Insufficient disk space"):
            sm.setup(approved=True)
        self.assertFalse(self.base.exists())
        self.run.assert_called_once()
