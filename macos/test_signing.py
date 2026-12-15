"""Offline checks for signature ordering and release-only options."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import importlib.util

path = Path(__file__).with_name("sign_app.py")
spec = importlib.util.spec_from_file_location("sign_app", path)
sign_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sign_app)


class SigningTests(unittest.TestCase):
    def test_only_universal_binaries_need_thinning(self):
        with TemporaryDirectory() as folder, patch.object(sign_app.subprocess, "run") as run:
            root = Path(folder)
            for name, magic in (("python", "cffaedfe"), ("core.so", "cafebabe"),
                                ("data.bin", "01020304")):
                (root / name).write_bytes(bytes.fromhex(magic))
            for path in sign_app.native_files(root):
                sign_app.compact(path)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual([cmd[0] for cmd in commands], ["lipo", "strip", "strip"])
            self.assertEqual(commands[0][1:], [root / "core.so", "-thin", "arm64", "-output", root / "core.so"])
            for cmd, name in zip(commands[1:], ("core.so", "python")):
                self.assertEqual(cmd[-1], root / name)
                self.assertIn("-S", cmd)
                self.assertIn("-x", cmd)
            self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))

    def test_build_modes(self):
        app = Path("Test Applications/Lowen.app")
        binaries = [app / "python", app / "core.so"]
        for identity in ("-", "test-identity"):
            with self.subTest(identity=identity), patch.object(sign_app, "native_files", return_value=binaries), \
                    patch.object(sign_app, "compact") as compact, \
                    patch.object(sign_app.subprocess, "run") as run:
                sign_app.sign(app, identity)
                self.assertEqual([call.args[0] for call in compact.call_args_list], binaries)
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual([cmd[-1] for cmd in commands], [*binaries, app, app])
                self.assertIn("--verify", commands[-1])
                for cmd in commands[:-1]:
                    self.assertEqual(cmd[cmd.index("--sign") + 1], identity)
                    self.assertEqual("runtime" in cmd, identity != "-")
                    self.assertEqual("--timestamp" in cmd, identity != "-")
                    self.assertNotIn("--deep", cmd)

    def test_missing_python_stops_build(self):
        with patch.object(sign_app, "native_files", return_value=[]), \
                patch.object(sign_app.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                sign_app.sign(Path("test.app"), "-")
            run.assert_not_called()

    def test_failed_compaction_stops_before_signing(self):
        with patch.object(sign_app, "native_files", return_value=[Path("python")]), \
                patch.object(sign_app, "compact", side_effect=OSError), \
                patch.object(sign_app.subprocess, "run") as run:
            with self.assertRaises(OSError):
                sign_app.sign(Path("test.app"), "-")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
