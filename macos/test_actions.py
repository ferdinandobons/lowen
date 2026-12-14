"""Test launcher routing with harmless stubs. No Terminal, model or network required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class LauncherTest(unittest.TestCase):
    def test_action_arguments(self):
        with tempfile.TemporaryDirectory(prefix="LowMemInfer Test ") as tmp:
            folder = Path(tmp)
            engine = folder / "engine"
            commands = engine / ".venv/bin"
            commands.mkdir(parents=True)
            for name in ("python", "lowmeminfer"):
                stub = commands / name
                stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
                stub.chmod(0o755)
            model = str(folder / "a path; $HOME")
            common = ["--model", model]
            cases = {
                "Setup": ["-IB", str(engine / "scripts/setup_model.py")],
                "Check": ["doctor", *common],
                "Chat": common,
                "Offline": [*common, "--offline"],
                "Serve": ["serve", *common, "--host", "127.0.0.1"],
                "Benchmark": ["benchmark", *common],
                "Share": ["benchmark", *common, "--share"],
            }
            for action, expected in cases.items():
                with self.subTest(action=action):
                    command = folder / (action + ".command")
                    shutil.copyfile(HERE / "action.sh", command)
                    result = subprocess.run(["/bin/sh", str(command)], capture_output=True,
                                            env=dict(os.environ, HOME=tmp, LOWMEMINFER_MODEL=model),
                                            text=True, check=True)
                    self.assertEqual(result.stdout.splitlines(), expected)


if __name__ == "__main__":
    unittest.main()
