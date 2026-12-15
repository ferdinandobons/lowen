"""Exercise the native launcher protocol without loading a model."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lowen import desktop_tools as tools


class LauncherTest(unittest.TestCase):
    def test_check(self):
        report = dict(platform=dict(problems=[]), machine="arm64", hardware=dict(chip="M2"),
                      hw=dict(ram=dict(avail_gb=3.54)), ok=True, model=dict(problems=[]),
                      settings=dict(cache_gb=0.5, max_ctx=4096), disk=dict(gbps=1.3))
        events = []
        def check(args):
            self.assertTrue(args.json)
            self.assertTrue(args.disk_test)
            self.assertEqual(args.model, "/a folder/$HOME")
            print(json.dumps(report))
            return 0
        with patch.object(tools.cli, "cmd_doctor", check):
            tools.run("disk", "/a folder/$HOME", lambda *event: events.append(event))
        self.assertEqual(events[0][0], "check")
        for value in ("Ready", "3.54 GB", "0.50 GB", "4,096", "1.30 GB/s"):
            self.assertIn(value, events[0][1])
        report.update(ok=False, reason="Free memory first.")
        self.assertIn("Free memory first.", tools.check(report))

    def test_server(self):
        with patch.object(tools.cli, "cmd_serve") as serve:
            tools.run("serve", "/local", lambda *_: None)
            args = serve.call_args.args[0]
            self.assertEqual((args.host, args.port, args.model), ("127.0.0.1", 8000, "/local"))

    def test_unknown_action(self):
        with self.assertRaises(ValueError):
            tools.run("share", None, None)


if __name__ == "__main__":
    unittest.main()
