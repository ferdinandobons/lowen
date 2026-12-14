"""Offline checks for the shared preview validator and the issue intake action."""

import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

from lowmeminfer.community import validate


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/aggregate.py"
aggregate = runpy.run_path(str(SCRIPT))["aggregate"]
REPORT = dict(schema=1, engine="0.4.0", chip="M2 Pro", ram_gib=32, available_gb=8.5,
              model="Qwen4-35B-A3B-GSQ", cache_gb=1.5, context=16384, tokens=64,
              decode_tps=5.1, ttft_s=2.3, peak_mlx_gb=3.0, swapout_mb=None)


def issue(**updates):
    return {"title": "[Benchmark] Mac", "body": "  ```json\r\n" + json.dumps(REPORT | updates) + "\r\n```\n"}


class TestCommunity(unittest.TestCase):
    def test_strict_schema(self):
        self.assertEqual(validate(REPORT), REPORT)
        self.assertEqual(validate(REPORT | {"swapout_mb": 0})["swapout_mb"], 0)
        for changes in ({"schema": True}, {"tokens": 64.0}, {"engine": "0.4.0\n"},
                        {"chip": "M2 Pro /Users/admin"}, {"chip": ["M2"]},
                        {"model": "Qwen4-35B-A3B-GSQ/private"}, {"ram_gib": 0},
                        {"available_gb": 35}, {"cache_gb": 0}, {"context": None},
                        {"swapout_mb": -1}, {"swapout_mb": False}, {"decode_tps": float("inf")},
                        {"ttft_s": float("nan")}, {"peak_mlx_gb": -2}, {"hostname": "private"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(REPORT | changes)
        for invalid in ([], None, {k: v for k, v in REPORT.items() if k != "swapout_mb"}):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_bad_issues_excluded(self):
        valid = issue()
        bodies = [None, "", valid["body"] + "extra", valid["body"] * 2, "x" * 4097,
                  valid["body"].replace('{"schema":', '{"schema": 1, "schema":'),
                  "```json\n" + "[" * 1500 + "]" * 1500 + "\n```"]
        rejected = [valid | {"body": b} for b in bodies]
        result = aggregate([*rejected, valid | {"pull_request": {}}, valid | {"title": "other"}])
        self.assertEqual(result["counts"]["invalid"], len(rejected))
        self.assertEqual(result["groups"], [])

    def test_rebuild_and_screen(self):
        issues = [issue(), issue(decode_tps=5.1), issue(decode_tps=5, swapout_mb=0),
                  issue(decode_tps=50), issue(chip="unknown"), issue(engine="0.4.1"),
                  issue(context=8192), issue(cache_gb=2), issue(chip="M1"), issue(peak_mlx_gb=55)]
        result = aggregate(issues)
        self.assertEqual(result, aggregate(reversed(issues)))
        self.assertTrue(result["review_required"])
        self.assertEqual(result["counts"], dict(accepted=6, duplicates=1, flagged=3, invalid=0))
        self.assertEqual(len(result["groups"]), 5)
        group, = (g for g in result["groups"] if g["samples"] == 2)
        self.assertEqual(group["swap_samples"], 1)
        self.assertAlmostEqual(group["medians"]["decode_tps"], 5.05)
        self.assertEqual(group["medians"]["swapout_mb"], 0)

    def test_artifact_contains_no_raw_issue_data(self):
        rows = [issue() | {"title": "[Benchmark] secret", "user": "secret"}, issue(path="/secret")]
        result = subprocess.run([sys.executable, "-I", str(SCRIPT)], text=True, capture_output=True,
                                input="".join(json.dumps(row) + "\n" for row in rows), check=True)
        self.assertNotIn("secret", result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout), aggregate(rows))
