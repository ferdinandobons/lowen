import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from lowmeminfer import benchmark, cli
from tests.test_community import REPORT, aggregate


class SharingTests(unittest.TestCase):
    def test_roundtrip(self):
        link = urlsplit(benchmark.issue_url(REPORT))
        self.assertEqual(link.hostname, "github.com")
        fields = {k: v[0] for k, v in parse_qs(link.query).items()}
        self.assertEqual(aggregate([fields])["counts"]["accepted"], 1)
        fields = parse_qs(urlsplit(benchmark.issue_url(REPORT | {"swapout_mb": 1552})).query)
        self.assertEqual(aggregate([{k: v[0] for k, v in fields.items()}])["counts"]["flagged"], 1)
        with self.assertRaises(ValueError):
            benchmark.issue_url(REPORT | {"path": "/Users/me/private"})

    @patch("lowmeminfer.benchmark.webbrowser.open")
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_default_and_exclusive_save(self, output, browser):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "report.json"
            args = cli.build_parser().parse_args(["benchmark", "--save", str(f)])
            benchmark.present(REPORT, args)
            self.assertEqual(json.loads(f.read_text()), REPORT)
            with self.assertRaises(FileExistsError):
                benchmark.present(REPORT, args)
        browser.assert_not_called()

    @patch("lowmeminfer.benchmark.webbrowser.open")
    @patch("sys.stdout")
    @patch("sys.stdin.isatty", return_value=True)
    def test_interactive_confirmation(self, tty, output, browser):
        args = SimpleNamespace(share=True, save=None)
        with patch("builtins.input", return_value=""):
            benchmark.present(REPORT, args)
        browser.assert_not_called()
        with patch("builtins.input", return_value="y"):
            benchmark.present(REPORT, args)
        browser.assert_called_once_with(benchmark.issue_url(REPORT))
        tty.return_value = False
        with self.assertRaises(cli.UserError):
            benchmark.present(REPORT, args)
        self.assertEqual(browser.call_count, 1)
