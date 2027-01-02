"""Exercise the quick start download with a tiny local response, including resume."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench import gguf_fetch as fetcher


class Download(unittest.TestCase):
    def test_manifest_interruption(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d, "file.ranges.json")
            fetcher.save_ranges(state, {(0, 4)})
            with patch.object(fetcher.os, "replace", side_effect=OSError), self.assertRaises(OSError):
                fetcher.save_ranges(state, {(0, 4), (4, 28)})
            self.assertEqual(state.read_text(), "[[0, 4]]")

    def test_nested_resume(self):
        blob = b"head" + b"x" * 24
        tensor = SimpleNamespace(name="per_layer_token_embd.weight", data_offset=4, n_bytes=24)
        reader = SimpleNamespace(GGUFReader=lambda _: SimpleNamespace(tensors=[tensor]))
        calls = []

        def response(req, timeout):
            if req.get_method() == "HEAD":
                result = io.BytesIO()
                result.headers = {"Content-Length": str(len(blob))}
                return result
            calls.append(req.get_header("Range"))
            result = io.BytesIO(blob if calls[-1] == "bytes=0-27" else blob[4:])
            result.headers = {"Content-Range": "bytes " + calls[-1].split("=")[1] + "/28"}
            result.status = 206
            return result

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"gguf": reader}), \
                patch.object(fetcher.urllib.request, "urlopen", side_effect=response), \
                patch.object(sys, "argv", ["fetch", "test", "ngram/table.gguf", d,
                                          "--tensors", "per_layer_token_embd"]), redirect_stdout(io.StringIO()):
            target = Path(d, "ngram/table.gguf")
            with patch.object(fetcher.time, "sleep"), patch.object(fetcher.os, "pwrite",
                    side_effect=[len(blob), 0, 0, 0, 0, 0]), self.assertRaises(SystemExit):
                fetcher.main()
            calls.clear()
            fetcher.main()
            self.assertEqual(calls, ["bytes=4-27"])
            self.assertEqual(target.read_bytes()[4:], blob[4:])
            fetcher.main()
            self.assertEqual(len(calls), 1)

    def test_discovery_and_header_survive_transient_failures(self):
        blob = b"head"
        info = io.BytesIO()
        info.headers = {"Content-Length": "4"}
        response = io.BytesIO(blob)
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-3/4"}
        tensor = SimpleNamespace(name="x", data_offset=0, n_bytes=4)
        reader = SimpleNamespace(GGUFReader=lambda _: SimpleNamespace(tensors=[tensor]))
        with (tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"gguf": reader}),
              patch.object(sys, "argv", ["fetch", "test", "x.gguf", d, "--tensors", "x"]),
              patch.object(fetcher.time, "sleep") as pause, redirect_stdout(io.StringIO()),
              patch.object(fetcher.urllib.request, "urlopen",
                           side_effect=[TimeoutError(), info, ConnectionResetError(), response]) as request):
            fetcher.main()
            self.assertEqual(pause.call_count, 2)
            self.assertEqual(request.call_count, 4)
            self.assertEqual(Path(d, "x.gguf").read_bytes(), blob)
            self.assertEqual(Path(d, "x.gguf.ranges.json").read_text(), "[[0, 4]]")

    def test_no_retry_for_missing_file(self):
        missing = fetcher.urllib.error.HTTPError("url", 404, "missing", {}, None)
        with (patch.object(fetcher.time, "sleep") as pause, self.assertRaisesRegex(SystemExit, "HTTP 404")):
            fetcher.retry_transfer("remote size", Mock(side_effect=missing))
        pause.assert_not_called()

    def test_disk_full_does_not_retry(self):
        full = OSError(fetcher.errno.ENOSPC, "disk full")
        with patch.object(fetcher.time, "sleep") as pause, self.assertRaises(OSError):
            fetcher.retry_transfer("range", Mock(side_effect=full))
        pause.assert_not_called()

    def test_reserve_before_first_range(self):
        with tempfile.TemporaryDirectory() as d:
            headers = io.BytesIO()
            headers.headers = {"Content-Length": "1048576"}
            args = ["gguf_fetch.py", "repo", "model.gguf", d, "--reserve-gb", "3"]
            with (patch.object(sys, "argv", args), patch.object(fetcher, "fetch") as transfer,
                  patch.object(fetcher.urllib.request, "urlopen", return_value=headers),
                  patch.object(fetcher.shutil, "disk_usage", return_value=SimpleNamespace(free=3_000_000_001)),
                  self.assertRaisesRegex(SystemExit, "free space")):
                fetcher.main()
            transfer.assert_not_called()
