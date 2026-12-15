"""Simulate codesign metadata without requiring signing credentials."""
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import check_signatures as signatures
else:
    import check_signatures as signatures


class ReleaseSignatures(unittest.TestCase):
    def test_metadata(self):
        valid = ("CodeDirectory v=20500 size=456 flags=0x10000(runtime) hashes=7\n"
                 "Timestamp=Dec 15, 2026 at 10:00:00 AM\n"
                 "Authority=Developer ID Application: Example (AB12345678)\nTeamIdentifier=AB12345678\n")
        with patch.object(signatures.subprocess, "run") as verify, \
                patch.object(signatures.subprocess, "check_output", return_value=valid) as metadata:
            self.assertEqual(signatures.identity("binary"), "AB12345678")
            verify.assert_called_once_with(["codesign", "--verify", "--strict", "binary"], check=True)
            for key in ("Timestamp", "runtime", "Developer ID Application", "TeamIdentifier"):
                metadata.return_value = valid.replace(key, "missing")
                with self.assertRaises(ValueError):
                    signatures.identity("binary")

    def test_disk_image_requires_timestamp_even_without_runtime(self):
        info = "Authority=Developer ID Application: Example (AB12345678)\nTeamIdentifier=AB12345678\n"
        with patch.object(signatures.subprocess, "run"), patch.object(signatures.subprocess, "check_output") as metadata:
            for field in ("Signed Time=local", "Timestamp=", "Timestamp=  "):
                metadata.return_value = info + field + "\n"
                with self.assertRaisesRegex(ValueError, "timestamp"):
                    signatures.identity("image", runtime=False)
            metadata.return_value = info + "Timestamp=Dec 15, 2026 at 10:00:00 AM\n"
            self.assertEqual(signatures.identity("image", runtime=False), "AB12345678")

    def test_mixed_team_and_missing_python(self):
        app = Path("Example.app")
        python = app / "Contents/Resources/engine/.venv/bin/python"
        with patch.object(signatures, "native_files", return_value=[python, Path("core.so")]) as files, \
                patch.object(signatures, "identity") as identity:
            identity.side_effect = ["a", "a", "a", "b"]
            with self.assertRaisesRegex(ValueError, "Different signing team"):
                signatures.verify("image", app)
            identity.side_effect = ["a"]*5
            signatures.verify("image", app)
            files.return_value = [Path("core.so")]
            with self.assertRaisesRegex(ValueError, "Missing embedded"):
                signatures.verify("image", app)
