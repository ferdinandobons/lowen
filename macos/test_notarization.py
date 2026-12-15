"""Simulate Apple responses without signing or sending any data."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Notarization(unittest.TestCase):
    def run_case(self, reply, *, changed=False, code=0):
        with tempfile.TemporaryDirectory(prefix="local image ") as folder:
            root = Path(folder)
            image = root / "Lowen.dmg"
            image.write_bytes(b"test")
            script = root / "notarize.sh"
            shutil.copyfile(Path(__file__).with_name(script.name), script)
            (root / "check_distribution.sh").write_text('echo "check $2" >> steps\n')
            tool = root / "xcrun"
            tool.write_text("""#!/bin/sh
echo "$1 $2" >> steps
if [ "$1" = notarytool ]; then
    [ "$CHANGED" = 0 ] || echo change >> "$3"
    echo "$REPLY"
    exit "$CODE"
fi
echo ticket >> "$3"
""")
            tool.chmod(0o700)
            env = dict(os.environ, PATH=f"{root}:/usr/bin:/bin", REPLY=reply,
                       CHANGED=str(int(changed)), CODE=str(code))
            checksum = root / "Lowen.dmg.sha256"
            original = subprocess.check_output(["shasum", "-a", "256", image.name], cwd=root)
            checksum.write_bytes(original)
            run = subprocess.run(["sh", script, image, "local-test"], env=env, capture_output=True)
            steps = (root / "steps").read_text().splitlines()
            self.assertEqual(steps[:2], ["check --before-submission", "notarytool submit"])
            if run.returncode:
                self.assertEqual(checksum.read_bytes(), original)
                self.assertEqual(len(steps), 2)
            else:
                self.assertEqual(steps[2:], ["stapler staple", "check "])
                self.assertNotEqual(checksum.read_bytes(), original)
                subprocess.run(["shasum", "-a", "256", "-c", checksum], cwd=root,
                               capture_output=True, check=True)
            return run.returncode

    def test_accepted(self):
        self.assertEqual(self.run_case('{"status":"Accepted"}'), 0)

    def test_no_ticket_on_failure(self):
        for result in ('{"status":"In Progress"}', '{"status":"Invalid"}', '{}', 'unexpected'):
            with self.subTest(result=result):
                self.assertNotEqual(self.run_case(result), 0)
        self.assertNotEqual(self.run_case('{"status":"Accepted"}', code=1), 0)
        self.assertNotEqual(self.run_case('{"status":"Accepted"}', changed=True), 0)

    def test_wrong_manifest_or_changed_during_preflight(self):
        for changed in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                image = root / "Lowen.dmg"
                image.write_bytes(b"test")
                script = root / "notarize.sh"
                shutil.copyfile(Path(__file__).with_name(script.name), script)
                other = root / "other.dmg"
                other.write_bytes(b"test")
                manifest = subprocess.check_output(["shasum", "-a", "256",
                                                    image.name if changed else other.name], cwd=root)
                (root / "Lowen.dmg.sha256").write_bytes(manifest)
                (root / "check_distribution.sh").write_text('echo checked > steps\necho edit >> "$1"\n')
                tool = root / "xcrun"
                tool.write_text("#!/bin/sh\necho submit >> steps\nexit 1\n")
                tool.chmod(0o700)
                run = subprocess.run(["sh", script, image, "local-test"], capture_output=True,
                                     env=dict(os.environ, PATH=f"{root}:/usr/bin:/bin"))
                self.assertNotEqual(run.returncode, 0)
                if changed:
                    self.assertEqual((root / "steps").read_text(), "checked\n")
                else:
                    self.assertFalse((root / "steps").exists())
