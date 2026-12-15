"""Read-only checks on the mounted release image, including embedded native code."""
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sign_app import native_files


def identity(path, *, runtime=True):
    subprocess.run(["codesign", "--verify", "--strict", path], check=True)
    metadata = subprocess.check_output(
        ["codesign", "--display", "--verbose=4", path], stderr=subprocess.STDOUT, text=True)
    team = re.search(r"^TeamIdentifier=([A-Z0-9]{10})$", metadata, re.M)
    if not team or not re.search(r"^Authority=Developer ID Application: ", metadata, re.M):
        raise ValueError(f"Missing Developer ID Application signature on {path}")
    if not re.search(r"^Timestamp=\S", metadata, re.M):
        raise ValueError(f"Missing secure timestamp on {path}")
    if runtime and not re.search(r"^CodeDirectory .*flags=0x[0-9a-fA-F]+\([^)]*\bruntime\b", metadata, re.M):
        raise ValueError(f"Missing hardened runtime on {path}")
    return team[1]


def verify(image, app):
    team = identity(image, runtime=False)
    engine = app / "Contents/Resources/engine"
    binaries = list(native_files(engine))
    if engine / ".venv/bin/python" not in binaries:
        raise ValueError("Missing embedded Python executable")
    for path in [app, *binaries]:
        if identity(path) != team:
            raise ValueError(f"Different signing team on {path}")
    print(f"Verified the same signing team on image, app and {len(binaries)} native binaries")


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Distribution blocked. {error}")
