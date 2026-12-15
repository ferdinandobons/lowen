"""Reject stale engine files and stale launcher inputs, even within a version."""
import hashlib
import os
from pathlib import Path
import plistlib
import sys
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LOWEN_SOURCE", HERE.parent)).resolve()


def inputs(root):
    cfg = tomllib.loads((root / "pyproject.toml").read_text())
    tools = cfg["tool"]["setuptools"]
    for package in tools["packages"]:
        folder = root.joinpath(*package.split("."))
        for pattern in ["*.py", *tools["package-data"].get(package, [])]:
            for path in sorted(folder.glob(pattern)):
                yield path.relative_to(root)


def digest(root):
    h = hashlib.sha256()
    for path in [root / "pyproject.toml", *[root / f for f in inputs(root)],
                 HERE.parent / "docs/brand/lowen/mark.svg", root / "scripts/setup_model.py", root / "bench/gguf_fetch.py", root / "LICENSE",
                 *[HERE / name for name in ("Launcher.swift", "Conversation.swift", "ChatPane.swift", "WebText.swift",
                    "DocumentText.swift", "ImageText.swift", "Artwork.swift", "Tools.swift", "Models.swift", "Updates.swift",
                    "THIRD_PARTY.txt", "disk.py", "package.py", "build.sh", "sign_app.py", "check_sources.py")]]:
        h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def check(contents, root):
    resources = contents / "Resources"
    notices = resources / "THIRD_PARTY.txt"
    if not notices.is_file() or notices.read_bytes() != (HERE / notices.name).read_bytes():
        sys.exit("Missing or stale third-party notices. Rebuild the DMG.")
    engine = resources / "engine"
    sites = list((engine / ".venv/lib").glob("python*/site-packages"))
    if len(sites) != 1:
        sys.exit("Expected one embedded runtime")
    site = sites[0]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    if plistlib.loads((contents / "Info.plist").read_bytes())["CFBundleShortVersionString"] != version:
        sys.exit("Stale app version. Rebuild the DMG.")
    expected = set(inputs(root))
    actual = {f.relative_to(site) for f in (site / "lowen").rglob("*") if f.is_file()}
    if expected != actual:
        sys.exit("Bundled engine file list changed. Rebuild the DMG.")
    for name in expected:
        if (site / name).read_bytes() != (root / name).read_bytes():
            sys.exit(f"Stale {name}. Rebuild the DMG.")
    for name in ("scripts/setup_model.py", "bench/gguf_fetch.py", "LICENSE"):
        if (engine / name).read_bytes() != (root / name).read_bytes():
            sys.exit(f"Stale {name}. Rebuild the DMG.")
    if (resources / "Source.sha256").read_text().strip() != digest(root):
        sys.exit("Build inputs changed. Rebuild the DMG.")
    print(f"Verified Lowen {version} and {len(expected)} engine files")


if __name__ == "__main__":
    if sys.argv[1:] == ["--digest"]:
        print(digest(ROOT))
    else:
        check(Path(sys.argv[1]), ROOT)
