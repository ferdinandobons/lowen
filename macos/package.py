"""Build an offline developer app from a relocatable CPython and installed MLX wheels."""
from importlib.metadata import distribution
from pathlib import Path
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LOWMEMINFER_SOURCE", HERE.parent)).resolve()
CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text())
PROJECT = CONFIG["project"]
VERSION = PROJECT["version"]


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    shutil.copymode(source, target)


def dependencies():
    pending = PROJECT["dependencies"] + PROJECT["optional-dependencies"]["mlx"]
    seen = set()
    while pending:
        spec = Requirement(pending.pop())
        if spec.marker and not spec.marker.evaluate():
            continue
        key = canonicalize_name(spec.name)
        dist = distribution(key)
        if dist.version not in spec.specifier or spec.extras:
            raise RuntimeError(f"Check dependency {spec}, installed {dist.version}")
        if key in seen:
            continue
        seen.add(key)
        pending.extend(dist.requires or ())
        yield dist


def build_engine(engine):
    prefix = engine / ".venv"
    binary = prefix / "bin/python"
    stdlib = Path("lib") / f"python{sys.version_info.major}.{sys.version_info.minor}"
    copy(Path(sys.executable).resolve(), binary)
    # Only use a self-contained interpreter. The app must work outside the build environment.
    linked = subprocess.check_output(["otool", "-L", str(binary)], text=True).splitlines()[1:]
    if any(not entry.strip().startswith(("/usr/lib/", "/System/Library/")) for entry in linked):
        raise RuntimeError("Use a relocatable CPython build (e.g. uv-managed Python).")
    shutil.copytree(Path(sys.base_prefix) / stdlib, prefix / stdlib, ignore=shutil.ignore_patterns(
        "site-packages", "__pycache__", "*.pyc", "_tkinter*.so", "idlelib", "tkinter", "turtledemo"))
    packages = prefix / stdlib / "site-packages"
    # Use wheel RECORDs. Never copy a development site-packages directory wholesale.
    for dist in dependencies():
        if not dist.files:
            raise RuntimeError(f"Missing package manifest for {dist.name}")
        for path in dist.files:
            if path.is_absolute() or ".." in path.parts or path.suffix in (".pyc", ".pth") or path.name == "direct_url.json":
                continue
            copy(dist.locate_file(path), packages / path)
    cfg = CONFIG["tool"]["setuptools"]
    for package in cfg["packages"]:
        folder = Path(*package.split("."))
        for pattern in ["*.py", *cfg["package-data"].get(package, [])]:
            for path in (ROOT / folder).glob(pattern):
                copy(path, packages / path.relative_to(ROOT))
    meta = packages / f"lowmeminfer-{VERSION}.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text(f"Metadata-Version: 2.1\nName: lowmeminfer\nVersion: {VERSION}\n")
    for path in ("LICENSE", "scripts/setup_model.py", "bench/gguf_fetch.py"):
        copy(ROOT / path, engine / path)
    for name, run in (("lowmeminfer", "-m lowmeminfer.cli"),
                      ("hf", "-c 'from huggingface_hub.cli.hf import main; raise SystemExit(main())'")):
        script = binary.with_name(name)
        script.write_text('#!/bin/sh\nset -eu\nexec "$(dirname "$0")/python" -IB ' + run + ' "$@"\n')
        script.chmod(0o755)
    subprocess.run([binary, "-IB", "-c",
                    "import sys, ssl, certifi, gguf, lowmeminfer.cli, lowmeminfer.hardware, lowmeminfer.benchmark; "
                    "from pathlib import Path; assert Path(sys.prefix) == Path(sys.executable).parents[1]; "
                    "assert Path(lowmeminfer.cli.__file__).is_relative_to(sys.prefix)"], check=True)
    subprocess.run([binary.with_name("lowmeminfer"), "--version"], check=True)
    subprocess.run([binary.with_name("lowmeminfer"), "benchmark", "--help"], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([binary, "-IB", "-c", "from huggingface_hub.cli.hf import main"], check=True)


def main(contents):
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("Build on Apple Silicon.")
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    info = dict(CFBundleName="LowMemInfer", CFBundleIdentifier="com.ferdinandobons.lowmeminfer",
                CFBundleVersion=VERSION, CFBundleShortVersionString=VERSION,
                CFBundleExecutable="LowMemInfer", CFBundlePackageType="APPL",
                CFBundleIconFile="AppIcon", LSMinimumSystemVersion=".".join(platform.mac_ver()[0].split(".")[:2]))
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    for action in ("Setup", "Check", "Offline", "Chat", "Serve", "Benchmark", "Share"):
        command = resources / (action + ".command")
        copy(HERE / "action.sh", command)
        command.chmod(0o755)
    build_engine(resources / "engine")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
