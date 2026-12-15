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
ROOT = Path(os.environ.get("LOWEN_SOURCE", HERE.parent)).resolve()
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


def runtime_file(path):
    """Keep the MLX runtime, tokenizer fallbacks and all bundled notices."""
    parts = path.parts
    if path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")):
        return True
    if parts[:2] in {("mlx", "include"), ("mlx", "share")}:
        return False  # C++ SDK and CMake files, not Metal libraries.
    if parts[0] == "numpy":
        return "tests" not in parts and path.suffix not in {".pyi", ".pxd"}
    # Transformers infers its lazy import table by scanning model source files.
    # MLX uses its own models. Keep auto mappings, configs, processors and tokenizers.
    if len(parts) >= 4 and parts[:2] == ("transformers", "models") and parts[2] != "auto":
        if path.suffix == ".py" and path.name.startswith(("modeling_", "modular_")):
            return False
    return True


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
        "site-packages", "__pycache__", "*.pyc", "_tkinter*.so", "idlelib", "tkinter", "turtledemo", "ensurepip"))
    packages = prefix / stdlib / "site-packages"
    # Use wheel RECORDs. Never copy a development site-packages directory wholesale.
    inventory = [f"CPython {platform.python_version()}"]
    for dist in dependencies():
        inventory.append(f"{dist.name} {dist.version}")
        if not dist.files:
            raise RuntimeError(f"Missing package manifest for {dist.name}")
        for path in dist.files:
            if path.is_absolute() or ".." in path.parts or path.suffix in (".pyc", ".pth") or path.name == "direct_url.json":
                continue
            if runtime_file(path):
                copy(dist.locate_file(path), packages / path)
    (engine / "RUNTIME.txt").write_text("\n".join(sorted(inventory)) + "\n")
    cfg = CONFIG["tool"]["setuptools"]
    for package in cfg["packages"]:
        folder = Path(*package.split("."))
        for pattern in ["*.py", *cfg["package-data"].get(package, [])]:
            for path in (ROOT / folder).glob(pattern):
                copy(path, packages / path.relative_to(ROOT))
    meta = packages / f"lowen-{VERSION}.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text(f"Metadata-Version: 2.1\nName: lowen\nVersion: {VERSION}\n")
    for path in ("LICENSE", "scripts/setup_model.py", "bench/gguf_fetch.py"):
        copy(ROOT / path, engine / path)
    for name, run in (("lowen", "-m lowen.cli"),
                      ("hf", "-c 'from huggingface_hub.cli.hf import main; raise SystemExit(main())'")):
        script = binary.with_name(name)
        script.write_text('#!/bin/sh\nset -eu\nexec "$(dirname "$0")/python" -IB ' + run + ' "$@"\n')
        script.chmod(0o755)
    subprocess.run([binary, "-IB", "-c",
                    "import sys, ssl, certifi, gguf, lowen.cli, lowen.hardware, lowen.benchmark, lowen.desktop; "
                    "from pathlib import Path; assert Path(sys.prefix) == Path(sys.executable).parents[1]; "
                    "assert Path(lowen.cli.__file__).is_relative_to(sys.prefix)"], check=True)
    subprocess.run([binary.with_name("lowen"), "--version"], check=True)
    subprocess.run([binary.with_name("lowen"), "benchmark", "--help"], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([binary, "-IB", "-c", "from huggingface_hub.cli.hf import main"], check=True)


def deployment_target(contents):
    """Read the actual arm64 deployment targets, including the selected MLX wheels."""
    import re
    binaries = [contents / "MacOS/Lowen", contents / "Resources/engine/.venv/bin/python"]
    binaries.extend(p for p in contents.rglob("*") if p.suffix in {".so", ".dylib"})
    loads = subprocess.check_output(["otool", "-arch", "arm64", "-l", *binaries], text=True)
    targets = re.findall(r"^\s*minos\s+([0-9.]+)", loads, re.MULTILINE)
    targets.extend(re.findall(r"cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([0-9.]+)", loads))
    if len(targets) != len(binaries):
        raise RuntimeError(f"Unverified deployment targets: {len(targets)} of {len(binaries)}")
    return max(["14.0", *targets], key=lambda v: tuple(map(int, v.split("."))))


def main(contents):
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("Build on Apple Silicon.")
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    build_engine(resources / "engine")
    info = dict(CFBundleName="Lowen", CFBundleIdentifier="com.ferdinandobons.lowen",
                CFBundleVersion=VERSION, CFBundleShortVersionString=VERSION,
                CFBundleExecutable="Lowen", CFBundlePackageType="APPL",
                CFBundleIconFile="AppIcon", LSMinimumSystemVersion=deployment_target(contents))
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    copy(HERE / "THIRD_PARTY.txt", resources / "THIRD_PARTY.txt")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
