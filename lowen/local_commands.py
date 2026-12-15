"""One-shot, explicitly approved commands in a dedicated local folder on macOS."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import stat
import sys
import time
import unicodedata

SANDBOX = "/usr/bin/sandbox-exec"
SECONDS = 10
OUTPUT = 8192
PROGRAMS = {p.name: str(p) for p in map(Path, (
    "/bin/echo", "/bin/pwd", "/bin/ls", "/bin/cat",
    "/usr/bin/wc", "/usr/bin/grep", "/usr/bin/head", "/usr/bin/tail",
    "/usr/bin/sort", "/usr/bin/uniq", "/usr/bin/printf",
))}
PROFILE = """
(version 1)
(deny default)
(import "system.sb")
(deny network* process-fork)
(deny file-read* file-write* (subpath "/System/Volumes/Data"))
(allow file-read* file-test-existence (subpath (param "ROOT")))
(allow file-write-data file-write-create (subpath (param "ROOT")))
(allow process-exec* file-map-executable file-read* (literal (param "PROGRAM")))
"""
PYTHON = """
(allow file-read* file-map-executable (subpath (param "STDLIB")))
(allow file-read-metadata (literal (param "PREFIX")) (literal (param "LIB")))
"""
# A fresh isolated interpreter sets per-child limits without preexec_fn in the threaded engine.
LIMITS = """
import os, resource, sys
for kind, cap in [(resource.RLIMIT_CORE,0),(resource.RLIMIT_CPU,6),(resource.RLIMIT_FSIZE,8388608),
                  (resource.RLIMIT_NOFILE,64)]:
    hard = resource.getrlimit(kind)[1]
    n = cap if hard == resource.RLIM_INFINITY else min(cap,hard)
    resource.setrlimit(kind,(n,n))
os.execv(sys.argv[1],sys.argv[1:])
"""


def _visible(text):
    return isinstance(text, str) and all(unicodedata.category(c) not in
                                        ("Cc", "Cf", "Cs", "Zl", "Zp") for c in text)


def _check_links(root):
    # A writable hard link inside the workspace may share an inode with private data elsewhere.
    # Avoid traversing an unbounded directory tree on the chat thread.
    pending = [root]
    budget = 4096
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                budget -= 1
                if budget < 0:
                    raise ValueError("Select a smaller dedicated folder for local commands.")
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
                    raise ValueError("Select a workspace without hard-linked files.")


def prepare(workspace, raw):
    if sys.platform != "darwin" or not os.access(SANDBOX, os.X_OK):
        raise ValueError("Local commands require the macOS sandbox.")
    root = workspace.root.resolve(strict=True)
    if (not _visible(str(root)) or root in (Path.home().resolve(), *Path.home().resolve().parents)
            or not os.path.samestat(workspace._identity, root.stat())):
        raise ValueError("Select a dedicated local workspace folder.")
    try:
        args = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Expected argv as a JSON array of strings.") from None
    if (not isinstance(args, list) or not 1 <= len(args) <= 32 or not all(map(_visible, args))
            or len(json.dumps(args)) > 2048):
        raise ValueError("Use up to 32 short, visible arguments.")
    script = None
    program = args[0]
    if program in ("python3", "sh", "/bin/sh"):
        python = program == "python3"
        if len(args) < 2:
            raise ValueError("Provide the name of a local script.")
        path = args[1].removeprefix("./")
        if (not path.endswith(".py" if python else ".sh") or "/" in path or path.startswith((".", "-"))
                or not (root/path).is_file() or (root/path).is_symlink() or (root/path).stat().st_nlink != 1):
            raise ValueError("Select a regular .py or .sh script directly inside the folder.")
        with (root/path).open("rb") as f:
            data = f.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("Local scripts must not exceed 1 MiB.")
        script = hashlib.sha256(data).digest()
        args = ([str(Path(sys.executable).resolve()), "-IBS"] if python else ["/bin/bash", "--noprofile", "--norc"]) + ["./"+path, *args[2:]]
    elif program in PROGRAMS:
        args[0] = PROGRAMS[program]
    elif program not in PROGRAMS.values():
        raise ValueError("Unsupported local command.")
    return root, tuple(args), script


def run(workspace, raw, approve, provider, on_start=lambda: None):
    root, argv, script = prepare(workspace, raw)
    if approve(root, "run_command", {"argv": list(argv)}, provider) is not True:
        raise ValueError("Permission denied. No further action taken.")
    if prepare(workspace, raw) != (root, argv, script):
        raise ValueError("The selected command changed during approval.")
    _check_links(root)
    on_start()
    profile = PROFILE
    params = ["-D", f"ROOT={root}", "-D", f"PROGRAM={argv[0]}"]
    if argv[0] == str(Path(sys.executable).resolve()):
        prefix = Path(sys.base_prefix).resolve()
        lib = prefix / "lib"
        stdlib = lib / f"python{sys.version_info.major}.{sys.version_info.minor}"
        profile += PYTHON
        params.extend(["-D", f"STDLIB={stdlib}", "-D", f"PREFIX={prefix}", "-D", f"LIB={lib}"])
    env = {"HOME": str(root), "TMPDIR": str(root), "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8"}
    cmd = [sys.executable, "-IBS", "-c", LIMITS, SANDBOX, *params, "-p", profile, *argv]
    with subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True, umask=0o077) as proc:
        try:
            return _collect(proc)
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def _collect(proc):
    deadline = time.monotonic() + SECONDS
    output = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                return "Command timed out."
            part = os.read(proc.stdout.fileno(), OUTPUT + 1 - len(output))
            if not part:
                break
            output.extend(part)
            if len(output) > OUTPUT:
                return "Command exceeded the output limit. Stopped."
    try:
        status = proc.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return "Command timed out."
    return f"Exit {status}\n" + output.decode("utf-8", "replace")
