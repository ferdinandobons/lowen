"""Command line: lowen [doctor | pack | run | serve]  (docs/USAGE.md).

Imports are lazy: --help and doctor need only the standard library. The HTTP server is loaded on demand.
"""
import argparse
import contextlib
import functools
import ctypes
import dataclasses
import json
import math
import os
import platform
import shutil
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from lowen import DEFAULT_SEARCH_PROVIDER, SEARCH_PROVIDERS
from lowen import autoconfig as ac
from lowen import chatui as ui
from lowen import generate as g, gguf_index
from lowen.chatui import eprint
from lowen.generate import UserError


# --------------------------------------------------------------------------------------------------- set-up ----
def options(a):
    return g.Options(**{f.name: getattr(a, f.name) for f in dataclasses.fields(g.Options)})


def debug():
    if os.environ.get("LOWEN_DEBUG"):
        traceback.print_exc()


def need_model(a):
    if not a.model:
        raise UserError("give the model directory with --model (or the LOWEN_MODEL environment variable)")
    return a.model


@gguf_index.loading()
def prepare(a):
    """Check platform and model, choose settings, load -> Session."""
    prepare.t0 = time.perf_counter()
    path, hw = need_model(a), g.probe_hw()
    pf = g.check_platform(hw)
    if pf["problems"]:
        raise UserError("this machine cannot run the engine:\n  - " + "\n  - ".join(pf["problems"]))
    m = g.check_model(path, pf["engine"])
    if m["problems"]:
        raise UserError(f"{path} cannot be used:\n  - " + "\n  - ".join(m["problems"]))
    if m["unpacked"]:
        raise UserError(m["unpacked"])
    st, pl, _, why = g.configure(hw, m, pf["engine"], options(a))
    if st is None:
        if (pl or {}).get("shortfall"):
            from .command_ui import MemoryShortfall
            raise MemoryShortfall(f"no configuration fits: {why}", *pl["shortfall"])
        if m.get("gsq"):
            raise UserError(f"no configuration fits: {why}")
        raise UserError(f"no configuration fits: {why}\n  (free some memory, or set --vram-gb and --ram-gb yourself)")
    if why:
        eprint(f"⚠️  warning: using your --vram-gb / --ram-gb although the planner finds no room: {why}")
    brief_ = getattr(a, "cmd", None) is None and not getattr(a, "verbose", False)  # the chat starts with 3 lines
    if getattr(a, "cmd", None) is None and st.get("gsq") and (sys.stdin.isatty() or getattr(a, "desktop", False)):
        a.startup_ram = hw["ram"]
    if brief_:
        g.ENGINE_LOG = False
        if pf["status"] != "tested":
            eprint("⚠️  warning:", *pf["notes"])
        if st.get("gsq") and not a.quiet:
            for w in pl.get("warnings", ()):
                eprint("⚠️  warning:", w)
        st_ = ui.Style(sys.stderr)
        eprint(st_.startup(m["id"], st.get("engine")))
        with ui.loading(st_):
            return g.load(m, st)
    if pf["status"] != "tested":
        eprint("⚠️  warning:", *pf["notes"])
    if getattr(a, "panel", None):
        for w in pl.get("warnings", ()):
            a.panel.line(w, ui.YELLOW)
        with a.panel.loading():
            return g.load(m, st)
    if not a.quiet:
        for w in pl.get("warnings", ()):
            eprint("⚠️  warning:", w)
        eprint("settings:", " ".join(f"{k}={v}" for k, v in st.items()))
        eprint("loading (the whole model, held in memory) ..." if m.get("dense") else
               "loading (fills the expert cache from disk: up to a minute on a SATA SSD) ...")
    return g.load(m, st)


def sampling(a, d):
    o = {k: getattr(a, k) for k in ("temperature", "top_p", "top_k", "seed") if getattr(a, k) is not None}
    return dataclasses.replace(d, **o) if o else d  # d itself: the session may use its no-thinking defaults


def stats_line(r):
    reused = f" ({r.reused_tokens} reused)" if r.reused_tokens else ""
    thought = ""
    if r.reasoning_tokens:
        cut = {"tokens": ", cut by the thinking budget", "time": ", cut by --thinking-time",
               "room": ", cut to leave room for the answer"}.get(r.think_cut, "")
        thought = f" ({r.reasoning_tokens} thinking{cut})"
    total = r.ttft_s + r.decode_s
    return (f"[{r.prompt_tokens} prompt tokens{reused}, first token {r.ttft_s:.1f} s; {r.completion_tokens} tokens"
            f"{thought} at {r.tok_s:.2f} tok/s; total {total:.1f} s; {r.finish_reason}]")




def think_of(a):
    return g.Think(a.think, a.think_budget, a.think_time)


DIM, RESET, BOLD, CYAN = "\x1b[2m", "\x1b[0m", "\x1b[1m", "\x1b[36m"


def _ansi_ok(stream):
    """Can this terminal show dim text? Turns on VT processing on Windows consoles."""
    if not stream.isatty() or os.environ.get("NO_COLOR"):
        return False
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h, mode = k.GetStdHandle(-12), ctypes.c_uint32()  # stderr
            return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 4))
        except Exception:  # noqa: BLE001
            return False
    return True


@contextlib.contextmanager
def ctrl_c():
    """Ctrl-C sets a flag polled between tokens: an exception in the middle of an engine step would leave its cache
    tables inconsistent. A second Ctrl-C interrupts at once."""
    flag = threading.Event()

    def handler(*_):
        if flag.is_set():
            raise KeyboardInterrupt
        flag.set()
    old = signal.signal(signal.SIGINT, handler)
    try:
        yield flag
    finally:
        signal.signal(signal.SIGINT, old)


def generate(sess, ids, a, show_progress):
    """Stream one answer -> (text, reasoning, Result). The answer goes to standard output; the thinking to standard
    error (dimmed, or only a counter with --hide-thinking), so a pipe receives only the answer."""
    text, thought, res, n = [], [], None, 0
    dim = _ansi_ok(sys.stderr)
    hide = a.hide_thinking or a.quiet
    with ctrl_c() as flag:
        for kind, v in sess.stream(ids, a.max_tokens, sampling(a, sess.defaults), cancel=flag.is_set, think=think_of(a)):
            if kind == "prefill" and show_progress:
                eprint(f"\rreading prompt {v[0]}/{v[1]}", end="" if v[0] < v[1] else "\r" + " " * 40 + "\r")
            elif kind == "reasoning":
                if not thought and not hide:
                    eprint((DIM if dim else "") + "thinking:", end="\n")
                thought.append(v)
                n += 1
                if hide and show_progress:
                    eprint(f"\rthinking... {n}", end="")
                elif not hide:
                    eprint((DIM + v + RESET) if dim else v, end="", flush=True)
            elif kind == "text":
                if thought and not text:
                    eprint("\r" + " " * 30 + "\r" if hide else "\n" + ("" if dim else "--- answer ---"))
                text.append(v)
                print(v, end="", flush=True)
            elif kind == "done":
                res = v
    print(flush=True)
    return "".join(text), "".join(thought), res


# ------------------------------------------------------------------------------------------------- commands ----
def cmd_benchmark(a):
    from .benchmark import run
    return run(a)


def cmd_doctor(a):
    hw = g.probe_hw()
    pf = g.check_platform(hw)
    out = dict(os=platform.system(), machine=platform.machine(), python=platform.python_version(), hw=hw,
               torch=g.torch_build(), platform=pf, model=None, settings=None, reason=None)
    ok, pl, mi = not pf["problems"], None, None
    if sys.platform == "darwin":
        from .hardware import detect
        out["hardware"] = detect()
    if a.model:
        try:
            m = g.check_model(a.model, pf["engine"] or "fast")
            out["model"] = dict(id=m["id"], problems=m["problems"], unpacked=m["unpacked"])
            ok = ok and not m["problems"] and not m["unpacked"]
            if not m["problems"] and pf["engine"]:
                out["settings"], pl, mi, out["reason"] = g.configure(hw, m, pf["engine"], options(a), a.disk_test)
                if m.get("gsq") and "minimum_ram_gb" in (pl or {}):
                    for field in ("minimum_ram_gb", "minimum_context", "minimum_cache_gb", "ram_reserve_gb"):
                        out[field] = pl[field]
                    if pl.get("shortfall"):
                        out["missing_ram_mb"] = g.missing_ram_mb(*pl["shortfall"])
                out["warnings"] = (pl or {}).get("warnings", [])
                ok = ok and out["settings"] is not None
                if m.get("gsq") and a.disk_test:
                    try:
                        out["disk"] = ac.probe_disk(m["gsq"]["gguf"], 1 << 20, sample_mb=64)
                    except (ValueError, OSError) as exc:
                        out["disk_error"] = str(exc)
                        ok = False
        except UserError as e:
            out["reason"], ok = str(e), False
    out["ok"] = ok
    if a.json:
        print(json.dumps(out, indent=1, default=str))
        return 0 if ok else 1
    if getattr(a, "panel", None):
        from .hardware import startup_memory
        a.panel.doctor(out, pl, startup_memory(hw["ram"]))
        return 0 if ok else 1
    r, gp, c, t = hw["ram"], hw["gpu"], hw["cpu"], out["torch"]
    print(f"system    {out['os']} {out['machine']}, Python {out['python']}")
    if "hardware" in out:
        device = out["hardware"]
        bandwidth = device.get("bandwidth_gbs")
        hint = f" · {bandwidth} GB/s rated memory bandwidth" if bandwidth else ""
        print(f"chip      {device['chip']}{hint}")
    if r.get("avail_gb") is None or r.get("total_gb") is None:
        print("RAM       Current memory reading unavailable")
    else:
        print(f"RAM       {r['avail_gb']:.2f} GB available of {r['total_gb']:.2f}")
    if "minimum_ram_gb" in out and "missing_ram_mb" not in out:
        print(f"minimum   {out['minimum_ram_gb']:.2f} GB estimated for {out['minimum_context']:,} tokens "
              f"with a {out['minimum_cache_gb']:.2f} GB cache and {out['ram_reserve_gb']:.2f} GB of headroom")
    if "hardware" in out:
        from .hardware import startup_memory
        history = startup_memory(r)
        if history:
            print(f"history   {history['samples']} recent chat starts · available RAM "
                  f"{history['median_gb']} GB median · {history['max_gb']} GB highest")
    print("GPU       " + (f"{gp['name']}, {gp['free_gb']:.1f} GB free of {gp['total_gb']:.1f}" if gp["kind"] == "cuda"
                          else gp["name"] or "none found"))
    print(f"CPU       {c['physical']} cores" + "".join(f", {k}" for k in ("avx2", "avx512", "neon") if c[k]))
    print("torch     " + (f"{t['version']} (CUDA {t['cuda'] or 'no'})" if t else "not installed"))
    print(f"platform  {pf['status'].upper()}" + (f" (engine: {pf['engine']})" if pf["engine"] else ""))
    for p in pf["problems"]:
        print("  PROBLEM:", p)
    for n in pf["notes"]:
        print("  note:", n)
    if not a.model:
        print("model     none given (add --model DIR to check a model and see the chosen plan)")
    elif out["model"]:
        om = out["model"]
        print(f"model     {om['id']}: " + ("cannot run" if om["problems"] else "supported"))
        for p in om["problems"]:
            print("  PROBLEM:", p)
        if om["unpacked"]:
            print(f"  TO DO: {om['unpacked']}")
    if "disk" in out:
        print(f"disk      {out['disk']['gbps']:.2f} GB/s (random reads from main GGUF)")
    if "disk_error" in out:
        print("  PROBLEM: disk test failed:", out["disk_error"])
    if pl and mi and (out["settings"] or {}).get("gsq"):
        print(f"memory    GSQ skeleton {mi['resident_gb']} GB + KV cache {mi['kv_gb']} GB "
              f"+ expert cache {pl['ram_gb']} GB")
        if out["settings"].get("live_gb"):
            print(f"cache     adaptive · up to {out['settings']['live_gb'][1]:.2f} GB")
    elif pl and mi:
        print("\n-- automatic plan " + "-" * 60)
        ac.report(hw, mi, pl)
        print("-" * 78)
    if out["settings"] and out["settings"].get("engine") == "mlx-dense":
        print("memory    dense model held whole in memory (no streaming from disk): "
              f"weights {out['settings']['weights_gb']} GB + KV cache {out['settings']['kv_gb']} GB")
    # Other sparse plans already print their warnings in ac.report.
    for w in out.get("warnings", ()) if not mi or (out["settings"] or {}).get("gsq") else ():
        print("⚠️  WARNING:", w)
    if out["settings"]:
        print("settings  " + " ".join(f"{k}={v}" for k, v in out["settings"].items()))
    if out["reason"]:
        print("⚠️  WARNING: your sizes are used although the planner finds no room:" if out["settings"] else "  PROBLEM:",
              out["reason"])
    print("\nresult    " + ("ready" if ok and a.model else "platform ready" if ok else "NOT ready (see above)"))
    return 0 if ok else 1


def cmd_pack(a):
    """Same expert file on every system (experts_pc.bin in the model directory; no torch needed)."""
    path = need_model(a)
    engine = "mlx" if platform.system() == "Darwin" else "fast"
    m = g.check_model(path, engine)
    if m["problems"]:
        raise UserError(f"{path} cannot be packed:\n  - " + "\n  - ".join(m["problems"]))
    cfg, p = m["cfg"], m["path"]
    if not m["unpacked"] and not a.force:
        print(f"already packed: {p / 'experts_pc.bin'} (use --force to pack again)")
        return 0
    if "lowen.planes" in (m["unpacked"] or "") and not a.force:
        raise UserError(m["unpacked"])
    return pack_pc(p, cfg["num_hidden_layers"] * cfg["num_experts"] * g.blob_bytes(cfg))


def disk_space(dst, size):
    where = dst.absolute()
    while not where.exists():
        where = where.parent
    free = shutil.disk_usage(where).free
    if free < size + 2e9:
        raise UserError(f"not enough disk space at {where}: need {(size + 2e9) / 1e9:.1f} GB, {free / 1e9:.1f} GB free")


def in_use(path):
    """Windows: is the file open in another program, so that it cannot be replaced? (Elsewhere it always can.)"""
    if os.name != "nt" or not path.exists():
        return False
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                              ctypes.c_ulong, ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k.CreateFileW(str(path), 0x10000, 7, None, 3, 0, None)  # DELETE access, sharing everything, existing file
    if h == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() in (5, 32)  # access denied, sharing violation
    k.CloseHandle(h)
    return False


def fsync(path):
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def pack_pc(p, size):
    """Pack for the PC engine. The old pair (experts_pc.bin, .json) stays valid until the new data is safely on disk;
    from then on there is no .json, which every reader treats as "not packed", until the new pair is in place. A .json
    must never describe the other .bin: formats v1 and v2 have the same size."""
    target, js, journal = p / "experts_pc.bin", p / "experts_pc.json", p / "experts_pc.journal"
    part, pjs = p / "experts_pc_new.partial", p / "experts_pc_new.json"  # pack_pc.main names the .json after its output
    try:
        from lowen.pack_pc import main as pack
        from lowen.planes import _lock
    except ImportError as e:
        raise UserError(f"missing package: {e} (run `lowen doctor`)") from e
    lock = _lock(p / "experts_pc.lock")  # the format converter's lock: never two writers
    try:
        lock.__enter__()
    except RuntimeError as e:
        raise UserError(f"{e} (or it is being packed)") from None
    try:
        for f in (part, pjs, p / "experts_pc.partial"):  # left by a killed run; they count against the free space
            f.unlink(missing_ok=True)
        disk_space(p, size)
        busy = f"{target} is in use: close the program that has it open (a lowen run, chat or serve?)"
        if in_use(target):
            raise UserError(busy)
        print(f"packing {size / 1e9:.1f} GB into {target} ...", flush=True)
        try:
            pack(p, part)
            fsync(part)
            fsync(pjs)
            old = js.read_bytes() if js.exists() else None
            js.unlink(missing_ok=True)
            try:
                os.replace(part, target)
            except OSError:
                if old is not None:
                    js.write_bytes(old)
                raise UserError(busy) from None
            journal.unlink(missing_ok=True)  # of an unfinished conversion of the old file
            os.replace(pjs, js)
        finally:
            for f in (part, pjs):
                f.unlink(missing_ok=True)
    finally:
        lock.__exit__(None, None, None)
    return 0


def cmd_run(a):
    need_model(a)
    prompt = " ".join(a.prompt) if a.prompt else "-"
    if prompt == "-":
        if sys.stdin.isatty():
            raise UserError("give a prompt (or pipe it on standard input)")
        prompt = sys.stdin.read()
    if not prompt.strip():
        raise UserError("empty prompt")
    sess = prepare(a)
    try:
        msgs = ([dict(role="system", content=a.system)] if a.system else []) + [dict(role="user", content=prompt)]
        _, _, res = generate(sess, sess.encode(msgs, a.think), a, not a.quiet)
        if not a.quiet:
            eprint(stats_line(res))
        return 130 if res.finish_reason == "cancelled" else 0
    finally:
        sess.close()


# ---------------------------------------------------------------------------------------------- job queue ----
# GOAL v6: hand a task to the big model and get on with your day (lowen/jobs.py).

def cmd_job(a):
    from lowen import jobs as J
    d = J.jobs_dir()
    if a.action == "add":
        task = " ".join(a.task) if a.task else (sys.stdin.read() if not sys.stdin.isatty() else "")
        if not task.strip():
            raise UserError("give the task (text, or on standard input)")
        files = []
        for f in a.file or []:
            try:
                files.append(dict(name=Path(f).name, text=Path(f).read_text(encoding="utf-8", errors="replace")))
            except OSError as e:
                raise UserError(f"cannot read {f}: {e}") from None
        try:
            j = J.new(d, task, files, a.out, a.max_tokens)
        except ValueError as e:
            raise UserError(str(e)) from None
        print(f"queued {j['id']}: the answer will be written to {j['out']} (run `lowen job run --model ...`, "
              f"or a running `lowen serve` takes it)")
        return 0
    jobs = J.load_all(d, warn=eprint)
    if a.action == "list":
        if not jobs:
            print("no jobs")
        for j in jobs:
            extra = f", {j['minutes']} min" if j.get("minutes") is not None else ""
            extra += f", {j['error']}" if j.get("error") else ""
            print(f"{j['id']}  {j['status']:8s} {j['task'][:60]!r}{extra}  -> {j['out']}")
        return 0
    if not any(j["status"] in ("queued", "running") for j in jobs):  # running: maybe cut off, requeued below
        print("no queued jobs")
        return 0
    need_model(a)
    lock = J.Lock(d)
    if not lock.acquire():
        raise UserError(f"another `job run` or server is working on the queue (if not, delete {lock.p})")
    try:
        failed = False
        J.requeue_running(d)
        todo = [j for j in J.load_all(d) if j["status"] == "queued"]
        sess = prepare(a)
        try:
            def gen(prompt, max_tokens):
                msgs = ([dict(role="system", content=a.system)] if a.system else []) + [dict(role="user", content=prompt)]
                a2 = argparse.Namespace(**{**vars(a), "max_tokens": max_tokens or a.max_tokens})
                text, _, res = generate(sess, sess.encode(msgs, a.think), a2, not a.quiet)
                return text, (res.finish_reason if res is not None else "incomplete")
            for j in todo:
                j = J.load(d, j["id"])
                if not j or j["status"] != "queued":
                    continue
                eprint(f"job {j['id']}: {j['task'][:60]!r}")
                try:
                    if not J.run_one(d, j, gen):
                        return 130
                except KeyboardInterrupt:
                    return 130
                failed = failed or j["status"] == "failed"
                eprint(f"job {j['id']} {j['status']}" + (f" in {j['minutes']} min -> {j['out']}" if j["status"] == "done"
                                                          else f": {j.get('error')}"))
        finally:
            sess.close()
    finally:
        lock.release()
    return 1 if failed else 0


def cmd_mcp(a):
    from lowen import jobs as J
    from importlib.metadata import PackageNotFoundError, version
    try:
        release = version("lowen")
    except PackageNotFoundError:
        release = "dev"
    J.mcp_serve(J.Remote(a.url, a.api_key or os.environ.get("LOWEN_API_KEY")), version=release)
    return 0


def chat_model():
    """Use the same explicit selection and download locations as ModelLocation."""
    import subprocess
    home = Path.home() / "models"
    default = home / "Qwen4-35B-A3B-GSQ"
    if sys.platform == "darwin":
        try:
            path = subprocess.check_output(
                ["/usr/bin/defaults", "read", "com.ferdinandobons.lowen", "selectedGSQFolder"],
                stderr=subprocess.DEVNULL, text=True, timeout=1).rstrip("\n")
            if path.startswith("/"):
                return Path(path)
        except (OSError, subprocess.SubprocessError):
            pass
    managed = home / "Lowen" / "Qwen4-GSQ"
    if not (default / "gsq.json").is_file() and (managed / ".managed").is_file():
        return managed / default.name
    return default


def cmd_chat(a):
    interactive = sys.stdin.isatty() and sys.stderr.isatty()
    if not a.model and interactive:
        local = chat_model()
        if (local / "gsq.json").is_file():
            a.model = str(local)
        else:
            raise UserError(f"No model found at {local}. Use lowen --model PATH "
                            "or follow docs/MAC_QUICKSTART.md to set up the model.")
    path = Path(need_model(a)).expanduser()
    a.model = str(path)
    if a.no_web and a.search_provider:
        raise UserError("--search-provider requires web search.")
    if a.no_web and a.no_files and not a.commands:
        a.offline = True
    tools = interactive and not a.offline and (path / "gsq.json").is_file()
    if not tools and (a.folder or a.anticipate or a.search_provider or a.commands):
        raise UserError("Tools require an interactive Qwen4 GSQ session without --offline.")
    workspace = None
    if tools:
        from lowen.local_files import Workspace
        a.search_provider = a.search_provider or DEFAULT_SEARCH_PROVIDER
        root = Path(a.folder).expanduser() if a.folder else Path(
            os.environ.get("LOWEN_HOME") or Path.home() / ".lowen") / "files"
        if not a.folder:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        workspace = Workspace(root)
        os.environ["LOWEN_PROMPT_STORE"] = "0"
    from lowen.chat_sessions import admission, terminal_lifetime
    with terminal_lifetime(interactive), admission() as allowed:
        if not allowed:
            eprint("Chat cancelled. No model loaded.")
            return 0
        sess = prepare(a)
        try:
            if getattr(a, "startup_ram", None):
                from .hardware import startup_memory
                startup_memory(a.startup_ram, record=True)
            return chat_loop(sess, a, workspace)
        finally:
            sess.close()


def chat_loop(sess, a, workspace=None):
    """Shared chat commands and display. Verbose mode adds engine statistics."""
    st = ui.Style(sys.stderr)
    first = [dict(role="system", content=a.system)] if a.system else []
    if workspace is not None:
        from lowen import standalone
        standalone.markers(sess.tok)
        web = standalone.WebState()
        commands = getattr(a, "commands", False)
        search = not getattr(a, "no_web", False)
        files = not getattr(a, "no_files", False)
        enabled_tools = standalone.chat_tools(search=search, files=files, commands=commands)
        first = [dict(role="system", content=standalone.chat_policy(search, commands, a.system))]
    used = 0
    msgs, history = list(first), None  # history: the conversation as token ids
    level = a.think  # the think level `history` was built with
    show = not (a.hide_thinking or a.quiet)
    last, before, after = None, None, None  # the last answer and the engine counters around it (/stats)
    try:
        import readline  # noqa: F401  arrows and history in input() (libedit on macOS: the prompt stays plain)
    except Exception:  # noqa: BLE001
        pass
    t0, m = getattr(prepare, "t0", None), ui.display_memory_gb()
    eprint(st.row("ready", " · ".join(x for x in (f"in {time.perf_counter() - t0:.0f} s" if t0 else None,
                                                   f"uses {m:.1f} GB of memory" if m else None,
                                                   "/help for commands") if x)))
    if workspace is not None:
        if commands:
            eprint(st.row("commands", "approval required for every command"))
        if files or commands:
            eprint(st.row("tools", standalone.safe(str(workspace.root)) + (" · file approval required" if files else " · file tools off"), cut=False))
        eprint(st.row("web", f"automatic search ({a.search_provider}) and HTTPS fetch" if search else "off", cut=False))
    elif a.offline:
        eprint(st.row("offline", "Web and file tools disabled"))
    eprint(st.row("thinking", "off" if a.think == "off" else a.think + (" · shown" if show else " · hidden")))
    eprint(st.row("commands", ui.COMMANDS if st.width() >= 55 else "/help · /exit"))
    eprint(st.rule())
    warm = workspace is not None and a.anticipate
    alerts = ui.ChatWarnings()

    def finish_turn(res, used, swap0):
        if a.quiet:
            return
        try:
            for msg in alerts.update(used, sess.max_ctx, swap0, ui.swap_io()):
                eprint(ui.warn_line(st, msg))
        except KeyboardInterrupt:
            pass
        eprint(st.summary(ui.footer(sess, res, used)))
        if a.verbose:
            eprint(stats_line(res))

    armed = False  # Ctrl+C pressed once at the prompt: a second press quits
    while True:
        try:
            prompt = st.section("You") + " "
            from .live_memory import waiting
            prime = None
            if warm:
                warm = False
                prime = lambda: standalone.prime(sess, first, think_of(a), tools=enabled_tools)
            line = ui.read_message(prompt, prime, idle=waiting(sess)).strip()
            armed = False
        except EOFError:
            eprint()
            return 0
        except KeyboardInterrupt:
            if armed:
                eprint()
                return 0
            armed = True
            eprint("\n" + st.dim("  (Ctrl+C again to quit · /exit)"))
            continue
        if not line:
            continue
        cmd = line.split()
        if cmd[0] in ("/exit", "/quit"):
            return 0
        if cmd[0] in ("/new", "/reset"):
            msgs, history = list(first), None
            if workspace is not None:
                web = standalone.WebState()
            last, before, after, used = None, None, None, 0
            eprint(st.row("new chat", "the conversation starts again"))
            continue
        if cmd[0] == "/stats":
            eprint(ui.stats(sess, st, last, before, after, used))
            continue
        if cmd[0] in ("/help", "/?"):
            eprint(ui.help_text(st))
            continue
        if cmd[0] == "/thinking":
            arg = cmd[1] if len(cmd) == 2 else None
            if arg in ("show", "hide"):
                show = arg == "show"
                if show and a.think == "off":
                    a.think = "low"
                eprint(st.row("thinking", a.think + (" · shown" if show else " · hidden (only how long)")))
            elif arg in ("on", "off") or arg in g.THINK_LEVELS:
                a.think = {"on": "low"}.get(arg, arg)
                eprint(st.row("thinking", a.think
                              + (" · the chat is read again on your next message" if history else "")))
            else:
                eprint(st.row("thinking", f"is {a.think} · {'shown' if show else 'hidden'} · /help for commands"))
            continue
        if line.startswith("/"):
            eprint(st.row("unknown", f"{cmd[0]} · /help lists the commands"))
            continue
        swap0 = None if a.quiet else ui.swap_io()
        if workspace is not None:
            policy = standalone.chat_policy(search, commands, a.system)
            if msgs[0]["content"] != policy:
                # The local date changed. A cached prompt from yesterday is stale.
                first[0] = msgs[0] = dict(role="system", content=policy)
                history = None
            trial = msgs + [dict(role="user", content=line)]
            try:
                res, history_ids, start, end = standalone.turn(
                    sess, trial, workspace, think_of(a), sampling(a, sess.defaults),
                    a.max_tokens, provider=a.search_provider, style=st, show=show, quiet=a.quiet,
                    history=history if level == a.think else None, web=web, tools=enabled_tools)
            except EOFError:
                return 0
            except KeyboardInterrupt:
                eprint("\nInterrupted. Completed actions are retained.")
                continue
            except (UserError, ValueError, OSError, RuntimeError) as exc:
                eprint(ui.error(st, standalone.safe(str(exc))))
                continue
            finally:
                # A completed tool action survives cancellation of its follow-up answer.
                if trial[-1]["role"] == "tool":
                    msgs, history = trial, None
                    last, before, after, used = None, None, None, len(getattr(sess, "fed", []))
            history, level = history_ids, a.think
            msgs, last, used, before, after = trial, res, len(history), start, end
            finish_turn(res, used, swap0)
            continue
        msgs.append(dict(role="user", content=line))
        try:
            if history and sess.think_kwargs(level) != sess.think_kwargs(a.think):
                history = None  # the level sits in the prompt's header: the prompt is rebuilt (and re-read)
            ids = sess.next_turn(history, line, a.think) if history else None
            if ids:
                try:
                    sess.room(len(ids), a.max_tokens)
                except g.ContextOverflow:
                    ids = None  # the kept thinking fills the context: rebuild from the messages (the template trims it)
            ids = ids or sess.encode(msgs, a.think)
            level = a.think
            before = ui.counters(sess)
            text, thought, res = ui.generate(sess, ids, a, st, sampling(a, sess.defaults), think_of(a), show)
            after, last = ui.counters(sess), res
        except UserError as e:
            msgs.pop()
            eprint(ui.error(st, f"{e} · /new or /reset starts a new chat"))
            continue
        except KeyboardInterrupt:  # the third Ctrl+C during an answer
            eprint()
            return 130
        except Exception as e:  # noqa: BLE001  the session resets the engine before the next answer
            msgs.pop()
            debug()
            eprint(f"error: {g.brief(e)}" if a.verbose else ui.error(st, f"{g.brief(e)} · the question was dropped, ask again or /new"))
            continue
        if text or thought:
            msgs.append(dict(role="assistant", content=text, **({"reasoning_content": thought} if thought else {})))
            history = ids + res.ids
            if sess.think_ids and res.reasoning_tokens and res.reasoning_s is None:
                history = None  # stopped inside the thinking: the next prompt is rebuilt from the messages
        else:
            msgs.pop()
        used = len(history) if history else len(ids) + len(res.ids)
        finish_turn(res, used, swap0)


# --------------------------------------------------------------------------------------------------- server ----
def cmd_serve(a):
    need_model(a)
    from lowen.chat_sessions import admission
    with admission() as allowed:
        if not allowed:
            raise UserError("Server cancelled. Another Lowen session is active. No model loaded.")
        return _serve(a)


def _serve(a):
    from .http_server import Server, Service, ServerRates

    try:
        srv = Server(a.host, a.port, a.quiet, api_key=a.api_key or os.environ.get("LOWEN_API_KEY"))  # before the slow load: a busy port fails at once
    except OSError as e:
        raise UserError(f"cannot listen on {a.host}:{a.port}: {e}") from None
    worker = None
    try:
        if not srv.local_only and not srv.api_key:
            eprint("⚠️  warning: no authentication or encryption: anyone who can reach this address can use the model "
                   "(set --api-key or LOWEN_API_KEY)")
        elif not srv.local_only:
            eprint("API key required; the connection is not encrypted: use it on your own network (or through a VPN)")

        def load():
            s = prepare(a)
            s.defaults = sampling(a, s.defaults)
            s.think_default = think_of(a)
            if a.verbose and not a.quiet:
                ServerRates.attach(s)
            return s
        srv.service = Service(load)
        if a.vision:
            from .vision_server import Images
            srv.service.images = Images(a.vision, srv.service.sess, a.max_images, a.image_tokens, a.image_min_tokens, a.image_room_gb)
            eprint(srv.service.images.status())
        from lowen import jobs as J
        worker = J.ServerWorker(srv.service.run_job, log=None if a.quiet else eprint)
        host = f"[{a.host}]" if ":" in a.host else a.host
        base_url = f"http://{host}:{srv.server_address[1]}"
        if getattr(a, "panel", None):
            a.panel.server(srv.service.sess, base_url, bool(srv.api_key))
        else:
            eprint(f"serving {srv.service.sess.model_id} at {base_url}/v1 (Ctrl-C to stop)")
        srv.serve_forever()
    except KeyboardInterrupt:
        eprint("stopping ...")
    finally:
        srv.server_close()
        if worker:
            worker.stop.set()
        if srv.service:
            srv.service.close()  # a running task stops after its current token and goes back in the queue
        if worker:
            worker.t.join(30)
    return 0


# --------------------------------------------------------------------------------------------------- parser ----
def _pos(kind=float, lo=0.0, hi=math.inf, above=False):
    def conv(s):
        v = kind(s)
        if not (v > lo if above else v >= lo) or v > hi or v in (math.inf, -math.inf):
            raise argparse.ArgumentTypeError(f"{s} is out of range")
        return v
    conv.__name__ = "number" if kind is float else "integer"
    return conv


def _ctx(s):
    if s.strip().lower() == "auto":
        return g.AUTO_CTX
    return _pos(int, 1)(s)


def build_parser():
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("-m", "--model", default=os.environ.get("LOWEN_MODEL"),
                       help="Qwen4 GSQ or MLX model folder (default: $LOWEN_MODEL)")

    eng = argparse.ArgumentParser(add_help=False)
    e = eng.add_argument_group("engine (default: chosen automatically for this machine)")
    e.add_argument("--quality", choices=["exact", "balanced", "fast"], default="exact",
                   help="exact (default): never skip an expert, output identical to the full model; "
                        "balanced: est. perplexity cost <= 1%%; fast: <= 3%%")
    e.add_argument("--vram-gb", type=_pos(), help="expert cache in VRAM")
    e.add_argument("--ram-gb", type=_pos(), help=f"expert cache in RAM (GSQ minimum {ac.MIN_RAM_TIER_GB:g} GB)")
    e.add_argument("--budget-gb", type=_pos(above=True), help="cap on RAM + VRAM used in total")
    e.add_argument("--ram-budget-gb", type=_pos(above=True), help="budget for estimated total RAM usage in GB")
    e.add_argument("--vram-budget-gb", type=_pos(above=True), help="cap on VRAM used in total")
    e.add_argument("--max-ctx", type=_ctx, default=g.AUTO_CTX,
                   help="context length in tokens (default: auto, up to 16K on an 8 GB Mac with GSQ)")
    e.add_argument("--skip-tau", type=_pos(hi=1.0), help="skip on-disk experts with router weight below this (0 = off)")
    e.add_argument("--runahead", type=_pos(int, 0, 16), help="layers of runahead at a disk stall (0 = off)")
    e.add_argument("--sub-ranks", type=_pos(int, 0, 512), help="a skipped expert is replaced by a resident one of router rank <= this (E60; 32; 0 = off)")
    e.add_argument("--prefill-tau", type=_pos(hi=1.0), help="skip rule while reading the prompt (E59; 0.15; 0 = off)")
    e.add_argument("--cpu-threads", type=_pos(int, 1), help="threads for CPU experts")
    e.add_argument("--no-cpu-experts", dest="cpu_experts", action="store_false",
                   help="GPU reads RAM experts over PCIe (disables skip rule and runahead)")
    e.add_argument("--prefetch-history", action=argparse.BooleanOptionalAction, default=None,
                   help="GSQ: learn which SSD reads to defer while generating (experimental, off by default)")
    e.add_argument("--os-cache", action="store_true", help="let the OS cache the expert file (uses more RAM)")

    thk = argparse.ArgumentParser(add_help=False)
    t = thk.add_argument_group("thinking (reasoning models: Qwen4, Qwen3.8; ignored by models that do not think)")
    t.add_argument("--thinking", dest="think", type=lambda x: "low" if x == "on" else x,
                   choices=(*g.THINK_LEVELS, "on"), default="low", help="reasoning level (default: low, on = low)")
    t.add_argument("--thinking-budget", dest="think_budget", type=_pos(int, 1), metavar="TOKENS",
                   help="close the thinking after this many tokens")
    t.add_argument("--thinking-time", dest="think_time", type=_pos(above=True), metavar="SECONDS",
                   help="close the thinking after this many seconds")
    t.add_argument("--hide-thinking", action="store_true", help="run/chat: do not print the thinking, only a counter")

    samp = argparse.ArgumentParser(add_help=False)
    s = samp.add_argument_group("sampling (default: the model's generation_config.json)")
    s.add_argument("--temperature", type=_pos(hi=2.0), help="0 = greedy")
    s.add_argument("--top-p", type=_pos(hi=1.0))
    s.add_argument("--top-k", type=_pos(int, 0), help="0 = off")
    s.add_argument("--seed", type=int)

    quiet = argparse.ArgumentParser(add_help=False)
    quiet.add_argument("-q", "--quiet", action="store_true", help="no progress or statistics")
    quiet.add_argument("-v", "--verbose", action="store_true", help="chat: show engine details. serve: log prefill and generation rates to stderr")

    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("--system", help="system prompt")
    text.add_argument("-n", "--max-tokens", type=_pos(int, 1), help="default: until stop or full context")

    p = argparse.ArgumentParser(prog="lowen", parents=[model, text, eng, thk, samp, quiet],
                                allow_abbrev=False, usage="lowen [options] [COMMAND ...]",
                                description="Run lowen to chat. Use lowen --offline to disable tools "
                                            "or lowen --folder . to work in the current folder.")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    p.add_argument("--folder", metavar="FOLDER", help="folder for approved file operations (default: ~/.lowen/files)")
    p.add_argument("--commands", action="store_true", help="allow approved commands in the tool folder on macOS")
    p.add_argument("--no-web", action="store_true", help="disable web search and page fetch in chat")
    p.add_argument("--no-files", action="store_true", help="disable file tools in chat")
    p.add_argument("--offline", action="store_true", help="disable all chat tools, including network access")
    p.add_argument("--anticipate", action="store_true",
                   help="experimental: read fixed instructions while you type (can change output)")
    p.add_argument("--search-provider", choices=SEARCH_PROVIDERS,
                   help=f"send queries only to this web search service (default: {DEFAULT_SEARCH_PROVIDER})")
    p.set_defaults(fn=cmd_chat)
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND",
                           parser_class=functools.partial(argparse.ArgumentParser, allow_abbrev=False))
    b = sub.add_parser("benchmark", parents=[model], help="run a local 64-token Qwen4 check (no upload)")
    b.add_argument("--save", metavar="FILE", help="save a new JSON report without overwriting existing files")
    output = b.add_mutually_exclusive_group()
    output.add_argument("--share", action="store_true", help="preview and confirm before opening a public GitHub draft")
    output.add_argument("--json", action="store_true", help="print the JSON report even in an interactive terminal")
    b.add_argument("--max-ctx", type=_ctx, default=g.AUTO_CTX, help="context size for memory planning")
    b.add_argument("--ram-budget-gb", type=_pos(above=True), help="estimated memory budget in GB")
    b.set_defaults(fn=cmd_benchmark)
    d = sub.add_parser("doctor", parents=[model, eng], help="check hardware and model, show the chosen settings")
    d.add_argument("--disk-test", action="store_true", help="measure the disk now (reads 64 MB)")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_doctor)
    k = sub.add_parser("pack", parents=[model], help="write experts_pc.bin in the model directory")
    k.add_argument("--force", action="store_true", help="pack again")
    k.set_defaults(fn=cmd_pack)
    r = sub.add_parser("run", parents=[model, text, eng, thk, samp, quiet], help="answer one prompt")
    r.add_argument("prompt", nargs="*", help="the prompt; none or '-' reads standard input")
    r.set_defaults(fn=cmd_run)
    jb = sub.add_parser("job", parents=[model, text, eng, thk, samp, quiet],
                        help="queue tasks for the big model and let it work through them (add, list, run)")
    jb.add_argument("action", choices=["add", "list", "run"])
    jb.add_argument("task", nargs="*", help="add: the task (or on standard input)")
    jb.add_argument("-f", "--file", action="append", help="add: a file to include (repeatable)")
    jb.add_argument("-o", "--out", help="add: where to write the answer (default: in the jobs folder)")
    jb.set_defaults(fn=cmd_job)
    mc = sub.add_parser("mcp", help="MCP server (stdio) for agent apps: lets your everyday model delegate hard tasks "
                                    "to the big model of a running `lowen serve`")
    mc.add_argument("--url", default="http://127.0.0.1:8000", help="the server (default %(default)s)")
    mc.add_argument("--api-key", dest="api_key", help="its API key (or LOWEN_API_KEY)")
    mc.set_defaults(fn=cmd_mcp)
    v = sub.add_parser("serve", parents=[model, eng, thk, samp, quiet], help="OpenAI-compatible HTTP server")
    v.add_argument("--host", default="127.0.0.1", help="address to listen on (default %(default)s: this machine only)")
    v.add_argument("--port", type=_pos(int, 0, 65535), default=8000, help="default %(default)s")
    v.add_argument("--api-key", dest="api_key", help="require this key from clients (or set LOWEN_API_KEY): for "
                   "serving another machine of yours, e.g. --host 0.0.0.0 --api-key <secret>")
    v.add_argument("--vision", metavar="FILE", help="read attached JPEG and PNG images using the model's mmproj GGUF file "
                   "(off by default)")
    v.add_argument("--max-images", type=_pos(int, 1, 16), default=4, help="images per conversation with --vision (default %(default)s)")
    v.add_argument("--image-tokens", type=_pos(int, 128, 16384), default=1024,
                   help="maximum tokens per image with --vision (default %(default)s)")
    v.add_argument("--image-min-tokens", type=_pos(int, 64, 16384), default=384,
                   help="minimum tokens per image with --vision (default %(default)s)")
    v.add_argument("--image-room-gb", type=_pos(), default=0.3,
                   help="GB of expert cache to lend to --vision while reading an image (default %(default)s)")
    v.set_defaults(fn=cmd_serve)
    return p


def main(argv=None):
    for f in (sys.stdin, sys.stdout, sys.stderr):  # Windows consoles and pipes default to a legacy code page
        with contextlib.suppress(AttributeError, ValueError, OSError):
            f.reconfigure(encoding="utf-8", errors="replace")
    p = build_parser()
    words = sys.argv[1:] if argv is None else list(argv)
    if words[:1] == ["chat"]:
        p.error("Start with lowen alone. Use lowen --folder PATH to choose a folder.")
    a = p.parse_args(words)
    if a.version:
        from importlib.metadata import PackageNotFoundError, version
        try:
            print("lowen", version("lowen"))
        except PackageNotFoundError:
            print("lowen (not installed)")
        return 0
    if a.cmd and words[0] != a.cmd:
        p.error("Place the command before its options.")
    if argv is None and sys.platform == "darwin" and a.cmd in (None, "run", "serve", "doctor", "job", "benchmark"):
        # An editable installation may live in a lightweight Python outside the project environment.
        from importlib.util import find_spec
        root = Path(__file__).resolve().parents[1]
        env = root / ".venv"
        python = env / "bin" / "python"
        if (find_spec("mlx") is None and (root / "pyproject.toml").is_file()
                and python.is_file() and Path(sys.prefix).resolve() != env.resolve()):
            os.execv(str(python), [str(python), "-I", "-m", "lowen.cli", *words])
    if getattr(a, "budget_gb", None) and (a.ram_budget_gb or a.vram_budget_gb):
        p.error("--budget-gb excludes --ram-budget-gb and --vram-budget-gb")
    panel = None
    if a.cmd in ("doctor", "benchmark", "serve"):
        from .command_ui import start
        panel = a.panel = start(a)
    try:
        return a.fn(a)
    except UserError as e:
        debug()
        if panel:
            panel.error(e)
        else:
            eprint(f"error: {e}")
        return 2
    except Exception as e:  # noqa: BLE001
        debug()
        if panel:
            panel.error(g.brief(e))
        else:
            eprint(f"error: {g.brief(e)} (LOWEN_DEBUG=1 shows details)")
        return 1
    except KeyboardInterrupt:
        eprint("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
