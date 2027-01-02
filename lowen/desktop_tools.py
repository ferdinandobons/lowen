"""Private desktop controls. Protocol messages go to a dedicated file descriptor."""
import contextlib
import io
import json
import os
import signal
import sys
import threading

from . import cli


class CacheFeed:
    """Only sample the two resident counters. Never touch MLX or the prompt's temporary budget."""

    def __init__(self, send):
        self.send = send
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.worker = self.engine = self.monitor = self.previous = None

    def start(self, session):
        from .live_memory import INTERVAL
        engine = getattr(getattr(session, "eng", None), "e", None)
        if not isinstance(getattr(engine, "cache_gb", None), (float, int)):
            return
        self.engine = engine
        self.monitor = getattr(session, "live_memory", None)
        self.publish()

        def watch():
            while not self.stop.wait(INTERVAL):
                try:
                    self.publish()
                except (OSError, ValueError):
                    return  # The window closed.

        self.worker = threading.Thread(target=watch, daemon=True, name="desktop-cache")
        self.worker.start()

    def publish(self):
        if self.engine is None:
            return
        with self.lock:
            # cache_gb changes only after a successful resize. The smaller budget
            # used inside a long prefill is not the session's configured limit.
            state = self.monitor.state if self.monitor is not None else "fixed"
            sample = (int(self.engine.cache_bytes), round(self.engine.cache_gb * 1e9), state)
            if self.previous != sample:
                used, limit, state = sample
                self.send("memory", "", cache=dict(used=used, limit=limit, state=state))
                self.previous = sample

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=1)


def check(data):
    platform = data["platform"]
    hardware = data.get("hardware", {})
    settings = data.get("settings") or {}
    model = data.get("model") or {}
    lines = [("Ready" if data["ok"] else "Needs attention") if model else
             ("Mac supported" if data["ok"] else "Check your Mac")]
    available = data["hw"]["ram"].get("avail_gb")
    reading = f"{available:.2f} GB available" if available is not None else "Memory reading unavailable"
    lines.append(f'{hardware.get("chip") or data["machine"]} · {reading}')
    if "minimum_ram_gb" in data and "missing_ram_mb" not in data:
        lines.append(f'Estimated minimum · {data["minimum_ram_gb"]:.2f} GB for {data["minimum_context"]:,} tokens '
                     f'with a {data["minimum_cache_gb"]:.2f} GB cache and {data["ram_reserve_gb"]:.2f} GB of headroom')
    if settings:
        lines.append(f'Expert cache · {settings["cache_gb"]:.2f} GB' if "cache_gb" in settings else "Model supported")
        lines.append(f'Context · {settings["max_ctx"]:,} tokens')
    if data.get("disk"):
        lines.append(f'SSD · {data["disk"]["gbps"]:.2f} GB/s')
    issues = [*platform["problems"], *model.get("problems", []), model.get("unpacked"),
              data.get("reason"), data.get("disk_error"), *data.get("warnings", [])]
    lines.extend(str(x) for x in issues if x)
    if not model and data["ok"] and not data.get("reason"):
        lines.append("Choose or download a model to check its memory plan.")
    return "\n".join(lines)


def run(action, folder, send):
    model = ["--model", folder] if folder else []
    if action == "serve":
        args = cli.build_parser().parse_args(["serve", *model, "--host", "127.0.0.1", "--port", "8000"])
        feed = CacheFeed(send)
        class Panel:
            def line(self, message, *_):
                send("status", str(message))

            def loading(self):
                return contextlib.nullcontext()

            def server(self, session, address, keyed):
                feed.start(session)
                send("ready", f'{session.max_ctx:,} tokens · ' + ("API key required" if keyed else "Local only · no API key"))
        args.panel = Panel()
        try:
            return cli.cmd_serve(args)
        finally:
            feed.close()
    if action not in ("check", "disk", "benchmark"):
        raise ValueError("Unknown desktop tool")
    args = cli.build_parser().parse_args(["benchmark" if action == "benchmark" else "doctor",
                                          *model, "--json", *(["--disk-test"] if action == "disk" else [])])
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = args.fn(args)
    data = json.loads(output.getvalue())
    if action == "benchmark":
        from .benchmark import issue_url
        url = issue_url(data)
        send("benchmark", json.dumps(data, sort_keys=True, indent=2), url=url)
    else:
        send("check", check(data))
    return rc


def main():
    from .desktop import Bridge
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        send = Bridge(sys.stdin, output).send
        # The app keeps the pipe open. Also stop if it crashes.
        def watch():
            if not os.read(0, 1):
                os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=watch, daemon=True).start()
        try:
            return run(sys.argv[1], os.getenv("LOWEN_MODEL"), send)
        except Exception as exc:
            send("error", str(exc) or "The operation failed.")
            return 1


if __name__ == "__main__":
    sys.exit(main())
