"""Small terminal summaries for Check Mac, Benchmark and the local API server."""
import contextlib
import os
import sys
import textwrap

from . import chatui as ui, generate as g

TITLES = {"doctor": "Check Mac", "benchmark": "Benchmark", "serve": "API Server"}
GREEN = "\033[32m"


def start(args):
    """Keep JSON, pipes, diagnostics, quiet runs and non-Mac platforms unchanged."""
    if (args.cmd not in TITLES or getattr(args, "json", False) or getattr(args, "verbose", False)
            or getattr(args, "quiet", False) or sys.platform != "darwin"
            or not sys.stderr.isatty() or not sys.stdout.isatty()):
        return None
    return Panel(args.cmd, sys.stderr if args.cmd == "serve" else sys.stdout)


class MemoryShortfall(g.UserError):
    def __init__(self, message, available, needed):
        super().__init__(message)
        self.available, self.needed = available, needed


class Panel:
    def __init__(self, cmd, stream):
        self.cmd = cmd
        self.stream = stream
        self.style = ui.Style(stream)
        if os.environ.get("TERM") == "dumb" or "NO_COLOR" in os.environ:
            self.style.on = False
        self.width = min(68, self.style.width())
        self.write()
        self.write("  " + self.style.c(ui.BOLD + ui.CYAN, "Lowen") + "  ·  " + TITLES[cmd])
        self.write(self.style.dim("  " + "─" * (self.width - 4)))
        self.line("Checking your Mac…", ui.DIM)

    def write(self, value=""):
        print(value, file=self.stream, flush=True)

    def line(self, text, colour="", label=""):
        # Never pass control characters from paths or error messages to the terminal.
        text = "".join(c if c.isprintable() else " " for c in str(text))
        column = 17 if self.width >= 44 else 0
        if label and not column:
            self.write("  " + self.style.dim(label))
        prefix = label.ljust(column) if label else ""
        for part in textwrap.wrap(text, width=self.width - 3 - len(prefix), break_on_hyphens=False):
            self.write("  " + (self.style.dim(prefix) if prefix else "") +
                       (self.style.c(colour, part) if colour else part))
            prefix = " " * len(prefix)

    def status(self, text, ok=True):
        self.write()
        self.line(("✓  " if ok else "⚠  ") + text, ui.BOLD + (GREEN if ok else ui.YELLOW))

    def error(self, reason):
        if isinstance(reason, MemoryShortfall):
            free, need = reason.available, reason.needed
            amount = f"{g.missing_ram_mb(free, need):,} MB"
            self.status("More memory needed", False)
            self.line(f"Free about {amount} more RAM to fit this model.", ui.BOLD)
            self.write()
            self.line(f"{free:.2f} GB", label="Available now")
            self.line(f"{need:.2f} GB", label="Est. minimum")
            self.write()
            retry = {"doctor": "check again", "serve": "start the server again",
                     "benchmark": "run the benchmark again"}[self.cmd]
            self.line(f"Close unused apps or browser tabs, then {retry}.")
        else:
            self.status({"doctor": "Check failed", "serve": "Server could not start",
                         "benchmark": "Benchmark interrupted"}[self.cmd], False)
            self.line(reason)
        self.write()

    def doctor(self, data, plan, history):
        model = data.get("model")
        device = data["hardware"]
        ram = data["hw"]["ram"]
        shortfall = (plan or {}).get("shortfall")
        if shortfall:
            self.error(MemoryShortfall(data["reason"], *shortfall))
        elif data["ok"]:
            self.status("Ready to run" if model else "Mac supported")
        else:
            self.status("Not ready", False)
        issues = list(data["platform"]["problems"])
        if model:
            issues.extend(model["problems"])
            if model["unpacked"]:
                issues.append(model["unpacked"])
        if data.get("reason") and not shortfall:
            issues.append(data["reason"])
        if data.get("disk_error"):
            issues.append("Disk check failed. " + data["disk_error"])
        for issue in issues:
            self.line(issue, ui.YELLOW)
        if not shortfall:
            self.write()
        chip = device["chip"]
        if chip != "unknown":
            self.line("Apple " + chip, label="Processor")
        if device["ram_gib"]:
            self.line(f"{device['ram_gib']} GiB unified memory", label="Installed")
        if not shortfall and ram.get("avail_gb") is not None:
            self.line(f"{ram['avail_gb']:.2f} GB", label="Available now")
        if not shortfall and "minimum_ram_gb" in data:
            self.line(f"{data['minimum_ram_gb']:.2f} GB for {data['minimum_context']:,} tokens "
                      f"with a {data['minimum_cache_gb']:.2f} GB cache and {data['ram_reserve_gb']:.2f} GB of headroom",
                      label="Est. minimum")
        if model:
            self.line(model["id"], label="Model")
        elif data["ok"]:
            self.line("Use --model PATH to check the model files.", label="Next step")
        if data.get("disk"):
            self.line(f"{data['disk']['gbps']:.2f} GB/s", label="Disk reads")
        settings = data.get("settings") or {}
        if settings.get("cache_gb") is not None:
            self.line(f"{settings['cache_gb']:.2f} GB", label="Expert cache")
        if settings.get("live_gb"):
            self.line(f"Adaptive · up to {settings['live_gb'][1]:.2f} GB", label="Cache mode")
        if settings.get("max_ctx"):
            self.line(f"{settings['max_ctx']:,} tokens", label="Context")
        if history:
            self.line(f"{history['median_gb']} GB median from {history['samples']} chat starts",
                      label="Past free RAM")
        for warning in data.get("warnings", []):
            self.line(warning, ui.YELLOW)
        self.write()

    @contextlib.contextmanager
    def loading(self):
        previous = g.ENGINE_LOG
        g.ENGINE_LOG = False
        try:
            if self.style.on:
                with ui.loading(self.style):
                    yield
            else:
                self.line("Loading model…")
                yield
        finally:
            g.ENGINE_LOG = previous

    def benchmark(self, report):
        self.status("Local benchmark complete")
        self.line(f"{report['decode_tps']} tokens/s", ui.BOLD, "Generation")
        self.line(f"{report['ttft_s']} s after loading", label="First token")
        self.line(f"{report['peak_mlx_gb']} GB", label="Peak MLX")
        swap = report["swapout_mb"]
        self.line("Unavailable" if swap is None else f"{swap:,} MB across the Mac", label="Swap writes")
        if swap is not None and swap >= 256:
            self.line("High swap activity. Close unused apps before comparing speeds.", ui.YELLOW)
        self.write()
        self.line(f"{report['chip']} · {report['ram_gib']} GiB installed · {report['available_gb']} GB available",
                  label="Mac")
        self.line(report["model"], label="Model")
        self.line(f"{report['cache_gb']} GB cache · {report['context']:,} tokens of context", label="Plan")
        self.line(f"{report['tokens']} tokens · v{report['engine']} · report v{report['schema']}", label="Test")
        self.write()

    def server(self, session, address, keyed):
        self.status("API server running")
        self.line(session.model_id, label="Model")
        self.line(f"{session.max_ctx:,} tokens (max_ctx)", label="Context")
        self.line(address + "/v1", ui.CYAN, "OpenAI")
        self.line(address, ui.CYAN, "Anthropic")
        self.line("API key required" if keyed else "No API key set", label="Access")
        self.write()
        self.line("Keep this window open. Press Control-C to stop the server.", ui.BOLD)
        self.write()
