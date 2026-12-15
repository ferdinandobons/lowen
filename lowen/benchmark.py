"""Small fixed-workload check. Never share a diagnostic dump or generated text."""
import contextlib
import json
import sys
import webbrowser
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlencode

from . import chatui, generate as g, gguf_index

ISSUES = "https://github.com/ferdinandobons/lowen/issues/new"
PROMPT = "def running_average(values):\n    total = 0\n"
CODE = """    for index, value in enumerate(values, start=1):
        total += value
        yield total / index

def test_running_average():
    values = [1, 3, 5, 7, 9]
    averages = list(running_average(values))
    assert averages == [1, 2, 3, 4, 5]
    assert list(running_average([])) == []
"""


def issue_url(report):
    from .community import validate
    validate(report)
    return ISSUES + "?" + urlencode({
        "title": f"[Benchmark] {report['chip']} / {report['ram_gib']} GiB",
        "body": "```json\n" + json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n```",
    })


def present(report, args):
    from .community import validate
    validate(report)
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    panel = getattr(args, "panel", None)
    if panel:
        panel.benchmark(report)
    else:
        print(data, flush=True)
    if args.save:
        with Path(args.save).expanduser().open("x", encoding="utf-8") as out:
            out.write(data + "\n")
        if panel:
            panel.line(f"Saved to {args.save}")
    if not args.share:
        if panel:
            panel.line("No data sent." + ("" if args.save else " Use --save FILE to keep a JSON copy."), chatui.DIM)
            panel.write()
        return 0
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise g.UserError("Sharing needs an interactive terminal. Nothing was sent.")
    print("Opening the draft sends the displayed data to GitHub and may save it in browser history.\n"
          "If you submit it, the issue and your GitHub username will be public.")
    try:
        if input("Open a GitHub draft? [y/N] ").strip().lower() not in ("y", "yes"):
            return 0
    except EOFError:
        return 0
    if not webbrowser.open(issue_url(report)):
        raise g.UserError(f"Open {ISSUES} and follow the manual instructions in docs/BENCHMARK.md.")
    return 0


@gguf_index.loading()
def measure(folder, opts, panel=None):
    from .hardware import detect
    hw = g.probe_hw()
    pf = g.check_platform(hw)
    if pf["engine"] != "mlx" or pf["problems"]:
        raise g.UserError("The benchmark requires an Apple Silicon Mac with MLX.")
    model = g.check_model(folder, "mlx")
    cfg = model["cfg"]
    if (model["problems"] or not model.get("gsq") or cfg.get("num_hidden_layers") != 40
            or cfg.get("num_experts") != 256 or cfg.get("hidden_size") != 2048):
        raise g.UserError("This benchmark requires Qwen4-35B-A3B GSQ. Check the model with lowen doctor.")
    settings, plan, _, why = g.configure(hw, model, "mlx", opts)
    if not settings:
        if (plan or {}).get("shortfall"):
            from .command_ui import MemoryShortfall
            raise MemoryShortfall(why, *plan["shortfall"])
        raise g.UserError(why or "No safe memory plan available.")
    for warning in plan.get("warnings", []):
        if panel:
            panel.line(warning, chatui.YELLOW)
        else:
            print(warning, file=sys.stderr)
    import mlx.core as mx
    from .tokenizer import load_tokenizer
    info = detect()
    if not info["ram_gib"]:
        raise g.UserError("Could not read installed memory. Retry in a regular macOS terminal.")
    tok = load_tokenizer(model["path"])
    forced = tok.encode(CODE)[:64]
    if len(forced) != 64:
        raise g.UserError("Unexpected benchmark tokenizer.")
    if not panel:
        print("Loading Qwen4 for a local 64-token check…", file=sys.stderr)
    start = chatui.swap_io()
    # Use the normal engine with no user profile, prompt store or tools.
    with panel.loading() if panel else contextlib.nullcontext():
        engine = g.MLXEngine(model["path"], tokenizer=tok, cache_gb=settings["cache_gb"],
                             gsq=settings["gsq"], prefetch_history=False)
    try:
        if panel:
            panel.line("Measuring 64 tokens locally…", chatui.DIM)
        result = engine.e.generate(PROMPT, max_tokens=64, chat=False, forced=forced)
        peak = mx.get_peak_memory()
        end = chatui.swap_io()
    finally:
        engine.close()
    return dict(schema=1, engine=version("lowen"), chip=info["chip"], ram_gib=info["ram_gib"],
                available_gb=round(hw["ram"]["avail_gb"], 1), model="Qwen4-35B-A3B-GSQ",
                cache_gb=settings["cache_gb"], context=settings["max_ctx"], tokens=result["tokens"],
                decode_tps=round(result["decode_tok_s"], 3), ttft_s=round(result["ttft_s"], 3),
                peak_mlx_gb=round(peak / 1e9, 3),
                swapout_mb=round((end[1] - start[1]) / 1e6) if start and end and end[1] >= start[1] else None)


def run(args):
    from .chat_sessions import admission
    folder = Path(args.model or "~/models/Qwen4-35B-A3B-GSQ").expanduser()
    if not (folder / "gsq.json").is_file():
        raise g.UserError("No Qwen4 GSQ model found. Use benchmark --model PATH or follow docs/MAC_QUICKSTART.md.")
    with admission() as allowed:
        if not allowed:
            raise g.UserError("Benchmark cancelled. No model loaded.")
        report = measure(folder, g.Options(ram_budget_gb=args.ram_budget_gb, max_ctx=args.max_ctx),
                         panel=getattr(args, "panel", None))
    return present(report, args)
