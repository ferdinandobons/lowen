"""Public benchmark schema. Only allowlisted metrics may leave the preview."""

import math
import re

MODEL = "Qwen4-35B-A3B-GSQ"
FIELDS = frozenset((
    "schema", "engine", "chip", "ram_gib", "available_gb", "model", "cache_gb",
    "context", "tokens", "decode_tps", "ttft_s", "peak_mlx_gb", "swapout_mb",
))


def validate(report):
    """Check schema v1 without printing or interpolating any user input."""
    if type(report) is not dict or report.keys() != FIELDS:
        raise ValueError("Unexpected benchmark fields")

    def number(key, low, high, *, integer=False):
        value = report[key]
        types = (int,) if integer else (int, float)
        if type(value) not in types or not low <= value <= high or not math.isfinite(value):
            raise ValueError(f"Invalid benchmark metric: {key}")
        return value

    def text(key, pattern):
        if type(report[key]) is not str or not re.fullmatch(pattern, report[key]):
            raise ValueError(f"Invalid benchmark field: {key}")

    number("schema", 1, 1, integer=True)
    number("tokens", 64, 64, integer=True)
    text("engine", r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}")
    text("chip", r"unknown|M[1-9][0-9]?(?: Pro| Max| Ultra)?")
    text("model", re.escape(MODEL))
    ram = number("ram_gib", 4, 4096, integer=True)
    # macOS reports bytes. Allow rounding to tenths of a decimal GB.
    number("available_gb", 0, ram * 2**30 / 1e9 + 0.05)
    number("cache_gb", 0.01, ram * 2**30 / 1e9)
    number("context", 1, 2**20, integer=True)
    number("decode_tps", 0.0001, 100000)
    number("ttft_s", 0, 86400)
    number("peak_mlx_gb", 0, 8192)
    if report["swapout_mb"] is not None:
        number("swapout_mb", 0, 10**8, integer=True)
    return report
