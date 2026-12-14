"""Small offline Apple Silicon catalogue. Bandwidth is nominal GB/s, never measured throughput."""

import sys

from .autoconfig import _run


# BEGIN CHIP DATA
# Nominal bandwidth by chip. Nested keys are physical CPU core counts.
BANDWIDTH_GBS = {
    "M1": None,
    "M1 Pro": 200,
    "M1 Max": 400,
    "M1 Ultra": 800,
    "M2": 100,
    "M2 Pro": 200,
    "M2 Max": 400,
    "M2 Ultra": 800,
    "M3": 100,
    "M3 Pro": 150,
    "M3 Max": {14: 300, 16: 400},
    "M3 Ultra": 819,
    "M4": 120,
    "M4 Pro": 273,
    "M4 Max": {14: 410, 16: 546},
    "M5": 153,
    "M5 Pro": 307,
    "M5 Max": None,
}
# END CHIP DATA


def _read(name):
    return _run(["/usr/sbin/sysctl", "-n", name], timeout=2).strip()


def _integer(name):
    value = _read(name)
    return int(value) if value.isascii() and value.isdigit() and len(value) <= 18 else 0


def detect():
    """Return only public chip family, installed GiB (0 if unavailable) and nominal bandwidth."""
    chip, ram, bandwidth = "unknown", 0, None
    if sys.platform == "darwin":
        ram = _integer("hw.memsize") // (1 << 30)
        brand = _read("machdep.cpu.brand_string")
        if brand.startswith("Apple ") and brand[6:] in BANDWIDTH_GBS:
            chip = brand[6:]
            bandwidth = BANDWIDTH_GBS[chip]
            if isinstance(bandwidth, dict):
                bandwidth = bandwidth.get(_integer("hw.physicalcpu"))
    return {"chip": chip, "ram_gib": ram, "bandwidth_gbs": bandwidth}


def startup_memory(ram, *, record=False):
    """Last 20 successful interactive GSQ starts. Never feed these into a shareable report."""
    import json
    import math
    import os
    from pathlib import Path
    from statistics import median
    from tempfile import NamedTemporaryFile

    if os.environ.get("LOWMEMINFER_PROFILE") == "0":
        return None
    home = Path(os.environ.get("LOWMEMINFER_HOME") or Path.home() / ".lowmeminfer")
    path = home / "profiles" / "startup-memory.json"
    try:
        total = round(ram["total_gb"], 1)
        if not math.isfinite(total) or total <= 0:
            return None
        values = []
        if path.is_file() and path.stat().st_size <= 1024:
            with path.open() as f:
                data = json.loads(f.read(1025))
            if isinstance(data, dict) and data.get("total") == total and isinstance(data.get("available"), list):
                values = [v for v in data["available"] if type(v) in (float, int) and 0 < v <= total][-20:]
        if record:
            current = round(ram["avail_gb"], 1)
            if not 0 < current <= total:
                return None
            values = values[-19:] + [current]
            path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
                json.dump(dict(total=total, available=values), tmp)
            os.replace(tmp.name, path)
        if values:
            return dict(samples=len(values), median_gb=round(median(values), 1), max_gb=max(values))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return None
