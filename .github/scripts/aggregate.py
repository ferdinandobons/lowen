"""Rebuild a review artifact from current issue bodies. Never emit raw issue data."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lowmeminfer.community import validate

GROUP = ("engine", "model", "chip", "ram_gib", "cache_gb", "context", "tokens")
METRICS = ("available_gb", "decode_tps", "ttft_s", "peak_mlx_gb", "swapout_mb")


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def parse(body):
    if not isinstance(body, str) or len(body) > 4096:
        raise ValueError("Missing or oversized benchmark")
    match = re.fullmatch(r"\s*```json[ \t]*\r?\n(.+?)\r?\n```\s*", body, re.DOTALL)
    if not match:
        raise ValueError("Expected one fenced JSON block")
    return validate(json.loads(match[1], object_pairs_hook=unique_keys))


def aggregate(issues):
    seen = set()
    counts = Counter(accepted=0, duplicates=0, invalid=0, flagged=0)
    groups = defaultdict(list)
    for issue in issues:
        if "pull_request" in issue or not (issue.get("title") or "").startswith("[Benchmark] "):
            continue
        try:
            row = parse(issue.get("body"))
        except (ValueError, RecursionError):
            counts["invalid"] += 1
            continue
        signature = tuple(sorted(row.items()))
        if signature in seen:
            counts["duplicates"] += 1
            continue
        seen.add(signature)
        groups[tuple(row[k] for k in GROUP)].append(row)

    candidates = []
    for key, rows in sorted(groups.items()):
        # Screening heuristics, never hardware limits. Withhold anomalies from medians.
        center = median(row["decode_tps"] for row in rows)
        accepted = []
        for row in rows:
            gb = row["ram_gib"] * 2**30 / 1e9
            if (row["chip"] == "unknown" or row["peak_mlx_gb"] <= 0 or row["peak_mlx_gb"] > gb
                    or (row["swapout_mb"] or 0) >= 256
                    or row["available_gb"] == 0 or row["ttft_s"] == 0
                    or (len(rows) >= 3 and not center / 3 <= row["decode_tps"] <= center * 3)):
                counts["flagged"] += 1
            else:
                accepted.append(row)
        counts["accepted"] += len(accepted)
        if not accepted:
            continue
        summary = dict(zip(GROUP, key))
        summary["samples"] = len(accepted)
        summary["flagged"] = len(rows) - len(accepted)
        summary["medians"] = {}
        for metric in METRICS:
            values = [r[metric] for r in accepted if r[metric] is not None]
            summary["medians"][metric] = median(values) if values else None
        summary["swap_samples"] = sum(r["swapout_mb"] is not None for r in accepted)
        candidates.append(summary)
    return {"schema": 1, "review_required": True, "counts": dict(counts), "groups": candidates}


if __name__ == "__main__":
    result = aggregate(json.loads(line) for line in sys.stdin)
    print(json.dumps(result, indent=2, allow_nan=False))
