"""Opt-in Mac experiments on the existing GGUF weights, with no change to default inference."""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from lowen import gguf_kernels as kernels


def weighted_group(experts, weights, x):
    """Return separate BF16 terms. The caller adds them in the original router order."""
    if len(experts) != len(weights) or not 1 <= len(experts) <= 8 or x.ndim != 2 or x.shape[0] != 1:
        raise ValueError("Invalid single-token expert group")
    if len(experts) == 1:
        return weights[0] * experts[0](x)
    parts = experts[0].p
    if any(expert.p is not parts for expert in experts):
        raise ValueError("Expected expert buffers from a single layer")
    h = kernels.matvec_group(parts["gate"]["kind"], [e.g for e in experts], x, parts["gate"]["out"])
    u = kernels.matvec_group(parts["up"]["kind"], [e.u for e in experts], x, parts["up"]["out"])
    y = kernels.matvec_group(parts["down"]["kind"], [e.d for e in experts], nn.silu(h) * u,
                             parts["down"]["out"]).astype(x.dtype)
    return mx.array(weights, dtype=x.dtype)[:, None] * y


def decode_groups(eng, order, ready, need, exact, weights, x, shared):
    """Fetch ready experts immediately, join all other reads before binding their views."""
    late = [key for key in order if key not in eng.cache]
    terms = {}
    pending = None
    try:
        if eng.early_shared and shared is not None and not ready and late:
            mx.async_eval(shared)
            eng.stats["early_shared_calls"] += 1
        for group in (ready, late):
            if not group:
                continue
            experts = [eng.get(key, need, key in exact) for key in group]
            y = weighted_group(experts, [weights[key[1]] for key in group], x)
            if group is ready and late:
                pending = y
                if eng.early_shared and shared is not None:
                    mx.async_eval(shared, y)
                    eng.stats["early_shared_calls"] += 1
                else:
                    mx.async_eval(y)
            for j, key in enumerate(group):
                terms[key] = y[j:j+1]
            eng.stats["group_projections"] += 3
        out = shared
        for key in order:
            out = terms[key] if out is None else out + terms[key]
        eng.stats["group_mixed"] += int(bool(ready and late))
        eng.stats["group_layers"] += 1
        return out
    except BaseException:
        # A failed late read must never let a reset recycle the early GPU inputs.
        if pending is not None:
            mx.eval(pending)
        raise


@lru_cache(maxsize=2)
def _ordered_kernel(width):
    if width not in (8, 16):
        raise ValueError("Expected windows of eight or sixteen experts")
    names = [f"term{j}" for j in range(width)]
    source = f"""
        uint col = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint dim = prev_shape[1];
        uint dest = row * dim + col;
        T value = prev[dest];
        const device int* maprow = offsets + row * {width};
    """
    for j in range(width):
        source += f"""
        if (maprow[{j}] >= 0) {{
            value = T(float(value) + float(term{j}[uint(maprow[{j}]) * dim + col]));
        }}
        """
    return mx.fast.metal_kernel(name=f"ordered_terms_{width}", input_names=["prev", "offsets", *names],
                                output_names=["result"], source=source + "result[dest] = value;")


def ordered_sum(acc, by, get_term, width):
    """Accumulate pre-weighted BF16 contributions in first-appearance order.

    Each row chooses a given expert at most once (top-k without replacement).
    A missing row skips the add, including for the final partial window.
    """
    kernel = _ordered_kernel(width)
    if acc.ndim != 2 or acc.dtype != mx.bfloat16:
        raise ValueError("Ordered accumulation requires a BF16 matrix")
    tokens, dim = acc.shape
    order = list(by)
    for start in range(0, len(order), width):
        offsets = np.full((tokens, width), -1, dtype=np.int32)
        terms = []
        for j, e in enumerate(order[start:start + width]):
            rows = by[e][0]
            term = get_term(e)
            if term.shape != (len(rows), dim) or term.dtype != acc.dtype:
                raise ValueError("Invalid expert contribution")
            offsets[rows, j] = np.arange(len(rows), dtype=np.int32)
            terms.append(term)
        terms += [terms[0]] * (width - len(terms))
        acc = kernel(inputs=[acc, mx.array(offsets), *terms], template=[("T", acc.dtype)],
                     grid=(dim, tokens, 1), threadgroup=(min(256, dim), 1, 1),
                     output_shapes=[acc.shape], output_dtypes=[acc.dtype])[0]
    return acc
