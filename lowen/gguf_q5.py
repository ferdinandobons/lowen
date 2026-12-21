"""Bit-exact Q5_K to compact QLinear conversion on Metal at load time."""
from functools import lru_cache

import mlx.core as mx
import numpy as np


# A 176-byte GGUF block supplies eight consecutive 32-weight MLX groups.
# One thread writes one group. Four lanes of a word first hold one code
# each. Close the three-bit gaps in pairs and then join the two pairs.
# All operations are integer, even on the two original FP16 multipliers.
_SOURCE = """
    uint i = thread_position_in_grid.x;
    uint block = i >> 3;
    uint group = i & 7u;
    const device uint* b = raw + 44u * block;
    if (group == 0) {
        ds[block] = ushort(b[0]);
        dmins[block] = ushort(b[0] >> 16);
    }
    uint shift = (group & 3u) * 8u;
    uint s = b[1] >> shift, m = b[2] >> shift, sm = b[3] >> shift;
    scales[i] = uchar(group < 4 ? s & 63u : (sm & 15u) | ((s >> 2) & 48u));
    mins[i] = uchar(group < 4 ? m & 63u : ((sm >> 4) & 15u) | ((m >> 2) & 48u));

    uint c[8];
    for (uint j = 0; j < 8; ++j) {
        uint lo = b[12 + 8 * (group >> 1) + j] >> (4 * (group & 1u));
        uint hi = b[4 + j] >> group;
        uint lanes = (lo & 0x0f0f0f0fu) | ((hi & 0x01010101u) << 4);
        uint pairs = (lanes & 0x001f001fu) | ((lanes >> 3) & 0x03e003e0u);
        c[j] = (pairs & 1023u) | ((pairs >> 16) << 10);
    }
    // Eight 20-bit fields, stored without padding in five little-endian words.
    words[5*i    ] = c[0]       | (c[1] << 20);
    words[5*i + 1] = c[1] >> 12 | (c[2] << 8) | (c[3] << 28);
    words[5*i + 2] = c[3] >> 4  | (c[4] << 16);
    words[5*i + 3] = c[4] >> 16 | (c[5] << 4) | (c[6] << 24);
    words[5*i + 4] = c[6] >> 8  | (c[7] << 12);
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name="compact_q5_k", input_names=["raw"],
                                output_names=["words", "ds", "dmins", "scales", "mins"],
                                source=_SOURCE)


def compact(raw):
    """Return MLX packed words and unrounded metadata. Release the input before the next matrix."""
    if raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size or raw.shape[1] % 176:
        raise ValueError("Invalid Q5_K row layout")
    rows, stride = raw.shape
    blocks = stride // 176
    if rows * blocks * 44 >= 2**32:
        raise ValueError("Q5_K source exceeds Metal index range")
    buf = np.require(np.ascontiguousarray(raw).view(np.uint32), requirements=["A"])
    base = (rows, blocks)
    groups = (*base, 8)
    n = rows * blocks * 8
    words, d, dmin, sc, m = _kernel()(
        inputs=[mx.array(buf)], grid=(n, 1, 1), threadgroup=(min(256, n), 1, 1),
        output_shapes=[(rows, blocks * 40), base, base, groups, groups],
        output_dtypes=[mx.uint32, mx.uint16, mx.uint16, mx.uint8, mx.uint8])
    result = words, d.view(mx.float16), dmin.view(mx.float16), sc, m
    mx.eval(*result)
    return result
