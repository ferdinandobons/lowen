"""Lossless packing and single-buffer reads for dense GGUF weights."""
import os
import numpy as np


def pack5(q):
    rows, cols = q.shape
    if cols % 32 or q.dtype != np.uint8:
        raise ValueError("Expected uint8 rows of complete 32-value groups")
    out = np.empty((rows, cols // 8, 5), dtype=np.uint8)
    for start in range(0, rows, 256):
        block = q[start:start+256].reshape(min(rows - start, 256), cols // 8, 8)
        a, b, c, d, e, f, g, h = np.moveaxis(block, 2, 0)
        dst = out[start:start+256]
        dst[..., 0] = a | (b << 5)
        dst[..., 1] = (b >> 3) | (c << 2) | (d << 7)
        dst[..., 2] = (d >> 1) | (e << 4)
        dst[..., 3] = (e >> 4) | (f << 1) | (g << 6)
        dst[..., 4] = (g >> 2) | (h << 3)
    return out.reshape(rows, cols // 8 * 5).view(np.uint32)


def fill(fd, name, offset, target):
    view = memoryview(target)
    pos = 0
    while pos < len(view):
        count = os.preadv(fd, [view[pos:]], offset + pos)
        if count <= 0:
            raise IOError(f"{name}: short read at {offset + pos}")
        pos += count
    if not target.any():
        raise IOError(f"{name}: {len(view)} zero bytes at {offset} (not downloaded?)")


def direct(src):
    from lowen.fast_mlx import ZSlot
    from lowen import gguf_kernels as gk
    name = "output.weight"
    off, n, kind, shape = src.t[name]
    if (kind != "Q6_K" or len(shape) != 2 or min(shape) <= 0 or shape[0] % gk.QK_K
            or n != shape[0] // gk.QK_K * shape[1] * gk.BLOCK_BYTES[kind]):
        raise ValueError("Unexpected output tensor layout")
    slot = ZSlot(n)
    fill(src.fd, name, off, slot.v)
    src.used.add(name)
    return slot.a[slot.off:slot.off+n]
