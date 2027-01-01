"""The eyes of Qwen4-35B-A3B in MLX: image file -> preparation -> 27-layer vision tower and merger -> one 2048-wide
vector per image token. Independent of the text model: nothing here loads or changes it.

`read_image(source, mmproj)` is the whole path: the weights (0.9 GB, the GGUF `mmproj` file) are read from the disk layer
by layer, each released before the next. The numbers follow transformers' Qwen4MoeVisionModel and Qwen2VLImageProcessor (compared in
tests/test_vision.py).

- Size: both sides rounded to multiples of 32, 64 to `max_tokens` tokens of 32 x 32 pixels, bicubic.
- Patches of 16 x 16 in merge order: the 4 patches of a token are consecutive (top left, top right, bottom left,
  bottom right), tokens in reading order. Each patch is [3 channels, 16, 16], RGB, values in [-1, 1].
- A still image is the same frame twice for the reference's Conv3d (2 frames): here the two halves of its kernel are
  summed once, and a patch has 768 values instead of 1536.
- The weights stay as the file has them (BF16 matrices, F32 vectors); the computation is in float32, each matrix being
  widened for its own call.
"""
import io
import math
import mmap
import os
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

PATCH, MERGE = 16, 2
SIDE = PATCH * MERGE  # pixels per token side
MIN_TOKENS, MAX_TOKENS, MODEL_MAX_TOKENS = 64, 2048, 16384  # the model's own limits are 64 and 16384
MIN_CAP = 128  # raising a small image to 64 tokens rounds up: it can give a few more than 64
STEP = 2048  # patches per evaluation of the wide (4304) layer
CACHE = 50_000_000  # freed buffers MLX may keep during a reading: 0.2 GB would add 0.15 GB to the peak, none costs time
MAX_RATIO = 200  # the reference's limit
MAX_SOURCE_PIXELS = 89_000_000  # before decoding (3 bytes per pixel in memory)


class ImageRefused(ValueError):
    """The image cannot be read or cannot be shown to the model; the message says why."""


class ImageTooLarge(ImageRefused):
    """Too many pixels."""


@dataclass(frozen=True)
class ImageTokens:
    embeddings: mx.array  # [tokens, model width], float32, evaluated
    grid: tuple           # (1, rows, columns) in patches, as the reference's image_grid_thw; tokens = rows * columns / 4

    @property
    def tokens(self):
        return self.embeddings.shape[0]


# ---- preparation ----

def _check_cap(max_tokens):
    if not MIN_CAP <= max_tokens <= MODEL_MAX_TOKENS:
        raise ValueError(f"max_tokens must be between {MIN_CAP} and {MODEL_MAX_TOKENS}, got {max_tokens}")


def target_size(height, width, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS):
    """(height, width) after resizing, as the reference's smart_resize; never more than max_tokens tokens. min_tokens
    over 64 (not the reference's): a smaller image is enlarged to at least that, or to what the cap allows."""
    _check_cap(max_tokens)
    if min(height, width) < 1 or max(height, width) > MAX_RATIO * min(height, width):
        raise ImageRefused(f"Image proportions too extreme: {width} x {height} (limit {MAX_RATIO}:1)")
    low, high = min_tokens * SIDE**2, max_tokens * SIDE**2
    h, w = round(height / SIDE) * SIDE, round(width / SIDE) * SIDE
    if h * w > high:
        beta = math.sqrt(height * width / high)
        h = max(SIDE, math.floor(height / beta / SIDE) * SIDE)
        w = max(SIDE, math.floor(width / beta / SIDE) * SIDE)
    elif h * w < low:
        beta = math.sqrt(low / (height * width))
        h, w = math.ceil(height * beta / SIDE) * SIDE, math.ceil(width * beta / SIDE) * SIDE
        if h * w > high and min_tokens > MIN_TOKENS:
            h, w = (max(SIDE, math.floor(x * beta / SIDE) * SIDE) for x in (height, width))
    if h * w > high:  # a long strip is at least one token thick; the reference lets it exceed the cap
        raise ImageRefused(f"Image too elongated for {max_tokens} tokens: {width} x {height}")
    return h, w


def _rgb(im):
    """Upright RGB image; transparency over white, as the reference."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I"):  # 16-bit grey: Pillow's own conversion would clip it to white
        im = Image.fromarray((np.asarray(im).astype(np.uint32) >> 8).astype(np.uint8))
    if "A" in im.getbands() or im.info.get("transparency") is not None:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return im.convert("RGB")


def prepare(source, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS, max_pixels=None):
    """A JPEG or PNG (path or bytes) -> (float32 patches [rows * columns, 768] in merge order, grid (1, rows, columns))."""
    from PIL import Image
    _check_cap(max_tokens)
    data = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else None
    if data is None:
        with open(source, "rb") as f:
            data = f.read()
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as im:
            if im.width * im.height > (max_pixels or MAX_SOURCE_PIXELS):
                raise ImageTooLarge(f"Image too large: {im.width} x {im.height} pixels")
            target_size(im.height, im.width, max_tokens, min_tokens)  # refuse before decoding
            im = _rgb(im)
    except (ImageRefused, MemoryError):
        raise
    except Image.UnidentifiedImageError:
        raise ImageRefused("Not a readable JPEG or PNG image") from None
    except Image.DecompressionBombError:
        raise ImageTooLarge("Image too large: more than 178 million pixels") from None
    except Exception as e:  # Pillow's decoders raise OSError, SyntaxError, struct.error...
        raise ImageRefused(f"Damaged image: {e}") from e
    h, w = target_size(im.height, im.width, max_tokens, min_tokens)
    # Columns first, then rows, in two calls: 8-bit rounding and clipping happen between the two, and the reference
    # (torchvision) works in that order. Pillow 13 in one call gives up to 16 levels of difference on sharp text.
    im = im.resize((w, im.height), Image.Resampling.BICUBIC).resize((w, h), Image.Resampling.BICUBIC)
    x = np.asarray(im, np.float32) / 127.5 - 1.0
    x = x.reshape(h // SIDE, MERGE, PATCH, w // SIDE, MERGE, PATCH, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return np.ascontiguousarray(x).reshape(-1, 3 * PATCH * PATCH), (1, h // PATCH, w // PATCH)


# ---- positions ----

def _merge_order(rows, cols):
    """Row and column of each patch, in merge order."""
    r, c = np.indices((rows, cols))
    return tuple(a.reshape(rows // MERGE, MERGE, cols // MERGE, MERGE).transpose(0, 2, 1, 3).reshape(-1)
                 for a in (r, c))


def _axis_taps(index, size, side):
    """Two neighbours and their weights on a learned axis of `side` points, corners aligned."""
    src = index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
    lo = np.floor(src).astype(np.int64)
    frac = src - lo
    return np.stack([lo, np.minimum(lo + 1, side - 1)], 1), np.stack([1 - frac, frac], 1)


# ---- the tower ----

def _norm(x, p, eps):
    return mx.fast.layer_norm(x, p[0], p[1], eps)


def _linear(x, p):
    return mx.addmm(p[1], x, p[0].astype(mx.float32).T)


class EyesFile:
    """A qwen3vl_merger `mmproj` GGUF: header and shapes checked here, without loading a weight; then each tensor on
    request. Raises ValueError or OSError."""

    def __init__(self, path):
        import gguf
        r = gguf.GGUFReader(os.fspath(path))

        def meta(key, default=None):
            f = r.fields.get("clip." + key)
            return default if f is None else f.contents()
        if (kind := meta("projector_type")) != "qwen3vl_merger":
            raise ValueError(f"Unsupported vision file: projector {kind!r}, expected 'qwen3vl_merger'")
        tensors = {t.name: t for t in r.tensors}
        if any("deepstack" in n for n in tensors) or any(meta("vision.is_deepstack_layers", ())):
            raise ValueError("Unsupported vision file: deepstack layers")
        for key, want in (("vision.patch_size", PATCH), ("vision.spatial_merge_size", MERGE)):
            if meta(key) != want:
                raise ValueError(f"Unsupported vision file: {key} = {meta(key)}, expected {want}")
        for key in ("vision.image_mean", "vision.image_std"):
            if list(meta(key) or ()) != [0.5] * 3:
                raise ValueError(f"Unsupported vision file: {key} = {meta(key)}")
        self.dim, self.heads = meta("vision.embedding_length"), meta("vision.attention.head_count")
        self.out_dim, self.eps = meta("vision.projection_dim"), meta("vision.attention.layer_norm_epsilon")
        self.depth, hidden = meta("vision.block_count"), meta("vision.feed_forward_length")
        d, d4 = self.dim, self.dim * MERGE**2
        self.layer = {"ln1": (d,), "ln2": (d,), "attn_qkv": (3 * d, d), "attn_out": (d, d), "ffn_up": (hidden, d),
                      "ffn_down": (d, hidden)}
        pairs = {"v.post_ln": (d,), "mm.0": (d4, d4), "mm.2": (self.out_dim, d4)}
        pairs |= {f"v.blk.{i}.{n}": s for i in range(self.depth) for n, s in self.layer.items()}
        pos = tensors.get("v.position_embd.weight")
        self.side = 0 if pos is None else math.isqrt(int(pos.shape[1]))
        want = {"v.patch_embd.weight": (d, 3, PATCH, PATCH), "v.patch_embd.weight.1": (d, 3, PATCH, PATCH),
                "v.patch_embd.bias": (d,), "v.position_embd.weight": (self.side**2, d)}
        for name, s in pairs.items():
            want |= {name + ".weight": s, name + ".bias": s[:1]}
        self.where = {}
        for name, shape in want.items():
            t = tensors.get(name)
            if t is None:
                raise ValueError(f"Incomplete vision file: {name} is missing")
            got, kind = tuple(int(x) for x in reversed(t.shape)), t.tensor_type.name
            if kind not in ("F32", "BF16") or got != shape:
                raise ValueError(f"Unexpected tensor {name}: {kind} {got}, expected {shape}")
            self.where[name] = kind, shape, int(t.data_offset), int(t.n_bytes)
        self.fd = os.open(path, os.O_RDONLY)  # pread: the reader's memory map would keep the pages of the whole file

    def get(self, name):
        kind, shape, offset, n = self.where[name]
        # An anonymous map, not bytes: large freed blocks stay in the Mac allocator (as in gguf_dense).
        raw = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE)
        if os.preadv(self.fd, [raw], offset) != n:
            raise ValueError(f"Truncated vision file: {name}")
        if kind == "F32":
            return mx.array(np.frombuffer(raw, np.float32).reshape(shape))
        return mx.array(np.frombuffer(raw, np.uint16).reshape(shape)).view(mx.bfloat16)

    def pair(self, name):
        return self.get(name + ".weight"), self.get(name + ".bias")

    def block(self, i):
        return {n: self.pair(f"v.blk.{i}.{n}") for n in self.layer}

    def close(self):
        os.close(self.fd)


class VisionEncoder:
    """The tower of a qwen3vl_merger `mmproj` GGUF. keep: its weights stay in memory until the object is dropped. Else
    each layer is read from the file when its turn comes and released after it: the same numbers to the bit, with
    0.03 GB of weights at a time in place of 0.9; close() it."""

    def __init__(self, path, keep=True):
        f = self.file = EyesFile(path)
        try:
            self.dim, self.heads, self.out_dim, self.eps, self.side = f.dim, f.heads, f.out_dim, f.eps, f.side
            self.patch = ((f.get("v.patch_embd.weight") + f.get("v.patch_embd.weight.1")).reshape(f.dim, -1),
                          f.get("v.patch_embd.bias"))
            self.pos = f.get("v.position_embd.weight")
            mx.eval(self.patch)
            self.blocks = [f.block(i) for i in range(f.depth)] if keep else None
            self.merger = self._merger() if keep else None
        except BaseException:
            f.close()
            raise
        if keep:
            f.close()

    def _merger(self):
        return [self.file.pair(n) for n in ("v.post_ln", "mm.0", "mm.2")]

    def close(self):
        if self.blocks is None:
            self.file.close()

    def _positions(self, rows, cols):
        """Learned positions [N, dim] and the rotary cos, sin [N, head dim]."""
        r, c = _merge_order(rows, cols)
        (ri, rw), (ci, cw) = _axis_taps(r, rows, self.side), _axis_taps(c, cols, self.side)
        idx = (ri[:, :, None] * self.side + ci[:, None, :]).reshape(-1, 4)
        wts = (rw[:, :, None] * cw[:, None, :]).reshape(-1, 4, 1).astype(np.float32)
        learned = (self.pos[mx.array(idx)] * mx.array(wts)).sum(1)
        half = self.dim // self.heads // 2
        freq = 1.0 / 10000.0 ** (np.arange(0, half, 2, dtype=np.float32) / half)
        a = np.concatenate([r[:, None] * freq, c[:, None] * freq], 1)
        a = np.concatenate([a, a], 1)
        return learned, mx.array(np.cos(a).astype(np.float32)), mx.array(np.sin(a).astype(np.float32))

    def _attention(self, x, b, cos, sin):
        n, d = x.shape
        w, bias = b["attn_qkv"]

        def project(i):  # q, k, v one after the other: together their temporaries take 0.5 GB for 2048 tokens
            t = _linear(x, (w[i * d:(i + 1) * d], bias[i * d:(i + 1) * d])).reshape(n, self.heads, -1).transpose(1, 0, 2)
            if i < 2:
                lo, hi = mx.split(t, 2, axis=-1)
                t = t * cos + mx.concatenate([-hi, lo], axis=-1) * sin
            mx.eval(t)
            return t[None]
        q, k, v = project(0), project(1), project(2)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        return _linear(y[0].transpose(1, 0, 2).reshape(n, d), b["attn_out"])

    def __call__(self, patches, grid):
        """Patches and grid of `prepare` -> float32 [rows * columns / 4, model width], evaluated."""
        t, rows, cols = grid
        if t != 1 or rows % MERGE or cols % MERGE or tuple(patches.shape) != (rows * cols, self.patch[0].shape[1]):
            raise ValueError(f"Patches {tuple(patches.shape)} do not match the grid {tuple(grid)}")
        learned, cos, sin = self._positions(rows, cols)
        x = _linear(mx.array(patches), self.patch) + learned
        for i in range(self.file.depth):  # evaluated in small steps: the temporaries of one are freed before the next
            b = self.file.block(i) if self.blocks is None else self.blocks[i]
            h = _norm(x, b["ln1"], self.eps)
            mx.eval(h)
            x = x + self._attention(h, b, cos, sin)
            mx.eval(x)
            parts = []
            for part in mx.split(x, range(STEP, x.shape[0], STEP)) if x.shape[0] > STEP else [x]:
                h = _linear(_norm(part, b["ln2"], self.eps), b["ffn_up"])
                parts.append(part + _linear(nn.gelu_approx(h), b["ffn_down"]))
                mx.eval(parts[-1])
            x = mx.concatenate(parts)
            mx.eval(x)
            del b, h, part, parts
        post, fc1, fc2 = self.merger or self._merger()
        x = _linear(_norm(x, post, self.eps).reshape(-1, self.dim * MERGE**2), fc1)
        x = _linear(nn.gelu(x), fc2)
        mx.eval(x)
        return x


def encode(patches, grid, mmproj):
    """Patches and grid of `prepare` -> the image's vectors. The eyes are read layer by layer, nothing of them stays."""
    limit, encoder = mx.set_cache_limit(CACHE), None
    try:
        encoder = VisionEncoder(mmproj, keep=False)
        return encoder(patches, grid)
    finally:
        if encoder is not None:
            encoder.close()
        mx.set_cache_limit(limit)
        del encoder
        mx.synchronize()  # the last buffers are returned when the GPU has finished with them
        mx.clear_cache()


def read_image(source, mmproj, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS):
    """A JPEG or PNG (path or bytes) -> ImageTokens."""
    patches, grid = prepare(source, max_tokens, min_tokens)
    return ImageTokens(encode(patches, grid, mmproj), grid)
