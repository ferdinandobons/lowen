"""Three-axis positions (time, row, column) for prompts with images, for lowen/mlx_qwen4.py.

As transformers' qwen4_moe (get_rope_index, Qwen4MoeTextRotaryEmbedding, Qwen4MoeTextQSAIndexer): a text token has the
same number on the three axes; an image token has the image's start, plus its row, plus its column; the text goes on
at the largest number + 1. Each rotary frequency follows one axis (interleaved: t h w t h w ...).

The positions of the whole prompt are kept by the caller and given at each call; the cache's offset says where the
call is in them. So nothing has to be stored in the cache, and a cache cut back (trim, restore) stays right: the QSA
selector finds the position of a block's first token even when that token was read by an earlier call.

    pos = image_positions(ids, [(1, 46, 62)], image_token_id)            # grids in patches, as image_grid_thw
    h = merge_image_embeddings(model.model.embed_tokens(mx.array([ids])), ids, vectors, image_token_id)
    model(mx.array([ids[a:b]]), cache=cache, input_embeddings=h[:, a:b], positions=pos)     # each chunk
    model(mx.array([[tok]]), cache=cache, positions=pos)                 # then each generated token

Without an image none of this is called: mlx_qwen4 keeps its one-number path.
"""
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass(frozen=True)
class ImagePositions:
    table: np.ndarray  # int [3, prompt tokens]: time, row, column
    delta: int  # a token at index i after the prompt has position i + delta on the three axes
    is_image: np.ndarray  # bool [prompt tokens]
    image_token_id: int

    def slice(self, start, stop):
        """int64 [3, stop - start]: the positions of the tokens start..stop - 1. Negative indices (the padding rows
        of the selector's first windows, never used) get 0."""
        i = np.arange(start, stop)
        n = self.table.shape[1]
        inside = (i >= 0) & (i < n)
        out = np.tile(np.where(i < 0, 0, i + self.delta), (3, 1)).astype(np.int64)
        out[:, inside] = self.table[:, i[inside]]
        return out

    def check(self, ids, offset, embedded):
        """Refuse a call whose image tokens are not where this prompt has them, or come without their vectors: the
        model would answer all the same, on a badly read image."""
        found = np.array(ids) == self.image_token_id
        if found.shape[0] != 1:
            raise ValueError("image positions: one sequence at a time")
        want = np.zeros(found.shape[1], bool)
        part = self.is_image[offset:offset + len(want)]
        want[:len(part)] = part
        if not np.array_equal(found[0], want):
            raise ValueError(f"image tokens at {offset}..{offset + len(want)} do not match the prompt's positions")
        if want.any() and not embedded:
            raise ValueError("image tokens without input_embeddings")

    def rotary(self, args, start, stop):
        return Rotary(self.slice(start, stop), start, args.head_dim, args.partial_rotary_factor, args.rope_theta,
                      args.rope_parameters.get("mrope_section", (11, 11, 10)))


def image_positions(ids, grids, image_token_id, merge=2):
    """ids: the prompt's tokens, <|image_pad|> repeated once per image token; grids: (t, h, w) of each image in
    patches, in order (image_grid_thw); merge: patches per token side -> ImagePositions."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    is_image, n = ids == image_token_id, len(ids)
    table, grids = np.empty((3, n), np.int64), [tuple(int(x) for x in g) for g in grids]
    i = pos = 0
    for t, h, w in grids:
        if min(t, h, w) < 1 or h % merge or w % merge:
            raise ValueError(f"image grid {(t, h, w)}: sides must be positive multiples of {merge}")
        rest = np.flatnonzero(is_image[i:])
        start = i + int(rest[0]) if len(rest) else n
        table[:, i:start] = np.arange(pos, pos + start - i)
        pos += start - i
        h, w = h // merge, w // merge
        i = start + t * h * w
        if i > n or not is_image[start:i].all():
            raise ValueError(f"image grid {(t, h * merge, w * merge)}: {t * h * w} image tokens expected at {start}")
        table[:, start:i] = np.indices((t, h, w)).reshape(3, -1) + pos
        pos += max(t, h, w)
    if is_image[i:].any():
        raise ValueError(f"image tokens from {i} on without an image grid")
    table[:, i:] = np.arange(pos, pos + n - i)
    return ImagePositions(table, pos - i, is_image, int(image_token_id))


def merge_image_embeddings(embeddings, ids, vectors, image_token_id):
    """embeddings [1, T, d] of ids, with the image vectors [image tokens, d] (all the images, in order) in place of
    those of <|image_pad|>; in the dtype of embeddings."""
    ids = np.asarray(ids).reshape(-1)
    at = np.flatnonzero(ids == image_token_id)
    if embeddings.shape[:2] != (1, len(ids)) or tuple(vectors.shape) != (len(at), embeddings.shape[-1]):
        raise ValueError(f"embeddings {embeddings.shape} and image vectors {vectors.shape} do not fit {len(ids)} tokens "
                         f"with {len(at)} image tokens")
    if not len(at):
        return embeddings
    out = mx.array(embeddings)  # a copy: the assignment below must not reach the caller's array
    out[:, mx.array(at)] = vectors.astype(embeddings.dtype)
    return out


class Rotary:
    """The rotations of the tokens start..stop - 1, shared by the attention layers of one call."""

    def __init__(self, positions, start, head_dim, partial_rotary_factor, theta, section):
        half = int(head_dim * partial_rotary_factor) // 2
        axis = np.zeros(half, np.int64)  # the axis each frequency follows
        for a in (1, 2):
            axis[a:section[a] * 3:3] = a
        # The positions are already on the host. A rounded reciprocal can lose
        # precision when multiplied by a long offset. Round only the final angles.
        inv_freq = theta ** (-np.arange(half, dtype=np.float64) / half)
        angles = mx.array((positions[axis].T * inv_freq).astype(np.float32))
        self.start, self.stop = start, start + positions.shape[1]
        self.cos, self.sin = mx.cos(angles), mx.sin(angles)

    def __call__(self, x, first, step=1):
        """x [..., T, d], its rows at the tokens first, first + step, ...: nn.RoPE's layout (the first rotary
        dimensions, halves paired), computed in fp32, in x's dtype."""
        T = x.shape[-2]
        if first < self.start or first + (T - 1) * step >= self.stop:
            raise ValueError(f"tokens {first}..{first + (T - 1) * step} outside {self.start}..{self.stop - 1}")
        rows = slice(first - self.start, first - self.start + (T - 1) * step + 1, step)
        cos, sin = self.cos[rows], self.sin[rows]
        half = cos.shape[-1]
        a, b = x[..., :half].astype(mx.float32), x[..., half:2 * half].astype(mx.float32)
        return mx.concatenate([(a * cos - b * sin).astype(x.dtype), (b * cos + a * sin).astype(x.dtype),
                               x[..., 2 * half:]], axis=-1)
