"""What was already read, when there are images: an identity for each image, and where it is compared.

Two images of the same size have the same tokens, so tokens cannot tell what an engine's state holds. A prompt with
images is therefore compared by its *keys*, one per token:

    an image token            (fingerprint of the image, index in the image)
    a text token before it    ("with image", token)
    any token after it        the token itself

A key of the first two kinds is a tuple: never equal to a token, and no model call accepts it. Session.fed, the
checkpoints and the conversations set aside hold keys. So a place that still compared plain tokens would find a
difference and read the prompt again; it could not take one image for another. The text before the first image has its
own keys because it is read by the three-axis path (vision_positions), equal to the text path only to rounding: a
text request shares nothing with an image request, and its logits do not depend on what images came before.

The fingerprint is a SHA-256 of what the text model is given: the image's vectors, bit by bit, and its grid. Whatever
changes them (the picture, the token cap, the eyes' file, their code) changes it, and no caller can get it wrong.

The engine checks for itself (Read, on the attention cache): it notes the keys of all it reads, and refuses a prompt
whose keys are not those of the state it would continue. A mistake in the session is an error, not a wrong answer.

On disk: nothing. A request with an image neither loads nor saves a prompt state (Session._stream); after a restart the
image is read again. Saved text states are not concerned: same keys, same files as before.

LOWEN_IMAGE_REUSE=0 (or eng.image_reuse = False): nothing is reused nor kept with an image.
"""
import hashlib
import os
from collections import OrderedDict
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

KEEP_TOKENS = 4096  # image vectors kept by Eyes: 34 MB at 2048 float32 a token, two images at the default cap


# ------------------------------------------------------------------------------------------------- the identity ----
def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        p = p if isinstance(p, (bytes, memoryview)) else repr(p).encode()
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.hexdigest()


def _bytes(a):
    a = np.ascontiguousarray(a)
    return memoryview(a.reshape(-1).view(np.uint8))


def fingerprint(vectors, grid):
    """vectors [tokens, width] of one image as the text model receives them; grid (t, h, w) in patches."""
    return _sha(tuple(int(x) for x in grid), tuple(vectors.shape), _bytes(np.array(vectors.astype(mx.float32))))


def prompt_keys(ids, is_image, grids, vectors, merge=2):
    """The keys of a prompt with images (module's docstring)."""
    keys, at, first = list(ids), np.flatnonzero(is_image), 0
    for i in range(int(at[0])):
        keys[i] = ("with image", ids[i])
    for t, h, w in grids:
        n = t * h * w // merge ** 2
        mark = fingerprint(vectors[first:first + n], (t, h, w))
        for k, i in enumerate(at[first:first + n]):
            keys[i] = (mark, k)
        first += n
    return tuple(keys)


# ------------------------------------------------------------------------------------------- the engine's own check ----
class Read:
    """The keys of all the tokens in a state that holds an image; on its first attention cache (attn.image_read), so it
    follows the state when it is set aside. It holds no vectors."""

    def __init__(self):
        self.keys = []
        self.prompt = None  # the keys (the object) of the prompt it was last checked against


def check(attn, image):
    """This image prompt may continue the state in attn, or start one. Raises ValueError otherwise."""
    start, read = attn.offset, getattr(attn, "image_read", None)
    if not start:
        attn.image_read = Read()
    elif read is None:
        raise ValueError("this state was read from another prompt than this image's (as text)")
    elif read.prompt is not image.keys and tuple(read.keys[:start]) != image.keys[:start]:
        raise ValueError("this state was read from another prompt than this image's")
    attn.image_read.prompt = image.keys


def note(attn, image, ids, start):
    """ids are read at start: after call_args, which has checked that they are the prompt's, or come after it."""
    keys = attn.image_read.keys
    del keys[start:]  # the state was cut back
    keys += image.keys[start:start + len(ids)] if start < len(image.keys) else ids


def _held(cache):
    """The Read of a cache that holds an image, or None."""
    return next((r for c in cache or () if (r := getattr(c, "image_read", None)) is not None and c.offset), None)


def holds_image(cache):
    return _held(cache) is not None


def mark_snapshot(cache, snap):
    """A snapshot of a state with an image remembers what had been read."""
    read = _held(cache)
    if read is not None:
        snap["image_keys"] = tuple(read.keys[:snap["pos"]])
    return snap


def check_snapshot(cache, snap):
    read = _held(cache)
    if snap.get("image_keys") != (None if read is None else tuple(read.keys[:snap["pos"]])):
        raise RuntimeError("this checkpoint is of another image or conversation")


# ------------------------------------------------------------------------------------------------------- the vectors ----
@dataclass(frozen=True)
class Seen:
    embeddings: mx.array  # [tokens, width]
    grid: tuple


class Eyes:
    """Image file -> its vectors, read once: the last ones are kept (at most keep_tokens image tokens in all; the one
    used the longest ago leaves first; an image larger than that is never kept). The weights of the eyes are loaded for
    a reading and released after it (lowen/vision.py). clear() forgets everything.

    Kept by the prepared patches, the grid, the cap and the eyes' file: not by the image's name, which can change
    content. This only saves the reading: what may be reused of a conversation is decided by fingerprint()."""

    def __init__(self, mmproj, max_tokens=None, keep_tokens=KEEP_TOKENS):
        from lowen import vision
        self.mmproj, self.keep_tokens = os.fspath(mmproj), keep_tokens
        self.max_tokens = vision.MAX_TOKENS if max_tokens is None else max_tokens
        self.kept, self.readings = OrderedDict(), 0

    def __call__(self, source):
        from lowen import vision
        return self.see(*vision.prepare(source, self.max_tokens))

    def see(self, patches, grid):
        """The vectors of an image already prepared (vision.prepare)."""
        from lowen import vision
        st = os.stat(self.mmproj)
        key = _sha(tuple(patches.shape), str(patches.dtype), _bytes(patches), tuple(grid), self.max_tokens,
                   os.path.realpath(self.mmproj), st.st_size, st.st_mtime_ns)
        if key in self.kept:
            self.kept.move_to_end(key)
            return self.kept[key]
        self.readings += 1
        seen = Seen(vision.encode(patches, grid, self.mmproj), tuple(grid))
        self.kept[key] = seen
        while self.kept and self.tokens > self.keep_tokens:
            self.kept.popitem(last=False)
        return seen

    @property
    def tokens(self):
        return sum(s.embeddings.shape[0] for s in self.kept.values())

    def clear(self):
        self.kept.clear()
