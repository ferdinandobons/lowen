"""Attached images in the HTTP server (`lowen serve --vision FILE`; without --vision nothing of this file is loaded, and an
image is replaced by a note as before).

The three APIs turn a request into plain messages in their own way (agentapi.py, http_server.parse_chat), made for text.
They stay as they are: take() first replaces each image of the body by a mark, a text made of a random number that no
client can guess; the body goes its usual way; place() then finds the marks in the messages and puts image parts there.
An image in a place the model cannot be shown (a system message, its own answers) is refused, never dropped in silence.

Only images inside the request: data: URLs (OpenAI) and base64 sources (Anthropic), JPEG or PNG. An address or a path is
refused and nothing is opened. All the checks, the decoding included, come before the answer's first byte: a refusal is
a 4xx with its reason.

Memory. The budget of `serve` covers the text model; the images must fit in what it leaves during an answer:
- the eyes are read from the disk layer by layer (lowen/vision.py) and nothing of them stays;
- a prompt with images is read CHUNK tokens at a time (text: 4096), the working memory growing with the piece;
- room_gb of the expert cache is lent from the eyes' reading to the end of the prompt, then given back: it fills again
  as the experts are used. Experts are the same wherever they are read from: no answer depends on it;
- what is kept of the images is bounded: their vectors for one full request (Eyes), and each waiting request its
  prepared pictures in 8 bits.
A request without images goes through none of this.
"""
import base64
import binascii
import hashlib
import re
import secrets
import threading
from contextlib import closing, contextmanager
from dataclasses import dataclass

import numpy as np

from . import autoconfig
from .chatui import eprint
from .http_server import MAX_WAITING, HTTPError

KINDS = ("image_url", "input_image", "image")
TYPES = ("image/jpeg", "image/jpg", "image/png")
CHUNK = 1280  # an image at the default cap and its question in one piece
HOW = "attach the image itself, JPEG or PNG in base64"


@dataclass(frozen=True)
class Picture:
    key: str             # of the file's bytes: tells two messages apart (what is reused is decided by vision_memory)
    pixels: np.ndarray   # uint8, the prepared patches
    grid: tuple

    @property
    def tokens(self):
        return self.grid[1] * self.grid[2] // 4

    def patches(self):
        return self.pixels.astype(np.float32) / 127.5 - 1.0  # as vision.prepare, to the bit


def _data(p):
    """The base64 text of an image part."""
    src = p.get("source") if p["type"] == "image" else None
    if isinstance(src, dict) and src.get("type") == "base64":
        kind, data = src.get("media_type"), src.get("data")
    else:
        u = src.get("url") if isinstance(src, dict) else p.get("image_url", p.get("url"))
        u = u.get("url") if isinstance(u, dict) else u
        if isinstance(u, str) and u and not u[:5].lower() == "data:":
            raise HTTPError(400, f"image addresses and file paths are not followed: {HOW}")
        head, comma, data = u.partition(",") if isinstance(u, str) else ("", "", None)
        kind, *more = head[5:].split(";")
        if not comma or "base64" not in [x.strip().lower() for x in more]:
            raise HTTPError(400, f"unreadable image part: {HOW} (data:image/png;base64,...)")
    if not isinstance(data, str):
        raise HTTPError(400, f"unreadable image part: {HOW}")
    if not isinstance(kind, str) or kind.strip().lower() not in TYPES:
        raise HTTPError(400, f"only JPEG and PNG images are read, not {str(kind)[:40] or 'an undeclared type'}")
    return data


class Images:
    """The eyes of a server. A file that is missing or wrong never stops it: `problem` says why, and images are refused."""

    def __init__(self, mmproj, sess, max_images=4, max_tokens=1024, min_tokens=384, room_gb=0.3, max_bytes=12_000_000,
                 max_pixels=16_000_000):
        self.max_images, self.max_tokens, self.min_tokens = max_images, max_tokens, min(min_tokens, max_tokens)
        self.max_bytes, self.max_pixels, self.room = max_bytes, max_pixels, room_gb * 1e9
        self.mmproj, self.problem, self.eyes = mmproj, None, None
        self.preparing = threading.Lock()  # one picture decoded at a time: up to 0.2 GB
        self.places = threading.BoundedSemaphore(MAX_WAITING)  # requests whose pictures wait for that
        try:
            self._open(sess)
        except Exception as e:  # noqa: BLE001  (a missing package, file, any damage)
            self.problem = f"{type(e).__name__}: {e}"

    def _open(self, sess):
        import PIL.Image  # noqa: F401
        from . import vision, vision_memory
        vision._check_cap(self.max_tokens)
        if not hasattr(sess.eng, "enable_vision") or sess.eng.e.model_type != "qwen4_moe":
            raise ValueError("this model does not read images")
        f = vision.EyesFile(self.mmproj)
        f.close()
        width = sess.eng.e.model.args.text.hidden_size
        if f.out_dim != width:
            raise ValueError(f"the vision file requires a model of width {f.out_dim}, this one has {width}")
        self.eyes = vision_memory.Eyes(self.mmproj, self.max_tokens, keep_tokens=self.max_images * self.max_tokens)
        sess.eng.enable_vision()
        sess.image_chunk = CHUNK
        self.startup_room = _lendable(sess, self.room)

    def status(self):
        if self.problem:
            return f"⚠️  images: unavailable, they will be refused ({self.mmproj}: {self.problem})"
        status = (f"images: on, JPEG and PNG attached to the request, at most {self.max_images} of {self.max_bytes / 1e6:g} MB and "
                  f"{self.max_pixels / 1e6:g} million pixels, {self.min_tokens} to {self.max_tokens} tokens each")
        if self.startup_room < self.room:
            status += (f"\nThe expert cache can free at most {self.startup_room / 1e6:g} MB of the requested "
                       f"{self.room / 1e6:g} MB. Image requests may need extra RAM. "
                       "Close unused apps if memory is tight.")
        return status

    # ---- before the answer, in the request's own thread ----
    def take(self, body):
        """-> (the body with a mark in place of each image, Taken) ; (body, None) without images."""
        if not isinstance(body, dict):
            return body, None
        mark, sources = secrets.token_hex(16), []

        def walk(content, allowed):
            if not isinstance(content, list):
                return content
            out = []
            for p in content:
                if isinstance(p, dict) and p.get("type") in KINDS:
                    if not allowed:
                        raise HTTPError(400, "images are read in user messages and tool results only")
                    p, _ = dict(type="text", text=f"\ue000{mark}:{len(sources)}\ue000"), sources.append(p)
                elif isinstance(p, dict) and p.get("type") == "tool_result":
                    p = dict(p, content=walk(p.get("content"), allowed))
                out.append(p)
            return out

        new = dict(body)
        if "system" in body:
            new["system"] = walk(body["system"], False)
        for field in ("messages", "input"):
            if isinstance(body.get(field), list):
                new[field] = [{**m, **{k: walk(m[k], m.get("role") in (None, "user", "tool", "function")) for k in ("content", "output") if k in m}}
                              if isinstance(m, dict) else m for m in body[field]]
        if not sources:
            return body, None
        if self.problem:
            raise HTTPError(503, "this server cannot read images now (see its log); text requests still work")
        if len(sources) > self.max_images:
            raise HTTPError(400, f"{len(sources)} images in the conversation, at most {self.max_images}: remove the oldest or start a new one")
        if not self.places.acquire(blocking=False):
            raise HTTPError(503, "too many requests waiting")
        try:
            return new, Taken(mark, [self._picture(_data(p)) for p in sources])
        finally:
            self.places.release()

    def _picture(self, text):
        from . import vision
        if len(text) > self.max_bytes * 1.4 + 100:  # base64 is 4/3, line ends included
            raise HTTPError(413, f"image larger than {self.max_bytes / 1e6:g} MB")
        try:
            data = base64.b64decode("".join(text.split()), validate=True)
        except (binascii.Error, ValueError):
            raise HTTPError(400, "the image is not valid base64") from None
        if not data:
            raise HTTPError(400, "the image is empty")
        if len(data) > self.max_bytes:
            raise HTTPError(413, f"image larger than {self.max_bytes / 1e6:g} MB")
        try:
            with self.preparing:
                patches, grid = vision.prepare(data, self.max_tokens, self.min_tokens, self.max_pixels)
                pixels = np.rint((patches + 1.0) * 127.5).astype(np.uint8)
        except vision.ImageTooLarge as e:
            raise HTTPError(413, str(e)) from None
        except vision.ImageRefused as e:
            raise HTTPError(400, str(e)) from None
        return Picture(hashlib.sha256(data).hexdigest(), pixels, tuple(grid))

    def encode(self, svc, req):
        """The prompt's tokens: http_server's way, with the images' grids."""
        from .vision_prompt import WORDS
        pictures, last = req["images"], req["messages"][-1]["content"]
        ids = None
        if not req["tools"] and isinstance(last, str) and not any(w in last for w in WORDS):
            ids = svc.follow_up(req)
        if ids is None or ids.count(svc.sess.eng.image_token_id) != sum(p.tokens for p in pictures):
            ids = svc.sess.encode(req["messages"], req["think"].level, tools=req["tools"], grids=[p.grid for p in pictures])
        return ids

    # ---- the answer, in the engine's thread ----
    def stream(self, sess, ids, req, cancel):
        """Session.stream's events for a request with images: the eyes read them first."""
        import mlx.core as mx

        from .vision_prompt import ImagePrompt
        pictures, vectors = req["images"], []
        with lent(sess, self.room) as give_back:
            for p in pictures:
                vectors.append(self._look(p))
                yield "prefill", (0, len(ids))  # the client is still there?
            image = ImagePrompt(ids, [p.grid for p in pictures], mx.concatenate(vectors), sess.eng.image_token_id)
            del vectors
            with closing(sess.stream(ids, req["max_tokens"], req["sampling"], req["stop"], cancel=cancel, think=req.get("think"),
                                     image=image)) as events:
                for ev in events:
                    if ev[0] != "prefill":
                        give_back()
                    yield ev

    def _look(self, p):
        import mlx.core as mx
        try:
            v = self.eyes.see(p.patches(), p.grid).embeddings
            if not mx.isfinite(v).all().item():
                raise ValueError("the vision encoder returned invalid values. Check the vision file.")
            return v
        except Exception as e:  # noqa: BLE001  (disk, memory, a file changed or removed)
            self.eyes.clear()
            eprint(f"image encoding failed: {type(e).__name__}: {e}")
            raise HTTPError(503, "the image could not be read (see the server log); text requests still work") from None


class Taken:
    """The images of one request, and the mark that stands for them in its messages."""

    def __init__(self, mark, pictures):
        self.mark, self.pictures = mark, pictures

    def place(self, req):
        """Image parts in req["messages"] in place of the marks; req["images"]: the pictures in the messages' order."""
        order, messages = [], []
        for m in req["messages"]:
            bits = re.split(f"\ue000{self.mark}:(\\d+)\ue000", m["content"])
            if len(bits) > 1:
                parts = []
                for i, b in enumerate(bits):
                    if i % 2:
                        order.append(int(b))
                        parts.append(dict(type="image", key=self.pictures[int(b)].key))
                    elif b:
                        parts.append(dict(type="text", text=b))
                m = dict(m, content=parts)
            messages.append(m)
        if sorted(order) != list(range(len(self.pictures))):
            raise HTTPError(400, "images are read in user messages and tool results only")
        req["messages"], req["images"] = messages, [self.pictures[i] for i in order]


def _lendable(sess, room):
    """Upper bound before checking which experts are still in use."""
    e = getattr(sess.eng, "e", None)
    if not room or e is None or sess.dirty or not e.exact_slots or not e.zc or e.slab is not None or e.live_memory is not None:
        return 0
    return min(room, max(0, e.budget - autoconfig.MIN_RAM_TIER_GB * 1e9))


@contextmanager
def lent(sess, room):
    """Yields give_back(). Meanwhile the expert cache is `room` bytes smaller, when the engine can change its size
    (the GSQ path) and nothing else does (live_memory). After a failure (dirty) the session resets the engine: not then."""
    amount = _lendable(sess, room)
    full = None
    if amount:
        e = sess.eng.e
        target = e.budget - amount
        full = e.budget, e.cache_gb

    def give_back():
        nonlocal full
        if full is not None:
            (budget, e.cache_gb), full = full, None
            e.resize_expert_cache(budget)
    try:
        if full is not None:
            try:
                e.resize_expert_cache(target)
            except RuntimeError as x:  # the last layer read needs more than that: go on with the whole cache
                eprint(f"no expert room lent: {x}")
                give_back()
        yield give_back
    finally:
        give_back()
