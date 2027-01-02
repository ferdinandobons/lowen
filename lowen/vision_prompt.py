"""Prompts with images on the ordinary generation path: Session.stream(ids, image=ImagePrompt(...)) -> MLXEngine ->
MacEngine.forward. The hooks in generate.py and fast_mlx.py are short; what they do is here. Without an image none of
this runs, except the checks that refuse an image token which comes without its vectors.

    ids = sess.encode(messages, "off", grids=[(1, 46, 62)])          # an image part per grid; patches, as image_grid_thw
    image = ImagePrompt(ids, [(1, 46, 62)], vectors, sess.eng.image_token_id)     # vectors [image tokens, model width]
    for kind, value in sess.stream(ids, 200, image=image): ...

Two images of the same size have the same tokens: what was already read is compared by the prompt's keys, which depend
on the images' content (lowen/vision_memory.py). A second question on the same image, or a question in text after it
(the prompt still holds the image: make its ImagePrompt with the same vectors), reads only what is new. The engine
checks on its side too. With LOWEN_IMAGE_REUSE=0 a request with an image starts from an empty state, and its state is
thrown away at its end: never matched, set aside, or saved.
"""
from contextlib import closing

import mlx.core as mx
import numpy as np

from lowen import vision_memory, vision_positions
from lowen.generate import UserError

WORDS = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>")
PER_IMAGE = {"<|image_pad|>": 1, "<|vision_start|>": 1, "<|vision_end|>": 1}  # written by the chat template


class ImagePrompt:
    """One prompt with its images: everything the engine needs at each call."""

    def __init__(self, ids, grids, vectors, image_token_id):
        """ids: the prompt's tokens, <|image_pad|> repeated once per image token (Session.encode with grids);
        grids: (t, h, w) of each image in patches; vectors: [image tokens, model width], all the images in order."""
        self.ids = tuple(int(i) for i in ids)
        self.positions = vision_positions.image_positions(self.ids, grids, image_token_id)
        n = int(self.positions.is_image.sum())
        if not n:
            raise ValueError("no image in this prompt")
        if vectors.ndim != 2 or vectors.shape[0] != n:
            raise ValueError(f"image vectors {tuple(vectors.shape)} for {n} image tokens")
        if not mx.isfinite(vectors).all().item():
            raise ValueError("image vectors with NaN or infinite values")
        self.vectors, self.image_token_id = mx.array(vectors), image_token_id  # the caller's array may change later
        self.keys = vision_memory.prompt_keys(self.ids, self.positions.is_image, grids, self.vectors)

    def call_args(self, embed_tokens, ids, start):
        """The model's extra arguments for the tokens ids, read at position start."""
        end = start + len(ids)
        if start < len(self.ids) and tuple(ids) != self.ids[start:end]:
            raise ValueError(f"tokens {start}..{end - 1} are not the prompt's tokens (an image prompt is read as it was made)")
        first, last = (int(self.positions.is_image[:p].sum()) for p in (start, end))
        if first == last:
            return dict(positions=self.positions)
        h = vision_positions.merge_image_embeddings(embed_tokens(mx.array([ids])), ids, self.vectors[first:last],
                                                    self.image_token_id)
        return dict(positions=self.positions, input_embeddings=h)


# ------------------------------------------------------------------------------------------------ the engine's side ----
def model_args(eng, ids, cache, image):
    """MacEngine.forward's extra arguments for the model: none without an image. Refuses image tokens without their
    vectors, and a state read with an image that is continued without it (or with another one)."""
    pad = getattr(eng, "image_token_id", None)
    if pad is None:
        if image is not None:
            raise ValueError("this model does not read images")
        return {}
    attn = next(c for c in cache if c.is_trimmable())
    start, held = attn.offset, getattr(attn, "image_read", None)
    if image is None:
        if start and held is not None:
            raise ValueError("this state holds an image: the ImagePrompt is needed at every call")
        # while decoding, the token is one the model chose itself in a text answer: as before
        if not eng.decoding and pad in ids:
            raise ValueError("image tokens without their vectors and positions (ImagePrompt)")
        if held is not None:
            attn.image_read = None
        return {}
    vision_memory.check(attn, image)
    args = image.call_args(eng.model.model.embed_tokens, ids, start)
    vision_memory.note(attn, image, ids, start)
    return args


# ----------------------------------------------------------------------------------------------- the session's side ----
class Run:
    """The image request being answered. keeps: its state may come from an earlier request and serve a later one."""

    def __init__(self, sess, image):
        self.keeps = bool(getattr(sess.eng, "image_reuse", False))
        self.banned = tuple(sorted({image.image_token_id, *special_ids(sess).values()}))


def answer(sess, start, ids, image):
    """The events of start() (Session._stream with this image). Without reuse: from an empty state, and nothing left
    behind."""
    if getattr(sess.eng, "image_token_id", None) is None:
        raise UserError("this model (or this engine) does not read images")
    if image.ids != tuple(ids) or image.image_token_id != sess.eng.image_token_id:
        raise ValueError("the ImagePrompt is of another prompt")
    end(sess)  # an earlier image request, left open
    run = sess.image_run = Run(sess, image)
    sess.eng.image = image
    if not run.keeps:
        sess.fed, sess.ckpts = [], []  # start
    try:
        with closing(start()) as events:
            yield from events
    finally:
        if sess.image_run is run:  # not when a later request has already closed this one
            end(sess)


def end(sess):
    """The image request is over, if there is one; without reuse its state is thrown away (after a failure the next
    request resets all)."""
    if sess.image_run is None:
        return
    keeps, sess.image_run, sess.eng.image = sess.image_run.keeps, None, None
    if keeps:
        return
    sess.fed, sess.ckpts = [], []  # end
    if not sess.dirty:
        sess._call(sess.eng.reset)


def ban(logits, ids):
    """The logits with the tokens ids impossible to choose."""
    out = mx.array(logits)
    out[mx.array(ids)] = -mx.inf
    return out


# ------------------------------------------------------------------------------------------------- the prompt's tokens ----
def special_ids(sess):
    """{word: id} of the vision words this tokenizer has as one token."""
    return {w: i for w in WORDS if (i := sess._single(w)) is not None}


def _image_parts(messages):
    return sum(isinstance(p, dict) and p.get("type") in ("image", "image_url")
               for m in messages if isinstance(m.get("content"), (list, tuple)) for p in m["content"])


def prompt_ids(sess, messages, ids, grids):
    """Session.encode's last step when there are images (grids) or image tokens in ids, the template's output.
    With grids: each image's <|image_pad|> repeated once per image token. The same word, or another vision word,
    written out in a text, a tool or a system message is refused: nothing would tell it from an image.
    Without: the word can only come from a text, and is read as ordinary text (same characters, no image token)."""
    pad, parts = getattr(sess.eng, "image_token_id", None), _image_parts(messages)
    if grids is None:
        if parts:
            raise UserError("the messages hold an image, but it comes without its vectors (encode with grids)")
        word = sess.tok.decode([pad])
        spelled = sess.tok.encode(word[:1], add_special_tokens=False) + sess.tok.encode(word[1:], add_special_tokens=False)
        return [j for i in ids for j in (spelled if i == pad else (i,))]
    if pad is None:
        raise UserError("this model (or this engine) does not read images")
    if not parts or parts != len(grids):
        raise UserError(f"{parts} images in the messages, {len(grids)} image grids")
    for word, i in special_ids(sess).items():
        if ids.count(i) != PER_IMAGE.get(word, 0) * parts:
            raise UserError(f"{word} is reserved for images: it cannot be written out in a request that holds one")
    merge, counts = 2, []
    for t, h, w in grids:
        if min(t, h, w) < 1 or h % merge or w % merge:
            raise UserError(f"image grid {(t, h, w)}: sides must be positive multiples of {merge}")
        counts.append(t * h * w // merge ** 2)
    left = iter(counts)
    return [j for i in ids for j in ([pad] * next(left) if i == pad else (i,))]
