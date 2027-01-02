"""Prompts with images through the real path (Session -> MLXEngine -> MacEngine), on a tiny random model: the same
logits as the model called directly (test_qwen4_vision_equivalence.py compares that one with transformers), nothing
read before is reused with LOWEN_IMAGE_REUSE=0 (with reuse, the default: test_vision_reuse.py), and plain text is
unchanged, to the bit, since the last commit without images.

    python -m unittest -v tests.test_vision_session
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import mlx.core as mx
    from mlx_lm.models.cache import QuantizedKVCache
except ImportError:  # no MLX (PC)
    mx = None
else:
    from lowen import generate as g
    from lowen import mlx_qwen4 as q4
    from lowen import vision_positions as vp
    from lowen import vision_memory, vision_prompt
from tests import vision_toy as toy

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "dadcbf10c2e3514e0e438160059705dbeba71378"  # v0.5.1, the last release without images
TOL = 1e-4
IMG = toy.IMG
A, B = (1, 12, 8), (1, 8, 20)  # 24 and 40 image tokens


def setUpModule():
    global DIR, _tmp
    if mx is None:
        raise unittest.SkipTest("needs MLX")
    _tmp = tempfile.TemporaryDirectory()
    DIR = Path(_tmp.name)
    toy.write(DIR)


def tearDownModule():
    _tmp.cleanup()


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def picture(text, *grids, before="Regarde ceci : "):
    """One user message: text, the images, text."""
    return [dict(role="user", content=[dict(type="text", text=before)] + [dict(type="image")] * len(grids)
                 + [dict(type="text", text=text)])]


def tokens(grids):
    return sum(t * h * w // 4 for t, h, w in grids)


class Case(unittest.TestCase):
    reuse = False

    def open(self, *a, **kw):
        s = toy.session(DIR, *a, **kw)
        s.eng.enable_vision()
        s.eng.image_reuse = self.reuse
        self.addCleanup(s.close)
        return s

    def image(self, sess, text="Que vois-tu ?", grids=(A,), name="a", think="off", **kw):
        """(ids, ImagePrompt) of a question on images whose vectors depend on `name`."""
        ids = sess.encode(picture(text, *grids, **kw), think, grids=grids)
        vectors = mx.array(toy.image_vectors(name, tokens(grids)))
        return ids, vision_prompt.ImagePrompt(ids, grids, vectors, IMG)


class SameAsTheModel(Case):
    """Criterion: relative error < 1e-4 and the same first choice, at the prompt's end and after every token."""

    def direct(self, ids, grids, vectors, answer, budget):
        """The logits after the prompt and after each token of the answer: lowen/mlx_qwen4.py alone, the prompt in one
        call."""
        model, _ = q4.load(DIR)
        self.addCleanup(q4.close, model)
        for layer in model.layers:
            toy.set_budget(layer, budget)
        pos, cache = vp.image_positions(ids, grids, IMG), model.make_cache()
        for c in cache:
            if isinstance(c, q4.AttnCache):  # as MacEngine.new_cache
                c.caches = (QuantizedKVCache(group_size=64, bits=8), c.caches[1])
        h = vp.merge_image_embeddings(model.model.embed_tokens(mx.array([ids])), ids, mx.array(vectors), IMG)
        out = [np.array(model(mx.array([ids]), cache=cache, input_embeddings=h, positions=pos)[0, -1])]
        for t in answer[:-1]:
            out.append(np.array(model(mx.array([[t]]), cache=cache, positions=pos)[0, -1]))
        return np.array(out)

    def same(self, raw, ref):
        self.assertEqual(raw.shape, ref.shape)
        worst = max(rel(a, b) for a, b in zip(raw, ref))
        self.assertLess(worst, TOL)
        np.testing.assert_array_equal(raw.argmax(-1), ref.argmax(-1))
        return worst

    def test_chunks_and_selector(self):
        grids, report = (A, B), []
        vectors = toy.image_vectors("a", tokens(grids))
        for budget in (4096, 32):  # the QSA selector off / on
            ref = None
            for chunk in (4096, 64, 37, 13, 1):
                s = self.open(chunk, budget)
                ids, image = self.image(s, "Compare les deux images. " * 4, grids)
                res, raw = toy.run(s, ids, 8, image=image)
                if ref is None:
                    ref = self.direct(ids, grids, vectors, res.ids, budget)
                with self.subTest(budget=budget, chunk=chunk):
                    self.assertEqual(len(res.ids), 8)
                    report.append(f"selector {'on ' if budget == 32 else 'off'} chunks of {chunk:4d}: "
                                  f"{self.same(raw, ref):.2e}")
                    self.assertGreater(s.eng.e.stats["missC"], 0)
        print("\n" + "\n".join(report), flush=True)

    def test_selector_matters(self):
        """Otherwise "selector on" proves nothing."""
        out = []
        for budget in (4096, 32):
            s = self.open(64, budget)
            ids, image = self.image(s, "Compare les deux images. " * 4, (A, B))
            out.append(toy.run(s, ids, 1, image=image)[1])
        self.assertGreater(rel(*out), 20 * TOL)

    def test_false_positions_fail(self):
        """The criterion sees an image numbered in a line, as text."""
        for budget in (4096, 32):
            s = self.open(37, budget)
            ids, image = self.image(s)
            ref = self.direct(ids, (A,), toy.image_vectors("a", tokens([A])), [40], budget)
            self.same(toy.run(s, ids, 1, image=image)[1], ref)
            n = len(ids)
            image.positions = vp.ImagePositions(np.tile(np.arange(n), (3, 1)), 0, image.positions.is_image, IMG)
            self.assertGreater(rel(toy.run(s, ids, 1, image=image)[1][0], ref[0]), 10 * TOL)

    def test_closed_thinking(self):
        """The wrap-up of a thinking budget is a prompt call after the prompt: it needs the positions too."""
        for budget in (4096, 32):
            s = self.open(37, budget)
            ids, image = self.image(s, think="model")
            res, raw = toy.run(s, ids, 90, image=image, think=g.Think("model", 3))
            self.assertEqual(res.think_cut, "tokens")
            ref = self.direct(ids, (A,), toy.image_vectors("a", tokens([A])), res.ids, budget)
            wrap = len(s.wrap_ids)
            self.assertEqual(len(ref) - len(raw), wrap)  # the wrap-up's tokens are not picked
            self.same(raw, np.concatenate([ref[:3], ref[3 + wrap:]]))

    def test_image_first_and_second_turn(self):
        s = self.open(64)
        ids, image = self.image(s, before="")
        res, _ = toy.run(s, ids, image=image)
        ids2 = s.next_turn(ids + res.ids, "Et sa taille ?", "off", images=True)
        again = vision_prompt.ImagePrompt(ids2, (A,), image.vectors, IMG)
        res2, raw = toy.run(s, ids2, image=again)
        self.assertEqual((res2.prompt_tokens, res2.reused_tokens), (len(ids2), 0))
        self.same(raw, self.direct(ids2, (A,), toy.image_vectors("a", tokens([A])), res2.ids, 4096))

    def test_prompt_budget_and_small_cache_branches(self):
        """MacEngine.forward has three calls of the model."""
        s = self.open(4096)
        ids, image = self.image(s, "Describe the scene. " * 40)
        self.assertGreater(len(ids), 512)
        res, raw = toy.run(s, ids, image=image)
        s.eng.e.prompt_budget = s.eng.e.budget / 2
        self.same(toy.run(s, ids, image=image)[1], raw)
        self.assertEqual(s.eng.e.stats["prompt_budget_chunks"], 1)
        s.eng.e.prompt_budget = None
        with unittest.mock.patch("lowen.fast_mlx._small_prefill", side_effect=lambda e, n: n > 1):
            self.same(toy.run(s, ids, image=image)[1], raw)


class NothingReused(Case):
    """Without reuse (LOWEN_IMAGE_REUSE=0), an image request reads everything, leaves nothing, and no state that held
    an image serves anyone."""

    def fresh(self, ids, image=None, **kw):
        """The logits of a session that has never seen anything else."""
        return toy.run(self.open(64), ids, image=image, **kw)[1]

    def test_two_images_of_the_same_size(self):
        s = self.open(64)
        ids, a = self.image(s, name="a")
        ids_b, b = self.image(s, name="b")
        self.assertEqual(ids, ids_b)  # only the vectors tell them apart
        want = [self.fresh(ids, a), self.fresh(ids, b)]
        self.assertGreater(rel(*want), 100 * TOL)  # the two pictures give different answers
        for which in (0, 1, 1, 0, 1):
            res, raw = toy.run(s, ids, image=(a, b)[which])
            np.testing.assert_array_equal(raw, want[which])
            self.assertEqual(res.reused_tokens, 0)

    def test_text_after_an_image(self):
        s = self.open(64)
        ids, a = self.image(s, before="Look closely at this, and take your time before answering. " * 3)
        cut = ids.index(IMG)
        after = ids[:cut] + s.tok.encode("nothing at all") + ids[-20:]  # the same beginning, no image
        want = self.fresh(after)
        toy.run(s, ids, image=a)
        self.assertEqual((s.fed, s.ckpts, s.eng.image, s.eng._pos()), ([], [], None, 0))  # nothing left
        self.assertFalse(vision_memory.holds_image(s.eng.cache))
        res, raw = toy.run(s, after)
        self.assertEqual(res.reused_tokens, 0)
        np.testing.assert_array_equal(raw, want)
        res, _ = toy.run(s, after + res.ids + [40, 41])  # text goes on reusing text
        self.assertGreater(res.reused_tokens, cut)

    def test_image_after_text(self):
        s = self.open(64)
        ids, a = self.image(s, before="Look closely at this, and take your time before answering. " * 3)
        want = self.fresh(ids, a)
        toy.run(s, ids[:ids.index(IMG)])
        res, raw = toy.run(s, ids, image=a)
        self.assertEqual(res.reused_tokens, 0)
        np.testing.assert_array_equal(raw, want)

    def test_long_conversations_are_not_mixed_by_parking(self):
        """Over PFX_PARK_MIN tokens a conversation is kept aside: never one with an image, and the text one comes back
        as it was."""
        s = self.open(512)
        self.assertGreater(s.slots, 1)
        text = s.encode(toy.user("Il pleut sur la ville. " * 60), "off")
        toy.run(s, text)
        other = s.encode(toy.user("Le soleil brille. " * 80), "off")
        toy.run(s, other)
        self.assertEqual(len(s.parked), 1)
        ids, a = self.image(s, before="Regarde. " * 200)
        ids, b = self.image(s, before="Regarde. " * 200, name="b")
        want = [toy.run(self.open(512), ids, image=x)[1] for x in (a, b)]
        for x, w in zip((a, b), want):
            res, raw = toy.run(s, ids, image=x)
            self.assertEqual(res.reused_tokens, 0)
            np.testing.assert_array_equal(raw, w)
            self.assertFalse(any(IMG in p["fed"] for p in s.parked))
            self.assertEqual((s.fed, s.ckpts), ([], []))
        res, raw = toy.run(s, text + [40])
        self.assertGreater(res.reused_tokens, 1024)
        toy.run(s, other + [40])  # the first one is aside again, and goes on with an image
        self.assertEqual([p["fed"][:len(text)] == text for p in s.parked], [True])
        more = s.parked[0]["fed"] + ids[-60:]
        more = vision_prompt.ImagePrompt(more, (A,), a.vectors, IMG)
        res, raw = toy.run(s, list(more.ids), image=more)
        self.assertEqual(res.reused_tokens, 0)
        np.testing.assert_array_equal(raw, toy.run(self.open(512), list(more.ids), image=more)[1])

    def test_disk(self):
        """A first message over 2048 tokens is kept on disk: not with an image in the request, before or after it."""
        with tempfile.TemporaryDirectory() as d:
            store = g.promptstore.PromptStore(d, "essai", spare_gb=0)
            s = self.open(512, store=store)
            files = lambda: sorted(p.name for p in Path(d).iterdir())  # noqa: E731
            system = [dict(role="system", content="Sois bref. " * 250)]
            head = s.encode(system + picture("Alors ?", A), "off", grids=(A,))
            # the toy's template opens with its own short system message: take it off, the long one comes first
            head = head[head.index(s.turn_id, 1):]
            a, b = (vision_prompt.ImagePrompt(head, (A,), mx.array(toy.image_vectors(n, tokens([A]))), IMG) for n in "ab")
            self.assertIsNotNone(g.promptstore.boundary(head, s.turn_id))
            want = [toy.run(self.open(512), head, image=x)[1] for x in (a, b)]
            np.testing.assert_array_equal(toy.run(s, head, image=a)[1], want[0])
            self.assertEqual(files(), [])  # nothing written
            first = head.index(s.turn_id, 1)
            with redirect_stderr(io.StringIO()):
                toy.run(s, head[:first] + [s.turn_id, 40, 41, 42])
            self.assertEqual(len(files()), 2)  # by the text request
            stamp = [(p, p.stat().st_mtime_ns) for p in Path(d).iterdir()]
            again = self.open(512, store=store)  # a restart
            res, raw = toy.run(again, head, image=b)
            self.assertEqual(res.reused_tokens, 0)  # nor read
            np.testing.assert_array_equal(raw, want[1])
            self.assertEqual(stamp, [(p, p.stat().st_mtime_ns) for p in Path(d).iterdir()])
            res, _ = toy.run(again, head[:first] + [s.turn_id, 50, 51])
            self.assertEqual(res.reused_tokens, first)  # text still uses it

    def test_requests_cut_short(self):
        """Cancelled, closed, abandoned without closing, or failed in the middle: the next request is still clean."""
        ids, a = self.image(self.open(13))
        _, b = self.image(self.open(13), name="b")
        text = ids[:ids.index(IMG)] + [40, 41, 42, 43]
        want, want_b = toy.run(self.open(13), text)[1], toy.run(self.open(13), ids, image=b)[1]
        for how in ("cancel", "close", "abandon", "fail"):
            for after in ("text", "image"):
                with self.subTest(how=how, after=after):
                    s, n = self.open(13), [0]

                    def cancel():
                        n[0] += 1
                        return how == "cancel" and n[0] > 4
                    it = s.stream(ids, 5, image=a, cancel=cancel)
                    if how == "fail":
                        forward = s.eng.e.forward

                        def broken(part, *x, **kw):
                            n[0] += 1
                            if n[0] > 8:
                                raise OSError("disk")
                            return forward(part, *x, **kw)
                        s.eng.e.forward = broken
                        with self.assertRaises(OSError):
                            list(it)
                        s.eng.e.forward = forward
                    elif how == "cancel":
                        self.assertEqual(list(it)[-1][1].finish_reason, "cancelled")
                    else:
                        for _ in range(4):
                            next(it)
                        if how == "close":
                            it.close()
                    res, raw = toy.run(s, text) if after == "text" else toy.run(s, ids, image=b)
                    self.assertEqual(res.reused_tokens, 0)
                    np.testing.assert_array_equal(raw, want if after == "text" else want_b)
                    del it  # an abandoned request ends now: it must not touch what came after
                    self.assertEqual(s.image_run, None)
                    if after == "text":
                        self.assertEqual(s.fed[:len(text)], text)

    def test_shortcuts_off(self):
        s = self.open(4096)
        ids, a = self.image(s)
        want = self.fresh(ids, a)
        s.eng.pair_checkpoint = s.eng.auto_long = s.prefix_checkpoint = True
        off = unittest.mock.Mock(side_effect=AssertionError("a shortcut without positions"))
        for name in ("prefill_pair", "long_prefill", "snapshot", "restore", "save_prefix", "load_prefix", "park", "unpark"):
            setattr(s.eng, name, off)
        self.assertLess(max(rel(x, y) for x, y in zip(toy.run(s, ids, image=a)[1], want)), TOL)
        # the long prompt's own entry (14,000 tokens and more): the session's choice only, without the model
        s.max_ctx, s.eng.e.forward = 16384, lambda *x, **kw: mx.zeros(512)
        with self.assertRaisesRegex(AssertionError, "a shortcut"):
            toy.run(s, [40] * 14000, 1)
        ids, a = self.image(s, "x" * 14000)
        self.assertEqual(len(toy.run(s, ids, 1, image=a)[1]), 1)


class Refused(Case):
    """Forgetting the vectors or the positions is an error, never a badly read image."""

    def test_engine(self):
        s = self.open(64)
        ids, a = self.image(s)
        eng, n = s.eng.e, len(ids)

        def fails(msg, *x, **kw):
            with self.assertRaisesRegex(ValueError, msg):
                eng.forward(*x, **kw)
        fails("without their vectors", ids, eng.new_cache(), False)
        cache = eng.new_cache()
        mx.eval(eng.forward(ids, cache, False, image=a))
        fails("holds an image", [40], cache, True)  # a generated token, the positions forgotten
        fails("holds an image", [40, 41], cache, False)
        _, b = self.image(s, name="b")
        fails("another prompt", [40], cache, True, image=b)
        cache = eng.new_cache()
        mx.eval(eng.forward(ids[:10], cache, False))
        fails("another prompt", ids[10:], cache, False, image=a)  # started as text
        fails("not the prompt's tokens", ids[1:], eng.new_cache(), False, image=a)
        fails("not the prompt's tokens", [40] + ids[1:], eng.new_cache(), False, image=a)
        cache = eng.new_cache()
        mx.eval(eng.forward(ids, cache, False, image=a))
        fails("do not match", [IMG], cache, True, image=a)  # an image token past the prompt
        self.assertEqual(n, cache[2].offset)
        eng.image_token_id = None
        fails("does not read images", ids, eng.new_cache(), False, image=a)

    def test_state_of_an_image_never_leaves_the_engine(self):
        s = self.open(64)
        ids, a = self.image(s)
        s.eng.image = a
        mx.eval(s.eng.prefill(ids))
        for held in (a, None):  # during the request; after it, if the state was not thrown away
            s.eng.image = held
            for name, args in (("save_prefix", ("x", len(ids))), ("load_prefix", ("x", 3)), ("snapshot", ()), ("park", ()),
                               ("long_prefill", ([40],)), ("prefill_pair", ([40] * 80, 75))):
                with self.subTest(name=name, held=held is a), self.assertRaisesRegex(RuntimeError, "image"):
                    getattr(s.eng, name)(*args)
        s.eng.reset()
        with self.assertRaisesRegex(RuntimeError, "image"):
            s.eng.prefill_pair(ids, len(ids) - 5)
        s.eng.snapshot()

    def test_session(self):
        s = self.open(64)
        ids, a = self.image(s)
        state = toy.run(s, s.encode(toy.user("Bonjour")))[0]
        with self.assertRaisesRegex(g.UserError, "without"):
            list(s.stream(ids, 3))
        self.assertFalse(s.dirty)
        self.assertGreater(len(s.fed), len(state.ids))  # refused before the state was touched
        with self.assertRaisesRegex(ValueError, "another prompt"):
            list(s.stream(ids + [40], 3, image=a))
        s.eng.image_token_id = None
        with self.assertRaisesRegex(g.UserError, "does not read images"):
            list(s.stream(ids, 3, image=a))

    def test_prompt(self):
        vectors = mx.array(toy.image_vectors("a", 24))
        ids = [1, 2] + [IMG] * 24 + [3]
        make = lambda i=ids, gr=(A,), v=vectors: vision_prompt.ImagePrompt(i, gr, v, IMG)  # noqa: E731
        make()
        bad = mx.array(vectors)
        bad[3, 5] = float("nan")
        for name, kw in (("vectors missing", dict(v=vectors[:-1])), ("a token missing", dict(i=ids[:-2])),
                         ("another grid", dict(gr=(B,))), ("no grid", dict(gr=())), ("nan", dict(v=bad)),
                         ("no image", dict(i=[1, 2, 3], gr=(), v=vectors[:0]))):
            with self.subTest(name), self.assertRaises(ValueError):
                make(**kw)
        wide = vision_prompt.ImagePrompt(ids, (A,), mx.zeros((24, 32)), IMG)
        s = self.open(64)
        with self.assertRaises(ValueError):  # not the model's width
            s.eng.e.forward(ids, s.eng.e.new_cache(), False, image=wide)


class ForbiddenTokens(Case):
    def test_never_picked(self):
        s = self.open(64)
        ids, a = self.image(s)
        words = {w: toy.ID[w] for w in toy.WORDS if "vision" in w or "_pad" in w}
        self.assertEqual(len(words), 5)
        logits = s.eng.logits
        for w, i in words.items():
            def favoured(h, i=i):
                out = mx.array(logits(h))
                out[i] = 1e4
                return out
            s.eng.logits = favoured
            for sampling in (g.Sampling(), g.Sampling(1.0, 0.9, 20, 1), g.Sampling(1.0, 1.0, 0, 1)):
                with self.subTest(w, sampling=sampling):
                    res, _ = toy.run(s, ids, 5, image=a, sampling=sampling)
                    self.assertFalse(set(res.ids) & set(words.values()))
                    self.assertEqual(len(res.ids), 5)
            self.assertEqual(toy.run(s, [40, 41, 42], 2)[0].ids[0], i)  # text: the choice is not touched

    def test_other_logits_untouched(self):
        h = mx.arange(600, dtype=mx.float32)
        out = vision_prompt.ban(h, (3, 599))
        np.testing.assert_array_equal(np.array(h), np.arange(600))
        got = np.array(out)
        self.assertTrue(np.isneginf(got[[3, 599]]).all())
        np.testing.assert_array_equal(np.delete(got, [3, 599]), np.delete(np.arange(600), [3, 599]))


class Encoding(Case):
    def test_repeated(self):
        s = self.open()
        one = s.tok.apply_chat_template(picture("?", A, B), add_generation_prompt=True, enable_thinking=False)
        ids = s.encode(picture("?", A, B), "off", grids=(A, B))
        i, j = (k for k, t in enumerate(one) if t == IMG)
        self.assertEqual(ids, one[:i] + [IMG] * 24 + one[i + 1:j] + [IMG] * 40 + one[j + 1:])

    def test_reserved_words_in_the_text(self):
        s = self.open()
        for w in toy.WORDS:
            if "vision" not in w and "_pad" not in w:
                continue
            for where in ("user", "system", "tools"):
                msgs, tools = picture(f"que veut dire {w} ?" if where == "user" else "?", A), None
                if where == "system":
                    msgs = [dict(role="system", content=f"ne dis pas {w}")] + msgs
                if where == "tools":
                    tools = [dict(name="f", description=w)]
                with self.subTest(w, where=where), self.assertRaisesRegex(g.UserError, "reserved"):
                    s.encode(msgs, "off", tools=tools, grids=(A,))

    def test_counts(self):
        s = self.open()
        for msgs, grids in ((picture("?", A), (A, B)), (picture("?", A, B), (A,)), (toy.user("?"), (A,)), (toy.user("?"), ()),
                            (picture("?", A), ((1, 3, 4),)), (picture("?", A), None),
                            ([dict(role="user", content=[dict(type="video")])], (A,))):
            with self.subTest(msgs=msgs, grids=grids), self.assertRaises(g.UserError):
                s.encode(msgs, "off", grids=grids)

    def test_the_word_in_plain_text(self):
        """A text request about the word itself (a page of documentation) is not an image: read as ordinary text, and
        everything else as before."""
        s = self.open()
        text = "Le mot <|image_pad|> et <|video_pad|>, deux <|image_pad|><|image_pad|>."
        ids = s.encode(toy.user(text), "off")
        self.assertNotIn(IMG, ids)
        self.assertIn(toy.ID["<|video_pad|>"], ids)  # only what the engine would refuse
        before = s.tok.apply_chat_template(toy.user(text), add_generation_prompt=True, enable_thinking=False)
        self.assertEqual(s.tok.decode(ids), s.tok.decode(before))
        self.assertEqual(len(toy.run(s, ids, 3)[0].ids), 3)

    def test_the_word_written_by_the_model(self):
        """A text answer may hold the image token: the next turn is encoded again and accepted, as ordinary text."""
        s = self.open()
        messages = [dict(role="user", content="Bonjour")]
        ids = s.encode(messages, "off")
        self.assertIsNotNone(s.next_turn(ids + [5, 6], "Et demain ?", "off"))
        self.assertIsNone(s.next_turn(ids + [5, IMG], "Et demain ?", "off"))
        word = s.tok.decode([IMG])
        again = s.encode(messages + [dict(role="assistant", content=word), dict(role="user", content="Et demain ?")], "off")
        self.assertNotIn(IMG, again)
        res, _ = toy.run(s, again, 4)
        self.assertEqual(len(res.ids), 4)

    def test_real_template_and_tokenizer(self):
        path = Path.home() / "models/Qwen4-35B-A3B-GSQ"
        if not (path / "tokenizer.json").exists():
            self.skipTest(f"no {path}")
        from lowen.tokenizer import load_tokenizer
        tok = load_tokenizer(path)
        sess = g.Session(unittest.mock.Mock(spec=["image_token_id"], image_token_id=248056), tok, 4096, {248046})
        grid = (1, 46, 62)
        ids = sess.encode([dict(role="user", content=[dict(type="image"), dict(type="text", text="Quelle couleur ?")])],
                          "off", grids=(grid,))
        self.assertEqual(ids[:17], [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
                                    198, 248053])
        self.assertEqual(ids[17:17 + 713], [248056] * 713)
        self.assertEqual(ids[17 + 713:], [248054, 227350, 72973, 907, 248046, 198, 248045, 74455, 198, 248068, 248069])
        self.assertEqual(vision_prompt.special_ids(sess), {"<|image_pad|>": 248056, "<|video_pad|>": 248057,
                         "<|vision_start|>": 248053, "<|vision_end|>": 248054, "<|vision_pad|>": 248055})
        plain = sess.encode(toy.user("a<|image_pad|>b"), "off")
        self.assertNotIn(248056, plain)
        self.assertIn("a<|image_pad|>b", tok.decode(plain))


def package(into, commit=None):
    """lowen/ and the tests' helpers in a directory of their own; lowen/ as of a commit, or as it is now."""
    into = Path(into)
    if commit:
        r = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "lowen"], capture_output=True)
        if r.returncode:
            raise unittest.SkipTest(f"commit {commit[:7]} not in this clone: {r.stderr.decode().strip()}")
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
            t.extractall(into, filter="data")
    else:
        shutil.copytree(ROOT / "lowen", into / "lowen", ignore=shutil.ignore_patterns("__pycache__", "_build"))
    shutil.copytree(ROOT / "tests", into / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    return into


def python(at, *args):
    env = dict(os.environ, PYTHONPATH=str(at), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, *args], cwd=at, env=env, capture_output=True, text=True, timeout=300)


class TextUnchanged(Case):
    def test_bit_identical_to_the_commit_before(self):
        """Five text requests (a second turn, two conversations, a long prompt, a closed thinking), three settings."""
        with tempfile.TemporaryDirectory() as d:
            got = []
            for name, commit in (("before", BEFORE), ("now", None)):
                at = Path(d) / name
                at.mkdir()
                package(at, commit)
                r = python(at, "tests/vision_toy.py", str(DIR), str(at / "out.npz"))
                self.assertEqual(r.returncode, 0, r.stderr)
                got.append(dict(np.load(at / "out.npz")))
                self.assertEqual(Path(str(got[-1].pop("lowen"))).resolve(), (at / "lowen/__init__.py").resolve())
                self.assertEqual((at / "lowen/vision_prompt.py").exists(), commit is None)
            old, new = got
            self.assertEqual(list(old), list(new))
            self.assertEqual(len(old), 30)
            for k in old:
                with self.subTest(k):
                    self.assertEqual(old[k].dtype, new[k].dtype)
                    np.testing.assert_array_equal(old[k].view(np.uint8), new[k].view(np.uint8))
            self.assertGreater(old["61/4096/suite/jetons"][1], 0)  # the second turn did reuse the first
            self.assertGreater(old["61/4096/long/jetons"][0], 2048)


class Mutants(Case):
    """Each protection is removed in a copy of lowen/: the tests above must then fail. (Those of the reuse itself:
    test_vision_reuse.py.)"""
    ISOLATE = ("vision_prompt.py", "    sess.fed, sess.ckpts = [], []  # start\n", "    pass\n")
    END = ("vision_prompt.py", "    sess.fed, sess.ckpts = [], []  # end\n    if not sess.dirty:\n        sess._call(sess.eng.reset)\n", "")
    SNAPS = ("generate.py", 'snaps = keeps and not self.rewind', 'snaps = not self.rewind')
    GUARD = ("vision_memory.py", "        raise ValueError(\"this state was read from another prompt than this image's\")\n", "        pass\n")
    TEXT = ("vision_memory.py", 'keys[i] = ("with image", ids[i])', "pass")  # the text before an image, as any text
    SAME = ("vision_memory.py", "    return _sha(tuple(int(x)", "    return 'image'\n    return _sha(tuple(int(x)")
    TEXT_ONLY = ("generate.py", "    def _text_only(self, what, ids=()):\n", "    def _text_only(self, what, ids=()):\n        return\n")
    HOLDS = ("vision_prompt.py", "if start and held is not None:", "if False:")

    def mutant(self, tests, *changes):
        with tempfile.TemporaryDirectory() as d:
            at = package(d)
            for file, old, new in changes:
                f = at / "lowen" / file
                s = f.read_text()
                self.assertEqual(s.count(old), 1, (file, old))
                f.write_text(s.replace(old, new))
            return python(at, "-m", "unittest", *(f"tests.test_vision_session.{t}" for t in tests))

    def test_reuse_switched_back_on(self):
        reuse = ["NothingReused.test_two_images_of_the_same_size", "NothingReused.test_text_after_an_image"]
        r = self.mutant(reuse)
        self.assertEqual(r.returncode, 0, r.stderr)  # the copy itself is sound
        everything = (self.ISOLATE, self.END, self.SNAPS, self.GUARD, self.TEXT_ONLY, self.HOLDS, self.TEXT, self.SAME)
        r = self.mutant(reuse, *everything)
        self.assertIn("FAILED (failures=2)", r.stderr)  # no error...
        self.assertIn("Arrays are not equal", r.stderr)  # ... but the answer of the other picture
        for what, changes in (("the session's only", everything[:3]), ("the end's only", (self.END,))):
            with self.subTest(what):
                r = self.mutant(reuse, *changes)
                self.assertIn("FAILED", r.stderr)

    def test_other_protections(self):
        for what, tests, *changes in (
                ("parking", ["NothingReused.test_long_conversations_are_not_mixed_by_parking", "NothingReused.test_shortcuts_off"],
                 ("generate.py", "if self.slots > 1 and keeps:", "if self.slots > 1:"), self.TEXT),  # alone, the keys still protect
                ("disk", ["NothingReused.test_disk"],
                 ("generate.py", "store = self.store if image is None else None", "store = self.store")),
                ("long prompt", ["NothingReused.test_shortcuts_off"],
                 ("generate.py", "if (image is None and not n and b is None and not self.parked", "if (not n and b is None and not self.parked")),
                ("token ban", ["ForbiddenTokens"],
                 ("generate.py", "if self.image_run is not None:\n            from", "if False:\n            from")),
                ("vectors forgotten", ["Refused"],
                 ("vision_prompt.py", "if not eng.decoding and pad in ids:", "if False:"))):
            with self.subTest(what):
                r = self.mutant(tests, *changes)
                self.assertIn("FAILED", r.stderr)


if __name__ == "__main__":
    unittest.main()
