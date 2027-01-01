"""Several questions on one image without reading it again, and one image never taken for another, on the tiny random model of vision_toy.py, through Session -> MLXEngine -> MacEngine.

    python -m unittest -v tests.test_vision_reuse            # VISION_FUZZ=0:300 for more random suites
"""
import gc
import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock
import weakref
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import test_vision_session as base  # noqa: E402
from tests import vision_toy as toy  # noqa: E402

if base.mx is not None:
    import mlx.core as mx
    from lowen import generate as g
    from lowen import vision_memory, vision_prompt
    from tests import vision_fuzz

IMG, A, LYING, B = toy.IMG, (1, 12, 8), (1, 8, 12), base.B
TOL = base.TOL
rel = base.rel


def setUpModule():
    base.setUpModule()


def tearDownModule():
    base.tearDownModule()


def images_in(ids):
    return sum(i == IMG for i in ids)


class Case(base.Case):
    reuse = True

    def open(self, *a, **kw):
        """The session, with the tokens of each engine call in sess.calls: [(ids, decoding)], since the last reset."""
        s = super().open(*a, **kw)
        s.calls, forward = [], s.eng.e.forward

        def noted(ids, cache, decoding, **k):
            s.calls.append((list(ids), decoding))
            return forward(ids, cache, decoding, **k)
        s.eng.e.forward = noted
        return s

    def prompt(self, ids, names=("a",), grids=(A,)):
        v = mx.concatenate([mx.array(toy.image_vectors(n, base.tokens([gr]))) for n, gr in zip(names, grids)])
        return vision_prompt.ImagePrompt(ids, grids, v, IMG)

    def fresh(self, ids, image=None, n=6, chunk=64, budget=4096):
        return toy.run(self.open(chunk, budget), ids, n, image=image)[1]

    def same(self, raw, want):
        self.assertEqual(raw.shape, want.shape)
        self.assertLess(max(rel(a, b) for a, b in zip(raw, want)), TOL)
        np.testing.assert_array_equal(raw.argmax(-1), want.argmax(-1))


class Identity(Case):
    def keys(self, name="a", grid=A, ids=None):
        ids = ids or [7, 8] + [IMG] * 24 + [9, 10]
        return self.prompt(ids, (name,), (grid,)).keys

    def test_keys(self):
        k = self.keys()
        self.assertEqual(k, self.keys())  # the same content, another object
        self.assertEqual(k[-2:], (9, 10))
        for x in k[:-2]:
            self.assertIsInstance(x, tuple)
            self.assertFalse(any(x == i for i in range(-1, 600)))
            with self.assertRaises(Exception):
                mx.array([[x, 3]]).astype(mx.int32)  # no model call takes one
        self.assertEqual(len(set(k)), len(k))
        for other in (self.keys("b"), self.keys(grid=LYING)):  # another picture; the same vectors in another shape
            self.assertEqual(k[:2] + k[-2:], other[:2] + other[-2:])
            self.assertFalse(set(k[2:-2]) & set(other[2:-2]))

    def test_one_bit(self):
        v = toy.image_vectors("a", 24)
        w = v.copy()
        w.view(np.uint32)[23, 63] ^= 1
        self.assertNotEqual(*(vision_memory.fingerprint(mx.array(x), A) for x in (v, w)))

    def test_vectors_changed_afterwards(self):
        """The fingerprint is that of the vectors the model will get, even if the caller writes in its array."""
        v = mx.array(toy.image_vectors("a", 24))
        p = vision_prompt.ImagePrompt([7] + [IMG] * 24, (A,), v, IMG)
        v[3] = 0
        self.assertEqual(vision_memory.fingerprint(p.vectors, A), p.keys[1][0])

    def test_two_images_and_time(self):
        p = self.prompt([7] + [IMG] * 24 + [8] + [IMG] * 24, ("a", "b"), (A, A))
        alone = self.prompt([7] + [IMG] * 24, ("b",))
        self.assertEqual(p.keys[26:], alone.keys[1:])
        self.assertNotEqual(p.keys[1:25], alone.keys[1:])
        v = mx.random.normal((2048, 2048))
        mx.eval(v)
        t = time.perf_counter()
        vision_memory.fingerprint(v, (1, 64, 128))
        print(f"\nfingerprint of 2048 vectors of 2048: {(time.perf_counter() - t) * 1000:.0f} ms", flush=True)

    def test_each_comparison(self):
        """The three places where the session compares: each on its own, without what the others would catch."""
        s = self.open(64)
        ids, a = self.image(s, before="Regarde. " * 12)
        b = self.prompt(ids, ("b",))
        toy.run(s, ids, image=a)
        n, whole = len(ids), len(ids) + 5
        again = list(a.keys) + s.fed[n:] + [40]
        other = list(b.keys) + s.fed[n:] + [40]
        self.assertEqual((len(s.fed), len(s.ckpts)), (whole, 1))
        self.assertEqual(s._usable(s.fed, s.ckpts, again), whole)
        self.assertEqual(s._usable(s.fed, s.ckpts, other), 0)
        self.assertEqual(s._usable(s.fed, s.ckpts, ids + s.fed[n:] + [40]), 0)  # plain tokens: forgotten keys
        self.assertIs(s._matching_snapshot(s.ckpts, again, whole), s.ckpts[0])
        self.assertIsNone(s._matching_snapshot(s.ckpts, other, whole))
        self.assertIsNone(s._matching_snapshot(s.ckpts, ids, whole))


class Reused(Case):
    def test_second_question(self):
        for chunk, budget in ((4096, 4096), (64, 4096), (37, 32), (13, 32)):
            for how in ("next turn", "written again", "asked again"):
                with self.subTest(chunk=chunk, budget=budget, how=how):
                    s = self.open(chunk, budget)
                    ids, a = self.image(s, before="Regarde bien ceci. " * 4)
                    res, _ = toy.run(s, ids, image=a)
                    if how == "next turn":
                        ids2 = s.next_turn(ids + res.ids, "Et sa taille ?", "off", images=True)
                    elif how == "written again":  # as the server does: the answer's tokens may change
                        ids2 = s.encode(base.picture("Que vois-tu ?", A, before="Regarde bien ceci. " * 4)
                                        + [dict(role="assistant", content="Un chat."), dict(role="user", content="Et sa taille ?")],
                                        "off", grids=(A,))
                    else:
                        ids2 = ids
                    second = self.prompt(ids2)  # the same content: another object
                    before = len(s.calls)
                    res2, raw = toy.run(s, ids2, image=second)
                    self.assertGreaterEqual(res2.reused_tokens, s._prompt_cut(ids))
                    self.assertEqual(images_in(ids2[:res2.reused_tokens]), 24)
                    read = sum((c for c, decoding in s.calls[before:] if not decoding), [])
                    self.assertEqual(read, ids2[res2.reused_tokens:])
                    self.assertEqual(images_in(read), 0)  # not one image token read again
                    self.same(raw, self.fresh(ids2, second, chunk=chunk, budget=budget))

    def replay(self, chunk, budget, ids, image, calls):
        """The logits of a new engine that reads everything, image included, in the calls given."""
        s = self.open(chunk, budget)
        s.eng.image = image
        for part, decoding in calls:
            h = s.eng.step(part[0]) if decoding else s.eng.prefill(part)
            mx.eval(h)
            s.eng.update_cache()
        return np.array(s.eng.logits(h))

    def test_reused_is_the_same_to_the_bit_as_read_again(self):
        """Read again in the same calls: the same logits, to the bit. Read again in other calls: text and images drift
        alike (measured)."""
        drift = dict(text=[], image=[])
        for chunk, budget in ((4096, 4096), (64, 4096), (37, 32)):
            for q in ("And its size?", "Describe the scene. " * 9, "Why?", "Compare the two. " * 3):
                for kind in drift:
                    s = self.open(chunk, budget)
                    image = lambda i: self.prompt(i) if kind == "image" else None  # noqa: B023, E731
                    ids = (self.image(s, before="Regarde bien ceci. " * 4)[0] if kind == "image"
                           else s.encode(toy.user("Regarde bien ceci. " * 5 + "Que vois-tu ?"), "off"))
                    res, _ = toy.run(s, ids, image=image(ids))
                    ids2 = s.next_turn(ids + res.ids, q, "off", images=True)
                    res2, raw = toy.run(s, ids2, 1, image=image(ids2))
                    self.assertEqual(res2.reused_tokens, len(ids) + 5)
                    self.assertEqual(sum((c for c, _ in s.calls), []), ids2)
                    with self.subTest(kind=kind, chunk=chunk, budget=budget, q=q):
                        np.testing.assert_array_equal(raw[0], self.replay(chunk, budget, ids2, image(ids2), s.calls))
                    drift[kind].append(rel(raw[0], self.fresh(ids2, image(ids2), 1, chunk, budget)[0]))
        print("\nreused / read again in other calls, relative error: " + " ; ".join(
            f"{k} median {np.median(v):.1e}, worst {max(v):.1e}" for k, v in drift.items()), flush=True)
        self.assertLess(max(drift["image"]), TOL)

    def test_another_image_later_in_the_conversation(self):
        s = self.open(64)
        ids, a = self.image(s, before="Regarde bien ceci. " * 4)
        toy.run(s, ids, image=a)
        talk = base.picture("Que vois-tu ?", A, before="Regarde bien ceci. " * 4) + [dict(role="assistant", content="Un chat.")]
        ids2 = s.encode(talk + base.picture("Et là ?", A), "off", grids=(A, A))
        want = {}
        for second in ("b", "a", "b"):
            before, both = len(s.calls), self.prompt(ids2, ("a", second), (A, A))
            res, raw = toy.run(s, ids2, image=both)
            want.setdefault(second, self.fresh(ids2, both))
            self.same(raw, want[second])
            self.assertEqual(images_in(ids2[:res.reused_tokens]), 24)  # the first only
            self.assertEqual(sum(images_in(c) for c, _ in s.calls[before:]), 24)
        self.assertGreater(rel(want["a"], want["b"]), 100 * TOL)
        res, _ = toy.run(s, ids2, image=self.prompt(ids2, ("b", "a"), (A, A)))  # swapped
        self.assertEqual(res.reused_tokens, 0)

    def test_closed_thinking_then_a_question(self):
        s = self.open(37, 32)
        ids, a = self.image(s, think="model")
        res, _ = toy.run(s, ids, 90, image=a, think=g.Think("model", 3))
        self.assertEqual(res.think_cut, "tokens")
        ids2 = s.next_turn(ids + res.ids, "Et sa taille ?", "off", images=True)
        second = self.prompt(ids2)
        res2, raw = toy.run(s, ids2, image=second)
        self.assertEqual(images_in(ids2[:res2.reused_tokens]), 24)
        self.same(raw, self.fresh(ids2, second, chunk=37, budget=32))

    def test_set_aside(self):
        """A long conversation with an image comes back after another image and after text; the vectors do not stay."""
        s = self.open(512)
        ids, a = self.image(s, before="Regarde. " * 130)
        self.assertGreater(len(ids), g.PFX_PARK_MIN)
        b, text = self.prompt(ids, ("b",)), s.encode(toy.user("Il pleut. " * 120), "off")
        res, _ = toy.run(s, ids, image=a)
        for name, other, image in (("text", text, None), ("b", ids, b)):
            with self.subTest(name):
                toy.run(s, other, image=image)
                self.assertEqual(len(s.parked), 1)
                ids2 = s.next_turn(ids + res.ids, "Et sa taille ?", "off", images=True)
                second = self.prompt(ids2)
                res2, raw = toy.run(s, ids2, image=second)
                self.assertGreater(res2.reused_tokens, len(ids))
                self.same(raw, self.fresh(ids2, second, chunk=512))
                toy.run(s, ids, image=a)
        gone = [weakref.ref(x) for x in (a, b, second)]
        del a, b, second, image
        gc.collect()
        self.assertEqual([x() for x in gone], [None] * 3)

    def test_cut_in_the_middle_of_an_image(self):
        s = self.open(13)
        ids, a = self.image(s, before="Regarde. ")
        b = self.prompt(ids, ("b",))
        want = {x: self.fresh(ids, x, chunk=13) for x in (a, b)}
        first = ids.index(IMG)
        for then in (a, b):
            n = [0]

            def stop():
                n[0] += 13
                return n[0] > first + 24
            self.assertEqual(list(s.stream(ids, 3, image=a, cancel=stop))[-1][1].finish_reason, "cancelled")
            inside = images_in(ids[:len(s.fed)])
            self.assertTrue(0 < inside < 24, inside)
            res, raw = toy.run(s, ids, image=then)
            self.assertEqual(images_in(ids[:res.reused_tokens]), inside if then is a else 0)
            self.same(raw, want[then])
            s.eng.reset()
            s.fed, s.ckpts = [], []


class NeverMixed(Case):
    def test_twenty_four_trials(self):
        """Images of the same size one after the other, short and long prompts, restarts in between: every logit is
        that of an engine that saw only this image."""
        with tempfile.TemporaryDirectory() as d:
            store = lambda: g.promptstore.PromptStore(d, "essai", spare_gb=0)  # noqa: E731
            s, trials = self.open(512, store=store()), 0
            for before in ("Regarde ceci : ", "Regarde. " * 130):
                ids, _ = self.image(s, before=before)
                want = {n: self.fresh(ids, self.prompt(ids, (n,)), chunk=512) for n in "abc"}
                far = min(rel(want[x], want[y]) for x, y in ("ab", "ac", "bc"))
                self.assertGreater(far, 10 * TOL)  # long texts thin the picture out
                for i, n in enumerate("abacbbcaabcb"):
                    if i in (3, 5, 8):  # the same picture before and after a restart, then another one
                        s = self.open(512, store=store())
                    self.same(toy.run(s, ids, image=self.prompt(ids, (n,)))[1], want[n])
                    trials += 1
            self.assertEqual(trials, 24)

    def test_same_tokens_other_shape(self):
        s = self.open(64)
        ids, a = self.image(s)
        lying = self.prompt(ids, grids=(LYING,))  # the same vectors, 4 rows of 6 in place of 6 rows of 4
        want = self.fresh(ids, lying)
        self.assertGreater(rel(want, self.fresh(ids, a)), 10 * TOL)
        toy.run(s, ids, image=a)
        res, raw = toy.run(s, ids, image=lying)
        self.assertEqual(res.reused_tokens, 0)
        self.same(raw, want)

    def test_text_and_images_share_nothing(self):
        s = self.open(64)
        ids, a = self.image(s, before="Regarde bien ceci, et prends ton temps. " * 4)
        text = ids[:ids.index(IMG)] + [40, 41, 42] + ids[-20:]
        want, want_a = self.fresh(text), self.fresh(ids, a)
        toy.run(s, ids, image=a)
        res, raw = toy.run(s, text)
        self.assertEqual(res.reused_tokens, 0)
        np.testing.assert_array_equal(raw, want)  # to the bit: images leave no trace in a text answer
        res, raw = toy.run(s, ids, image=a)
        self.assertEqual(res.reused_tokens, 0)
        np.testing.assert_array_equal(raw, want_a)
        toy.run(s, ids[:ids.index(IMG)], 1)
        self.assertEqual(toy.run(s, ids, image=a)[0].reused_tokens, 0)

    def test_disk(self):
        """A first message that holds an image, over 2048 tokens: the disk is neither written nor read."""
        with tempfile.TemporaryDirectory() as d:
            store = g.promptstore.PromptStore(d, "essai", spare_gb=0)
            s = self.open(512, store=store)
            ids = s.encode(base.picture("Alors ? " * 260, A) + toy.user("Oui ?"), "off", grids=(A,))
            ids = ids[ids.index(s.turn_id, 1):]
            self.assertIsNotNone(g.promptstore.boundary(ids, s.turn_id))
            a, b = self.prompt(ids), self.prompt(ids, ("b",))
            want = self.fresh(ids, b, chunk=512)
            self.assertGreater(rel(want, self.fresh(ids, a, chunk=512)), 5 * TOL)
            load, save = store.load, store.save
            store.load, store.save = unittest.mock.Mock(side_effect=load), unittest.mock.Mock(side_effect=save)
            with redirect_stderr(StringIO()):
                toy.run(s, ids, image=a)
                again = self.open(512, store=store)  # a restart
                res, raw = toy.run(again, ids, image=b)
            self.same(raw, want)
            self.assertEqual((res.reused_tokens, list(Path(d).iterdir())), (0, []))
            self.assertEqual((store.load.call_count, store.save.call_count), (0, 0))

    def test_random_suites(self):
        first, last = map(int, os.environ.get("VISION_FUZZ", "0:25").split(":"))
        out = vision_fuzz.campaign(base.DIR, first, last)
        print(f"\n{out}", flush=True)
        self.assertEqual(out["wrong"], [])
        for what in ("image tokens reused", "swapped", "unparked", "restored", "restarts", "loaded from disk", "fail", "cancel"):
            self.assertGreater(out["count"].get(what, 0), 0, what)


class EngineRefuses(Case):
    """Without the session's comparisons: the engine alone."""

    def test_forward(self):
        s = self.open(64)
        ids, a = self.image(s)
        b, eng = self.prompt(ids, ("b",)), s.eng.e
        cut = ids.index(IMG) + 5
        cache = eng.new_cache()
        mx.eval(eng.forward(ids[:cut], cache, False, image=a))
        for image, why in ((b, "another prompt"), (self.prompt(ids, grids=(LYING,)), "another prompt"), (None, "holds an image")):
            with self.assertRaisesRegex(ValueError, why):
                eng.forward(ids[cut:], cache, False, **(dict(image=image) if image else {}))
        mx.eval(eng.forward(ids[cut:], cache, False, image=self.prompt(ids)))  # the same content
        mx.eval(eng.forward([40], cache, True, image=a))
        for token, ok in ((41, False), (40, True)):  # the next prompt must hold what the model had written
            more = self.prompt(ids + [token, 50, 51])
            if ok:
                mx.eval(eng.forward([50, 51], cache, False, image=more))
            else:
                with self.assertRaisesRegex(ValueError, "another prompt"):
                    eng.forward([50, 51], cache, False, image=more)

    def test_checkpoints(self):
        s = self.open(64)
        ids, a = self.image(s)
        snaps = {}
        for name in "ab":
            s.eng.reset()
            s.eng.image = self.prompt(ids, (name,))
            mx.eval(s.eng.prefill(ids))
            snaps[name] = s.eng.snapshot()
        s.eng.restore(snaps["b"])
        with self.assertRaisesRegex(RuntimeError, "another image"):
            s.eng.restore(snaps["a"])
        s.eng.image = None
        s.eng.reset()
        mx.eval(s.eng.prefill([40] * len(ids)))
        with self.assertRaisesRegex(RuntimeError, "another image"):
            s.eng.restore(snaps["a"])
        text = s.eng.snapshot()
        self.assertEqual(set(text), {"pos", "st"})
        s.eng.restore(text)


class Kept(Case):
    """The vectors kept by Eyes."""

    def eyes(self, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        weights = self.dir / "mmproj.gguf"
        weights.write_bytes(b"x")
        encode = lambda patches, grid, mmproj: mx.array(patches[::4, :64])  # noqa: E731
        patch = unittest.mock.patch("lowen.vision.encode", side_effect=encode)
        self.encode = patch.start()
        self.addCleanup(patch.stop)
        return vision_memory.Eyes(weights, **kw)

    def picture(self, name, color, size=(256, 256)):
        from PIL import Image
        Image.new("RGB", size, color).save(self.dir / name)
        return self.dir / name

    def test_once_and_by_content(self):
        eyes = self.eyes()
        f = self.picture("a.png", "red")
        red = eyes(f)
        self.assertIs(eyes(f), red)
        self.assertIs(eyes(f.read_bytes()), red)
        self.assertEqual(eyes.readings, 1)
        self.picture("a.png", "blue")  # the same name and size, another picture
        blue = eyes(f)
        self.assertGreater(rel(np.array(blue.embeddings), np.array(red.embeddings)), 0.1)
        self.assertEqual(eyes.readings, 2)
        eyes.max_tokens = 1024
        eyes(f)
        self.assertEqual(eyes.readings, 3)
        os.utime(eyes.mmproj, ns=(1, 1))  # another file of the eyes
        eyes(f)
        self.assertEqual(eyes.readings, 4)

    def test_bounded(self):
        eyes = self.eyes(keep_tokens=200)
        f = [self.picture(f"{i}.png", (i, 9, 9)) for i in range(5)]  # 64 tokens each
        for x in f[:3] + [f[0]] + f[3:4]:
            eyes(x)
            self.assertLessEqual(eyes.tokens, 200)
        self.assertEqual((eyes.readings, len(eyes.kept)), (4, 3))
        eyes(f[0])  # used again: it stayed, and the second left
        self.assertEqual(eyes.readings, 4)
        eyes(f[1])
        self.assertEqual(eyes.readings, 5)
        self.assertEqual(eyes(self.picture("grande.png", "red", (512, 512))).embeddings.shape[0], 256)
        self.assertEqual(eyes.tokens, 0)
        eyes(f[0])
        eyes.clear()
        self.assertEqual(eyes.tokens, 0)


STORE = """
import sys, numpy as np
from pathlib import Path
from lowen import generate as g
from tests import vision_toy as toy
d = Path(sys.argv[1])
eng = g.MLXEngine(d, 2e-4, tokenizer=toy.Tok())
s = g._make_session(dict(id="jouet", path=d, cfg=toy.CFG), dict(engine="mlx", cache_gb=2e-4, max_ctx=8192), eng, toy.Tok(), "mlx", 8192)
raw, logits = [], eng.logits
eng.logits = lambda h: (raw.append(np.array(logits(h))), logits(h))[1]
ids = s.encode([dict(role="system", content="Sois bref. " * 250)] + toy.user("Bonjour"), "off")
ids = ids[ids.index(s.turn_id, 1):]
res = [v for k, v in s.stream(ids, 6) if k == "done"][0]
np.savez(sys.argv[2], raw=np.array(raw), ids=np.array(res.ids), reused=res.reused_tokens, tag=s.store.tag)
s.close()
"""


class DiskStatesStillRead(Case):
    def test_files_of_the_commit_before_images(self):
        """A state saved by v0.5.1 is found, loaded and used by this code, to the bit; and the other way round."""
        with tempfile.TemporaryDirectory() as d:
            d, got = Path(d), {}
            for name, commit in (("before", base.BEFORE), ("now", None)):
                (d / name).mkdir()
                base.package(d / name, commit)
            for home, order in (("h1", ("before", "before", "now")), ("h2", ("now", "before"))):
                files = None
                for i, who in enumerate(order):
                    with unittest.mock.patch.dict(os.environ, LOWEN_HOME=str(d / home)):
                        r = base.python(d / who, "-c", STORE, str(base.DIR), str(d / "out.npz"))
                    self.assertEqual(r.returncode, 0, r.stderr)
                    got[home, i] = dict(np.load(d / "out.npz"))
                    now = {p.name: p.read_bytes() for p in (d / home / "prompts").rglob("*") if p.is_file()}
                    self.assertEqual(len(now), 2)
                    self.assertEqual(files or now, now)  # found again, not written again
                    files = now
            self.assertEqual([int(x["reused"]) > 2048 for x in got.values()], [False, True, True, False, True])
            self.assertEqual(len({str(x["tag"]) for x in got.values()}), 1)
            for x, y in ((("h1", 1), ("h1", 2)), (("h1", 0), ("h2", 0)), (("h1", 1), ("h2", 1))):
                np.testing.assert_array_equal(got[x]["raw"], got[y]["raw"])
                np.testing.assert_array_equal(got[x]["ids"], got[y]["ids"])


class WayBack(unittest.TestCase):
    def test_switch(self):
        """LOWEN_IMAGE_REUSE=0; what it gives back is tested by test_vision_session.py."""
        for value, want in ((None, "True"), ("1", "True"), ("0", "False")):
            env = {k: v for k, v in os.environ.items() if k != "LOWEN_IMAGE_REUSE"} | ({} if value is None else dict(LOWEN_IMAGE_REUSE=value))
            with unittest.mock.patch.dict(os.environ, env, clear=True):
                r = base.python(base.ROOT, "-c", "from lowen.generate import MLXEngine as E; print(E.image_reuse)")
            self.assertEqual(r.stdout.strip(), want, r.stderr)


class Sabotage(Case):
    """The identity of the image is taken out of each place where it counts, one place at a time, in a copy of lowen/:
    a test above must fail. Then with the engine's own check out too: the answer of the other picture."""
    BLIND = "(lambda k: k[1:] if isinstance(k, tuple) else k)"  # an image token without its fingerprint
    ACTIVE = ("generate.py", "if self.fed[i] != keys[i]), top)", f"if {BLIND}(self.fed[i]) != {BLIND}(keys[i])), top)")
    PARKED = ("generate.py", "if fed[i] != ids[i]), top)", f"if {BLIND}(fed[i]) != {BLIND}(ids[i])), top)")
    CHECKPOINT = ("generate.py", 'tuple(ids[:pos]) != c["ids"]', f'[*map({BLIND}, ids[:pos])] != [*map({BLIND}, c["ids"])]')
    DISK = ("generate.py", "store = self.store if image is None else None", "store = self.store")
    DISK_ENGINE = ("generate.py", '        self._text_only("saved prompt")\n', "")  # twice: save and load
    DISK_LOADED = ("vision_memory.py", """raise ValueError("this state was read from another prompt than this image's (as text)")""",
                   "attn.image_read = Read()")  # a state from the disk bears no mark: taken for text
    FED = ("generate.py", "self.fed += keys[n:n + len(part)]", "self.fed += part")
    SAVED = ("generate.py", "ids=tuple(keys[:n])", "ids=tuple(ids[:n])")
    PRINT = ("vision_memory.py", "tuple(vectors.shape), _bytes(np.array(vectors.astype(mx.float32))))", "0)")
    GRID = ("vision_memory.py", "return _sha(tuple(int(x) for x in grid), ", "return _sha(")
    TEXT = ("vision_memory.py", 'keys[i] = ("with image", ids[i])', "pass")
    ENGINE = ("vision_memory.py", "        raise ValueError(\"this state was read from another prompt than this image's\")\n", "        pass\n")
    SNAPSHOT = ("vision_memory.py", '        raise RuntimeError("this checkpoint is of another image or conversation")\n', "        pass\n")
    EYES = ("vision_memory.py", "_bytes(patches), tuple(grid)", "tuple(grid)")
    EYES_FILE = ("vision_memory.py", "st.st_size, st.st_mtime_ns)", "0)")

    def sabotage(self, *changes, tests):
        with tempfile.TemporaryDirectory() as d:
            at = base.package(d)
            for file, old, new in changes:
                f = at / "lowen" / file
                s = f.read_text()
                self.assertEqual(s.count(old), 2 if old == self.DISK_ENGINE[1] else 1, (file, old))
                f.write_text(s.replace(old, new))
            with unittest.mock.patch.dict(os.environ, VISION_FUZZ="0:12"):
                r = base.python(at, "-W", "ignore", "-m", "unittest", *(f"tests.test_vision_reuse.{t}" for t in tests))
        failed = sorted({line.split()[1] for line in r.stderr.splitlines() if line.startswith(("FAIL:", "ERROR:"))})
        return r, failed

    CAUGHT = dict(ACTIVE="Reused.test_cut_in_the_middle_of_an_image", PARKED="Reused.test_set_aside",
                  CHECKPOINT="Identity.test_each_comparison", DISK="NeverMixed.test_disk", FED="Reused.test_second_question",
                  SAVED="Reused.test_second_question", PRINT="NeverMixed.test_twenty_four_trials",
                  GRID="NeverMixed.test_same_tokens_other_shape", TEXT="NeverMixed.test_text_and_images_share_nothing",
                  ENGINE="EngineRefuses.test_forward", SNAPSHOT="EngineRefuses.test_checkpoints",
                  EYES="Kept.test_once_and_by_content", EYES_FILE="Kept.test_once_and_by_content")

    def test_each_alone(self):
        r, failed = self.sabotage(tests=sorted(set(self.CAUGHT.values())))
        self.assertEqual((r.returncode, failed), (0, []), r.stderr)  # the copy itself is sound
        for name, test in self.CAUGHT.items():
            with self.subTest(name):
                r, failed = self.sabotage(getattr(self, name), tests=(test,))
                self.assertEqual(failed, [test.split(".")[1]], r.stderr)

    def test_without_the_engine_either(self):
        """The tests see the confusion itself: an answer, no error, and it is the other picture's."""
        trials, disk, fuzz = "NeverMixed.test_twenty_four_trials", "NeverMixed.test_disk", "NeverMixed.test_random_suites"
        report = []
        for name, changes, tests in (
                ("session", (self.ACTIVE, self.PARKED, self.CHECKPOINT, self.ENGINE, self.SNAPSHOT), (trials, fuzz)),
                ("fingerprint", (self.PRINT,), (trials, fuzz)),
                ("disk", (self.DISK, self.DISK_ENGINE, self.DISK_LOADED), (disk,))):
            with self.subTest(name):
                r, failed = self.sabotage(*changes, tests=tests)
                self.assertEqual(len(failed), len(tests), r.stderr[-3000:])
                self.assertNotIn("ERROR:", r.stderr)
                wrong = r.stdout.count("'far':")
                report.append(f"{name:11s} {', '.join(failed)}" + (f" ; random suites: {wrong} confusions" if fuzz in tests else ""))
                if fuzz in tests:
                    self.assertGreater(wrong, 0)
        print("\n" + "\n".join(report), flush=True)


if __name__ == "__main__":
    unittest.main()
