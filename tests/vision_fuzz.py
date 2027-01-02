"""Random suites of requests on one session of the toy model, each answer compared with that of an engine that has
never seen anything else, and with that of the same prompt on another picture of the same size: images of the same size or not, questions after an image, the image of an old conversation
swapped for another, text, cancelled and failed requests, old conversations taken up again, restarts.

    python tests/vision_fuzz.py <first seed> <last seed, not included>      # or through tests/test_vision_reuse.py

The thresholds of the session (conversation set aside, first message kept on disk) are lowered to the toy's sizes.
"""
import io
import random
import sys
import tempfile
import time
from collections import Counter
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx  # noqa: E402

from lowen import generate as g  # noqa: E402
from lowen import promptstore, vision_prompt  # noqa: E402
from tests import vision_toy as toy  # noqa: E402

TOL = 1e-4  # between the same tokens read in other chunks
NO_EFFECT = 1e-5  # two new engines, one picture each, closer than this: the model no longer looks at it (the selector at 32
# tokens and a long text after the image: 1e-7, rounding; otherwise 1e-3 and more). Counted apart: nothing to tell.
NEARER = 5  # the answer is at least this many times nearer to its own picture's than to another one's
TIE = 1e-3  # two first choices closer than this may swap (relative to the logits' spread)
GRIDS = {"a": (1, 8, 12), "b": (1, 8, 12), "c": (1, 8, 12), "couche": (1, 12, 8), "grande": (1, 8, 20)}
SYSTEMS = ("", "Be brief. " * 9, "Answer in verse. " * 7)
QUESTIONS = ("Que vois-tu ?", "Quelle couleur ?", "Et sa taille ? " * 6)
PARK_MIN, STORE_MIN = 120, 60


def small_thresholds():
    """Conversations of a few hundred tokens are set aside, first messages of 60 tokens go on disk."""
    old = g.PFX_PARK_MIN, promptstore.boundary.__defaults__
    g.PFX_PARK_MIN, promptstore.boundary.__defaults__ = PARK_MIN, (STORE_MIN,)

    def back():
        g.PFX_PARK_MIN, promptstore.boundary.__defaults__ = old
    return back


def vectors(name):
    t, h, w = GRIDS[name]
    return mx.array(toy.image_vectors("couche" if name == "couche" else name, t * h * w // 4))


def strip_header(sess, ids):
    """Without the toy template's own short system message: the conversation's first message comes first."""
    return ids[ids.index(sess.turn_id, 1):]


class Talk:
    """A conversation: its messages (images by name), and the exact tokens after its last answer."""

    def __init__(self, messages, names, history=None):
        self.messages, self.names, self.history = messages, names, history

    def parts(self):
        return [dict(m, content=[dict(type="image") if isinstance(p, tuple) else dict(type="text", text=p) for p in m["content"]])
                if isinstance(m["content"], list) else m for m in self.messages]


class Suite:
    def __init__(self, directory, seed, log=None):
        self.dir, self.rng, self.log = directory, random.Random(seed), log
        self.chunk, self.budget = self.rng.choice(((4096, 4096), (64, 4096), (37, 32), (13, 4096), (4096, 32)))
        self.store_dir = tempfile.TemporaryDirectory()
        self.count, self.worst, self.wrong = Counter(), dict(text=0.0, images=0.0), []
        self.talks, self.known, self.margin = [], {}, float("inf")
        self.sess = self.open()

    def open(self, store=True):
        s = toy.session(self.dir, self.chunk, self.budget,
                        store=promptstore.PromptStore(self.store_dir.name, "essai", spare_gb=0) if store else None)
        s.eng.enable_vision()
        if store:  # only the session under test
            unpark, restore = s.eng.unpark, s.eng.restore
            s.eng.unpark = lambda c: (self.count.update(["unparked"]), unpark(c))[1]
            s.eng.restore = lambda c: (self.count.update(["restored"]), restore(c))[1]
            load = s.store.load

            def counted(*a):
                ok = load(*a)
                self.count["loaded from disk"] += ok is True
                return ok
            s.store.load = counted
        return s

    # ---- the requests ----
    def encode(self, talk, think="off"):
        grids = [GRIDS[n] for n in talk.names] or None
        return strip_header(self.sess, self.sess.encode(talk.parts(), think, grids=grids))

    def prompt(self, ids, names):
        if not names:
            return None
        v = mx.concatenate([vectors(n) for n in names])
        return vision_prompt.ImagePrompt(ids, [GRIDS[n] for n in names], v, toy.IMG)

    def new(self, images):
        r = self.rng
        names = [r.choice(list(GRIDS)) for _ in range(images)]
        system = r.choice(SYSTEMS)
        messages = [dict(role="system", content=system)] if system else []
        before = r.choice(("", "Regarde ceci. ", "Regarde bien ceci. " * 8))
        content = [before] * bool(before) + [(n,) for n in names] + [r.choice(QUESTIONS)]
        return Talk(messages + [dict(role="user", content=content if names else "".join(content))], names)

    def another(self):
        """(a conversation, its ids)"""
        r, kind = self.rng, self.rng.random()
        if not self.talks or kind < 0.3:
            t = self.new(r.choice((0, 1, 1, 1, 2)))
            self.count["new"] += 1
            return t, self.encode(t)
        old = r.choice(self.talks[-5:])
        if kind < 0.5 and old.names:  # the same tokens, another picture
            i = r.randrange(len(old.names))
            name = r.choice([n for n in GRIDS if np.prod(GRIDS[n]) == np.prod(GRIDS[old.names[i]])])
            names = old.names[:i] + [name] + old.names[i + 1:]
            left = iter(names)
            messages = [dict(m, content=[(next(left),) if isinstance(p, tuple) else p for p in m["content"]])
                        if isinstance(m["content"], list) else m for m in old.messages]
            t = Talk(messages, names, old.history)
            self.count["swapped"] += 1
            if old.history and r.random() < 0.5:
                ids = self.sess.next_turn(old.history, r.choice(QUESTIONS), "off", images=True)
                return Talk(messages + [dict(role="user", content="?")], names, old.history), ids
            return t, self.encode(t)
        if kind < 0.6:  # asked again
            self.count["again"] += 1
            return old, self.encode(old)
        question = r.choice(QUESTIONS)
        if kind < 0.8 and old.history:  # the next turn, on the tokens the model wrote
            self.count["next turn"] += 1
            return (Talk(old.messages + [dict(role="assistant", content="Bien."), dict(role="user", content=question)], old.names),
                    self.sess.next_turn(old.history, question, "off", images=True))
        more = [r.choice(list(GRIDS))] if r.random() < 0.3 else []  # the next turn, written again from the messages
        t = Talk(old.messages + [dict(role="assistant", content="Bien."),
                                 dict(role="user", content=[(n,) for n in more] + [question] if more else question)], old.names + more)
        self.count["written again"] += 1
        return t, self.encode(t)

    def step(self):
        r = self.rng
        if r.random() < 0.08:
            self.sess.close()
            self.sess = self.open()
            self.count["restarts"] += 1
        talk, ids = self.another()
        if len(ids) > 2500:
            return
        image, how = self.prompt(ids, talk.names), r.random()
        if how < 0.24:
            return self.cut_short(ids, image, ("cancel", "close", "abandon", "fail")[int(how / 0.06)])
        n = r.choice((1, 3, 5))
        res, raw = toy.run(self.sess, ids, n, image=image)
        talk.history = list(ids) + res.ids
        self.talks.append(talk)
        self.count["answers"] += 1
        self.count["reused"] += res.reused_tokens
        if image is not None:
            self.count["answers with images"] += 1
            self.count["image tokens"] += sum(i == toy.IMG for i in ids)
            self.count["image tokens reused"] += sum(i == toy.IMG for i in ids[:res.reused_tokens])
        self.compare(ids, talk.names, n, res, raw)
        if talk.names:
            self.tell_apart(ids, talk.names, res, raw)

    def cut_short(self, ids, image, how):
        self.count[how] += 1
        left = self.rng.randrange(1, 9)
        calls = [0]

        def tick():
            calls[0] += 1
            return calls[0] > left
        it = self.sess.stream(ids, 5, g.Sampling(), image=image, cancel=tick if how == "cancel" else lambda: False)
        if how == "cancel":
            return list(it) and None
        if how == "fail":
            forward = self.sess.eng.e.forward

            def broken(*a, **kw):
                if tick():
                    raise OSError("disk")
                return forward(*a, **kw)
            self.sess.eng.e.forward = broken
            try:
                list(it)
            except OSError:
                pass
            finally:
                self.sess.eng.e.forward = forward
            return
        for _ in range(left):
            if next(it, None) is None:
                break
        if how == "close":
            it.close()
        else:
            self.abandoned = it  # ends when the next one replaces it, in the middle of something else

    # ---- the engine that has seen nothing ----
    def fresh(self, ids, names, n):
        key = (tuple(ids), tuple(names), n)
        if key not in self.known:
            s = self.open(store=False)
            self.known[key] = toy.run(s, ids, n, image=self.prompt(ids, names))
            s.close()
        return self.known[key]

    def compare(self, ids, names, n, res, raw):
        want, ref = self.fresh(ids, names, n)
        for i, (x, y) in enumerate(zip(raw, ref)):
            far = float(np.linalg.norm(x - y) / np.linalg.norm(y))
            kind = "images" if names else "text"
            self.worst[kind] = max(self.worst[kind], far)
            a, b = int(x.argmax()), int(y.argmax())
            if far >= TOL or (a != b and abs(y[a] - y[b]) > TIE * np.abs(y).max()):
                self.wrong.append(dict(answer=self.count["answers"], token=i, far=far, images=names, reused=res.reused_tokens))
                return
            if i < min(len(res.ids), len(want.ids)) and res.ids[i] != want.ids[i]:
                self.count["ties"] += 1
                return  # from here on the two answers go different ways

    def tell_apart(self, ids, names, res, raw):
        """A weak picture in a long text could change the logits by less than TOL: then compare() would prove nothing."""
        i = self.rng.randrange(len(names))
        other = self.rng.choice([n for n in GRIDS if n != names[i] and np.prod(GRIDS[n]) == np.prod(GRIDS[names[i]])] or [None])
        if other is None:
            return
        right, wrong = (self.fresh(ids, x, 1)[1][0] for x in (names, names[:i] + [other] + names[i + 1:]))
        near, far = (float(np.linalg.norm(raw[0] - x)) for x in (right, wrong))
        if np.linalg.norm(right - wrong) < NO_EFFECT * np.linalg.norm(right):
            self.count["picture without effect"] += 1
            return
        self.count["told apart"] += 1
        self.margin = min(self.margin, far / max(near, 1e-12))
        if far < NEARER * near:
            self.wrong.append(dict(answer=self.count["answers"], far=near / far, images=names, other=other, reused=res.reused_tokens))

    def play(self, steps):
        for _ in range(steps):
            self.step()
        self.abandoned = None
        self.sess.close()
        self.count["saved on disk"] += len(list(Path(self.store_dir.name).glob("*.json")))
        self.store_dir.cleanup()
        return self


def campaign(directory, first, last, steps=10):
    """-> dict(suites, count, worst, wrong: the confusions, by seed)"""
    back, total, worst, margin, wrong = small_thresholds(), Counter(), dict(text=0.0, images=0.0), float("inf"), []
    try:
        with redirect_stderr(io.StringIO()):
            for seed in range(first, last):
                s = Suite(directory, seed).play(steps)
                total += s.count
                worst = {k: max(v, s.worst[k]) for k, v in worst.items()}
                margin = min(margin, s.margin)
                wrong += [dict(w, seed=seed) for w in s.wrong]
    finally:
        back()
    return dict(suites=last - first, count=dict(total), worst=worst, margin=margin, wrong=wrong)


if __name__ == "__main__":
    t = time.time()
    with tempfile.TemporaryDirectory() as d:
        toy.write(d)
        out = campaign(d, int(sys.argv[1]), int(sys.argv[2]))
    print(f"{out['suites']} suites (seeds {sys.argv[1]}..{int(sys.argv[2]) - 1}), {time.time() - t:.0f} s: "
          f"{len(out['wrong'])} confusions, worst relative error {out['worst']['text']:.1e} in text, {out['worst']['images']:.1e} with images ; an answer is at least {out['margin']:.0f} times nearer to its own picture\n{out['count']}")
    for w in out["wrong"][:5]:
        print("  ", w)
    sys.exit(bool(out["wrong"]))
