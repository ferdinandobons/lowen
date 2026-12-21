"""Independent, heap-free LFU reference for paired prompt cache repair."""
import random
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from lowen.core import warmstart
from lowen.core.lfu import LfuScores
from lowen.core.paired_cache import PromptResidency, restore_residency
from lowen.generate import MLXEngine


def normal(initial, sizes, budget, phases, decay):
    cache, scores = set(initial), {}
    for step, phase in enumerate(phases):
        for i, by in enumerate(phase):
            protect = {(i, expert) for expert in by}
            for expert, (rows, _) in by.items():
                key = (i, expert)
                for _ in rows:
                    scores[key] = scores.get(key, 0.) + (1.0 / decay) ** step
            for expert in by:
                key = (i, expert)
                if key in cache:
                    continue
                while sum(sizes[index] for index, _ in cache) + sizes[i] > budget:
                    cache.remove(min(cache - protect, key=lambda k: (scores.get(k, 0.), k)))
                cache.add(key)
    return cache, scores


class Rebuild(unittest.TestCase):
    def test_equal_frequency_profile_keeps_the_reference_preload_order(self):
        wrapper = MLXEngine.__new__(MLXEngine)
        e = wrapper.e = Fixture()
        e.stats = {"checkpoint_reloads": 0, "checkpoint_reload_bytes": 0}
        e.uses = {(1, 0): 2}
        e.cache = dict.fromkeys([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)])
        e.slot_of = e.cache.copy()
        e.cache_bytes = len(e.cache) * e._slot_bytes((0, 0))
        e.lfu.rebuild(e.cache)
        tracker = PromptResidency(e.cache, [16400, 16400], e.budget, .98, uses=e.uses)
        for i, phase, picks in ((0, 0, [0]), (0, 1, [1, 2]), (1, 0, [1]), (1, 1, [0])):
            e.lfu.t = phase
            for expert in picks:
                key = (i, expert)
                e.lfu.use(key, True)
                e.uses[key] = e.uses.get(key, 0) + 1
            tracker.record(i, {k: ([0], None) for k in picks}, [picks])
        wrapper.finish_pair(tracker, 2)
        expected = {(1, 0): 3, (0, 0): 1, (1, 1): 1, (0, 1): 1, (0, 2): 1}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired.json"
            original = Path(tmp) / "original.json"
            self.assertTrue(warmstart.save(path, e.uses, 2, 32))
            self.assertTrue(warmstart.save(original, expected, 2, 32))
            self.assertEqual(warmstart.order(warmstart.load(path, 2, 32), 2, 32, 3), list(expected)[:3])
            self.assertEqual(path.read_bytes(), original.read_bytes())

    def test_prefix_restores_zero_weight_and_prior_history(self):
        tracker = PromptResidency([(0, 0)], [1], 3, .95)
        tracker.record(0, {1: ([0], None)}, [[1, 2]])
        tracker.record(0, {1: ([0], None)}, [[1, 3]])
        lfu = LfuScores(.95)
        lfu.score.update({(0, 1): 1+1/.95, (0, 2): 1., (0, 3): 1/.95})
        scores = lfu.score
        eng = SimpleNamespace(uses={(0, 1): 5, (0, 2): 1, (0, 3): 1}, lfu=lfu)
        self.assertEqual(tracker.prefix_only(eng), {(0, 0), (0, 1)})
        self.assertEqual(eng.uses, {(0, 1): 4, (0, 2): 1})
        self.assertIs(eng.lfu.score, scores)
        self.assertEqual(scores, {(0, 1): 1., (0, 2): 1.})

    def test_zero_weight_counts_but_does_not_read(self):
        tracker = PromptResidency([(0, 0), (0, 1)], [1], 2, 1.)
        tracker.record(0, {2: ([1], None)}, [[0, 2]])
        tracker.record(0, {2: ([0], None)}, [[2, 3]])
        self.assertEqual(tracker.finish({(0, 2): 2., (0, 0): 1., (0, 3): 1.}), {(0, 0), (0, 2)})

    def test_exact_residency(self):
        for seed in range(24):
            rng = random.Random(seed)
            charges = [rng.randint(80, 148) for _ in range(9)]
            budget = rng.randrange(1600, 4200)
            decay = (.95, .98, 1.)[seed % 3]
            keys = [(i, e) for i in range(len(charges)) for e in range(12)]
            initial = rng.sample(keys, rng.randrange(11))
            phases = [[{e: (list(range(rng.randrange(1, n))), None) for e in rng.sample(range(12), rng.randrange(1, 11))}
                       for _ in charges] for n in (30, 6)]
            expected, scores = normal(initial, charges, budget, phases, decay)
            tracker = PromptResidency(initial, charges, budget, decay)
            for i, pair in enumerate(zip(*phases, strict=True)):
                for by in pair:
                    tracker.record(i, by)
            self.assertEqual(tracker.finish(scores), expected)
            self.assertEqual(tracker.used, sum(charges[i] for i, _ in expected))
            self.assertLessEqual(tracker.used, budget)

    def test_reject_incomplete_or_inconsistent(self):
        tracker = PromptResidency([], [16], 32, .95)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            tracker.record(1, {})
        with self.assertRaisesRegex(ValueError, "exceeds"):
            tracker.record(0, {e: ([0], None) for e in range(3)})
        tracker.record(0, {0: ([0], None)})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            tracker.finish({})
        tracker.record(0, {0: ([1], None)})
        with self.assertRaisesRegex(ValueError, "Different"):
            tracker.finish({(0, 0): 2.0})


class Fixture:
    def __init__(self):
        self.cache = dict.fromkeys([(0, e) for e in range(32)])
        self.slot_of = self.cache.copy()
        self.lfu = LfuScores()
        self.lfu.rebuild(self.cache)
        self.src = SimpleNamespace(nbytes=lambda key: 16, sizes=[16, 16])
        self.inflight, self.dying, self.low, self.prefetched, self.stale = {}, [], set(), set(), set()
        self.zc = self.exact_slots = True
        self.live_memory = self.slab = self.planes = self._last_out = self._spec_pend = None
        self.slot_pool = self.spec_out = False
        self.E, self.ordered_width = 32, 0
        self.cache_bytes = self.budget = (16 + 16384) * self.E
        self.settled, self.fail, self.peak = False, False, 0

    def _wait_tail(self):
        self.settled = True

    def _slot_bytes(self, key):
        return 16 + 16384

    def _evict(self, key):
        assert self.settled
        self.cache_bytes -= self._slot_bytes(key)
        del self.cache[key], self.slot_of[key]

    def submit(self, key):
        assert self.settled and key not in self.cache and key not in self.inflight
        self.inflight[key] = True
        self.peak = max(self.peak, len(self.inflight))

    def _get(self, key, protect, *, refill):
        assert refill and key in protect
        self.inflight.pop(key)
        if self.fail:
            raise OSError("refill failed")
        self.cache[key] = self.slot_of[key] = True
        self.cache_bytes += self._slot_bytes(key)
        assert self.cache_bytes <= self.budget


class Restore(unittest.TestCase):
    target = {(1, e) for e in range(27)} | {(0, 0), (0, 9)}

    def test_restore_keeps_hits_and_bounds(self):
        eng = Fixture()
        self.assertEqual(restore_residency(eng, self.target), (27, 432))
        self.assertEqual(eng.peak, 16)
        self.assertIsNone(eng.cache[0, 0])
        self.assertEqual(eng.cache.keys(), self.target)
        self.assertEqual(eng.lfu.victim(eng.cache.__contains__, ()), (0, 0))
        self.assertEqual(restore_residency(eng, self.target), (0, 0))

    def test_strict_admission(self):
        wrapper = MLXEngine.__new__(MLXEngine)
        wrapper.e = Fixture()
        self.assertTrue(wrapper.can_pair())
        for field in ("prefetched", "dying", "inflight", "stale", "low", "slab", "live_memory", "_last_out",
                      "ordered_width", "spec_out", "slot_pool", "_pair_plan", "_spec_pend", "planes"):
            wrapper.e = Fixture()
            setattr(wrapper.e, field, True)
            self.assertFalse(wrapper.can_pair(), field)
        for field in ("zc", "exact_slots", "budget"):
            wrapper.e = Fixture()
            setattr(wrapper.e, field, 0)
            self.assertFalse(wrapper.can_pair(), field)
        wrapper.e = Fixture()
        wrapper.e.lfu.use((0, 1), True)
        self.assertFalse(wrapper.can_pair())
        wrapper.e = Fixture()
        wrapper.e.lfu.tick(wrapper.e.cache)
        self.assertFalse(wrapper.can_pair())

    def test_restore_errors_do_not_recycle_unfinished_slots(self):
        eng = Fixture()
        with self.assertRaisesRegex(ValueError, "budget"):
            restore_residency(eng, eng.cache.keys() | self.target)
        self.assertFalse(eng.settled)
        eng.fail = True
        with self.assertRaisesRegex(OSError, "refill failed"):
            restore_residency(eng, self.target)
        self.assertEqual(len(eng.inflight), 15)
        self.assertEqual(set(eng.slot_of), {(0, 0), (0, 9)})
        self.assertTrue(eng.cache.keys().isdisjoint(eng.inflight))
        self.assertEqual(eng.lfu.victim(eng.cache.__contains__, ()), (0, 0))
        with self.assertRaisesRegex(RuntimeError, "Unsettled"):
            restore_residency(eng, self.target)
