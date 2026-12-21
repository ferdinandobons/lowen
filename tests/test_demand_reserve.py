import unittest
from types import SimpleNamespace

from lowen.core.demand import reserve_layer


class ReserveLayer(unittest.TestCase):
    def make(self):
        e = SimpleNamespace(cache={(0, 0), (0, 1), (1, 0)}, cache_bytes=30, budget=30,
                            exact_slots=True, slot_pool=False, slab=None, inflight={(1, 1): object()}, dying=[],
                            zc=True, decoding=False, _slot_bytes=lambda key: 10)

        def evict(key):
            e.cache.remove(key)
            e.cache_bytes -= 10

        e.sizes = dict.fromkeys(e.cache, 10)
        e._evict = evict
        e._victim = lambda keep: min(e.cache-keep, default=None)
        return e

    def test_only_missing_charge(self):
        e = self.make()
        self.assertEqual(reserve_layer(e, {(1, 0), (1, 1), (1, 2)}), 2)
        self.assertEqual(e.cache, {(1, 0)})
        self.assertEqual(e.cache_bytes, 10)

    def test_fallbacks(self):
        for attr, value in (("slot_pool", True), ("slab", 1), ("inflight", {}), ("inflight", {(1, 1): 2, (1, 2): 1}), ("dying", [1]),
                            ("exact_slots", False), ("decoding", True), ("zc", False), ("budget", 19)):
            e = self.make()
            setattr(e, attr, value)
            self.assertEqual(reserve_layer(e, {(1, 0), (1, 1)}), 0)
            self.assertEqual(e.cache_bytes, 30)
        for group in (set(), {(1, 0)}, {(1, 0), (2, 1)}):
            e = self.make()
            self.assertEqual(reserve_layer(e, group), 0)
            self.assertEqual(e.cache_bytes, 30)

    def test_incomplete_victim_set_keeps_cache(self):
        e = self.make()
        original = e.cache.copy()
        picked = iter([(0, 0), None])
        e._victim = lambda keep: next(picked)
        restored = []
        e.lfu = SimpleNamespace(rebuild=lambda keys: restored.append(set(keys)))
        e.sizes = dict.fromkeys(e.cache, 10)
        self.assertEqual(reserve_layer(e, {(1, 0), (1, 1), (1, 2)}), 0)
        self.assertEqual(e.cache, original)
        self.assertEqual(restored, [original])

    def test_exact_victim_sequence_vs_ordinary_insertions(self):
        import random
        from lowen.core.lfu import LfuScores

        rng = random.Random(127)
        for _ in range(250):
            e = self.make()
            e.lfu = LfuScores()
            e.cache = {(0, i) for i in range(18)} | {(1, i) for i in range(3)}
            e.sizes = {k: (10 if k[0] else rng.choice([8, 10, 12])) for k in sorted(e.cache)}
            e.cache_bytes = sum(e.sizes.values())
            e.budget = e.cache_bytes + rng.randrange(35)
            e.inflight = {(1, 3): object()}
            need = {(1, i) for i in range(rng.randint(4, 16))}
            for k in sorted(e.cache):
                e.lfu.added(k)
                for _ in range(rng.randrange(5)):
                    e.lfu.use(k, True)
            e._victim = lambda keep: e.lfu.victim(e.cache.__contains__, keep)
            chosen = []

            def evict(k):
                chosen.append(k)
                e.cache.remove(k)
                e.cache_bytes -= e.sizes[k]

            e._evict = evict
            expected = []
            remaining = e.cache_bytes
            available = sorted(e.cache-need, key=lambda k: (e.lfu.score.get(k, 0), k))
            for _ in sorted(need-e.cache):
                remaining += 10
                while remaining > e.budget:
                    k = available.pop(0)
                    remaining -= e.sizes[k]
                    expected.append(k)
            self.assertEqual(reserve_layer(e, need), len(expected))
            self.assertEqual(chosen, expected)
            self.assertEqual(e.cache_bytes+10*len(need-e.cache), remaining)

    def test_selection_error_restores_eligibility(self):
        from lowen.core.lfu import LfuScores
        e = self.make()
        e.lfu = LfuScores()
        e.lfu.rebuild(e.cache)
        pending = []

        def interrupt(protect):
            if pending:
                raise RuntimeError("interrupted")
            pending.append(e.lfu.victim(e.cache.__contains__, protect))
            return pending[0]

        e._victim = interrupt
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            reserve_layer(e, {(1, 0), (1, 1), (1, 2)})
        self.assertEqual(e.cache_bytes, 30)
        self.assertEqual(e.lfu.victim(e.cache.__contains__, set()), (0, 0))

    def test_partial_eviction_never_restores_a_freed_slot(self):
        from lowen.core.lfu import LfuScores
        e = self.make()
        e.lfu = LfuScores()
        e.lfu.rebuild(e.cache)
        e._victim = lambda keep: e.lfu.victim(e.cache.__contains__, keep)
        evict = e._evict

        def interrupted(key):
            evict(key)
            raise KeyboardInterrupt

        e._evict = interrupted
        with self.assertRaises(KeyboardInterrupt):
            reserve_layer(e, {(1, 0), (1, 1), (1, 2)})
        self.assertEqual(e.cache, {(0, 1), (1, 0)})
        self.assertEqual(e.lfu.victim(e.cache.__contains__, set()), (0, 1))
        self.assertEqual(e.lfu.victim(e.cache.__contains__, set()), (1, 0))
        self.assertIsNone(e.lfu.victim(e.cache.__contains__, set()))

    def test_failed_rebuild_preserves_original_exception(self):
        from unittest.mock import Mock
        e = self.make()
        e._victim = Mock(side_effect=RuntimeError("selection failed"))
        e.lfu = SimpleNamespace(rebuild=Mock(side_effect=MemoryError("rebuild failed")))
        with self.assertRaisesRegex(RuntimeError, "selection failed") as caught:
            reserve_layer(e, {(1, 0), (1, 1)})
        self.assertIsInstance(caught.exception.__cause__, MemoryError)
