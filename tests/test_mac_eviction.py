"""Interruption checks against MacEngine, without loading model weights."""
import unittest
from unittest.mock import patch

try:
    from lowen.fast_mlx import MacEngine
except ImportError:
    MacEngine = None


@unittest.skipIf(MacEngine is None, "needs MLX")
class Eviction(unittest.TestCase):
    key = (0, 0)

    def engine(self):
        e = MacEngine.__new__(MacEngine)
        e.cache, e.loc, e.slot_of = ({self.key: object()} for _ in range(3))
        e.sizes, e.cache_bytes = {self.key: 100}, 100
        e.prefetched, e.stale, e.low = ({self.key} for _ in range(3))
        e.stats = {"prefetch_wasted": 0}
        e.slab = e._last_out = e._spec_pend = None
        return e

    def test_preload_fits_before_reads_including_alignment(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        from lowen.core.lfu import LfuScores

        e = MacEngine.__new__(MacEngine)
        e.inflight, e.dying, e.lfu, e.stats = {}, [], LfuScores(), {}
        e.prefetch_history = e.slot_distances = e.slab = None
        e.rotate_slots = e.probation = e.slot_pool = False
        e.preload = e.exact_slots = e.zc = True
        e.src = SimpleNamespace(nbytes=lambda key: (90_000, 110_000)[key[0]])
        e.L, e.E, e.nB = 2, 100, 80
        e.warm = {(1, 99): 1.0}
        e.file = SimpleNamespace(bytes_read=0)
        e._expert = lambda buf, key: key
        reads = []

        def submit(key):
            reads.append(key)
            e.file.bytes_read += e.src.nbytes(key)
            f = Future()
            f.set_result(None)
            e.inflight[key] = (f, None)

        e.submit = submit
        e._evict = lambda key: self.fail(f"preload evicted {key}")
        # A partial second batch, including one higher-ranked, larger expert.
        e.budget = 65 * (100_000 + 16_384) + 10_000
        for expected in (65, 64):
            reads.clear()
            e.reset_all()
            self.assertEqual(len(reads), expected)
            self.assertEqual(reads[0], (1, 99))
            self.assertEqual(set(reads), set(e.cache))
            self.assertEqual(e.cache_bytes, sum(e._slot_bytes(k) for k in reads))
            self.assertLessEqual(e.cache_bytes, e.budget)
            self.assertEqual(e.stats["preload_bytes"], e.cache_bytes - 16_384 * expected)
            e.budget -= 1

    def test_interrupted_recycling(self):
        e = self.engine()
        with patch.object(e, "_recycle", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            e._evict(self.key)
        self.assertEqual(e.cache_bytes, 0)
        for group in (e.cache, e.loc, e.slot_of, e.sizes, e.prefetched, e.stale, e.low):
            self.assertNotIn(self.key, group)
        self.assertEqual(e.stats["prefetch_wasted"], 1)

    def test_failed_gpu_wait_does_not_detach_buffer(self):
        e = self.engine()
        e._last_out = object()
        with patch.object(e, "_wait_tail", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            e._evict(self.key)
        self.assertEqual(e.cache_bytes, 100)
        for group in (e.cache, e.loc, e.slot_of, e.sizes, e.prefetched, e.stale, e.low):
            self.assertIn(self.key, group)

    def test_normal_path_recycles_once(self):
        e = self.engine()
        slot = e.slot_of[self.key]
        with patch.object(e, "_recycle") as recycle:
            e._evict(self.key)
            recycle.assert_called_once_with(slot)
        self.assertEqual(e.cache_bytes, sum(e.sizes.values()))
        self.assertEqual(e.stats["prefetch_wasted"], 1)
