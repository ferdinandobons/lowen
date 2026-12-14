"""Interruption checks against MacEngine, without loading model weights."""
import unittest
from unittest.mock import patch

try:
    from lowmeminfer.fast_mlx import MacEngine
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
