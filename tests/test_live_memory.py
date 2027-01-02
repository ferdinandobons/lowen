"""Simulated memory trajectories and a small real MLX buffer release test."""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lowen import live_memory as lm
from tests import test_adaptive_plan as plans

MB = 1_000_000


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.policy = lm.Policy(500 * MB, 1500 * MB, 750 * MB)

    def test_sustained_pressure_and_recovery(self):
        budget = 1500 * MB
        for free in [300, 400, 1800, 400, 400]:
            self.assertEqual(self.policy.observe(lm.Sample(free * MB, 0, 1), budget, budget), budget)
        budget = self.policy.observe(lm.Sample(400 * MB, 0, 1), budget, budget)
        self.assertEqual(budget, 1250 * MB)
        good = lm.Sample(1800 * MB, 0, 1)
        for _ in range(10):
            self.assertEqual(self.policy.observe(good, budget, 650 * MB), budget)
        for _ in range(5):
            self.assertEqual(self.policy.observe(good, budget, budget), budget)
        self.assertEqual(self.policy.observe(good, budget, budget), 1375 * MB)

    def test_swap_delta_not_existing_swap_and_floor(self):
        budget = 1500 * MB
        for _ in range(6):
            self.assertEqual(self.policy.observe(lm.Sample(2000 * MB, 9999 * MB, 1), budget, budget), budget)
        budget = self.policy.observe(lm.Sample(2000 * MB, 10300 * MB, 1), budget, budget)
        self.assertEqual(budget, 1000 * MB)
        for _ in range(8):
            budget = self.policy.observe(lm.Sample(2000 * MB, 10300 * MB, 4), budget, budget)
        self.assertEqual(budget, 500 * MB)

    def test_invalid_readings_reset_streak(self):
        for reading in [lm.Sample(900 * MB, 0, 2)] * 2 + [None] + [lm.Sample(900 * MB, 0, 2)] * 2:
            self.assertEqual(self.policy.observe(reading, 1000 * MB, 1000 * MB), 1000 * MB)

    def test_sample(self):
        vm = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nAnonymous pages: 10.\n"
              "Pages wired down: 4.\nPages purgeable: 1.\nPages occupied by compressor: 2.\nSwapouts: 7.\n")
        with patch.object(lm, "_darwin_reader", return_value=lambda _: None), \
                patch.object(lm.ac, "_run", side_effect=[vm, "1", vm, "", "", "1"]):
            self.assertEqual(lm.sample(100 * 16384), lm.Sample(85 * 16384, 7 * 16384, 1))
            self.assertIsNone(lm.sample(100 * 16384))
            self.assertIsNone(lm.sample(100 * 16384))

    @unittest.skipUnless(lm.sys.platform == "darwin", "requires macOS")
    def test_native_sampling(self):
        # Only check live ranges. Other processes can change availability between calls.
        total = int(lm.ac._run(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip())
        with patch.object(lm, "_command_sample", side_effect=AssertionError("unexpected child process")):
            first, second = lm.sample(total), lm.sample(total)
        self.assertIn(first.pressure, (1, 2, 4))
        self.assertTrue(0 <= first.available <= total)
        self.assertGreaterEqual(second.swapout, first.swapout)

    @patch.dict(os.environ, LOWEN_DYNAMIC_MEMORY="1")
    def test_limits_with_apps_open(self):
        for total in (8, 16, 24, 32):
            st = plans.AdaptivePlanTests.plan(total * 2**30 / 1e9, 4)[0]
            maximum = st["live_gb"][1]
            self.assertLessEqual(maximum, 1.5 if total == 8 else 12.1)
            self.assertGreaterEqual(maximum, st["cache_gb"])
        self.assertIsNone(plans.AdaptivePlanTests.plan(32, 4, ram_gb=1.5)[0])
        self.assertNotIn("live_gb", plans.AdaptivePlanTests.plan(32, 5, ram_gb=1.5)[0])
        limited = plans.AdaptivePlanTests.plan(32, 4, ram_budget_gb=3.5)[0]
        self.assertLessEqual(limited["live_gb"][1] - limited["cache_gb"], .011)

    def test_simulated_daily_memory_changes(self):
        for total in (8, 16, 24, 32):
            with self.subTest(gib=total), patch.dict(os.environ, LOWEN_DYNAMIC_MEMORY="1"):
                settings = plans.AdaptivePlanTests.plan(total * 2**30 / lm.GB, 4)[0]
                _, ceiling, reserve = settings["live_gb"]
                policy = lm.Policy(500 * MB, round(ceiling * lm.GB), round(reserve * lm.GB))
                budget = round(settings["cache_gb"] * lm.GB)
                # A browser opens, then closes. The user keeps asking questions.
                for _ in range(12):
                    budget = policy.observe(lm.Sample(350 * MB, 0, 2), budget, budget)
                self.assertEqual(budget, policy.floor)
                for _ in range(24):
                    budget = policy.observe(lm.Sample(4 * lm.GB, 0, 1), budget, budget)
                self.assertGreater(budget, policy.floor)
                self.assertLessEqual(budget, policy.ceiling)

    def test_busy_prompt_coalesces_pressure_at_one_safe_boundary(self):
        warn = lm.Sample(350 * MB, 0, 2)
        critical = lm.Sample(80 * MB, 0, 4)
        normal = lm.Sample(2000 * MB, 0, 1)
        for readings, expected in [
            ([warn] * 30, 1250),
            ([warn, warn, warn, critical], 1000),
            ([critical] + [normal] * 30, 1000),
            ([warn, None, warn, warn], None),
            ([normal] * 30, None),
        ]:
            with self.subTest(expected=expected):
                e = Mock(budget=1500 * MB, cache_bytes=1500 * MB)
                m = lm.Monitor(e, 8.59, 1.5, 0.75)
                self.addCleanup(m.close)
                now = time.monotonic()
                for i, reading in enumerate(readings):
                    m._record(now - (len(readings) - i - 1) * lm.INTERVAL, reading)
                m.apply()
                m.apply()
                if expected:
                    e.resize_expert_cache.assert_called_once_with(expected * MB)
                else:
                    e.resize_expert_cache.assert_not_called()
                m.close()

    def test_failed_idle_resize_does_not_disable_monitor(self):
        e = Mock(budget=1500 * MB, cache_bytes=1500 * MB)
        m = lm.Monitor(e, 8.59, 1.5, 0.75)
        self.addCleanup(m.close)
        e.resize_expert_cache.side_effect = [RuntimeError(), None]
        for state in ("resize failed", "resized"):
            m._record(time.monotonic(), lm.Sample(80 * MB, 0, 4))
            m.apply(idle=True)
            self.assertEqual(m.state, state)
        self.assertEqual(m.changes, 1)

    def test_sleep_breaks_pressure_streak(self):
        e = Mock(budget=1500 * MB, cache_bytes=1500 * MB)
        m = lm.Monitor(e, 8.59, 1.5, 0.75)
        self.addCleanup(m.close)
        warn = lm.Sample(350 * MB, 0, 2)
        for age in (68, 64, 60, 0):
            m._record(time.monotonic() - age, warn)
        m.apply()
        e.resize_expert_cache.assert_not_called()

    def test_first_input_lends_cache_only_after_preparation(self):
        from lowen import chatui
        e = Mock(budget=1500 * MB, cache_bytes=1500 * MB)
        m = lm.Monitor(e, 8.59, 1.5, 0.75)
        self.addCleanup(m.close)
        session = SimpleNamespace(live_memory=m)
        states = []

        def read(prompt):
            states.append(("input", m.idle))
            raise EOFError

        with patch.object(chatui, "eprint"), patch.object(chatui.sys, "stdin") as stdin, \
                patch("select.select", return_value=([], [], [])), patch("builtins.input", read):
            stdin.isatty.return_value = True
            with self.assertRaises(EOFError):
                chatui.read_message("> ", lambda: states.append(("prime", m.idle)), idle=lm.waiting(session))
        self.assertEqual(states, [("prime", False), ("input", True)])
        self.assertFalse(m.idle)
        e._wait_tail.assert_called_once()

    def test_idle_ownership_and_stale_sample(self):
        e = Mock(budget=1500 * MB, cache_bytes=1500 * MB)
        m = lm.Monitor(e, 8.59, 1.5, 0.75)
        try:
            session = SimpleNamespace(live_memory=m)
            with lm.waiting(session):
                self.assertTrue(m.idle)
            self.assertFalse(m.idle)
            critical = lm.Sample(50 * MB, 0, 4)
            m._record(time.monotonic() - 60, critical)
            m.apply()
            e.resize_expert_cache.assert_not_called()
            m._record(time.monotonic(), critical)
            m.apply()
            m.apply()
            e.resize_expert_cache.assert_called_once_with(1000 * MB)
        finally:
            m.close()
        self.assertFalse(m.thread.is_alive())


class CacheTests(unittest.TestCase):
    def test_release(self):
        try:
            from lowen import fast_mlx as fm
        except ImportError:
            self.skipTest("requires MLX")
        from lowen.core.lfu import LfuScores
        e = fm.MacEngine.__new__(fm.MacEngine)
        size = 1024 * 1024
        e.zc = e.exact_slots = True
        e.slab = e.slot_next = e._last_out = e._spec_pend = None
        e.probation = e.slot_pool = False
        e.src = SimpleNamespace(mean_bytes=size)
        e.k, e.free_cap, e.free_order, e.free_slots, e.free_bytes = 2, size * 4, [], {}, 0
        e.cache, e.loc, e.sizes, e.slot_of = {}, {}, {}, {}
        e.prefetched, e.stale, e.low, e._protect = set(), set(), set(), {0}
        e.lfu = LfuScores()
        e.inflight = {100: object()}
        for i in range(48):
            e.cache[i] = e.slot_of[i] = fm.ZSlot(size)
            e.loc[i] = ("B", 0)
            e.sizes[i] = size
            e.lfu.added(i)
        e.cache_bytes = e.budget = size * len(e.cache)
        before = fm.mx.get_active_memory()
        e.resize_expert_cache(12 * size)
        released = before - fm.mx.get_active_memory()
        self.assertGreaterEqual(released, 36 * size)
        self.assertEqual(e.cache_bytes, sum(e.sizes.values()))
        self.assertEqual((len(e.cache), e.free_bytes, e.free_order, e.free_slots), (12, 0, [], {}))
        self.assertIn(0, e.cache)
        self.assertIn(100, e.inflight)
        e.resize_expert_cache(48 * size)
        self.assertEqual(len(e.cache), 12)  # growth is lazy
        e._protect = set(e.cache)
        with self.assertRaisesRegex(RuntimeError, "Protected experts"):
            e.resize_expert_cache(size)
        self.assertEqual(e.budget, 48 * size)
        self.assertEqual(len(e.cache), 12)
