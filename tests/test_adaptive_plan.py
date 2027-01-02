"""Simulate memory snapshots without loading a model or reserving any of the simulated RAM."""
import os
import unittest
from unittest.mock import patch

from lowen import cli, generate as g


MODEL = dict(cfg=dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                      num_key_value_heads=2, head_dim=256, max_position_embeddings=262144),
             gsq={"gguf": "example.gguf"})


@patch.dict(os.environ, PT_MAX_CTX="16384")
@patch.object(g.ac, "RAM_OVERHEAD_GB", 0.5)
class AdaptivePlanTests(unittest.TestCase):
    @staticmethod
    def plan(total, available, **kwargs):
        hw = dict(ram=dict(total_gb=total, avail_gb=available, swap_gb=64))
        return g.configure(hw, MODEL, "mlx", g.Options(**dict({"max_ctx": g.AUTO_CTX}, **kwargs)))

    def test_available_ram_limits_cache_even_on_large_mac(self):
        for total, available in [(8.59, 5), (8.59, 4), (17.18, 8), (32, 4), (32, 24)]:
            with self.subTest(total=total, available=available):
                st, plan, _, why = self.plan(total, available)
                self.assertIsNone(why)
                self.assertTrue(plan["ok"])
                estimated = (g.GSQ_SKELETON_GB + g.ac.RAM_OVERHEAD_GB + st["cache_gb"]
                             + g.kv_gb(MODEL["cfg"], st["max_ctx"], "mlx"))
                self.assertLessEqual(estimated + g.GSQ_HEADROOM_GB, available)
                self.assertGreaterEqual(st["cache_gb"], g.ac.MIN_RAM_TIER_GB)
        self.assertEqual(self.plan(8.59, 5)[0]["cache_gb"], 1.5)
        self.assertEqual(self.plan(32, 24)[0]["cache_gb"], 12.1)
        self.assertLess(self.plan(32, 4)[0]["cache_gb"], 1.5)

    def test_context_only_shrinks_when_automatic(self):
        st, plan, _, _ = self.plan(32, 4)
        self.assertEqual(st["max_ctx"], 32768)
        self.assertIn("32768", plan["warnings"][0])
        self.assertEqual(self.plan(32, 4.5, max_ctx=65536)[0]["max_ctx"], 65536)
        self.assertIsNone(self.plan(32, 4, max_ctx=65536)[0])

    def test_small_mac_fallback_is_visible_and_bounded(self):
        st, plan, _, _ = self.plan(8.59, 3.47)
        self.assertEqual((st["cache_gb"], st["max_ctx"]), (0.5, 4096))
        self.assertIn("4096", " ".join(plan["warnings"]))
        self.assertIsNone(self.plan(8.59, 3.1)[0])
        self.assertIsNone(self.plan(8.59, 2.6)[0])
        self.assertIsNone(self.plan(8.59, 2.3)[0])
        self.assertIsNone(self.plan(8.59, 2.6, budget_gb=2.6)[0])

    def test_manual_cache_never_silently_increases(self):
        parser = cli.build_parser()
        hw = dict(ram=dict(total_gb=8.59, avail_gb=4))
        for command in ([], ["doctor"], ["run"], ["serve"]):
            for value in ("0.25", "0.499", "0.5", "0.51"):
                with self.subTest(command=command, value=value):
                    options = cli.options(parser.parse_args(command + ["--ram-gb", value]))
                    if float(value) < g.ac.MIN_RAM_TIER_GB:
                        with self.assertRaisesRegex(g.UserError, "--ram-gb must be at least 0.5 GB"):
                            g.configure(hw, MODEL, "mlx", options)
                    else:
                        plan = g.configure(hw, MODEL, "mlx", options)[0]
                        self.assertEqual(plan["cache_gb"], float(value))
                        self.assertNotIn("live_gb", plan)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(g.UserError):
                self.plan(8.59, 4, ram_gb=value)

    def test_manual_limits(self):
        self.assertEqual(self.plan(32, 6, ram_gb=2.5)[0]["cache_gb"], 2.5)
        self.assertIsNone(self.plan(32, 4, ram_gb=2.5)[0])
        for flag in ("budget_gb", "ram_budget_gb"):
            limited = self.plan(32, 24, **{flag: 3.5})[0]
            self.assertEqual(limited, self.plan(32, 4)[0])
            self.assertIsNone(self.plan(32, 24, **{flag: 2})[0])
            with self.assertRaises(g.UserError):
                self.plan(32, 24, ram_gb=3, **{flag: 4})

    def test_unreliable_or_exhausted_ram_readings(self):
        for total, available in [(0, 0), (None, 0), (16, None), (16, -1), (16, 0),
                                 (16, 17), (16, float("nan")), (float("inf"), 10)]:
            st, plan, _, why = self.plan(total, available)
            self.assertIsNone(st)
            self.assertFalse(plan["ok"])
            self.assertTrue(why)
        self.assertIsNone(self.plan(16, None, ram_gb=1.5)[0])

    def test_minimum_tracks_model_context_and_requested_cache_in_bytes(self):
        for flags, context, cache in (({}, 4096, 0.5), ({"ram_gb": 1.5}, 4096, 1.5),
                                      ({"max_ctx": 16384}, 16384, 0.5),
                                      ({"max_ctx": 8192, "ram_gb": 1}, 8192, 1),
                                      ({"ram_gb": 32}, 4096, g.GSQ_SLOT_CAPACITY_GB)):
            with self.subTest(flags=flags):
                need = round(1.9 + .5 + context * 16000 / 1e9 + cache + .5, 9)
                st, pl, _, why = self.plan(32, need - 1e-9, **flags)
                self.assertIsNone(st)
                self.assertFalse(pl["ok"])
                self.assertEqual(pl["shortfall"], (need - 1e-9, need))
                self.assertIn("Free about 1 MB", why)
                for available in (need, need + 0.01, 30):
                    st, pl, _, why = self.plan(32, available, **flags)
                    self.assertIsNone(why)
                    self.assertEqual(pl["minimum_ram_gb"], need)
                    self.assertEqual(pl["minimum_context"], context)
                    self.assertEqual(pl["minimum_cache_gb"], cache)
                    if available == need:
                        self.assertEqual(st["max_ctx"], context)
                        self.assertEqual(pl["ram_reserve_gb"], .5)

    def test_one_chat_minimum_across_macs_even_with_a_shorter_context(self):
        floor = 3.465536
        for gib in (8, 16, 24, 32, 64):
            total = gib * 2**30 / 1e9
            for args in ({}, {"ram_gb": .5}, {"max_ctx": 256}, {"ram_budget_gb": 2.97}):
                with self.subTest(gib=gib, args=args):
                    st, pl, _, why = self.plan(total, floor - 1e-9, **args)
                    self.assertIsNone(st)
                    self.assertEqual(pl["minimum_ram_gb"], floor)
                    self.assertIn("0.50 GB of headroom", why)
                    st, pl, _, why = self.plan(total, floor, **args)
                    self.assertIsNone(why)
                    # A shorter requested context frees space for the automatic cache.
                    self.assertEqual(st["max_ctx"], args.get("max_ctx", 4096))
                    self.assertEqual(st["cache_gb"], .56 if args.get("max_ctx") == 256 else .5)
                    self.assertEqual(pl["minimum_ram_gb"], floor)
            with patch.dict(os.environ, PT_MAX_CTX="512", LOWEN_DYNAMIC_MEMORY="1"):
                self.assertIsNone(self.plan(total, 3.45)[0])

    def test_system_reserve_is_separate_from_engine_budget(self):
        for key in ("budget_gb", "ram_budget_gb"):
            flags = {key: 3.17, "max_ctx": 16384}
            st, pl, _, why = self.plan(8.59, 3.17, **flags)
            self.assertIsNone(st)
            self.assertIn("Not enough RAM", why)
            self.assertEqual(pl["minimum_ram_gb"], 3.662144)
            st, pl, _, why = self.plan(8.59, 3.662144, **flags)
            self.assertIsNone(why)
            self.assertEqual((st["max_ctx"], st["cache_gb"]), (16384, .5))
            self.assertEqual(self.plan(8.59, 3.662144)[0]["max_ctx"], 16384)

    def test_minimum_uses_actual_kv_dimensions_and_distinguishes_budget(self):
        with patch.dict(MODEL["cfg"], num_key_value_heads=4):
            st, pl, _, _ = self.plan(8.59, 3.47)
            self.assertIsNone(st)
            self.assertAlmostEqual(pl["minimum_ram_gb"], 3.4 + g.kv_gb(MODEL["cfg"], 4096, "mlx"))
        st, pl, _, why = self.plan(8.59, 5, ram_budget_gb=2.8)
        self.assertIsNone(st)
        self.assertNotIn("shortfall", pl)
        self.assertIn("budget", why)

    def test_doctor_and_startup_use_same_snapshot_policy(self):
        parser = cli.build_parser()
        hw = dict(ram=dict(total_gb=32, avail_gb=4))
        for flags in ([], ["--ram-budget-gb", "3.25"], ["--ram-gb", "1.5"]):
            plans = [g.configure(hw, MODEL, "mlx", cli.options(parser.parse_args(command + flags)))
                     for command in ([], ["doctor"], ["run"], ["serve"])]
            self.assertEqual(plans, [plans[0]] * len(plans))
