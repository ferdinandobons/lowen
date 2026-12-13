"""One-step prefetch feedback, without model files or a compute backend."""
import os
import unittest
from unittest.mock import patch

from pockettitan.core.prefetch_history import PrefetchHistory


class PrefetchHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = PrefetchHistory(4, [100, 200, 300])
        self.stats = self.history.counters()

    def step(self, key, confirmed):
        deferred = self.history.defer(key)
        self.history.observe(key[0], {key} if confirmed else set(), self.stats)
        return deferred

    def test_strict_threshold_and_recovery_even_from_deferred(self):
        key = (1, 0)
        # With three misses the smoothed rate is exactly 20%. Still prefetch.
        for _ in range(4):
            self.assertFalse(self.step(key, False))
        self.assertTrue(self.step(key, False))
        self.assertTrue(self.step(key, True))
        self.assertFalse(self.step(key, True))
        self.assertEqual(self.stats, dict(
            prefetch_history_candidates=7, prefetch_history_confirmed=2,
            prefetch_history_deferred=2, prefetch_history_deferred_used=1,
            prefetch_history_deferred_bytes=400, prefetch_history_deferred_used_bytes=200,
        ))

    def test_independent_scores_and_byte_sizes(self):
        for key in [(1, 0), (1, 1), (2, 1)]:
            for _ in range(4):
                self.assertFalse(self.step(key, False))
        need = {(1, 1), (1, 2), (1, 3)}
        self.assertTrue(self.history.defer((1, 0)))
        self.assertTrue(self.history.defer((1, 1)))
        self.assertFalse(self.history.defer((1, 2)))
        self.history.observe(1, need, self.stats)
        self.assertEqual(need, {(1, 1), (1, 2), (1, 3)})
        self.assertTrue(self.step((2, 1), True))
        self.assertFalse(self.step((2, 0), True))
        self.assertEqual(self.stats["prefetch_history_deferred_bytes"], 700)
        self.assertEqual(self.stats["prefetch_history_deferred_used_bytes"], 500)
        self.assertEqual(self.stats["prefetch_history_confirmed"], 4)

    def test_matches_smoothed_fraction_using_only_past_events(self):
        key = (2, 3)
        hits = 0
        for n, actual in enumerate([False] * 16 + [True, False, False, True, False] * 10):
            self.assertEqual(self.step(key, actual), (hits + 1) / (n + 2) < 0.2)
            hits += actual

    def test_reset_forgets_scores_and_unresolved_guesses(self):
        for _ in range(4):
            self.step((1, 3), False)
        self.assertTrue(self.history.defer((1, 3)))
        self.history.reset()
        stats = self.history.counters()
        self.history.observe(1, {(1, 3)}, stats)
        self.assertEqual(stats, self.history.counters())
        self.assertFalse(self.step((1, 3), False))

    def test_failed_forward_does_not_train_next_token(self):
        self.history.defer((2, 1))
        self.history.observe(0, set(), self.stats)
        self.history.observe(2, {(2, 1)}, self.stats)
        self.assertEqual(self.stats, self.history.counters())


class HistoryOptionsTests(unittest.TestCase):
    def plan(self, words, env="0", batch="0", gsq=True):
        from pockettitan import cli, generate as g
        cfg = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                   num_key_value_heads=2, head_dim=256, max_position_embeddings=262144)
        model = dict(cfg=cfg, gsq=dict(gguf="a", ngram_gguf="b") if gsq else None)
        with patch.dict(os.environ, PT_PREFETCH_HISTORY=env, POCKETTITAN_MLX_BATCH=batch):
            args = cli.build_parser().parse_args(words)
            return g.configure(dict(ram=dict(total_gb=8.59, avail_gb=4.0)), model,
                               "mlx", cli.options(args))[0]

    def test_explicit_option_wins_and_cache_stays_exact(self):
        for command in ([], ["doctor"], ["run"], ["serve"]):
            with self.subTest(command=command):
                self.assertFalse(self.plan(command)["prefetch_history"])
                self.assertTrue(self.plan(command, env="1")["prefetch_history"])
                self.assertFalse(self.plan(command + ["--no-prefetch-history"], env="1")["prefetch_history"])
                settings = self.plan(command + ["--prefetch-history"])
                self.assertTrue(settings.pop("prefetch_history"))
                self.assertEqual(settings, {k: v for k, v in self.plan(command).items() if k != "prefetch_history"})

    def test_unsupported_modes(self):
        from pockettitan.generate import UserError
        with self.assertRaisesRegex(UserError, "GSQ"):
            self.plan(["--prefetch-history"], gsq=False)
        with self.assertRaisesRegex(UserError, "single-token"):
            self.plan(["--prefetch-history"], batch="1")


if __name__ == "__main__":
    unittest.main()
