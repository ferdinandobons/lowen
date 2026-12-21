"""Check the prompt-only cache cap before and after the model call."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import mlx.core as mx
    from lowen.fast_mlx import MacEngine
except ImportError:
    MacEngine = None


@unittest.skipIf(MacEngine is None, "needs MLX")
class PromptBudget(unittest.TestCase):
    def setUp(self):
        eng = SimpleNamespace(live_memory=None, model_type="qwen4_moe", prompt_budget=750_000_000, prompt_trim=False,
                              budget=1_500_000_000, stats=dict(prompt_budget_chunks=0))
        self.eng, self.seen = eng, []

        def body(ids, cache):
            self.seen.append(eng.budget)
            return mx.ones((1, ids.shape[1], 2))

        eng.model = SimpleNamespace(model=body, lm_head=lambda h: h)

    def test_limit_is_temporary(self):
        for length, decode in ((511, False), (512, False), (4096, False), (1, True), (512, True)):
            MacEngine.forward(self.eng, [1] * length, None, decode)
            self.assertEqual(self.eng.budget, 1_500_000_000)
        self.assertEqual(self.seen, [1.5e9, 750e6, 750e6, 1.5e9, 1.5e9])
        self.assertEqual(self.eng.stats["prompt_budget_chunks"], 2)

    def test_lower_live_limit_wins_before_prompt(self):
        self.eng.live_memory = Mock()
        self.eng.live_memory.apply.side_effect = lambda: setattr(self.eng, "budget", 500_000_000)
        MacEngine.forward(self.eng, [1] * 512, None, False)
        self.assertEqual(self.seen, [500_000_000])
        self.assertEqual(self.eng.budget, 500_000_000)

    def test_disabled(self):
        self.eng.prompt_budget = None
        MacEngine.forward(self.eng, [1] * 512, None, False)
        self.assertEqual(self.seen, [1.5e9])

    def test_minimum_tier_bounds_prompt_scratch_only(self):
        import os
        from lowen.fast_mlx import _small_prefill
        e = self.eng
        e.__dict__.update(_exact_dense=True, exact_slots=True, zc=True, slab=None, slot_pool=False,
                          probation=False, prefill_tau=None, packed_prefill=0, ordered_width=0,
                          prompt_budget=None, budget=500_000_000, decoding=False)
        self.assertTrue(_small_prefill(e, 105))
        self.assertFalse(_small_prefill(e, 1))
        for key, value in (("_exact_dense", False), ("exact_slots", False), ("zc", False), ("slab", []),
                           ("probation", True), ("slot_pool", True), ("prefill_tau", .05), ("decoding", True),
                           ("packed_prefill", 1), ("ordered_width", 16), ("budget", 500_000_001),
                           ("prompt_budget", 250_000_000)):
            with self.subTest(key=key), patch.object(e, key, value):
                self.assertFalse(_small_prefill(e, 105))
        with patch.dict(os.environ), patch.object(mx, "set_cache_limit", wraps=mx.set_cache_limit) as limit:
            os.environ.pop("PT_ALLOC_GB", None)
            MacEngine.forward(e, [1] * 105, None, False)
            self.assertEqual(limit.call_args_list[0].args, (8 * 2**20,))
            self.assertEqual(e.budget, 500_000_000)
            limit.reset_mock()
            MacEngine.forward(e, [1, 2], None, True)
            os.environ["PT_ALLOC_GB"] = "0.05"
            MacEngine.forward(e, [1] * 105, None, False)
            limit.assert_not_called()
        self.assertEqual(self.seen, [500_000_000]*3)

    def test_trim_before_model_only_for_long_prompts(self):
        self.eng.prompt_trim = True
        self.eng._trim_prompt_cache = Mock(side_effect=lambda: self.seen.append("trim"))
        for n, decode in ((511, False), (512, False), (1, True)):
            MacEngine.forward(self.eng, [1] * n, None, decode)
        self.assertEqual(self.seen, [1.5e9, "trim", 750e6, 1.5e9])
        self.eng._trim_prompt_cache.side_effect = RuntimeError
        with self.assertRaises(RuntimeError):
            MacEngine.forward(self.eng, [1] * 512, None, False)
        self.assertEqual(self.eng.budget, 1.5e9)

    def test_trim_keeps_first_layer_and_protected_slots(self):
        eng = self.eng
        eng.cache = {(0, 3): 5, (1, 0): 6, (2, 1): 2}
        eng.cache_bytes, eng.budget = 13, 7
        eng._protect = {(2, 1)}
        eng.stats["prompt_trim_bytes"] = 0
        eng._wait_tail = Mock()
        eng._victim = lambda keep: next((k for k in eng.cache if k not in keep), None)

        def evict(k):
            eng._wait_tail.assert_called_once()
            eng.cache_bytes -= eng.cache.pop(k)

        eng._evict = evict
        MacEngine._trim_prompt_cache(eng)
        self.assertEqual(eng.cache, {(0, 3): 5, (2, 1): 2})
        self.assertEqual(eng.stats["prompt_trim_bytes"], 6)
        eng.budget = 1
        MacEngine._trim_prompt_cache(eng)
        self.assertEqual(eng.cache_bytes, 7)

    def test_restored_on_error(self):
        self.eng.model.model = Mock(side_effect=RuntimeError("test"))
        with self.assertRaises(RuntimeError):
            MacEngine.forward(self.eng, [1] * 512, None, False)
        self.assertEqual(self.eng.budget, 1_500_000_000)
