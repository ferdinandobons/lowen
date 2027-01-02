"""lowen/vision_positions.py without the reference, and the text path of lowen/mlx_qwen4.py unchanged, to the bit,
since the last commit without images (test_qwen4_vision_equivalence.py compares with transformers).

    python -m unittest -v tests.test_vision_positions
"""
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import QuantizedKVCache
    from lowen import mlx_qwen4 as q4
except ImportError:  # no MLX (PC)
    mx = None
else:
    from lowen import vision_positions as vp
    from tests.test_mlx_qwen4 import TEXT

BEFORE = "dadcbf10c2e3514e0e438160059705dbeba71378"  # v0.5.1, the last release without image positions
ROOT = Path(__file__).resolve().parents[1]
IMG = 99


@unittest.skipIf(mx is None, "needs MLX")
class Positions(unittest.TestCase):
    def test_by_hand(self):
        # 2 text tokens, an image of 4 x 6 patches (2 rows x 3 columns of tokens), 2 text tokens
        p = vp.image_positions([1, 2] + [IMG] * 6 + [3, 4], [(1, 4, 6)], IMG)
        np.testing.assert_array_equal(p.table, [[0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
                                                [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
                                                [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]])
        self.assertEqual(p.delta, -3)
        np.testing.assert_array_equal(p.slice(8, 13), [[5, 6, 7, 8, 9]] * 3)  # past the prompt: index + delta
        np.testing.assert_array_equal(p.slice(-2, 1), [[0, 0, 0]] * 3)  # before the start: padding rows

    def test_no_image_is_a_line(self):
        p = vp.image_positions([1, 2, 3], [], IMG)
        np.testing.assert_array_equal(p.table, [[0, 1, 2]] * 3)
        self.assertEqual(p.delta, 0)

    def test_adjacent_images(self):
        p = vp.image_positions([IMG] * 2 + [IMG] * 3, [(1, 2, 4), (1, 6, 2)], IMG)
        np.testing.assert_array_equal(p.table[1:], [[0, 0, 2, 3, 4], [0, 1, 2, 2, 2]])

    def test_errors(self):
        for ids, grids in (([1, IMG, IMG], [(1, 2, 2)]),  # a token too many
                           ([1, IMG, 2], [(1, 2, 4)]),  # one missing
                           ([1, IMG], []), ([1, 2], [(1, 2, 2)]),  # an image without a grid, a grid without an image
                           ([IMG], [(1, 3, 2)]), ([IMG], [(1, 0, 2)])):  # not a multiple of the merge, empty
            with self.subTest(ids=ids, grids=grids), self.assertRaises(ValueError):
                vp.image_positions(ids, grids, IMG)

    def test_merge_embeddings(self):
        h = mx.arange(10, dtype=mx.float32).reshape(1, 5, 2)
        out = vp.merge_image_embeddings(h, [1, IMG, 2, IMG, 3], mx.array([[-1.0, -2], [-3, -4]]), IMG)
        np.testing.assert_array_equal(np.array(out[0]), [[0, 1], [-1, -2], [4, 5], [-3, -4], [8, 9]])
        self.assertEqual(vp.merge_image_embeddings(h.astype(mx.bfloat16), [1, IMG, 2, 3, 4], mx.ones((1, 2)), IMG).dtype,
                         mx.bfloat16)
        for ids, v in (([1, IMG, 2, 3, 4], mx.ones((2, 2))), ([1, IMG, 2, 3, 4], mx.ones((1, 3))),
                       ([1, IMG], mx.ones((1, 2)))):
            with self.assertRaises(ValueError):
                vp.merge_image_embeddings(h, ids, v, IMG)


def module_before():
    """lowen/mlx_qwen4.py as committed in BEFORE."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{BEFORE}:lowen/mlx_qwen4.py"], capture_output=True, text=True)
    if src.returncode:
        raise unittest.SkipTest(f"commit {BEFORE[:7]} not in this clone: {src.stderr.strip()}")
    m = types.ModuleType("mlx_qwen4_before")
    sys.modules[m.__name__] = m  # dataclasses look their module up
    exec(compile(src.stdout, f"{BEFORE[:7]}:lowen/mlx_qwen4.py", "exec"), m.__dict__)
    return m


class Rows:
    """Made-up n-gram rows, the same for both models."""

    def __init__(self, a, dtype):
        self.n, self.eos, self.w, self.dtype = a.ngram_size, a.eos_token_id, a.ple_embed_dim, dtype

    def table_rows(self, hist):
        return hist[:, 2:] * 3 + hist[:, 1:-1] * 5 + hist[:, :-2] * 7

    def start(self, rows):
        return rows

    def finish(self, rows):
        return mx.sin(mx.array(rows[..., None].astype(np.float32)) * (1 + mx.arange(self.w)) * 0.37).astype(self.dtype)


@unittest.skipIf(mx is None, "needs MLX")
class TextUnchanged(unittest.TestCase):
    def models(self, dtype, quantized):
        """The model of BEFORE and today's, with the same weights."""
        cfg, out, weights = dict(model_type="qwen4_moe", text_config=dict(TEXT, indexer_budget=32)), [], None
        for m in (module_before(), q4):
            mx.random.seed(4)
            model = m.Model(m.ModelArgs.from_dict(cfg))
            model.set_dtype(dtype)
            if quantized:
                nn.quantize(model, group_size=64, bits=4,
                            class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate"))
            if weights is None:
                weights = tree_flatten(model.parameters())
            model.load_weights(weights)
            model.layers[1].ple.ngram = Rows(model.args.text, dtype)
            out.append(model)
        return out

    def same(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        np.testing.assert_array_equal(np.array(a.view(mx.uint8)), np.array(b.view(mx.uint8)))

    def test_bit_identical_with_and_without_cache(self):
        rng = np.random.default_rng(0)
        ids = mx.array(rng.integers(0, 128, (1, 150)))
        compared = 0
        for dtype, quantized in ((mx.float32, False), (mx.bfloat16, True)):
            old, new = self.models(dtype, quantized)
            for budget in (4096, 32):
                for m in (old, new):
                    idx = m.layers[3].self_attn.indexer
                    idx.token_budget, idx.block_topk = budget, budget // 4
                with self.subTest(dtype=str(dtype), budget=budget, cache=False):
                    self.same(old(ids), new(ids))
                for kv8 in (False, True):
                    caches = []
                    for m in (old, new):
                        c = m.make_cache()
                        if kv8:  # as MacEngine.new_cache
                            c[3].caches = (QuantizedKVCache(group_size=64, bits=8), c[3].caches[1])
                        caches.append(c)
                    for a, b in [(0, 61), (61, 130)] + [(t, t + 1) for t in range(130, 150)]:
                        with self.subTest(dtype=str(dtype), budget=budget, kv8=kv8, a=a):
                            self.same(old(ids[:, a:b], cache=caches[0]), new(ids[:, a:b], cache=caches[1]))
                            compared += 1
                    for x, y in zip(tree_flatten([c.state for c in caches[0]]), tree_flatten([c.state for c in caches[1]]),
                                    strict=True):
                        if isinstance(x[1], mx.array):
                            self.same(x[1], y[1])
        self.assertEqual(compared, 2 * 2 * 2 * 22)

    def test_line_through_the_new_path(self):
        """Plain text through the image path is the old result up to rounding, also far in a long context."""
        args = q4.TextArgs.from_dict(TEXT)
        rope = nn.RoPE(32, base=args.rope_theta)
        x = mx.random.normal((1, 2, 40, 64), key=mx.random.key(42))
        # The two implementations round at different points. The existing relative
        # error bounds also apply to long positions.
        for first, tol in ((0, 1e-6), (5000, 1e-4), (200_000, 5e-3)):
            n = first + 40
            line = vp.ImagePositions(np.tile(np.arange(n), (3, 1)), 0, np.zeros(n, bool), IMG)
            got = line.rotary(args, first, n)(x, first)
            old = rope(x, offset=first)
            self.assertLess((mx.linalg.norm(got - old) / mx.linalg.norm(old)).item(), tol)

    def test_long_image_angles_round_once(self):
        # Use the real three-axis frequency layout, including unequal positions.
        positions = np.arange(200_000, 200_040)[None, :] + np.array([[0], [17], [23]])
        rot = vp.Rotary(positions, 200_000, 256, 0.25, 10_000_000., (11, 11, 10))
        reference = np.array([[positions[k % 3, i] / (10_000_000. ** (k / 32))
                               for k in range(32)] for i in range(40)], dtype=np.float32)
        np.testing.assert_allclose(np.array(rot.cos), np.cos(reference), atol=2e-6, rtol=0)
        np.testing.assert_allclose(np.array(rot.sin), np.sin(reference), atol=2e-6, rtol=0)

    def test_refusals(self):
        """What would be read wrong without a sign is refused."""
        _, model = self.models(mx.float32, False)
        ids = [1, 2] + [IMG] * 6 + [3]
        pos = vp.image_positions(ids, [(1, 4, 6)], IMG)
        h = model.model.embed_tokens(mx.array([ids]))
        model(mx.array([ids]), input_embeddings=h, positions=pos)
        with self.assertRaises(ValueError):  # image vectors, positions forgotten
            model(mx.array([ids]), input_embeddings=h)
        with self.assertRaises(ValueError):  # positions of another prompt (or a cache at the wrong place)
            model(mx.array([ids[1:]]), input_embeddings=h[:, 1:], positions=pos)
        with self.assertRaises(ValueError):  # an image after the prompt: its grid is unknown
            model(mx.array([ids + [IMG]]), positions=pos)
        with self.assertRaises(ValueError):  # image tokens of the prompt without their vectors
            model(mx.array([ids]), positions=pos)
        with self.assertRaises(ValueError):  # wrong shape
            model(mx.array([ids]), input_embeddings=h[:, 1:], positions=pos)


if __name__ == "__main__":
    unittest.main()
