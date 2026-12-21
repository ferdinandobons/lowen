"""Numerical and ordering contracts for the local expert experiments."""
import unittest
from types import SimpleNamespace

import numpy as np

from lowen.gguf_packed import _MASKS, _UNPACK

try:
    import mlx.core as mx
    from lowen import gguf_kernels as gk
    from tests.test_gguf_kernels import random_blocks
except ImportError:
    mx = None


def bits(x):
    return np.asarray(x.view(mx.uint8)).copy()


class SignMasks(unittest.TestCase):
    def test_integer_identity(self):
        for n in range(16):
            mask = ((n * 0x204081) & 0x01010101) * 255
            self.assertEqual(_MASKS[n], mask)
            for v in range(1, 128):
                gs = (v, 128-v, 1, 127)
                word = int.from_bytes(bytes(gs), "little")
                signed = (word ^ mask) + (mask & 0x01010101)
                expected = bytes((-g if n >> j & 1 else g) % 256 for j, g in enumerate(gs))
                self.assertEqual(signed.to_bytes(4, "little"), expected)


@unittest.skipIf(mx is None, "needs MLX with Metal")
class PackedSigns(unittest.TestCase):
    def test_all_grid_quartets(self):
        for kind in _UNPACK:
            data = np.asarray(gk._grid(kind)).reshape(-1, 4)
            self.assertTrue(np.all((data > 0) & (data < 128)))
            for n, mask in enumerate(_MASKS):
                packed = data.view("<u4") ^ np.uint32(mask)
                signed = packed + np.uint32(mask & 0x01010101)
                expected = data.astype(np.int16) * [(-1 if n >> j & 1 else 1) for j in range(4)]
                np.testing.assert_array_equal(signed.view(np.int8), expected)

    def test_signs_exact(self):
        for kind in _UNPACK:
            for n, rows, cols in ((16, 7, 512), (19, 17, 2048), (128, 64, 512)):
                raw = random_blocks(kind, rows, cols // 256, seed=n * 13)
                w = mx.array(raw.reshape(-1))
                x = mx.random.normal((n, cols), key=mx.random.key(n + 11))
                if cols == 2048:
                    x = x.astype(mx.bfloat16)
                ref = bits(gk.matvec(kind, w, x, rows))
                for signs in ("arithmetic", "table", "shuffle", None):
                    with self.subTest(kind=kind, n=n, signs=signs):
                        z = gk._packed_matvec(kind, w, x, rows, count=False, signs=signs)
                        np.testing.assert_array_equal(bits(z), ref)


@unittest.skipIf(mx is None, "needs MLX with Metal")
class DecodeGroup(unittest.TestCase):
    def test_group_projection(self):
        for kind in (*_UNPACK, "IQ1_M"):
            buffers = [mx.array(random_blocks(kind, 27, 2, seed=i).reshape(-1)) for i in range(8)]
            for n in (1, 2, 5, 8):
                for shared in (False, True):
                    x = mx.random.normal((1 if shared else n, 512), key=mx.random.key(42))
                    a = [gk.matvec(kind, buffers[j], x if shared else x[j:j+1], 27) for j in range(n)]
                    b = gk.matvec_group(kind, buffers[:n], x, 27)
                    np.testing.assert_array_equal(bits(b), bits(mx.concatenate(a)))
        for buffers, x in (([], x), ([buffers[0]] * 9, x), ([buffers[0]], x[:, :511])):
            with self.assertRaises(ValueError):
                gk.matvec_group("IQ1_M", buffers, x, 27)

    def test_split_order_and_failure(self):
        from lowen import exact_moe
        from lowen.gguf_experts import GGUFExpert
        parts, experts = {}, {}
        ids = [4, 1, 3]
        for e in ids:
            data = []
            for name in ("gate", "up", "down"):
                kind = "IQ3_S" if name == "down" else "IQ2_S"
                raw = random_blocks(kind, 256, 1, seed=100 * e + len(data))
                parts[name] = dict(kind=kind, nb=raw.size, out=256)
                data.append(raw.reshape(-1))
            experts[e] = GGUFExpert(np.concatenate(data), parts)
        x = mx.random.normal((1, 256), key=mx.random.key(17)).astype(mx.bfloat16)
        order = [(0, e) for e in ids]
        weights = dict(zip(ids, [.2, .3, .5]))
        shared = mx.random.normal(x.shape, key=mx.random.key(4)).astype(x.dtype)
        expected = shared
        for e in ids:
            expected = expected + weights[e] * experts[e](x)
        for ready in ([], order, order[1:], order[::2], order[1:2]):
            calls = []

            def fetch(key, need, exact):
                calls.append(key)
                return experts[key[1]]

            stats = dict(group_mixed=0, group_layers=0, group_projections=0, early_shared_calls=0)
            eng = SimpleNamespace(cache=set(ready), stats=stats, early_shared=True, get=fetch)
            actual = exact_moe.decode_groups(eng, order, ready, set(order), set(order), weights, x, shared)
            np.testing.assert_array_equal(bits(actual), bits(expected))
            self.assertEqual(calls, ready + [k for k in order if k not in ready])
            self.assertEqual(stats["group_projections"], 6 if 0 < len(ready) < 3 else 3)
            self.assertEqual(stats["early_shared_calls"], int(len(ready) < len(order)))

        def broken(key, *args):
            if key not in eng.cache:
                raise OSError("read failed")
            return experts[key[1]]

        eng.get = broken
        with self.assertRaisesRegex(OSError, "read failed"):
            exact_moe.decode_groups(eng, order, ready, set(order), set(order), weights, x, shared)
        self.assertEqual(eng.stats["group_layers"], 1)


@unittest.skipIf(mx is None, "needs MLX with Metal")
class OrderedSum(unittest.TestCase):
    def test_rounding_order(self):
        from lowen.exact_moe import ordered_sum
        # A token picking C before B must still see B before C when B
        # was encountered first in a previous token. This matters at 256.
        vals = {42: 256.0, 4: -256.0, 3: 1.0}
        by = {e: ([0, 1], None) for e in vals}
        terms = {e: mx.full((2, 256), val, dtype=mx.bfloat16) for e, val in vals.items()}
        init = mx.zeros((2, 256), dtype=mx.bfloat16)
        expected = (terms[42] + terms[4]) + terms[3]
        wrong = (terms[42] + terms[3]) + terms[4]
        self.assertFalse(np.array_equal(bits(expected), bits(wrong)))
        np.testing.assert_array_equal(bits(ordered_sum(init, by, terms.get, 8)), bits(expected))

    def test_irregular_windows(self):
        from lowen.exact_moe import ordered_sum
        rng = np.random.default_rng(312)
        for n, d, k, experts in ((5, 37, 3, 10), (16, 512, 8, 63), (123, 2048, 8, 255)):
            by = {}
            for r in range(n-1):  # always leave one row untouched
                for e in rng.choice(experts, k, replace=False):
                    by.setdefault(int(e), ([], None))[0].append(r)
            init = mx.random.normal((n, d), key=mx.random.key(42)).astype(mx.bfloat16)
            terms = {}
            acc = init
            for e, (rows, _) in by.items():
                val = mx.random.normal((len(rows), d), key=mx.random.key(e)).astype(init.dtype)
                terms[e] = val * mx.array(rng.random((len(rows), 1)), dtype=init.dtype)
                acc = acc.at[mx.array(rows)].add(terms[e])
            for width in (8, 16):
                result = ordered_sum(init, by, terms.get, width)
                np.testing.assert_array_equal(bits(result), bits(acc))
            with self.assertRaises(ValueError):
                ordered_sum(init, by, lambda _: mx.zeros_like(init), 8)
