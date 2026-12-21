"""C1 repacking (lowen/gguf_dense.py): Q8_0 / Q4_K / Q5_K raw blocks -> MLX affine (group 32) must dequantize to
gguf-py's values exactly; the value-head permutation as llama.cpp's."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    import gguf
    import mlx.core as mx
    from lowen import gguf_dense as gd
except ImportError:
    gd = None

BB = {"Q8_0": (34, 32), "Q4_K": (144, 256), "Q5_K": (176, 256)}


def random_rows(kind, rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    nb, per = BB[kind]
    raw = rng.integers(0, 256, size=(rows * (cols // per), nb), dtype=np.uint8)
    d = (rng.random((raw.shape[0], 2)) * 0.02 + 0.001).astype(np.float16)
    raw[:, 0:2] = d[:, :1].view(np.uint8)
    if kind != "Q8_0":
        raw[:, 2:4] = d[:, 1:].view(np.uint8)
    return raw.reshape(rows, -1)


@unittest.skipIf(gd is None, "needs MLX and gguf-py")
class Repack(unittest.TestCase):
    def test_bf16_all_encodings_match_original_device_cast(self):
        src = object.__new__(gd._Src)
        codes = np.arange(65536, dtype=np.uint16)
        finite = (codes & 0x7f80) != 0x7f80
        for dev in (mx.cpu, mx.gpu) if mx.metal.is_available() else (mx.cpu,):
            for exceptional in (False, True):
                with self.subTest(device=dev, exceptional=exceptional), mx.stream(dev):
                    raw = codes[~finite if exceptional else finite].reshape(-1, 256).view(np.uint8)
                    reference = mx.array(src.dense(raw, "BF16")).astype(mx.bfloat16)
                    with patch.object(src, "dense", wraps=src.dense) as expand:
                        layer = gd._linear_from(src, raw, "BF16")
                    self.assertEqual(expand.call_count, int(exceptional))
                    self.assertEqual(layer.weight.dtype, mx.bfloat16)
                    np.testing.assert_array_equal(np.asarray(layer.weight.view(mx.uint16)),
                                                  np.asarray(reference.view(mx.uint16)))

    def test_bf16_unaligned_input_and_repeated_rows(self):
        raw = np.zeros(1 + 6 * 16, np.uint8)[1:].reshape(6, 16)
        words = np.arange(48, dtype=np.uint16).reshape(6, 8) + 0x3f00
        raw[:] = words.view(np.uint8)
        for idx in (None, np.array([3, 5, 0, 3])):
            layer = gd._linear_from(None, raw, "BF16", idx)
            actual = np.asarray(layer.weight.view(mx.uint16))
            np.testing.assert_array_equal(actual, words if idx is None else words[idx])

    def test_compact_q4_matches_unpacked_path_across_tile_boundary(self):
        for n in (1, 255, 256, 257):
            raw = random_rows("Q4_K", n, 2048)
            original = raw.copy()
            for source in (raw, raw[::-1]):
                q, bits, d, dmin, sc, m = gd.parts_of("Q4_K", source, n, 2048)
                expected = gd.pack(q, bits), d, dmin, sc, m
                with patch.object(gd, "parts_of", side_effect=AssertionError):
                    layer = gd._linear_from(None, source, "Q4_K")
                for key, ref in zip(("weight", "scales", "biases", "sc", "m"), expected, strict=True):
                    self.assertEqual(np.asarray(getattr(layer, key)).tobytes(), ref.tobytes())
                np.testing.assert_array_equal(raw, original)

    @unittest.skipUnless(sys.platform == "darwin", "Mac staging buffers")
    def test_large_staging_does_not_alias_another_read(self):
        src = object.__new__(gd._Src)
        src.t = {str(i): (i, 2**20, "BF16", [2048, 256]) for i in (1, 2, 3)}
        src.fd, src.used = -1, set()

        def fill(fd, name, offset, target):
            if offset == 3:
                raise OSError("test read error")
            target[:] = offset

        with patch.object(gd.dense_io, "fill", side_effect=fill):
            first = src.raw("1")[0][:4]
            second = src.raw("2")[0]
            with self.assertRaisesRegex(OSError, "test read error"):
                src.raw("3")
        self.assertEqual(src.used, {"1", "2"})
        self.assertTrue(np.all(first == 1) and np.all(second == 2))
        self.assertFalse(np.shares_memory(first, second))

    def test_pack_bit_order_and_strides(self):
        for bits in (4, 5, 8):
            full = np.arange(512, dtype=np.uint8).reshape(4, 128) & ((1 << bits) - 1)
            for q in (full, full[:, ::2], full[:, ::-1], full[:, 1:65], full[::-1], full[:0]):
                with self.subTest(bits=bits, strides=q.strides, shape=q.shape):
                    ref = np.packbits(((q[..., None] >> np.arange(bits)) & 1).astype(np.uint8)
                                      .reshape(len(q), q.shape[1]*bits), axis=1, bitorder="little")
                    actual = gd.pack(q, bits)
                    self.assertTrue(actual.flags.c_contiguous)
                    self.assertTrue(actual.flags.aligned)
                    np.testing.assert_array_equal(actual, ref.view(np.uint32))

    def test_all_q8_codes(self):
        raw = np.zeros((8, 34), dtype=np.uint8)
        raw[:, 2:] = np.arange(256, dtype=np.uint8).reshape(8, 32)
        original = raw.copy()
        q, bits, *_ = gd.parts_of("Q8_0", raw, 8, 32)
        self.assertEqual(bits, 8)
        np.testing.assert_array_equal(q, (raw[:, 2:].view(np.int8).astype(np.int16)+128).astype(np.uint8))
        np.testing.assert_array_equal(raw, original)

    def test_promote_affine(self):
        x = mx.random.normal((3, 512), key=mx.random.key(42))
        for kind in BB:
            with self.subTest(kind=kind), patch.object(gd, "_AFF_REPLACE", True), patch.dict(
                gd._AFF, left=2**20, used=0, order="first"
            ):
                raw = random_rows(kind, 8, 512)
                linear = gd._linear_from(None, raw, kind)
                with patch.dict(gd._AFF, left=0):
                    reference = np.array(linear(x)).view(np.uint32)
                needed = gd._aff_bytes(linear)
                for _ in range(2):
                    np.testing.assert_array_equal(np.array(linear(x)).view(np.uint32), reference)
                    self.assertEqual(gd._AFF["used"], needed)
                self.assertEqual(linear.scales.dtype, mx.float32)
                self.assertNotIn("sc", linear)
                self.assertNotIn("m", linear)

    def test_exact(self):
        for kind in BB:
            rows, cols = 8, 512
            raw = random_rows(kind, rows, cols)
            ref = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, kind)).reshape(rows, cols)
            q, s, b, bits = gd.affine_of(kind, raw, rows, cols)
            w = np.array(mx.dequantize(mx.array(gd.pack(q, bits)), mx.array(s), mx.array(b), group_size=32, bits=bits))
            err = np.abs(w - ref).max() / np.abs(ref).max()
            self.assertLess(err, 1e-6, (kind, err))
            x = np.random.default_rng(2).standard_normal((3, cols)).astype(np.float32)
            ys = []
            for compact in (False, True):  # compact: the scales as stored, the fp32 ones rebuilt per call -> the same
                mod = gd._linear_from(None, raw, kind, compact=compact)
                self.assertEqual(np.abs(np.array(mod.dense()) - w).max(), 0.0, (kind, compact))
                ys.append(np.array(mod(mx.array(x))))
                self.assertLess(np.abs(ys[-1] - x @ ref.T).max() / np.abs(x @ ref.T).max(), 1e-5, kind)
                self.assertEqual(mod(mx.array(x).astype(mx.bfloat16)).dtype, mx.bfloat16)
            self.assertEqual(np.abs(ys[0] - ys[1]).max(), 0.0, kind)
            nb = lambda m: sum(v.nbytes for _, v in gd.nn.utils.tree_flatten(m.parameters()))
            # compact: the GGUF's bytes (K quants: + 4 per block, the 6-bit scales and mins in bytes)
            self.assertLessEqual(nb(mod), raw.size + (0 if kind == "Q8_0" else 4 * rows * (cols // 256)), kind)

    def test_rows_and_columns(self):  # a row subset (qkv / z of attn_qkv_gate) and permuted input columns (ssm_out)
        rows, cols = 8, 512
        raw = random_rows("Q5_K", rows, cols)
        ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q5_K).reshape(rows, cols)
        idx = np.array([5, 0, 3])
        self.assertEqual(np.abs(gd._eff_dense(gd._linear_from(None, raw, "Q5_K", idx)) - ref[idx]).max(), 0.0)
        cidx = np.random.default_rng(3).permutation(cols)
        mod = gd.PermIn(gd._linear_from(None, raw, "Q5_K"), cidx)
        x = np.random.default_rng(4).standard_normal((2, cols)).astype(np.float32)
        want = x[:, cidx] @ ref.T  # the GGUF matrix sees x in its own column order
        self.assertLess(np.abs(np.array(mod(mx.array(x))) - want).max() / np.abs(want).max(), 1e-5)
        self.assertLess(np.abs(x @ gd._eff_dense(mod).T - want).max() / np.abs(want).max(), 1e-5)

    def test_disk_embedding(self):
        import os, tempfile
        vocab, dim, off = 50, 16, 24
        tab = np.random.default_rng(5).standard_normal((vocab, dim)).astype(np.float32)
        bf = (tab.view(np.uint32) >> 16).astype(np.uint16)
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"\0" * off + bf.tobytes())
        try:
            emb = gd.DiskEmbedding(f.name, off, dim, vocab)
            ids = np.array([[3, 49, 3, 0], [7, 7, 7, 49]])
            got = np.array(emb(mx.array(ids)).astype(mx.float32))
            self.assertEqual(got.shape, (2, 4, dim))
            self.assertEqual(np.abs(got - (bf.astype(np.uint32) << 16).view(np.float32)[ids]).max(), 0.0)
            self.assertEqual(emb(mx.array(ids)).dtype, mx.bfloat16)
            with self.assertRaises(AssertionError):
                emb(mx.array([vocab]))
            emb.close()
            emb.close()  # idempotent
        finally:
            os.unlink(f.name)

    def test_perm(self):  # llama.cpp: value heads tiled over the key heads (GGUF), MLX: repeated (interleaved)
        p = gd.value_head_perm(32, 16)
        self.assertEqual(p[:4].tolist(), [0, 16, 1, 17])
        self.assertEqual(sorted(p.tolist()), list(range(32)))


@unittest.skipIf(gd is None, "needs MLX and gguf-py")
class StartupHead(unittest.TestCase):
    def test_default_single_buffer_and_opt_out(self):
        import os
        from unittest.mock import Mock
        raw = np.arange(420, dtype=np.uint8).reshape(2, 210)
        src = Mock()
        src.t = {"output.weight": (1, 420, "Q6_K", [256, 2])}
        src.raw.return_value = raw, "Q6_K", [256, 2]
        with (patch.dict(os.environ), patch("lowen.fast_mlx.zero_copy_works", return_value=True),
              patch.object(gd.dense_io, "direct", return_value=mx.array(raw.ravel())) as direct):
            os.environ.pop("PT_DENSE_START", None)
            os.environ.pop("LOWEN_MLX_ZEROCOPY", None)
            head, original, kind = gd._output_head(src, False)
            self.assertIsNone(original)
            self.assertEqual(kind, "Q6_K")
            np.testing.assert_array_equal(np.asarray(head.raw), raw.ravel())
            direct.assert_called_once_with(src)
            src.raw.assert_not_called()
            for name in ("PT_DENSE_START", "LOWEN_MLX_ZEROCOPY"):
                with patch.dict(os.environ, {name: "0"}):
                    self.assertIs(gd._output_head(src, False)[1], raw)
            with patch("lowen.fast_mlx.zero_copy_works", return_value=False):
                self.assertIs(gd._output_head(src, False)[1], raw)
            self.assertIs(gd._output_head(src, True)[1], raw)
            direct.assert_called_once()

    def test_gguf_buffer_scope_even_on_failure(self):
        from lowen.fast_mlx import _limit_gguf_buffers
        mib = 2**20
        for original in (0, mib, 256*mib):
            state = original

            def set_limit(size):
                nonlocal state
                before, state = state, size
                return before

            with patch.object(mx, "set_cache_limit", side_effect=set_limit):
                with _limit_gguf_buffers():
                    self.assertEqual(state, min(original, 8*mib))
                self.assertEqual(state, original)
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    with _limit_gguf_buffers():
                        self.assertEqual(state, min(original, 8*mib))
                        raise RuntimeError("test failure")
                self.assertEqual(state, original)

    def test_existing_read_path(self):
        import os
        from unittest.mock import Mock
        raw = np.arange(420, dtype=np.uint8).reshape(2, 210)
        for enabled, allow, available, check in (
                ("0", "1", True, False), ("1", "0", True, False),
                ("1", "1", False, False), ("1", "1", True, True)):
            src = Mock()
            src.t = {"output.weight": (1, 420, "Q6_K", [256, 2])}
            src.raw.return_value = raw, "Q6_K", [256, 2]
            with (patch.dict(os.environ, PT_DENSE_START=enabled, LOWEN_MLX_ZEROCOPY=allow),
                  patch("lowen.fast_mlx.zero_copy_works", return_value=available),
                  patch.object(gd.dense_io, "direct", side_effect=AssertionError)):
                head, original, kind = gd._output_head(src, check)
            self.assertIs(original, raw)
            self.assertEqual(kind, "Q6_K")
            np.testing.assert_array_equal(np.asarray(head.raw), raw.ravel())
            src.raw.assert_called_once_with("output.weight")


if __name__ == "__main__":
    unittest.main()
