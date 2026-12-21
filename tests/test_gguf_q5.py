"""One-pass Q5 conversion must preserve the compact MLX layout, including raw half bits."""
import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from lowen import gguf_dense as gd, gguf_q5


class CompactQ5(unittest.TestCase):
    def assert_arrays(self, arrays, reference):
        for value, expected in zip(arrays, reference, strict=True):
            actual = np.asarray(value)
            self.assertEqual((actual.shape, actual.dtype), (expected.shape, expected.dtype))
            self.assertTrue(actual.tobytes() == expected.tobytes())

    def test_single_bits_independent_wire_layout(self):
        # Each possible source bit on its own. Locate its only destination
        # without calling the existing NumPy unpacker or new Metal code.
        n = 176 * 8
        raw = np.zeros((n, 176), np.uint8)
        out = np.zeros((n, 160), np.uint8)
        meta = np.zeros((n, 20), np.uint8)
        for i in range(n):
            byte, bit = divmod(i, 8)
            raw[i, byte] = 1 << bit
            if byte < 4:
                meta[i, byte] = 1 << bit
            elif byte < 12:
                which, j = divmod(byte - 4, 4)
                meta[i, 4 + 8*which + j + 4*(bit >= 6)] = 1 << (bit if bit < 6 else bit-2)
            elif byte < 16:
                meta[i, 8 + byte - 12 + 8*(bit >= 4)] = 1 << (bit % 4)
            else:
                if byte < 48:
                    target = (32*bit + byte - 16)*5 + 4
                else:
                    pair, j = divmod(byte-48, 32)
                    target = (pair*64 + (bit//4)*32 + j)*5 + bit%4
                out[i, target//8] = 1 << (target%8)
        ref = (out.view(np.uint32), meta[:, :2].view(np.float16), meta[:, 2:4].view(np.float16),
               meta[:, None, 4:12], meta[:, None, 12:20])
        self.assert_arrays(gguf_q5.compact(raw), ref)

    def test_every_half_pattern(self):
        # Never pass d/dmin through FP32. That may canonicalize NaNs or lose subnormals.
        raw = np.zeros((65536, 176), np.uint8)
        pair = raw[:, :4].view(np.uint16)
        pair[:, 0] = np.arange(65536, dtype=np.uint16)
        pair[:, 1] = ~pair[:, 0]
        _, d, dmin, _, _ = gguf_q5.compact(raw)
        self.assert_arrays((d, dmin), (pair[:, :1].view(np.float16), pair[:, 1:].view(np.float16)))

    def test_irregular_shapes_and_strides(self):
        rng = np.random.default_rng(1281)
        for rows, blocks in ((1, 1), (31, 1), (32, 1), (33, 1), (17, 3), (255, 8), (256, 8), (257, 16)):
            x = rng.integers(256, size=1 + rows*blocks*176, dtype=np.uint8)[1:].reshape(rows, -1)
            for raw in (x, x[::-1], x[:, ::-1]):
                with self.subTest(rows=rows, blocks=blocks, strides=raw.strides):
                    self.assert_arrays(gguf_q5.compact(raw), gd._pack5_tiled(raw, 256*blocks))

    def test_invalid_inputs(self):
        for shape in ((0, 176), (2, 0), (3, 175), (4, 177), (176,), (1, 176, 1)):
            with self.assertRaises(ValueError):
                gguf_q5.compact(np.empty(shape, np.uint8))
        with self.assertRaises(ValueError):
            gguf_q5.compact(np.empty((1, 176), np.int8))
        oversized = np.broadcast_to(np.zeros((1, 176), np.uint8), (1 << 27, 176))
        with self.assertRaisesRegex(ValueError, "index range"):
            gguf_q5.compact(oversized)

    def test_dispatch_and_permutation(self):
        raw = np.random.default_rng(3).integers(256, size=(71, 352), dtype=np.uint8)
        idx = np.array([0, 70, 5, 5, 1, 11, 12, 14, 33, 42])
        with patch.dict(os.environ, PT_DENSE_START="1", PT_Q5_TILED="1", PT_Q5_METAL="0"), \
                patch.object(gguf_q5, "compact", wraps=gguf_q5.compact) as convert:
            expected = gd._linear_from(None, raw, "Q5_K", idx)
            convert.assert_not_called()
            for tiled in ("0", "1"):
                os.environ.update(PT_Q5_METAL="1", PT_Q5_TILED=tiled, PT_DENSE_START=tiled)
                layer = gd._linear_from(None, raw, "Q5_K", idx)
                fields = ("weight", "scales", "biases", "sc", "m")
                self.assert_arrays([getattr(layer, k) for k in fields], [np.asarray(getattr(expected, k)) for k in fields])
                self.assertEqual(layer.bits, 5)
            self.assertEqual(convert.call_count, 2)
            gd._linear_from(None, np.zeros_like(raw), "Q5_K", compact=False)
            gd._linear_from(None, np.zeros((8, 144), np.uint8), "Q4_K")
            self.assertEqual(convert.call_count, 2)

    def test_errors_are_not_silent_fallbacks(self):
        with patch.dict(os.environ, PT_Q5_METAL="1"), \
                patch.object(gguf_q5, "_kernel", side_effect=RuntimeError("test compile failure")):
            with self.assertRaisesRegex(RuntimeError, "test compile failure"):
                gd._linear_from(None, np.zeros((4, 176), np.uint8), "Q5_K")

    def test_default_dispatch_matches_cpu_at_boundary(self):
        raw = np.random.default_rng(35873).integers(256, size=(65, 8 * 176), dtype=np.uint8)
        with patch.dict(os.environ), patch.object(gguf_q5, "compact", wraps=gguf_q5.compact) as convert:
            for name in ("PT_Q5_METAL", "PT_Q5_TILED", "PT_DENSE_START"):
                os.environ.pop(name, None)
            gd._linear_from(None, raw[:63], "Q5_K")
            gd._linear_from(None, np.zeros_like(raw), "Q5_K", compact=False)
            convert.assert_not_called()
            for idx in (None, np.arange(63, -1, -1)):
                metal = gd._linear_from(None, raw, "Q5_K", idx)
                with patch.dict(os.environ, PT_Q5_METAL="0"):
                    cpu = gd._linear_from(None, raw, "Q5_K", idx)
                fields = ("weight", "scales", "biases", "sc", "m")
                self.assert_arrays([getattr(metal, k) for k in fields],
                                   [np.asarray(getattr(cpu, k)) for k in fields])
            self.assertEqual(convert.call_count, 2)

    def test_default_respects_device_and_all_measured_shapes(self):
        with patch.dict(os.environ):
            os.environ.pop("PT_Q5_METAL", None)
            for rows, cols in ((4096, 2048), (8192, 2048), (2048, 4096)):
                self.assertTrue(gd._metal_q5(rows, cols))
                with patch.object(mx.metal, "is_available", return_value=False):
                    self.assertFalse(gd._metal_q5(rows, cols))
                with patch.object(mx, "default_device", return_value=mx.cpu):
                    self.assertFalse(gd._metal_q5(rows, cols))
