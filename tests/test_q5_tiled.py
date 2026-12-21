import os
import unittest
from unittest.mock import patch

import numpy as np

from lowen import gguf_dense as gd


class TiledPacking(unittest.TestCase):
    def test_exact_on_partial_tiles_and_strides(self):
        raw = np.random.default_rng(42).integers(256, size=(1026, 352), dtype=np.uint8)[::2]
        for rows in (1, 255, 256, 257, 513):
            with self.subTest(rows=rows):
                expected = gd._pack5_rows(raw[:rows], 512)
                actual = gd._pack5_tiled(raw[:rows], 512)
                for a, b in zip(expected, actual, strict=True):
                    self.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()))

    def test_invalid_blocks(self):
        for size in (0, 175, 177):
            with self.assertRaises(ValueError):
                gd._pack5_tiled(np.zeros((1, size), np.uint8), 256)

    def test_selection_and_opt_in(self):
        raw = np.random.default_rng(37).integers(256, size=(300, 176), dtype=np.uint8)
        indices = np.arange(299, 2, -1)
        with patch.dict(os.environ, PT_DENSE_START="1", PT_Q5_TILED="0", PT_Q5_METAL="0"), \
                patch.object(gd, "_pack5_tiled", wraps=gd._pack5_tiled) as tiled:
            ref = gd._linear_from(None, raw, "Q5_K", indices)
            tiled.assert_not_called()
            os.environ["PT_Q5_TILED"] = "1"
            mod = gd._linear_from(None, raw, "Q5_K", indices)
            tiled.assert_called_once()
            for k in ("weight", "scales", "biases", "sc", "m"):
                self.assertEqual(np.asarray(getattr(ref, k)).tobytes(), np.asarray(getattr(mod, k)).tobytes())

    def test_interrupted_conversion_releases_buffers(self):
        import gc
        import weakref

        raw = np.zeros((257, 176), np.uint8)
        refs = []
        allocate = np.empty

        def track(*args, **kwargs):
            result = allocate(*args, **kwargs)
            refs.append(weakref.ref(result))
            return result

        first = gd._pack5_rows(raw[:256], 256)
        with patch.object(gd.np, "empty", side_effect=track), \
                patch.object(gd, "_pack5_rows", side_effect=[first, MemoryError]):
            with self.assertRaises(MemoryError):
                gd._pack5_tiled(raw, 256)
        gc.collect()
        self.assertEqual(len(refs), 5)
        self.assertTrue(all(ref() is None for ref in refs))
