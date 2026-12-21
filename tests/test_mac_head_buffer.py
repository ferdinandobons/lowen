"""Model-free checks for reading into a preallocated output buffer."""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lowen.dense_io import fill


class HeadReadTest(unittest.TestCase):
    def setUp(self):
        if not hasattr(os, "preadv"):
            def simulated(fd, buffers, offset):
                os.lseek(fd, offset, os.SEEK_SET)
                data = os.read(fd, len(buffers[0]))
                buffers[0][:len(data)] = data
                return len(data)
            self.enterContext(patch.object(os, "preadv", simulated, create=True))

    def test_partial_reads_preserve_offset_and_guards(self):
        target = np.full(10, 255, dtype=np.uint8)
        preadv = os.preadv
        def short(fd, buffers, offset):
            return preadv(fd, [buffers[0][:3]], offset)
        with tempfile.TemporaryFile() as f, patch("os.preadv", short):
            f.write(b"ignore" + bytes(range(8)) + b"ignore")
            f.flush()
            fill(f.fileno(), "output.weight", 6, target[1:-1])
        np.testing.assert_array_equal(target, [255, *range(8), 255])

    def test_short_and_missing_payloads(self):
        with tempfile.TemporaryFile() as f:
            f.write(bytes(7))
            f.flush()
            with self.assertRaisesRegex(IOError, "short read at 7"):
                fill(f.fileno(), "output.weight", 1, np.empty(7, dtype=np.uint8))
            with self.assertRaisesRegex(IOError, "not downloaded"):
                fill(f.fileno(), "output.weight", 0, np.empty(7, dtype=np.uint8))

    def test_error_after_partial_read(self):
        with patch("os.preadv", side_effect=[2, OSError("interrupted read")]):
            with self.assertRaisesRegex(OSError, "interrupted read"):
                fill(-1, "output.weight", 0, np.zeros(8, dtype=np.uint8))

    @unittest.skipUnless(os.uname().sysname == "Darwin" if hasattr(os, "uname") else False, "needs Mac MLX")
    def test_real_view_address_and_lifetime(self):
        import gc
        from types import SimpleNamespace
        import mlx.core as mx
        from lowen import dense_io as hb
        from lowen.fast_mlx import zero_copy_works
        self.assertTrue(zero_copy_works())
        payload = np.arange(420, dtype=np.uint8)
        pointers = []

        def observe(fd, name, offset, target):
            pointers.append(target.ctypes.data)
            fill(fd, name, offset, target)

        with tempfile.TemporaryFile() as f, patch.object(hb, "fill", observe):
            f.write(b"x" + payload.tobytes())
            f.flush()
            src = SimpleNamespace(fd=f.fileno(), used=set(),
                                  t={"output.weight": (1, 420, "Q6_K", [256, 2])})
            result = hb.direct(src)
            self.assertEqual(src.used, {"output.weight"})
        gc.collect()
        churn = [mx.full((420 + 16384,), i, dtype=mx.uint8, stream=mx.cpu) for i in range(8)]
        mx.eval(churn)
        mx.eval(result)
        self.assertEqual(pointers, [np.asarray(result).ctypes.data])
        self.assertEqual(pointers[0] % 16384, 0)
        np.testing.assert_array_equal(np.asarray(result), payload)
        self.assertEqual(mx.sum(result.astype(mx.int32), stream=mx.gpu).item(), int(payload.sum()))
        copy = mx.array(np.asarray(result))
        mx.eval(copy)
        self.assertNotEqual(pointers[0], np.asarray(copy).ctypes.data)
