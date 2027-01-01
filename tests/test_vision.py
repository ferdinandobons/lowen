"""lowen/vision.py: the image preparation against explicit rules, and a tiny random vision tower (written to a temporary
GGUF) against transformers' Qwen4MoeVisionModel. No large file. The transformers part needs 5.27+, torch and torchvision
(a separate environment) and is skipped elsewhere."""
import gc
import io
import os
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import gguf
    import mlx.core as mx
    from PIL import Image
    from lowen import vision
except ImportError:
    vision = None

try:
    import torch
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor, smart_resize
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
except ImportError:
    torch = None


def png(array_or_image, fmt="PNG", **kw):
    im = array_or_image if hasattr(array_or_image, "save") else Image.fromarray(array_or_image)
    out = io.BytesIO()
    im.save(out, fmt, **kw)
    return out.getvalue()


def noise(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


@unittest.skipIf(vision is None, "needs MLX, gguf-py and Pillow")
class Preparation(unittest.TestCase):
    def test_sizes_are_multiples_of_32_and_under_the_cap(self):
        rng = random.Random(0)
        for _ in range(3000):
            h, w = rng.randint(1, 6000), rng.randint(1, 6000)
            cap = rng.choice((128, 256, 1000, 2048, 16384))
            if max(h, w) > 200 * min(h, w):
                continue
            try:
                th, tw = vision.target_size(h, w, cap)
            except vision.ImageRefused:
                self.assertGreater(max(h, w) / min(h, w), 100)  # only long strips may fail to fit
                continue
            self.assertEqual((th % 32, tw % 32), (0, 0))
            self.assertLessEqual(th * tw // 1024, cap)
            if cap >= 1000:  # a small cap rounds down below the 64-token floor, as the reference does
                self.assertGreaterEqual(th * tw // 1024, 64)

    def test_known_sizes(self):
        self.assertEqual(vision.target_size(800, 1280), (800, 1280))
        self.assertEqual(vision.target_size(1080, 1920), (1088, 1920))
        self.assertEqual(vision.target_size(1024, 2048), (1024, 2048))
        self.assertEqual(vision.target_size(3024, 4032, 16384), (3008, 4032))  # round half to even, as the reference
        self.assertEqual(vision.target_size(10, 10), (256, 256))

    def test_extreme_proportions_and_bad_caps_are_refused(self):
        for h, w in ((1, 201), (4020, 20), (0, 5)):
            with self.assertRaises(vision.ImageRefused):
                vision.target_size(h, w)
        with self.assertRaises(vision.ImageRefused):
            vision.target_size(40, 8000, 128)  # 200:1 cannot fit in 128 tokens
        for cap in (127, 16385):
            with self.assertRaises(ValueError):
                vision.target_size(500, 500, cap)

    def test_patches_follow_the_2x2_block_order(self):
        h, w = 256, 320
        a = noise(h, w)
        patches, grid = vision.prepare(png(a))
        self.assertEqual(grid, (1, 16, 20))
        self.assertEqual((patches.shape, patches.dtype), ((320, 768), np.float32))
        k = 0
        for br in range(8):
            for bc in range(10):
                for r in range(2):
                    for c in range(2):
                        y, x = (2 * br + r) * 16, (2 * bc + c) * 16
                        want = a[y:y + 16, x:x + 16].transpose(2, 0, 1).reshape(-1) / 127.5 - 1
                        np.testing.assert_allclose(patches[k], want, atol=1e-6)
                        k += 1

    def test_exif_orientation_is_applied(self):
        im = Image.fromarray(noise(256, 320))
        for orientation, op in ((3, Image.Transpose.ROTATE_180), (6, Image.Transpose.ROTATE_270),
                                (8, Image.Transpose.ROTATE_90)):
            exif = Image.Exif()
            exif[274] = orientation
            got, grid = vision.prepare(png(im, exif=exif))
            want, wgrid = vision.prepare(png(im.transpose(op)))
            self.assertEqual(grid, wgrid)
            np.testing.assert_array_equal(got, want)

    def test_modes(self):
        rgb = np.full((256, 256, 3), 255, np.uint8)
        white, _ = vision.prepare(png(rgb))
        clear = np.zeros((256, 256, 4), np.uint8)  # fully transparent black shows the white background
        np.testing.assert_array_equal(vision.prepare(png(clear))[0], white)
        np.testing.assert_array_equal(vision.prepare(png(rgb[..., 0]))[0], white)
        deep = np.full((256, 256), 32768, np.uint16)  # 16-bit grey: scaled, not clipped to white
        np.testing.assert_allclose(vision.prepare(png(deep))[0], 128 / 127.5 - 1, atol=1e-6)

    def test_broken_or_foreign_files_are_refused(self):
        good_png, good_jpg = png(noise(300, 300)), png(noise(300, 300), "JPEG")
        gif = png(Image.fromarray(noise(64, 64)).convert("P"), "GIF")
        for name, data in (("empty", b""), ("text", b"not an image"), ("half png", good_png[:len(good_png) // 2]),
                           ("half jpeg", good_jpg[:len(good_jpg) // 2]), ("header only", good_png[:20]), ("gif", gif)):
            with self.subTest(name), self.assertRaises(vision.ImageRefused):
                vision.prepare(data)
        with self.assertRaises(FileNotFoundError):
            vision.prepare("/no/such/image.png")

    def test_too_many_pixels_is_refused_before_decoding(self):
        with patch.object(vision, "MAX_SOURCE_PIXELS", 1000), self.assertRaises(vision.ImageRefused):
            vision.prepare(png(noise(64, 64)))


TINY = dict(depth=3, hidden_size=72, num_heads=2, intermediate_size=100, out_hidden_size=40, num_position_embeddings=36)


def tiny_reference(seed=0):
    torch.manual_seed(seed)
    m = Qwen4MoeVisionModel(Qwen4MoeVisionConfig(**TINY)).eval()
    with torch.no_grad():
        for p in m.parameters():  # wide values: every wrong order must show
            p.copy_(torch.randn_like(p) * (0.2 if p.ndim > 1 else 0.5))
            if p.ndim > 1:  # exact in BF16, as the real file
                p.copy_(p.to(torch.bfloat16).float())
    return m


def write_gguf(path, model, projector="qwen3vl_merger", drop=()):
    w = gguf.GGUFWriter(path, "clip")
    w.add_string("clip.projector_type", projector)
    for key, val in (("embedding_length", 72), ("block_count", 3), ("attention.head_count", 2), ("patch_size", 16),
                     ("spatial_merge_size", 2), ("projection_dim", 40), ("feed_forward_length", 100)):
        w.add_uint32("clip.vision." + key, val)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5] * 3)
    w.add_array("clip.vision.image_std", [0.5] * 3)

    def put(name, t, bf16=False):
        if name in drop:
            return
        a = np.ascontiguousarray(t.detach().numpy().astype(np.float32))
        if bf16:
            kind = gguf.GGMLQuantizationType.BF16
            w.add_tensor(name, gguf.quants.quantize(a, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, a)
    sd = dict(model.state_dict())
    pe = sd["patch_embed.proj.weight"]
    put("v.patch_embd.weight", pe[:, :, 0])
    put("v.patch_embd.weight.1", pe[:, :, 1])
    put("v.patch_embd.bias", sd["patch_embed.proj.bias"])
    put("v.position_embd.weight", sd["pos_embed.weight"])
    names = [("merger.norm", "v.post_ln"), ("merger.linear_fc1", "mm.0"), ("merger.linear_fc2", "mm.2")]
    for i in range(3):
        names += [(f"blocks.{i}.{a}", f"v.blk.{i}.{b}") for a, b in (
            ("norm1", "ln1"), ("norm2", "ln2"), ("attn.qkv", "attn_qkv"), ("attn.proj", "attn_out"),
            ("mlp.linear_fc1", "ffn_up"), ("mlp.linear_fc2", "ffn_down"))]
    for a, b in names:
        put(b + ".weight", sd[a + ".weight"], bf16=sd[a + ".weight"].ndim == 2)
        put(b + ".bias", sd[a + ".bias"])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def min_cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))).min())


@unittest.skipIf(vision is None or torch is None, "needs MLX, Pillow and transformers 5.27+ with torch")
class AgainstTransformers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.path = os.path.join(cls.dir.name, "tiny.gguf")
        cls.ref = tiny_reference()
        write_gguf(cls.path, cls.ref)

    def reference(self, patches, grid):
        """patches [N, 768] as ours; the reference wants the still frame twice."""
        p = torch.from_numpy(patches).reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(len(patches), -1)
        with torch.no_grad():
            return self.ref(p, torch.tensor([grid])).pooler_output.numpy()

    def test_size_rule_is_the_reference_rule(self):
        rng = random.Random(1)
        for _ in range(5000):
            h, w = rng.randint(1, 5000), rng.randint(1, 5000)
            cap = rng.choice((128, 500, 2048, 16384))
            try:
                got = vision.target_size(h, w, cap)
            except vision.ImageRefused:
                continue
            self.assertEqual(got, smart_resize(h, w, 32, 65536, cap * 1024), (h, w, cap))

    def test_preparation_equals_the_reference_processor(self):
        proc = Qwen2VLImageProcessor(size={"shortest_edge": 65536, "longest_edge": 2048 * 1024}, patch_size=16,
                                     image_mean=[0.5] * 3, image_std=[0.5] * 3)
        for h, w in ((256, 320), (300, 500), (90, 130), (1700, 2200)):
            im = Image.fromarray(noise(h // 10 + 1, w // 10 + 1)).resize((w, h), Image.Resampling.BICUBIC)
            out = proc(im, return_tensors="pt")
            got, grid = vision.prepare(png(im))
            self.assertEqual(list(grid), out["image_grid_thw"][0].tolist())
            want = out["pixel_values"].numpy().reshape(len(got), 3, 2, 16, 16)[:, :, 0].reshape(len(got), -1)
            d = np.abs(got - want) * 127.5  # the two libraries round differently: one level, rarely two
            self.assertLess(d.max(), 2.01, (h, w))
            self.assertLess((d > 1.5).mean(), 1e-3, (h, w))

    def test_sharp_edges_are_resized_as_the_reference(self):
        """Black on white: with the two passes in the other order, the clipping between them costs up to 16 levels."""
        proc = Qwen2VLImageProcessor(size={"shortest_edge": 65536, "longest_edge": 2048 * 1024}, patch_size=16,
                                     image_mean=[0.5] * 3, image_std=[0.5] * 3)
        a = np.repeat(np.repeat(np.random.default_rng(5).integers(0, 2, (60, 180, 1), np.uint8), 5, 0), 5, 1) * 255
        im = Image.fromarray(np.repeat(a, 3, 2).astype(np.uint8))
        want = proc(im, return_tensors="pt")["pixel_values"].numpy().reshape(-1, 3, 2, 256)[:, :, 0].reshape(-1, 768)
        self.assertLess(np.abs(vision.prepare(png(im))[0] - want).max() * 127.5, 1.01)

    def test_tower_equals_the_reference(self):
        enc = vision.VisionEncoder(self.path)
        rng = np.random.default_rng(3)
        for h, w in ((16, 16), (16, 28), (40, 12), (2, 128), (50, 62)):  # the last one takes two steps
            p = rng.uniform(-1, 1, (h * w, 768)).astype(np.float32)
            got, want = np.array(enc(p, (1, h, w))), self.reference(p, (1, h, w))
            self.assertEqual(got.shape, (h * w // 4, 40))
            self.assertGreater(min_cos(got, want), 0.99999, (h, w))
            self.assertLess(np.abs(got - want).max() / np.abs(want).max(), 1e-4)

    def test_wrong_inputs_do_not_pass(self):
        """The comparison itself must be able to fail."""
        enc = vision.VisionEncoder(self.path)
        p = np.random.default_rng(4).uniform(-1, 1, (16 * 20, 768)).astype(np.float32)
        want = self.reference(p, (1, 16, 20))
        raster = p.reshape(8, 10, 2, 2, 768).transpose(0, 2, 1, 3, 4).reshape(-1, 768)
        self.assertLess(min_cos(np.array(enc(raster, (1, 16, 20))), want), 0.999)
        swapped = p.reshape(-1, 3, 256)[:, ::-1].reshape(-1, 768)
        self.assertLess(min_cos(np.array(enc(swapped, (1, 16, 20))), want), 0.999)
        with self.assertRaises(ValueError):
            enc(p, (1, 20, 20))

    def test_read_image_returns_tokens_and_frees_the_weights(self):
        data = png(noise(300, 500))
        vision.read_image(data, self.path)  # kernels compiled once
        gc.collect()
        mx.clear_cache()
        before, limit = mx.get_active_memory(), mx.set_cache_limit(123_000_000)
        self.addCleanup(mx.set_cache_limit, limit)
        out = vision.read_image(data, self.path)
        h, w = out.grid[1:]
        self.assertEqual(out.tokens, h * w // 4)
        self.assertEqual(out.embeddings.shape, (out.tokens, 40))
        self.assertLessEqual(mx.get_active_memory() - before, out.embeddings.nbytes + 65536)
        self.assertEqual(mx.get_cache_memory(), 0)
        self.assertEqual(mx.set_cache_limit(limit), 123_000_000)  # the text model's setting is untouched

    def test_foreign_or_incomplete_files_are_refused(self):
        p = os.path.join(self.dir.name, "bad.gguf")
        write_gguf(p, self.ref, projector="gemma3")
        with self.assertRaisesRegex(ValueError, "gemma3"):
            vision.VisionEncoder(p)
        write_gguf(p, self.ref, drop=("v.blk.1.ffn_up.bias",))
        with self.assertRaisesRegex(ValueError, "v.blk.1.ffn_up.bias"):
            vision.VisionEncoder(p)


if __name__ == "__main__":
    unittest.main()
