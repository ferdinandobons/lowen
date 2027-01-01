"""Image positions (lowen/vision_positions.py in lowen/mlx_qwen4.py) against the transformers reference.

A tiny random Qwen4-MoE (test_qwen4_equivalence.build), the same fp32 weights on both sides. The reference is the
whole Qwen4MoeForConditionalGeneration: it computes its own three-axis positions and puts the (random) image vectors
in place of the <|image_pad|> embeddings itself. Criterion, never to be loosened: relative logit error < 1e-4 and the
same top-1 at every position, with the QSA selector off and on, in one pass, with a cache, and in chunks.

Needs torch, transformers >= 5.27 and mlx / mlx-lm together (not in Lowen's own environment: skipped there).

    python -m unittest -v tests.test_qwen4_vision_equivalence
"""
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import mlx.core as mx
    import torch
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import test_qwen4_equivalence as base
    from lowen import mlx_qwen4 as q4
    from lowen import vision_positions as vp
    MISSING = None
except ImportError as e:
    if "vision_positions" in str(e):
        raise
    MISSING = str(e)

TOL = 1e-4
IMG, VIDEO, START, END = 500, 503, 501, 502  # the special tokens of the tiny vocabulary (512)
OFF, ON = 4096, 32  # indexer_budget: the selector off (everything fits) / on


def text(rng, n):
    """Random text tokens, a few EOS (7) and a repeated piece (the n-gram table reads them)."""
    t = [rng.randrange(8, 490) for _ in range(n)]
    for j in range(5, n, 19):
        t[j] = 7
    if n > 20:
        t[14:18] = t[2:6]
    return t


def image(grid):
    return [START] + [IMG] * (grid[0] * grid[1] * grid[2] // 4) + [END]


def cases():
    """name -> (token ids, grids in patches (t, h, w), chunk bounds). No image is square."""
    r = random.Random(3)
    a, b, c, d = (1, 6, 10), (1, 12, 4), (1, 4, 14), (1, 8, 14)
    first = image(a) + text(r, 45)
    middle = text(r, 23) + image(b) + text(r, 30)
    two = text(r, 9) + image(c) + text(r, 11) + image(a) + text(r, 17)
    cut = text(r, 18) + image(d) + text(r, 29)  # the image is at 19..46: cut at 30 and 41, no multiple of 4
    long = text(r, 70) + image(d) + text(r, 81) + image(b) + text(r, 90)
    return {
        "image first": (first, [a], [0, 40, len(first)]),
        "image in the middle": (middle, [b], [0, 21, 50, len(middle)]),
        "two images": (two, [c, a], [0, 27, len(two)]),
        "image cut": (cut, [d], [0, 30, 41, 43, len(cut)]),
        "long text": (long, [d, b], [0, 83, 90, 191, len(long)]),
    }


class TableNGram(q4.NGramHash if MISSING is None else object):
    """The n-gram rows from memory, in fp32."""

    def __init__(self, a, ple_index, table):
        super().__init__(a, ple_index)
        self.table, self.first = table, np.concatenate([[0], np.cumsum(self.sizes)[:-1]])

    def start(self, rows):
        return rows + self.first

    def finish(self, rows):
        return mx.array(self.table[rows].reshape(*rows.shape[:2], -1))


def to_mlx(sd, text_config):
    """The reference's text weights (fp32) in the layout of lowen/mlx_qwen4.py."""
    model, out, tables = q4.Model(q4.ModelArgs(model_type="qwen4_moe", text_config=text_config)), {}, {}
    sd = {k: v.float().numpy() for k, v in sd.items() if v.dtype != torch.long}
    for k, v in sd.items():
        if k.endswith(base.FOLD):
            out[k] = 1 + v
        elif k.endswith("conv1d.weight"):
            out[k] = np.moveaxis(v, 2, 1)
        elif k.endswith("ngram_embedding.weight"):
            tables[int(k.split(".")[2])] = v
        elif k.endswith("experts.gate_up_proj"):
            p = k.replace("experts.gate_up_proj", "switch_mlp.")
            out[p + "gate_proj.weight"], out[p + "up_proj.weight"] = np.split(v, 2, axis=1)
        elif k.endswith("experts.down_proj"):
            out[k.replace("experts.down_proj", "switch_mlp.down_proj.weight")] = v
        elif k.endswith("input_mix_weight_down.weight"):
            inject = sd.get(k.replace("input_mix_weight_down", "block_inject_weight"))
            out[k] = v if inject is None else np.concatenate([v, inject])
        elif "block_inject_weight" not in k:
            out[k] = v
    model.load_weights([(k, mx.array(v)) for k, v in out.items()])
    for i, t in tables.items():
        ple = model.layers[i].ple
        ple.ngram = TableNGram(model.args.text, ple.ple_index, t)
    model.eval()
    return model


@unittest.skipIf(MISSING is not None, f"needs torch, transformers 5.27 and mlx: {MISSING}")
class ImagePositionsVsReference(unittest.TestCase):
    # 16 selector heads: with 2 or 4, a block often scores exactly 0 (relu on every head) and the choice among such ties
    # is arbitrary in both programs, whatever the positions (test_qwen4_equivalence, "QSA active": 2 heads)
    HEADS = 16

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        torch.set_num_threads(4)
        over = dict(indexer_n_heads=cls.HEADS, indexer_budget=ON)
        with tempfile.TemporaryDirectory() as d:
            lm = base.build(d, **over)
        cfg = Qwen4MoeConfig(
            text_config=dict(base.TEXT, **over), image_token_id=IMG, video_token_id=VIDEO, vision_start_token_id=START,
            vision_end_token_id=END,
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=base.D,
                               num_position_embeddings=16))
        cls.hf = Qwen4MoeForConditionalGeneration(cfg).float().eval()
        cls.hf.model.language_model.load_state_dict(lm.model.state_dict())
        cls.hf.lm_head.load_state_dict(lm.lm_head.state_dict())
        cls.model = to_mlx(lm.state_dict(), dict(base.TEXT, **over))
        cls.cases, cls.refs = cases(), {}
        g = torch.Generator().manual_seed(5)
        cls.vectors = {n: [torch.randn(t * h * w // 4, base.D, generator=g) * 0.5 / base.D ** 0.5 for t, h, w in c[1]]
                       for n, c in cls.cases.items()}
        cls.report = []

    @classmethod
    def tearDownClass(cls):
        print(f"\n--- selector with {cls.HEADS} heads\n" + "\n".join(cls.report), flush=True)

    # ------------------------------------------------------------------------------------------------- both sides
    def budget(self, n):
        for m in self.hf.modules():
            if hasattr(m, "token_budget"):
                m.token_budget = n
        for l in self.model.layers:
            if l.layer_type == "full_attention":
                l.self_attn.indexer.token_budget, l.self_attn.indexer.block_topk = n, n // 4

    def hf_inputs(self, name):
        ids, grids, _ = self.cases[name]
        t = torch.tensor([ids])
        return dict(input_ids=t, mm_token_type_ids=(t == IMG).int(), image_grid_thw=torch.tensor(grids),
                    mm_encoder_outputs=dict(image=BaseModelOutputWithPooling(pooler_output=self.vectors[name])))

    def reference(self, name, budget):
        """The reference's logits in one pass, its positions computed by itself."""
        if (name, budget) not in self.refs:
            self.hf.model.rope_deltas = None
            with torch.no_grad():
                self.refs[name, budget] = self.hf(**self.hf_inputs(name), use_cache=False).logits[0].numpy()
        return self.refs[name, budget]

    def ours(self, name, bounds=None, positions=None, cache=None, text_first=0):
        """Our logits: one pass without a cache (bounds None), or one call per chunk with a cache. The first
        text_first chunks go through the ordinary text path (no positions)."""
        ids, grids, _ = self.cases[name]
        positions = positions or vp.image_positions(ids, grids, IMG)
        vectors = mx.array(torch.cat(self.vectors[name]).numpy())
        whole = vp.merge_image_embeddings(self.model.model.embed_tokens(mx.array([ids])), ids, vectors, IMG)
        if bounds is None:
            return np.array(self.model(mx.array([ids]), input_embeddings=whole, positions=positions)[0])
        cache, out = cache or self.model.make_cache(), []
        for j, (a, b) in enumerate(zip(bounds, bounds[1:])):
            kw = {} if j < text_first else dict(input_embeddings=whole[:, a:b], positions=positions)
            out.append(self.model(mx.array([ids[a:b]]), cache=cache, **kw)[0])
            mx.eval(out[-1])
        return np.array(mx.concatenate(out))

    def measure(self, label, ours, ref):
        rel = float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))
        top1 = float((ours.argmax(-1) == ref.argmax(-1)).mean())
        passed = rel < TOL and top1 == 1.0
        self.report.append(f"{label:66s} error {rel:.2e}  same top-1 {top1:.3f}  {'PASS' if passed else 'FAIL'}")
        return passed

    # ------------------------------------------------------------------------------------------------ the criterion
    def check(self, name):
        bounds, n = self.cases[name][2], len(self.cases[name][0])
        for budget, tag in ((OFF, "selector off"), (ON, "selector on")):
            self.budget(budget)
            ref = self.reference(name, budget)
            for how, b in (("d'un coup", None), ("d'un coup, avec cache", [0, n]), (f"morceaux {bounds}", bounds),
                           ("jeton par jeton", list(range(n + 1)))):
                with self.subTest(budget=budget, how=how):
                    self.assertTrue(self.measure(f"{name}, {tag}, {how}", self.ours(name, b), ref))

    def test_1_image_first(self):
        self.check("image first")

    def test_2_image_in_the_middle(self):
        self.check("image in the middle")

    def test_3_two_images(self):
        self.check("two images")

    def test_4_image_cut_between_chunks(self):
        self.check("image cut")

    def test_5_long_enough_for_the_selector(self):
        self.check("long text")

    def test_the_selector_matters(self):
        """Otherwise "selector on" would prove nothing."""
        for name in self.cases:
            refs = []
            for b in (OFF, ON):
                self.budget(b)
                refs.append(self.reference(name, b))
            self.assertGreater(np.linalg.norm(refs[0] - refs[1]) / np.linalg.norm(refs[0]), 100 * TOL)

    # --------------------------------------------------------------------------------------------- negative controls
    def test_false_positions_fail(self):
        """Tokens numbered in a line (Lowen before this change) must fail the criterion in the five cases."""
        for name, (ids, grids, bounds) in self.cases.items():
            for budget, tag in ((OFF, "selector off"), (ON, "selector on")):
                self.budget(budget)
                true = vp.image_positions(ids, grids, IMG)
                line = vp.ImagePositions(np.tile(np.arange(len(ids)), (3, 1)), 0, true.is_image, IMG)
                with self.subTest(name=name, budget=budget):
                    self.assertFalse(self.measure(f"WRONG positions (in a line), {name}, {tag}",
                                                  self.ours(name, bounds, line), self.reference(name, budget)))

    def test_each_of_the_three_places_is_seen(self):
        """One wrong place at a time: attention, selector queries, block keys (wrong token of the block; positions of
        the earlier chunk forgotten)."""
        true = vp.Rotary.__call__
        d_attn, d_idx = base.TEXT["head_dim"], base.TEXT["indexer_head_dim"]
        self.assertNotEqual(d_attn, d_idx)
        name = "long text"
        ids, grids, bounds = self.cases[name]
        line = vp.ImagePositions(np.tile(np.arange(len(ids)), (3, 1)), 0, np.array(ids) == IMG, IMG)
        args = self.model.args.text

        def wrong(where):
            def call(rot, x, first, step=1):
                place = "attention" if x.shape[-1] == d_attn else "queries" if x.ndim == 4 else "block keys"
                if place == "block keys" and where == "key at the block's 2nd token":
                    return true(rot, x, min(first + 1, rot.stop - x.shape[1]), step)
                if place == "block keys" and where == "past positions forgotten":
                    # r - 1 rows of x start before this chunk: numbered in a line, as if the past were unknown
                    past = min(-min(first, 0) + 3, x.shape[1]) if rot.stop - x.shape[1] > 0 else 0
                    other = line.rotary(args, rot.start, rot.stop)
                    return mx.concatenate([true(other, x[:, :past], first), true(rot, x[:, past:], first + past)], 1)
                if place == where:
                    return true(line.rotary(args, rot.start, rot.stop), x, first, step)
                return true(rot, x, first, step)
            return call
        self.budget(ON)
        ref = self.reference(name, ON)
        for where in ("nothing", "attention", "queries", "block keys", "key at the block's 2nd token",
                      "past positions forgotten"):
            with self.subTest(where=where), mock.patch.object(vp.Rotary, "__call__", wrong(where)):
                good = self.measure(f"fault in one place only: {where}", self.ours(name, bounds), ref)
                self.assertEqual(good, where == "nothing")

    # ------------------------------------------------------------------------------------------------- around the five
    def test_text_prefix_read_by_the_old_path(self):
        """The text before the image read without positions (a cached system prompt), the rest with them."""
        self.budget(ON)
        for name, first in (("image in the middle", 21), ("long text", 62)):
            n = len(self.cases[name][0])
            self.assertTrue(self.measure(f"start read by the text path, {name}",
                                         self.ours(name, [0, first, n], text_first=1), self.reference(name, ON)))

    def test_trim_then_read_again(self):
        """A cache cut back into the image, then read on: the positions follow (the recurrent layers restored)."""
        from lowen.generate import MLXEngine
        self.budget(ON)
        name = "long text"
        n = len(self.cases[name][0])
        eng = MLXEngine.__new__(MLXEngine)
        eng.cache = self.model.make_cache()
        first = self.ours(name, [0, 85], cache=eng.cache)
        snap = eng.snapshot()
        self.ours(name, [85, n], cache=eng.cache)
        eng.restore(snap)
        again = np.concatenate([first, self.ours(name, [85, 87, n], cache=eng.cache)])
        self.assertTrue(self.measure("back into the image, long text", again, self.reference(name, ON)))

    def test_decode_after_the_prompt(self):
        """Tokens generated after the prompt, beyond the table: the reference goes on with its own rope_deltas."""
        self.budget(ON)
        for name in ("image in the middle", "two images", "long text"):
            ids, grids, _ = self.cases[name]
            more = text(random.Random(8), 25)
            self.hf.model.rope_deltas = None
            pos, cache = vp.image_positions(ids, grids, IMG), self.model.make_cache()
            with torch.no_grad():
                o = self.hf(**self.hf_inputs(name), use_cache=True)
                ref = [self.hf(input_ids=torch.tensor([[t]]), cache=o.cache, use_cache=True).logits[0]
                       for t in more]
            self.ours(name, [0, len(ids)], pos, cache)
            got = [self.model(mx.array([[t]]), cache=cache, positions=pos)[0] for t in more]
            self.assertTrue(self.measure(f"25 tokens written after, {name}", np.array(mx.concatenate(got)),
                                         torch.cat(ref).numpy()))

    def test_positions_equal_the_reference(self):
        """image_positions against get_rope_index: the five cases, then 200 random prompts (0 to 4 images)."""
        r = random.Random(0)
        prompts = [c[:2] for c in self.cases.values()]
        for _ in range(200):
            ids, grids = text(r, r.randrange(0, 12)), []
            for _ in range(r.randrange(0, 5)):
                grids.append((1, 2 * r.randrange(1, 12), 2 * r.randrange(1, 12)))
                ids += image(grids[-1]) + text(r, r.randrange(0, 15))
            prompts.append((ids or [9], grids))
        for ids, grids in prompts:
            t = torch.tensor([ids])
            want, delta = self.hf.model.get_rope_index(t, (t == IMG).int(), torch.tensor(grids) if grids else None)
            got = vp.image_positions(ids, grids, IMG)
            np.testing.assert_array_equal(got.table, want[:, 0].numpy())
            self.assertEqual(got.delta, delta.item())
        self.report.append(f"image_positions = get_rope_index : {len(prompts)} prompts, equal positions and offsets")

    def test_rotations_of_the_real_config(self):
        """Qwen4-35B-A3B's rotary settings (32 frequencies, sections 11 / 11 / 10): the same cos and sin."""
        rp = dict(rope_type="default", rope_theta=10_000_000, partial_rotary_factor=0.25, mrope_section=[11, 11, 10],
                  mrope_interleaved=True)
        text_config = dict(base.TEXT, head_dim=256, indexer_head_dim=128, rope_parameters=rp)
        rotary = modeling.Qwen4MoeTextRotaryEmbedding(Qwen4MoeTextConfig(**text_config))
        ids = text(random.Random(1), 3000) + image((1, 46, 62)) + text(random.Random(2), 50)
        pos = vp.image_positions(ids, [(1, 46, 62)], IMG)
        cos, sin = rotary(torch.zeros(1), torch.tensor(pos.table)[:, None])
        rot = pos.rotary(q4.TextArgs.from_dict(text_config), 0, len(ids))
        for ours, ref in ((rot.cos, cos), (rot.sin, sin)):
            self.assertEqual(ours.shape, (len(ids), 32))
            self.assertLess(np.abs(np.array(ours) - ref[0, :, :32].numpy()).max(), 1e-3)


@unittest.skipIf(MISSING is not None, f"needs torch, transformers 5.27 and mlx: {MISSING}")
class RealHeadCount(ImagePositionsVsReference):
    """The same with the real model's 4 selector heads, ties going to the earliest block on both sides."""
    HEADS = 4

    def setUp(self):
        pick = modeling.select_topk_indices
        for p in (mock.patch.object(modeling, "select_topk_indices", lambda s, b: pick(s, b, deterministic=True)),
                  mock.patch.object(mx, "argpartition", lambda a, kth, axis=-1: mx.argsort(a, axis=axis))):
            p.start()
            self.addCleanup(p.stop)


if __name__ == "__main__":
    unittest.main()
