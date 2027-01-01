"""A tiny random Qwen4-MoE on disk, its tokenizer, and the real path on it: MacEngine (experts packed in a file, a
cache too small for them) behind MLXEngine and Session. For tests/test_vision_session.py, and, run as a program with
another commit's lowen on PYTHONPATH, the same text requests there:

    python tests/vision_toy.py <checkpoint directory> <out.npz>
"""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

WORDS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
         "<|image_pad|>", "<|video_pad|>"]
ID = {w: 500 + i for i, w in enumerate(WORDS)}
IMG = ID["<|image_pad|>"]
TEXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            vocab_size=512, rms_norm_eps=1e-6, eos_token_id=5,
            rope_parameters=dict(rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=[6, 5, 5]),
            num_experts=16, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
            linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64,
            linear_conv_kernel_dim=4, hc_count=2, hc_lowrank=64, indexer_budget=4096, indexer_compress_ratio=4,
            indexer_n_heads=16, indexer_head_dim=64, indexer_kv_heads=1, ngram_size=3, heads_per_ngram=1,
            ngram_vocab_size_base=50, ple_embed_dim=128, ple_layer_ids=[2], output_gate_type="sigmoid",
            layer_types=["linear_attention"] * 2 + ["full_attention"] * 2)
CFG = dict(model_type="qwen4_moe", text_config=TEXT, quantization=dict(group_size=64, bits=4), image_token_id=IMG,
           eos_token_id=[ID["<|im_end|>"]])


class Tok:
    """One token per byte, one per special word, and the shape of Qwen4's chat template."""
    chat_template = "toy"
    eos_token_id = ID["<|im_end|>"]

    def encode(self, text, add_special_tokens=True):
        out = []
        for piece in re.split("(" + "|".join(map(re.escape, WORDS)) + ")", text):
            out += [ID[piece]] if piece in ID else [10 + b for b in piece.encode()]
        return out

    def decode(self, ids, skip_special_tokens=False):
        ids = [ids] if isinstance(ids, int) else ids
        return b"".join(bytes([i - 10]) if 10 <= i < 266 else b"" if skip_special_tokens or i < 500 or i >= 500 + len(WORDS)
                        else WORDS[i - 500].encode() for i in ids).decode(errors="replace")

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=True,
                            enable_thinking=True):
        def part(p):
            if p["type"] == "text":
                return p["text"]
            return f"<|vision_start|><|{p['type'].removesuffix('_url')}_pad|><|vision_end|>"
        s = "<|im_start|>system\n" + json.dumps(tools or "-") + "<|im_end|>\n"
        for m in messages:
            c = m["content"]
            s += f"<|im_start|>{m['role']}\n" + (c if isinstance(c, str) else "".join(map(part, c))) + "<|im_end|>\n"
        if add_generation_prompt:
            s += "<|im_start|>assistant\n<think>" + ("" if enable_thinking else "</think>")
        return self.encode(s) if tokenize else s


class WideTok(Tok):
    """Every token can be read in the answer (one character each), so that two answers differ as soon as one token does."""

    def decode(self, ids, skip_special_tokens=False):
        ids = [ids] if isinstance(ids, int) else ids
        return "".join(chr(0x4E00 + i) if i < 500 or i >= 500 + len(WORDS) else "" if skip_special_tokens else WORDS[i - 500] for i in ids)


def write(d):
    """The checkpoint: fp32, except the experts (4 bits, bf16 scales, as the expert file wants them)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from lowen import mlx_qwen4 as q4
    from lowen.core import packfile
    mx.random.seed(0)
    model = q4.Model(q4.ModelArgs.from_dict(CFG))
    nn.quantize(model, group_size=64, bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and ".switch_mlp." in p)
    flat = {k: v.astype(mx.bfloat16) if ".switch_mlp." in k and v.dtype != mx.uint32 else v
            for k, v in tree_flatten(model.parameters())}
    a = model.args.text
    for h, s in enumerate(q4._primes_from(a.ngram_vocab_size_base, (a.ngram_size - 1) * a.heads_per_ngram)):
        t = mx.quantize((mx.random.normal((s, a.ple_embed_dim // 2)) * 0.5).astype(mx.bfloat16), group_size=64, bits=4)
        for name, v in zip(("weight", "scales", "biases"), t):
            flat[f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}.{name}"] = v
    d = Path(d)
    mx.save_safetensors(str(d / "model.safetensors"), flat)
    (d / "config.json").write_text(json.dumps(CFG))
    packfile.pack(d, d / "experts_pc.bin", log=None)


def tokenizer_files(d):
    """Tok as files, for what loads a model by its path."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    # GPT-2's printable character for each byte
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars = {b: chr(b) for b in keep} | {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in keep)}
    t = Tokenizer(models.BPE({c: 10 + b for b, c in chars.items()} | ID, []))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False), decoders.ByteLevel()
    t.add_special_tokens(WORDS)
    d = Path(d)
    t.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<|im_end|>")))
    (d / "chat_template.jinja").write_text(
        "{{- '<|im_start|>system\n' + (tools | tojson if tools else '-') + '<|im_end|>\n' -}}"
        "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' -}}"
        "{%- if m.content is string -%}{{- m.content -}}{%- else -%}{%- for p in m.content -%}"
        "{{- p.text if p.type == 'text' else '<|vision_start|><|image_pad|><|vision_end|>' -}}{%- endfor -%}{%- endif -%}"
        "{{- '<|im_end|>\n' -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}"
        "{%- if enable_thinking is defined and not enable_thinking -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}")


def eyes(source, mmproj, max_tokens):
    """In place of lowen.vision.read_image: 24 vectors of the toy's width, which depend on the file's bytes."""
    import mlx.core as mx
    from types import SimpleNamespace
    return SimpleNamespace(embeddings=mx.array(image_vectors(str(zlib.crc32(Path(source).read_bytes())), 24)), grid=(1, 12, 8))


def eyes_file(path, width=TEXT["hidden_size"], spoil=False):
    """A tiny random pair of eyes, in the format of the real file (lowen/vision.EyesFile). spoil: one weight is NaN."""
    import gguf
    dim, depth, hidden, rng = 72, 3, 100, np.random.default_rng(7)
    w = gguf.GGUFWriter(str(path), "clip")
    w.add_string("clip.projector_type", "qwen3vl_merger")
    for key, val in (("embedding_length", dim), ("block_count", depth), ("attention.head_count", 2), ("patch_size", 16),
                     ("spatial_merge_size", 2), ("projection_dim", width), ("feed_forward_length", hidden)):
        w.add_uint32("clip.vision." + key, val)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    for key in ("image_mean", "image_std"):
        w.add_array("clip.vision." + key, [0.5] * 3)

    def put(name, *shape):
        a = rng.normal(0, 0.2 if name.startswith("v.") else 0.05, shape).astype(np.float32)
        if spoil and name == "v.blk.1.ffn_up.weight":
            a[3, 3] = np.nan
        if len(shape) == 2 and "embd" not in name:
            kind = gguf.GGMLQuantizationType.BF16
            w.add_tensor(name, (a.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8), raw_dtype=kind)
        else:
            w.add_tensor(name, a)
    for s in ("", ".1"):
        put("v.patch_embd.weight" + s, dim, 3, 16, 16)
    put("v.patch_embd.bias", dim)
    put("v.position_embd.weight", 16, dim)
    shapes = {"v.post_ln": (dim,), "mm.0": (4 * dim, 4 * dim), "mm.2": (width, 4 * dim)}
    for i in range(depth):
        shapes |= {f"v.blk.{i}.{n}": s for n, s in dict(ln1=(dim,), ln2=(dim,), attn_qkv=(3 * dim, dim), attn_out=(dim, dim),
                                                       ffn_up=(hidden, dim), ffn_down=(dim, hidden)).items()}
    for name, s in shapes.items():
        put(name + ".weight", *s)
        put(name + ".bias", s[0])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def session(d, chunk=4096, budget=4096, store=None, cache_gb=2e-4, max_ctx=8192):
    """Session on the real engine; sess.raw receives the raw logits of each pick. cache_gb: 28 experts of the 64."""
    from lowen import generate as g
    log, g.ENGINE_LOG = g.ENGINE_LOG, False
    try:
        eng = g.MLXEngine(d, cache_gb, tokenizer=Tok())
    finally:
        g.ENGINE_LOG = log
    for layer in eng.e.model.layers:
        set_budget(layer, budget)
    sess = g.Session(eng, Tok(), max_ctx, {ID["<|im_end|>"]}, chunk=chunk, store=store)
    sess.raw, logits = [], eng.logits

    def keep(h):
        out = logits(h)
        sess.raw.append(np.array(out))
        return out
    eng.logits = keep
    return sess


def set_budget(layer, n):
    if layer.layer_type == "full_attention":
        layer.self_attn.indexer.token_budget, layer.self_attn.indexer.block_topk = n, n // 4


def run(sess, ids, n=6, **kw):
    """-> (Result, raw logits [picks, vocabulary])"""
    from lowen import generate as g
    sess.raw.clear()
    res = [v for k, v in sess.stream(ids, n, kw.pop("sampling", g.Sampling()), **kw) if k == "done"][0]
    return res, np.array(sess.raw)


def user(text):
    return [dict(role="user", content=text)]


def text_requests(sess):
    """Yields (name, ids, reused tokens, answer, logits): one turn, a second turn, another conversation, back to the
    first one, a long prompt."""
    from lowen import generate as g
    hist = None
    for name, text in (("court", "Bonjour, quelle heure est-il ?"), ("suite", "Et demain ?"),
                       ("autre", "Parle de la pluie. " * 70), ("long", "Le chat dort sur le toit de la maison. " * 60)):
        ids = sess.next_turn(hist, text) if name == "suite" else sess.encode(user(text), "off")
        res, raw = run(sess, ids)
        hist = ids + res.ids
        yield name, ids, res.reused_tokens, res.ids, raw
    ids = sess.encode(user("Raconte."), "model")  # the thinking is closed after 3 tokens: one more prefill call
    res, raw = run(sess, ids, 90, think=g.Think("model", 3))
    assert res.think_cut == "tokens", res
    yield "budget", ids, res.reused_tokens, res.ids, raw


def image_vectors(name, n):
    """n made-up image vectors, always the same for one name."""
    return np.random.default_rng(zlib.crc32(name.encode())).normal(0, 0.06, (n, TEXT["hidden_size"])).astype(np.float32)


if __name__ == "__main__":
    import lowen
    out = {"lowen": np.array(lowen.__file__)}
    for chunk, budget in ((4096, 4096), (61, 4096), (61, 32)):
        s = session(sys.argv[1], chunk, budget)
        for name, ids, reused, answer, raw in text_requests(s):
            out[f"{chunk}/{budget}/{name}"] = raw
            out[f"{chunk}/{budget}/{name}/jetons"] = np.array([len(ids), reused, *answer])
        s.close()
    np.savez(sys.argv[2], **out)
