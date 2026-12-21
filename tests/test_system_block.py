"""Whole-block disk reuse for Qwen4's two leading system messages, without MLX."""
import json
from pathlib import Path
import tempfile
import unittest

from lowen import generate as g
from lowen.promptstore import system_block
from tests.test_prefix_checkpoint import State, Tokens, run


class Template(Tokens):
    def encode(self, text, **kwargs):
        return {"<|im_start|>system\n": [250, 1], "<|im_end|>\n": [249, 4],
                "<|im_start|>user\n": [250, 2]}.get(text, super().encode(text))


class MemoryStore:
    def __init__(self):
        self.saved = {}

    def load(self, eng, ids):
        if tuple(ids) in self.saved:
            eng.restore(self.saved[tuple(ids)])
            return True

    def save(self, eng, ids):
        self.saved[tuple(ids)] = eng.snapshot()


def make(store=None, enabled=True):
    eng = State()
    eng.system_block = enabled
    eng.prefix_checkpoint = False
    eng.prefill_chunk = 1024
    s = g.Session(eng, Template(), 16384, set(), chunk=1024, store=store)
    s.slots = 1
    return s


class SystemBlockTests(unittest.TestCase):
    system = [250, 1, 3, 249, 4]
    doc = [250, 1] + [5] * 2300 + [249, 4]
    question = [250, 2, 6, 249, 4, 250, 3, 7]
    prompt = system + doc + question

    def test_restart_and_changed_question(self):
        store = MemoryStore()
        a = make(store)
        run(a, self.prompt)
        self.assertEqual(list(store.saved), [tuple(self.prompt[:2048])])
        b = self.prompt[:]
        b[-6] += 1
        warm, cold = make(store), make()
        hit, ref = run(warm, b), run(cold, b)
        self.assertEqual(hit.reused_tokens, 2048)
        self.assertEqual(hit.ids, ref.ids)
        self.assertEqual(warm.eng.cache, cold.eng.cache)

    def test_changed_inside_block(self):
        store = MemoryStore()
        run(make(store), self.prompt)
        changed = self.prompt[:]
        changed[2047] += 1
        self.assertEqual(run(make(store), changed).reused_tokens, 0)

    def test_ram_and_disk_keep_the_same_complete_block(self):
        store = MemoryStore()
        s = make(store)
        s.prefix_checkpoint = True
        run(s, self.prompt)
        self.assertEqual([c["pos"] for c in s.ckpts if "chunk" in c], [2048])
        store.saved.clear()  # only the in-memory snapshot can supply this hit
        changed = self.prompt[:]
        changed[-6] += 1
        cold = make()
        hit, ref = run(s, changed), run(cold, changed)
        self.assertEqual(hit.reused_tokens, 2048)
        self.assertEqual(hit.ids, ref.ids)
        self.assertEqual(s.eng.cache, cold.eng.cache)

    def test_off_or_different_chunk(self):
        store = MemoryStore()
        run(make(store, False), self.prompt)
        other = make(store)
        other.chunk = 2048
        run(other, self.prompt)
        self.assertFalse(store.saved)

    def test_no_user_message_saved_as_system(self):
        for p in (self.system + [250, 2] + self.doc[2:] + self.question,
                  self.system + self.doc + [250, 3],
                  self.system + self.doc[:-2] + self.question,
                  self.system + self.doc[:500] + [249, 4] + self.question):
            self.assertIsNone(system_block(p, 250, [250, 1], [249, 4], [250, 2], 1024))

    def test_complementary_checkpoints(self):
        # The user text belongs in RAM only. Do not write it into the system cache.
        prompt = self.system + self.doc + [250, 2] + [10] * 3000 + self.question
        for restart in (False, True):
            with self.subTest(restart=restart):
                changed = prompt.copy()
                changed[-6] += 1
                store = MemoryStore()
                if restart:
                    run(make(store), self.prompt)
                s = make(store)
                s.prefix_checkpoint = True
                first = run(s, prompt)
                self.assertEqual(first.reused_tokens, 2048 if restart else 0)
                self.assertEqual(list(store.saved), [tuple(self.prompt[:2048])])
                self.assertEqual([c["pos"] for c in s.ckpts if "chunk" in c], [5120])
                ref = make()
                hit = run(s, changed)
                self.assertEqual(hit.reused_tokens, 5120)
                self.assertEqual(hit.ids, run(ref, changed).ids)
                self.assertEqual(s.eng.cache, ref.eng.cache)
                changed[2500] += 1
                self.assertEqual(run(s, changed).reused_tokens, 2048)
                cold = make()
                run(cold, changed)
                self.assertEqual(s.eng.cache, cold.eng.cache)
                self.assertEqual(list(store.saved), [tuple(self.prompt[:2048])])

    def test_aligned_restore_respects_global_checkpoint_budget(self):
        store = MemoryStore()
        run(make(store), self.prompt)
        s = make(store)
        s.prefix_checkpoint = True
        s.slots = 2
        run(s, [7] * 3100)
        prompt = self.system + self.doc + [250, 2] + [10] * 3000 + self.question
        self.assertEqual(run(s, prompt).reused_tokens, 2048)
        self.assertFalse(any("chunk" in c for c in s.ckpts))
        self.assertEqual([c["pos"] for p in s.parked for c in p["ckpts"] if "chunk" in c], [3072])
        oversized = make(store)
        oversized.prefix_checkpoint = True
        oversized.eng.size = g.PREFIX_CHECKPOINT_BYTES + 1
        self.assertEqual(run(oversized, prompt).reused_tokens, 2048)
        self.assertFalse(any("chunk" in c for c in oversized.ckpts))

    def test_isolated_disk_reopen_then_edit(self):
        class DiskState(State):
            system_block = True
            prefill_chunk = 1024

            def prefix_bytes(self, n):
                return n * 8

            def save_prefix(self, path, n):
                path.write_text(json.dumps(self.cache))

            def load_prefix(self, path, n):
                self.cache = [tuple(part) for part in json.loads(path.read_text())]
                return sum(map(len, self.cache)) == n

        with tempfile.TemporaryDirectory() as d:
            def opened():
                store = g.promptstore.PromptStore(Path(d), "system-block-v1:1024")
                return g.Session(DiskState(), Template(), 16384, set(), chunk=1024, store=store)

            p = self.system + self.doc + [250, 2] + [10] * 3000 + self.question
            self.assertEqual(run(opened(), p).reused_tokens, 0)
            s = opened()
            self.assertEqual(run(s, p).reused_tokens, 2048)
            edited = p.copy()
            edited[-6] += 1
            r = run(s, edited)
            self.assertEqual(r.reused_tokens, 5120)
            self.assertEqual(r.ids, run(make(), edited).ids)
            self.assertEqual([json.loads(f.read_text())["ids"] for f in Path(d).glob("*.json")], [p[:2048]])
