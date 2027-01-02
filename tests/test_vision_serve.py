"""The server with images, on the tiny random model of vision_toy.py and a tiny random
pair of eyes: real HTTP, real Session, real engine.

    python -m unittest -v tests.test_vision_serve
"""
import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import vision_toy as toy  # noqa: E402

try:
    import mlx.core as mx
    from PIL import Image
except ImportError:
    mx = None
else:
    from lowen import cli, http_server, vision, vision_memory, vision_server
    from lowen import generate as g

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "dadcbf10c2e3514e0e438160059705dbeba71378"  # v0.5.1, the last release without images
NOTE = "[image omitted: this server reads text only]"
HOT = dict(temperature=1.5, seed=3)  # the same draws every time: a small change of the logits changes the answer


def setUpModule():
    global DIR, EYES, _tmp
    if mx is None:
        raise unittest.SkipTest("needs MLX and Pillow")
    _tmp = tempfile.TemporaryDirectory()
    DIR, EYES = Path(_tmp.name) / "model", Path(_tmp.name) / "eyes.gguf"
    DIR.mkdir()
    toy.write(DIR)
    toy.eyes_file(EYES)


def tearDownModule():
    _tmp.cleanup()


def picture(color=(200, 30, 30), size=(640, 640), kind="PNG", **kw):
    """Two colours, so that a picture is not uniform; bytes of the file."""
    im = Image.new("RGB", size, color)
    im.paste(tuple(255 - c for c in color), (0, size[1] // 2, size[0], size[1]))
    b = io.BytesIO()
    im.save(b, kind, **kw)
    return b.getvalue()


def b64(data):
    return base64.b64encode(data).decode()


def part(data, mime="image/png"):
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64(data)}"}}


def block(data, mime="image/png"):
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64(data)}}


def text(t, kind="text"):
    return {"type": kind, "text": t}


class Case(unittest.TestCase):
    def serve(self, eyes=True, chunk=4096, **kw):
        def load():
            sess = toy.session(DIR, chunk=chunk)
            sess.think_default, sess.tok = g.Think("off"), toy.WideTok()
            return sess
        srv = http_server.Server("127.0.0.1", 0, quiet=True)
        srv.service = http_server.Service(load)
        sess = srv.service.sess
        if eyes:
            srv.service.images = vision_server.Images(EYES if eyes is True else eyes, sess, **kw)
        t = threading.Thread(target=srv.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True)
        t.start()
        self.err = io.StringIO()
        p = unittest.mock.patch.multiple(http_server, eprint=lambda *a, **k: print(*a, file=self.err))
        q = unittest.mock.patch.multiple(vision_server, eprint=lambda *a, **k: print(*a, file=self.err))
        p.start(), q.start()

        def stop():
            srv.shutdown()
            srv.server_close()
            srv.service.close()
            t.join(5)
            p.stop(), q.stop()
        self.addCleanup(stop)
        self.srv, self.svc, self.sess = srv, srv.service, sess
        return srv

    def post(self, path, body, srv=None):
        c = http.client.HTTPConnection("127.0.0.1", (srv or self.srv).server_address[1], timeout=60)
        try:
            c.request("POST", path, body if isinstance(body, bytes) else json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def chat(self, content, srv=None, before=(), n=12, **kw):
        """-> (status, answer's text or error message, usage)"""
        st, b = self.post("/v1/chat/completions", dict(messages=[*before, dict(role="user", content=content)], max_tokens=n,
                                                       **HOT, **kw), srv)
        d = json.loads(b)
        return (st, d["choices"][0]["message"]["content"], d["usage"]) if st == 200 else (st, d["error"]["message"], None)

    def refused(self, got, status, *words):
        self.assertEqual(got[0], status, got)
        for w in words:
            self.assertIn(w, got[1])


class Accepted(Case):
    """The same picture through every format gives the answer of the engine called directly."""

    def direct(self, question, *files, hot=True, min_tokens=384, max_tokens=1024):
        s = toy.session(DIR)
        self.addCleanup(s.close)
        s.eng.enable_vision()
        seen = [vision.read_image(f, EYES, max_tokens, min_tokens) for f in files]
        from lowen.vision_prompt import ImagePrompt
        ids = s.encode([dict(role="user", content=[dict(type="image")] * len(files) + [dict(type="text", text=question)])],
                       "off", grids=[x.grid for x in seen])
        image = ImagePrompt(ids, [x.grid for x in seen], mx.concatenate([x.embeddings for x in seen]), toy.IMG)
        res, _ = toy.run(s, ids, 12, image=image, sampling=g.Sampling(**HOT) if hot else g.Sampling())
        return toy.WideTok().decode(res.ids, skip_special_tokens=True), len(ids)

    def test_every_format(self):
        a, b = picture(), picture((10, 90, 200), kind="JPEG")
        want, n = self.direct("Que vois-tu ?", a)
        want2, n2 = self.direct("Compare.", a, b)
        self.assertNotEqual(want, self.direct("Que vois-tu ?", b)[0])
        cold = self.direct("Que vois-tu ?", a, hot=False)[0]  # the Anthropic API has no seed
        self.serve()
        url = part(a)["image_url"]["url"]
        for stream in (False, True):
            common = dict(stream=stream, **HOT)
            cases = {
                "chat": ("/v1/chat/completions", dict(messages=[dict(role="user", content=[part(a), text("Que vois-tu ?")])], max_tokens=12), want),
                "chat, url as a string": ("/v1/chat/completions", dict(messages=[dict(role="user", content=[
                    dict(type="image_url", image_url=url), text("Que vois-tu ?")])], max_tokens=12), want),
                "chat, two images": ("/v1/chat/completions", dict(messages=[dict(role="user", content=[
                    part(a), part(b, "image/jpeg"), text("Compare.")])], max_tokens=12), want2),
                "anthropic": ("/v1/messages", dict(messages=[dict(role="user", content=[block(a), text("Que vois-tu ?")])], max_tokens=12,
                                                   temperature=0), cold),
                "responses": ("/v1/responses", dict(input=[dict(role="user", content=[
                    dict(type="input_image", image_url=url), text("Que vois-tu ?", "input_text")])], max_output_tokens=12), want),
            }
            for name, (path, body, expected) in cases.items():
                with self.subTest(name, stream=stream):
                    st, out = self.post(path, common | body)
                    self.assertEqual(st, 200, out)
                    self.assertEqual(self.said(path, out, stream), expected)
        st, out = self.post("/v1/messages/count_tokens", dict(messages=[dict(role="user", content=[block(a), text("Que vois-tu ?")])]))
        self.assertEqual((st, json.loads(out)["input_tokens"]), (200, n))
        self.assertGreater(n2, n + 300)
        self.assertEqual(self.svc.images.eyes.readings, 2)  # each picture read once by the eyes

    def said(self, path, out, stream):
        if not stream:
            d = json.loads(out)
            return ("".join(c["text"] for c in d["content"]) if "messages" in path else d["choices"][0]["message"]["content"]
                    if "chat" in path else d["output"][0]["content"][0]["text"])
        ev = [json.loads(x[6:]) for x in out.splitlines() if x.startswith("data: {")]
        self.assertFalse([e for e in ev if "error" in e and e["error"]], out)
        if "messages" in path:
            return "".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta")
        if "chat" in path:
            return "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e["choices"])
        return "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta")

    def test_image_in_a_tool_result(self):
        """What an agent sends when it opens a picture; the two APIs give the same prompt."""
        self.serve()
        a = picture()
        ask = [dict(role="user", content="Ouvre a.png")]
        call = dict(id="call_1", type="function", function=dict(name="read", arguments="{}"))
        st, x = self.post("/v1/chat/completions", dict(temperature=0, max_tokens=12, messages=[
            *ask, dict(role="assistant", content="", tool_calls=[call]), dict(role="tool", tool_call_id="call_1", content=[text("Voici : "), part(a)])]))
        self.assertEqual(st, 200, x)
        st, y = self.post("/v1/messages", dict(temperature=0, max_tokens=12, messages=[
            *ask, dict(role="assistant", content=[dict(type="tool_use", id="call_1", name="read", input={})]),
            dict(role="user", content=[dict(type="tool_result", tool_use_id="call_1", content=[text("Voici : "), block(a)])])]))
        self.assertEqual(st, 200, y)
        self.assertEqual(self.said("chat", x, False), self.said("messages", y, False))
        st, z = self.post("/v1/responses", dict(temperature=0, max_output_tokens=12, input=[
            *ask, dict(type="function_call", call_id="call_1", name="read", arguments="{}"),
            dict(type="function_call_output", call_id="call_1", output=[text("Voici : ", "input_text"),
                                                                        dict(type="input_image", image_url=part(a)["image_url"]["url"])])]))
        self.assertEqual(st, 200, z)
        self.assertEqual(self.said("responses", z, False), self.said("chat", x, False))

    def test_second_question_does_not_read_the_image_again(self):
        self.serve()
        a = picture()
        first = [part(a), text("Que vois-tu ?")]
        _, said, _ = self.chat(first)
        before = [dict(role="user", content=first), dict(role="assistant", content=said)]
        st, again, use = self.chat("Et sa taille ?", before=before)
        self.assertEqual(st, 200, again)
        self.assertGreater(use["prompt_tokens_details"]["cached_tokens"], 400)
        self.assertEqual(self.svc.images.eyes.readings, 1)
        # the other picture in the same place, same size, same words: nothing of the first one
        other = [dict(role="user", content=[part(picture((10, 90, 200))), first[1]]), before[1]]
        st, different, use = self.chat("Et sa taille ?", before=other)
        self.assertEqual((st, use["prompt_tokens_details"]["cached_tokens"]), (200, 0))
        self.assertEqual(self.chat("Et sa taille ?", before=other)[1], different)
        self.assertNotEqual(again, different)
        st, new, _ = self.chat([text("And there?"), part(picture((9, 200, 9)))], before=before)  # a new image in the last turn
        self.assertEqual(st, 200, new)

    def test_the_next_turn_keeps_what_was_generated(self):
        """A finished answer, then a question: nothing of the first turn is read again, not even the answer."""
        self.serve()
        logits, n = self.sess.eng.logits, [0]

        def ends_at_five(h):
            out, n[0] = np.array(logits(h)), n[0] + 1
            if n[0] == 5:
                out[toy.ID["<|im_end|>"]] = 1e9
            return out if n[0] < 5 else mx.array(out)
        self.sess.eng.logits = lambda h: mx.array(ends_at_five(h))
        first = [part(picture()), text("Que vois-tu ?")]
        _, said, use = self.chat(first)
        self.assertEqual(use["completion_tokens"], 4)
        held = len(self.svc.conv["ids"])
        before = [dict(role="user", content=first), dict(role="assistant", content=said)]
        st, out, use = self.chat("Et sa taille ?", before=before)
        self.assertEqual((st, use["prompt_tokens_details"]["cached_tokens"]), (200, held), out)
        n[0] = 0
        self.chat(first)
        for last, status in (([part(picture((3, 3, 99))), text("And there?")], 200), ("And <|vision_start|> ?", 400)):
            self.assertEqual(self.chat(last, before=before)[0], status)  # not the next turn's short way
            n[0] = 0
            _, said, _ = self.chat(first)
            before[1]["content"] = said

    def test_small_image_is_enlarged(self):
        self.serve()
        small = picture(size=(256, 256))
        st, said, use = self.chat([part(small), text("Que vois-tu ?")])
        self.assertEqual(said, self.direct("Que vois-tu ?", small)[0])
        self.assertGreaterEqual(use["prompt_tokens"], 384)


class Refused(Case):
    """Each refusal: a readable 4xx before anything is read, and the server goes on."""

    def test_too_many_pictures_waiting(self):
        """Pictures are decoded one at a time: past a number of waiting requests, refused at once; text still passes."""
        self.serve()
        places = self.svc.images.places
        for _ in range(http_server.MAX_WAITING):
            self.assertTrue(places.acquire(blocking=False))
        self.refused(self.chat([part(picture()), text("?")]), 503, "too many requests waiting")
        self.assertEqual(self.chat("Bonjour")[0], 200)
        for _ in range(http_server.MAX_WAITING):
            places.release()
        self.assertEqual(self.chat([part(picture()), text("?")])[0], 200)
        self.refused(self.chat([part(b"not a picture")]), 400)  # a refused picture gives its place back
        for _ in range(http_server.MAX_WAITING):
            self.assertTrue(places.acquire(blocking=False))

    def test_each_one(self):
        self.serve(max_images=2, max_bytes=300_000, max_pixels=2_000_000)
        ok = picture()
        noise = io.BytesIO()
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8)).save(noise, "PNG")
        gif = io.BytesIO()
        Image.new("RGB", (300, 300)).save(gif, "GIF")
        url = lambda u: dict(type="image_url", image_url=dict(url=u))  # noqa: E731
        cases = {
            "https": (url("https://example.com/a.png"), 400, "not followed"),
            "http": (url("http://127.0.0.1:1/a.png"), 400, "not followed"),
            "file address": (url("file:///etc/passwd"), 400, "not followed"),
            "path": (url("/etc/passwd"), 400, "not followed"),
            "no address": (dict(type="image_url"), 400, "base64"),
            "a number": (url(12), 400, "base64"),
            "file id": (dict(type="input_image", file_id="file-1"), 400, "base64"),
            "anthropic url": (dict(type="image", source=dict(type="url", url="https://example.com/a.png")), 400, "not followed"),
            "anthropic file": (dict(type="image", source=dict(type="file", file_id="f")), 400, "base64"),
            "anthropic nothing": (dict(type="image", source=None), 400, "base64"),
            "not base64": (url("data:image/png;base64,@@@@"), 400, "base64"),
            "not declared base64": (url("data:image/png,abc"), 400, "base64"),
            "empty": (url("data:image/png;base64,"), 400, "empty"),
            "gif": (part(gif.getvalue(), "image/gif"), 400, "JPEG and PNG"),
            "gif called png": (part(gif.getvalue()), 400, "JPEG or PNG"),
            "svg": (part(b"<svg/>", "image/svg+xml"), 400, "JPEG and PNG"),
            "text called png": (part(b"bonjour"), 400, "JPEG or PNG"),
            "cut": (part(ok[:len(ok) // 2]), 400, "amaged"),
            "cut jpeg": (part(picture(kind="JPEG")[:900], "image/jpeg"), 400, "amaged"),
            "too many bytes": (part(noise.getvalue()), 413, "larger than"),
            "too many pixels": (part(picture(size=(2000, 1500))), 413, "pixels"),
            "a bomb": (part(picture(size=(20000, 20000))), 413, ""),
            "a thread": (part(picture(size=(4000, 10))), 400, "proportions"),
        }
        before = self.chat("Bonjour")[1]
        calls = []
        forward = self.sess.eng.e.forward
        self.sess.eng.e.forward = lambda *a, **k: calls.append(1) or forward(*a, **k)
        look, mine = socket.getaddrinfo, self.srv.server_address[1]

        def watched(host, port, *a, **k):
            self.assertEqual((host, port), ("127.0.0.1", mine), "an address was looked up")
            return look(host, port, *a, **k)
        with unittest.mock.patch("socket.getaddrinfo", watched):
            for name, (p, status, words) in cases.items():
                for stream in (False, True):
                    with self.subTest(name, stream=stream):
                        self.refused(self.chat([p, text("Que vois-tu ?")], stream=stream) if not stream else self.raw([p, text("?")]), status, words)
        self.refused(self.chat([part(ok)] * 3), 400, "3 images", "at most 2")
        for role in ("system", "assistant"):
            self.refused(self.chat("?", before=[dict(role=role, content=[part(ok)])]), 400, "user messages and tool results")
        self.refused(self.chat([part(ok), text("Que veut dire <|image_pad|> ?")]), 400, "reserved")
        st, out = self.post("/v1/messages", dict(max_tokens=3, messages=[dict(role="user", content=[block(noise.getvalue())])]))
        self.assertEqual((st, json.loads(out)["error"]["type"]), (413, "request_too_large"))
        st, out = self.post("/v1/messages", dict(max_tokens=3, system=[block(ok)], messages=[dict(role="user", content="?")]))
        self.assertEqual(st, 400, out)
        self.assertEqual(calls, [])  # the model never ran: no made-up answer
        self.assertEqual(self.svc.images.eyes.readings, 0)
        self.assertEqual(self.chat("Bonjour")[1], before)
        self.assertEqual(self.chat([part(ok), text("?")])[0], 200)

    def raw(self, content):
        st, out = self.post("/v1/chat/completions", dict(messages=[dict(role="user", content=content)], stream=True))
        return st, json.loads(out)["error"]["message"]

    def test_too_long_for_the_context(self):
        self.serve()
        self.sess.max_ctx = 400
        st, out = self.post("/v1/chat/completions", dict(messages=[dict(role="user", content=[part(picture())])]))
        self.assertEqual((st, json.loads(out)["error"]["code"]), (400, "context_length_exceeded"))

    def test_other_files_keep_their_note(self):
        """A PDF or a sound is not an image: today's note, with the switch on or off."""
        said = []
        for eyes in (False, True):
            self.serve(eyes)
            said.append(self.post("/v1/messages/count_tokens", dict(messages=[dict(role="user", content=[dict(type="document"), text("?")])]))[1])
        self.assertEqual(*said)


class Eyes(Case):
    """Missing, foreign or damaged eyes: the server starts, says it, answers text, and refuses images clearly."""

    def test_bad_files(self):
        d = Path(_tmp.name)
        whole = EYES.read_bytes()
        (d / "cut.gguf").write_bytes(whole[:len(whole) // 2])
        (d / "text.gguf").write_text("bonjour")
        (d / "empty.gguf").write_bytes(b"")
        toy.eyes_file(d / "narrow.gguf", width=32)
        for name in ("absent.gguf", "cut.gguf", "text.gguf", "empty.gguf", "narrow.gguf", "."):
            with self.subTest(name):
                self.serve(d / name)
                self.assertIn("images: unavailable", self.svc.images.status())
                self.refused(self.chat([part(picture()), text("?")]), 503, "text requests still work")
                self.assertEqual(self.chat("Bonjour")[0], 200)

    def test_damaged_weights(self):
        """A file whose header is good and whose numbers are not: refused when read, never an answer."""
        bad = Path(_tmp.name) / "nan.gguf"
        toy.eyes_file(bad, spoil=True)
        self.serve(bad)
        self.assertIn("images: on", self.svc.images.status())
        self.refused(self.chat([part(picture()), text("?")]), 503, "text requests still work")
        self.assertEqual(self.chat("Bonjour")[0], 200)

    def test_failure_then_recovery(self):
        want = self.serve() and self.chat([part(picture()), text("?")])[1]
        hello = self.chat("Bonjour")[1]
        self.serve()
        with unittest.mock.patch.object(vision, "encode", side_effect=MemoryError("plus de place")):
            for stream in (False, True):
                st, out = self.post("/v1/chat/completions", dict(messages=[dict(role="user", content=[part(picture()), text("?")])], stream=stream))
                self.assertEqual(st, 200 if stream else 503)
                self.assertIn("text requests still work", out)
                self.assertNotIn("[DONE]", out)
        self.assertIn("plus de place", self.err.getvalue())
        self.assertFalse(self.sess.dirty)
        self.assertEqual(self.chat("Bonjour")[1], hello)
        self.assertEqual(self.chat([part(picture()), text("?")])[1], want)

    def test_file_removed_while_serving(self):
        mine = Path(_tmp.name) / "mine.gguf"
        mine.write_bytes(EYES.read_bytes())
        self.serve(mine)
        mine.unlink()
        self.refused(self.chat([part(picture()), text("?")]), 503)
        self.assertEqual(self.chat("Bonjour")[0], 200)

    def test_by_layers_is_the_same_to_the_bit(self):
        patches, grid = vision.prepare(picture(size=(900, 1300)))
        whole, layers = vision.VisionEncoder(EYES), vision.VisionEncoder(EYES, keep=False)
        self.addCleanup(layers.close)
        np.testing.assert_array_equal(np.array(whole(patches, grid)), np.array(layers(patches, grid)))
        self.assertIsNone(layers.blocks)

    def test_sizes(self):
        """Without a minimum, the rule of lowen/vision.py; with one, at least that, never over the cap."""
        rng = random.Random(2)
        for _ in range(20000):
            h, w, cap = rng.randint(1, 4000), rng.randint(1, 4000), rng.choice((384, 500, 1024, 2048))
            try:
                plain = vision.target_size(h, w, cap)
            except vision.ImageRefused:
                continue
            a, b = vision.target_size(h, w, cap, 384)
            n = a * b // 1024
            self.assertLessEqual(n, cap, (h, w, cap))
            if plain[0] * plain[1] // 1024 >= 384:
                self.assertEqual((a, b), plain)
            elif cap > 500 and max(h, w) < 12 * min(h, w):
                self.assertGreaterEqual(n, 384, (h, w, cap))
                self.assertLess(abs(np.log((a / b) / (h / w))), 0.2, (h, w, a, b))
        self.assertEqual(vision.target_size(256, 384, 1024, 384), (512, 768))
        same = picture(size=(700, 900))
        for x, y in zip(vision.prepare(same), vision.prepare(same, min_tokens=384)):
            np.testing.assert_array_equal(x, y)


class Trouble(Case):
    def open_socket(self, body):
        c = socket.create_connection(self.srv.server_address)
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        return c

    def quiet(self):
        t0 = time.monotonic()
        while self.svc.active and time.monotonic() - t0 < 20:
            time.sleep(0.01)
        self.assertEqual(self.svc.active, 0)

    def test_client_gone(self):
        """While the eyes read, while the prompt is read, while the answer is written."""
        self.serve()
        hello, seen = self.chat("Bonjour")[1], self.chat([part(picture()), text("?")])[1]
        for when in ("eyes", "prompt", "answer"):
            for stream in (False, True):
                with self.subTest(when, stream=stream):
                    self.serve(chunk=64)
                    self.sess.image_chunk = 64
                    at, go = threading.Event(), threading.Event()

                    def wait(f, cond=lambda *a: True):
                        def g_(*a, **k):
                            if cond(*a, **k) and not at.is_set():
                                at.set()
                                go.wait(10)
                            return f(*a, **k)
                        return g_
                    e = self.sess.eng.e
                    if when == "eyes":
                        p = unittest.mock.patch.object(vision, "encode", wait(vision.encode))
                    else:
                        p = unittest.mock.patch.object(e, "forward", wait(e.forward, lambda ids, c, decoding, **k: decoding == (when == "answer")))
                    with p:
                        c = self.open_socket(json.dumps(dict(stream=stream, max_tokens=400, messages=[
                            dict(role="user", content=[part(picture((1, 2, 3))), part(picture((9, 9, 200))), text("?")])])).encode())
                        self.assertTrue(at.wait(10))
                        c.close()
                        time.sleep(0.05)
                        go.set()
                        self.quiet()
                    self.assertLess(len(self.sess.fed), 1200)
                    self.assertIsNone(self.sess.image_run)
                    self.assertEqual(self.chat("Bonjour")[1], hello)
                    self.assertEqual(self.chat([part(picture()), text("?")])[1], seen)

    def test_engine_failure(self):
        self.serve()
        hello = self.chat("Bonjour")[1]
        e = self.sess.eng.e
        with unittest.mock.patch.object(e, "forward", side_effect=OSError("disque")):
            self.refused(self.chat([part(picture()), text("?")]), 500, "failed")
        self.assertEqual(self.chat("Bonjour")[1], hello)
        self.assertEqual(self.chat([part(picture()), text("?")])[0], 200)

    def test_two_at_once(self):
        self.serve()
        asked = [[part(picture((10 * i, 40, 250 - 20 * i))), text("Que vois-tu ?")] if i % 2 else f"Parle-moi de {i}." for i in range(6)]
        want = [self.chat(a)[1] for a in asked]
        self.serve()
        got = [None] * 6
        ts = [threading.Thread(target=lambda i=i: got.__setitem__(i, self.chat(asked[i])[1])) for i in range(6)]
        [t.start() for t in ts], [t.join(60) for t in ts]
        self.assertEqual(got, want)

    def test_image_room_at_the_expert_cache_floor(self):
        s = toy.session(DIR)
        self.addCleanup(s.close)
        e = s.eng.e
        for mb, available in ((500, 0), (650, 150), (800, 300), (1500, 300)):
            with self.subTest(mb=mb), unittest.mock.patch.multiple(
                    e, exact_slots=True, budget=mb * 1e6, zc=True, slab=None, live_memory=None), \
                    unittest.mock.patch.object(e, "resize_expert_cache") as resize:
                images = vision_server.Images(EYES, s)
                self.assertIsNone(images.problem)
                self.assertEqual(images.startup_room, available * 1e6)
                if available < 300:
                    self.assertIn(f"at most {available} MB of the requested 300 MB", images.status())
                else:
                    self.assertNotIn("extra RAM", images.status())
                resize.assert_not_called()
                with vision_server.lent(s, images.room):
                    if available:
                        resize.assert_called_once_with((mb - available) * 1e6)
                if available:
                    resize.assert_called_with(mb * 1e6)
                else:
                    resize.assert_not_called()

    def test_expert_room_is_lent_and_given_back(self):
        """resize_expert_cache is for the real model's experts (exact slots): here its calls are watched."""
        for failing in (False, True):
            self.serve(room_gb=0.3)
            e = self.sess.eng.e
            log = []
            e.exact_slots, e.budget = True, 2.55e9
            self.addCleanup(setattr, e, "exact_slots", False)
            order = lambda what, f: lambda *a, **k: log.append(what) or f(*a, **k)  # noqa: E731

            def resize(n):
                log.append(round(n / 1e9, 2))
                e.budget = n
            enc = unittest.mock.Mock(side_effect=MemoryError) if failing else vision.encode
            real = e.forward

            def forward(ids, cache, decoding, **k):
                log.append("answer" if decoding else "prompt")
                e.exact_slots = False
                try:
                    return real(ids, cache, decoding, **k)
                finally:
                    e.exact_slots = True
            with unittest.mock.patch.object(e, "resize_expert_cache", resize), unittest.mock.patch.object(e, "forward", forward), \
                    unittest.mock.patch.object(vision, "encode", order("eyes", enc)):
                self.assertEqual(self.chat("Bonjour")[0], 200)
                self.assertNotIn(2.25, log)  # text alone: nothing lent
                log.clear()
                self.chat([part(picture()), text("?")], n=3)
            self.assertEqual(log[:3], [2.25, "eyes", 2.55] if failing else [2.25, "eyes", "prompt"])
            self.assertEqual(log.count(2.55), 1)
            if not failing:
                self.assertLess(log.index(2.55), log.index("answer"))
            self.assertEqual((e.budget, e.cache_gb), (2.55e9, 2e-4))

    def test_long_image_prompts_are_read_in_smaller_pieces(self):
        self.serve()
        sizes, real = [], self.sess.eng.e.forward
        self.sess.eng.e.forward = lambda ids, *a, **k: sizes.append(len(ids)) or real(ids, *a, **k)
        long = "Le chat dort sur le toit. " * 90
        self.chat(long)
        self.assertGreater(max(sizes), 2000)  # text: as before
        sizes.clear()
        self.chat([part(picture()), text(long)])
        self.assertLessEqual(max(sizes), vision_server.CHUNK)

    def test_fifty_mixed_requests(self):
        """Text, images, follow-ups, refusals, clients that leave, two at a time: every answer is that of a server that
        has seen nothing else."""
        rng = random.Random(6)
        colors = [(200, 30, 30), (30, 160, 60), (20, 60, 210), (230, 200, 20)]
        files = [picture(c) for c in colors] + [picture(c, (300, 200), "JPEG") for c in colors]
        ask = lambda i, q: [part(files[i], "image/jpeg" if i > 3 else "image/png"), text(q)]  # noqa: E731
        self.serve()
        plans = []
        for n in range(50):
            kind = rng.choice(["text", "image", "image", "follow", "refused", "leave"]) if n > 5 else ("text", "image", "follow", "refused", "leave", "image")[n]
            plans.append((kind, rng.randrange(8), rng.choice(["Que vois-tu ?", "Quelle couleur ?"])))

        def forget():  # the reference: everything forgotten between two requests
            self.sess.fed, self.sess.ckpts = [], []
            self.sess.parked.clear()
            self.svc.conv = None
            self.svc.images.eyes.clear()
            self.svc.worker.submit(self.sess.eng.reset).result()
        expected = {}
        for kind, i, q in plans:
            key = (kind, i, q)
            if kind in ("refused", "leave") or key in expected:
                continue
            forget()
            if kind == "text":
                expected[key] = [self.chat(f"{q} {i}")[1]]
            else:
                first = self.chat(ask(i, q))[1]
                expected[key] = [first]
                if kind == "follow":
                    forget()
                    expected[key].append(self.chat("Et le bas ?", before=[dict(role="user", content=ask(i, q)), dict(role="assistant", content=first)])[1])
        self.assertGreater(len({v[0] for k, v in expected.items() if k[0] == "image"}), 7)
        self.serve()
        wrong, done = [], []

        def one(n, kind, i, q):
            key = (kind, i, q)
            if kind == "text":
                got = [self.chat(f"{q} {i}")[1]]
            elif kind == "image":
                got = [self.chat(ask(i, q))[1]]
            elif kind == "follow":
                got = [self.chat(ask(i, q))[1]]
                got.append(self.chat("Et le bas ?", before=[dict(role="user", content=ask(i, q)), dict(role="assistant", content=got[0])])[1])
            elif kind == "refused":
                st, msg, _ = self.chat([part(files[i][:200]), text(q)])
                if st != 400:
                    wrong.append((n, key, st, msg))
                done.append(kind)
                return
            else:
                c = self.open_socket(json.dumps(dict(stream=bool(i % 2), messages=[dict(role="user", content=ask(i, q))], max_tokens=300)).encode())
                time.sleep(0.02 * (i % 4))
                c.close()
                done.append(kind)
                return
            if got != expected[key]:
                wrong.append((n, key, got, expected[key]))
            done.append(kind)
        for a in range(0, 50, 2):  # two at a time
            ts = [threading.Thread(target=one, args=(n, *plans[n])) for n in range(a, min(a + 2, 50))]
            [t.start() for t in ts], [t.join(60) for t in ts]
        self.quiet()
        self.assertEqual(wrong, [])
        self.assertEqual(len(done), 50)
        self.assertNotIn("error", self.err.getvalue().replace("connection error", ""))
        self.assertLessEqual(self.svc.images.eyes.tokens, self.svc.images.eyes.keep_tokens)
        print("\n50 mixed requests:", {k: done.count(k) for k in sorted(set(done))}, flush=True)


class SwitchOff(Case):
    """Without --vision: the bytes on the wire are those of the commits before. With it and no image: too."""

    def test_text_only_never_scans_for_image_tokens_or_image_state(self):
        from lowen import vision_prompt

        class TextIds(list):
            def __contains__(self, value):
                if value in (None, toy.IMG):
                    raise AssertionError("image token scan in a text-only session")
                return super().__contains__(value)

        s = toy.session(DIR)
        self.addCleanup(s.close)
        self.assertEqual(s.eng.e.config["image_token_id"], toy.IMG)
        self.assertIsNone(s.eng.image_token_id)
        self.assertIsNone(s.eng.e.image_token_id)
        with (unittest.mock.patch.object(vision_prompt, "model_args", side_effect=AssertionError),
              unittest.mock.patch.object(vision_prompt, "prompt_ids", side_effect=AssertionError),
              unittest.mock.patch.object(vision_memory, "holds_image", side_effect=AssertionError)):
            ids = TextIds(s.encode(toy.user("Explain <|image_pad|>."), "off"))
            self.assertIn(toy.IMG, list(ids))
            s.next_turn(ids, "More", "off")
            _, scores = toy.run(s, ids, 4)
            self.assertGreater(len(scores), 1)

    def test_only_a_valid_projector_enables_cache_checks(self):
        from lowen import vision_prompt
        s = toy.session(DIR)
        self.addCleanup(s.close)
        bad = vision_server.Images(DIR / "missing.gguf", s)
        self.assertIsNotNone(bad.problem)
        self.assertIsNone(s.eng.image_token_id)
        self.assertIsNone(s.eng.e.image_token_id)
        ready = vision_server.Images(EYES, s)
        self.assertIsNone(ready.problem)
        self.assertEqual(s.eng.image_token_id, toy.IMG)
        self.assertEqual(s.eng.e.image_token_id, toy.IMG)
        with unittest.mock.patch.object(vision_prompt, "model_args", wraps=vision_prompt.model_args) as check:
            toy.run(s, s.encode(toy.user("Text only"), "off"), 4)
            self.assertGreater(check.call_count, 1)

    def record(self, lowen, *args):
        out = Path(_tmp.name) / f"wire-{time.monotonic_ns()}.json"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONPATH": str(lowen), "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "tests/vision_wire.py"), str(DIR), str(out), *map(str, args)],
                           env=env, cwd=_tmp.name, capture_output=True, text=True, timeout=110)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        d = json.loads(out.read_text())
        self.assertTrue(Path(d.pop("lowen")).resolve().is_relative_to(Path(lowen).resolve()))
        return d

    def old(self, commit):
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", commit], capture_output=True).returncode:
            self.skipTest(f"no commit {commit} here")
        d = Path(_tmp.name) / commit
        if not d.exists():
            a = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "lowen"], capture_output=True, check=True).stdout
            with tarfile.open(fileobj=io.BytesIO(a)) as t:
                t.extractall(d, filter="data")
        return d

    def test_same_bytes(self):
        now = self.record(ROOT)
        self.assertGreater(len(now), 20)
        self.assertEqual(sum(NOTE in v for v in now["seen by the model"]), 7)
        for commit in (BEFORE,):
            with self.subTest(commit):
                self.assertEqual(self.record(self.old(commit)), now)
        with self.subTest("switch on, requests without images"):
            on = self.record(ROOT, EYES)
            self.assertEqual({k: v for k, v in on.items() if "image" not in k and k != "seen by the model"},
                             {k: v for k, v in now.items() if "image" not in k and k != "seen by the model"})
            self.assertTrue([k for k in on if "image" in k and on[k] != now[k]])  # the switch does something

    def test_command(self):
        a = cli.build_parser().parse_args(["serve", "-m", "x"])
        self.assertIsNone(a.vision)
        sess, seen = toy.session(DIR), {}

        def forever(srv, *a, **k):
            seen["images"] = srv.service.images
            raise KeyboardInterrupt
        from contextlib import nullcontext
        for args, word in ((["--vision", str(EYES), "--image-tokens", "512", "--max-images", "3"], "images: on"),
                           (["--vision", "/no/eyes.gguf"], "images: unavailable"), ([], "")):
            err = io.StringIO()
            with unittest.mock.patch.object(cli, "prepare", lambda a: toy.session(DIR, max_ctx=8192)), contextlib.redirect_stderr(err), \
                    unittest.mock.patch("lowen.chat_sessions.admission", lambda: nullcontext(True)), \
                    unittest.mock.patch.object(http_server.Server, "serve_forever", forever):
                self.assertEqual(cli.main(["serve", "-m", "x", "--port", "0", "-q", *args]), 0, err.getvalue())
            self.assertIn(word, err.getvalue())
            if not args:
                self.assertIsNone(seen["images"])
                self.assertNotIn("images:", err.getvalue())
        sess.close()


if __name__ == "__main__":
    unittest.main()
