"""The bytes a server sends for a list of requests, on the toy model, with any commit's lowen on PYTHONPATH:

    python tests/vision_wire.py <checkpoint directory> <out.json> [vision file]

For tests/test_vision_serve.py. Identifiers and the clock are fixed; everything else is as sent, headers included."""
import base64
import importlib.util
import io
import itertools
import json
import socket
import sys
import threading
import time
import uuid
from pathlib import Path

spec = importlib.util.spec_from_file_location("vision_toy", Path(__file__).with_name("vision_toy.py"))
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


def requests(png):
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    u = lambda c: dict(role="user", content=c)  # noqa: E731
    t = lambda s, kind="text": dict(type=kind, text=s)  # noqa: E731
    tools = [dict(type="function", function=dict(name="read", description="lit", parameters=dict(type="object", properties=dict(path=dict(type="string")))))]
    talk = [dict(role="system", content="Sois bref."), u("Bonjour"), dict(role="assistant", content="Oui ?"), u("Quelle heure est-il ?")]
    chat, msg, resp = "/v1/chat/completions", "/v1/messages", "/v1/responses"
    yield "models", "GET", "/v1/models", None
    for s in (False, True):
        k = dict(stream=s, max_tokens=8, temperature=0)
        yield f"chat {s}", "POST", chat, k | dict(messages=talk)
        yield f"chat parts {s}", "POST", chat, k | dict(messages=[u([t("Bon"), t("jour")])], stream_options=dict(include_usage=True))
        yield f"chat long {s}", "POST", chat, k | dict(messages=[u("Le chat dort sur le toit. " * 100)])
        yield f"chat json {s}", "POST", chat, k | dict(messages=[u("Une ville ?")], response_format=dict(type="json_object"))
        yield f"chat tools {s}", "POST", chat, k | dict(messages=[u("Lis a.txt")], tools=tools)
        yield f"chat forced {s}", "POST", chat, k | dict(messages=[u("Lis a.txt")], tools=tools, tool_choice="required")
        yield f"chat hot {s}", "POST", chat, k | dict(messages=talk, temperature=0.8, seed=5)
        yield f"messages {s}", "POST", msg, k | dict(messages=talk[1:], system="Sois bref.")
        yield f"messages result {s}", "POST", msg, k | dict(messages=[u("Lis"), dict(role="assistant", content=[dict(type="tool_use", id="a", name="read", input={})]),
                                                                       u([dict(type="tool_result", tool_use_id="a", content=[t("abc")]), t("Alors ?")])])
        yield f"responses {s}", "POST", resp, dict(stream=s, temperature=0, max_output_tokens=8, instructions="Sois bref.", input=[u([t("Bonjour", "input_text")])])
        yield f"chat image {s}", "POST", chat, k | dict(messages=[u([dict(type="image_url", image_url=dict(url=url)), t("Que vois-tu ?")])])
        yield f"messages image {s}", "POST", msg, k | dict(messages=[u([dict(type="image", source=dict(type="base64", media_type="image/png", data=url[22:])), t("?")])])
        yield f"responses image {s}", "POST", resp, dict(stream=s, temperature=0, max_output_tokens=8, input=[u([dict(type="input_image", image_url=url), t("?", "input_text")])])
    yield "count", "POST", msg + "/count_tokens", dict(messages=talk[1:])
    yield "chat http address, image", "POST", chat, dict(max_tokens=3, temperature=0, messages=[u([dict(type="image_url", image_url=dict(url="https://example.com/a.png"))])])
    for name, body in (("no messages", {}), ("bad role", dict(messages=[dict(role="x", content="a")])), ("bad parts", dict(messages=[u([1])])),
                       ("number", dict(messages=[u(3)])), ("list", []), ("n", dict(messages=talk, n=3)), ("too long", dict(messages=[u("a " * 9000)]))):
        for path in (chat, msg, resp):
            yield f"{name} {path}", "POST", path, body
    yield "nowhere", "POST", "/v1/nowhere", {}


def main(model, out, eyes=None):
    from PIL import Image
    import lowen
    from lowen import generate as g, http_server
    ids = itertools.count(1)
    uuid.uuid4 = lambda: uuid.UUID(int=next(ids) << 64)
    time.time = lambda: 1_800_000_000.0
    buf = io.BytesIO()
    Image.new("RGB", (640, 640), (200, 30, 30)).save(buf, "PNG")
    seen = []

    def load():
        sess = toy.session(model)
        sess.think_default, sess.tok, encode = g.Think("off"), toy.WideTok(), sess.encode
        sess.encode = lambda messages, *a, **k: seen.append(json.dumps(messages, ensure_ascii=False)) or encode(messages, *a, **k)
        return sess
    srv = http_server.Server("127.0.0.1", 0, quiet=True)
    srv.service = http_server.Service(load)
    if eyes:
        from lowen.vision_server import Images
        srv.service.images = Images(eyes, srv.service.sess)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    wire = {}
    for name, method, path, body in requests(buf.getvalue()):
        b = b"" if body is None else json.dumps(body).encode()
        with socket.create_connection(srv.server_address, timeout=60) as c:
            c.sendall(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\n\r\n".encode() + b)
            got = b""
            while x := c.recv(65536):
                got += x
        wire[name] = got.decode("latin-1")
    srv.shutdown()
    srv.service.close()
    if not eyes:
        loaded = sorted(name for name in sys.modules if name.startswith("lowen.vision"))
        if loaded:
            raise AssertionError(f"text-only server imported {loaded}")
    Path(out).write_text(json.dumps(wire | {"lowen": lowen.__file__, "seen by the model": seen}))


if __name__ == "__main__":
    main(*sys.argv[1:])
