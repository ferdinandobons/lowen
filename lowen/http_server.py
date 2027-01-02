"""Local API service. Imported only when starting the HTTP server."""
import contextlib
import dataclasses
import ipaddress
import json
import os
import select
import socket
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import agentapi, generate as g
from .chatui import eprint
from .generate import UserError


JOB_MAX_TOKENS = 2048  # a delegated task's answer, unless the task says otherwise
MAX_BODY = 32 << 20  # agents send long conversations (Claude Code: several MB)
MAX_WAITING = 8
KEEPALIVE_S = 10


class HTTPError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.code = status, code


class Disconnected(Exception):
    """The client went away."""


class EngineError(Exception):
    """Generation failed (wraps the engine's exception, so that its OSErrors are not taken for socket errors)."""


def _num(d, key, lo, hi, integer=False):
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)) or not lo <= v <= hi:
        raise HTTPError(400, f"{key} must be {'an integer' if integer else 'a number'} between {lo} and {hi}")
    return v


def _bool(v, name):
    if v is not None and not isinstance(v, bool):
        raise HTTPError(400, f"{name} must be true or false")
    return bool(v)


def _content(c):
    if isinstance(c, list):  # OpenAI content parts; images and files: a placeholder (this server reads text only)
        if not all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in c):
            raise HTTPError(400, "content parts must be objects with a type")
        c = "".join(p.get("text") or "" if p["type"] == "text" else agentapi.OMITTED for p in c)
    if not isinstance(c, str):
        raise HTTPError(400, "message content must be a string")
    try:
        c.encode("utf-8")
    except UnicodeEncodeError:
        raise HTTPError(400, "message content is not valid Unicode") from None
    return c


# OpenAI's reasoning_effort words (and a few other clients' names) -> our levels
EFFORT = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
          "model": "model"}


def parse_think(d, default=None):
    """Thinking settings of a request: reasoning_effort (OpenAI), chat_template_kwargs.enable_thinking (vLLM, SGLang),
    think (Ollama), reasoning_budget_tokens or thinking_budget / thinking_budget_tokens / thinking_token_budget (as
    Strata, llama.cpp, vLLM and Qwen name it), reasoning_time_s (ours). Anything missing comes from the server's options."""
    default = default or g.Think()
    level, budget, secs = default.level, default.budget, default.seconds
    eff = d.get("reasoning_effort")
    if eff is None and isinstance(d.get("reasoning"), dict):
        eff = d["reasoning"].get("effort")
    if eff is not None:
        if not isinstance(eff, str) or eff.lower() not in EFFORT:
            raise HTTPError(400, "reasoning_effort must be one of " + ", ".join(EFFORT))
        level = EFFORT[eff.lower()]
    kw = d.get("chat_template_kwargs")
    if kw is not None and not isinstance(kw, dict):
        raise HTTPError(400, "chat_template_kwargs must be an object")
    ke = (kw or {}).get("reasoning_effort")
    if eff is None and ke is not None:
        if not isinstance(ke, str) or ke.lower() not in EFFORT:
            raise HTTPError(400, "chat_template_kwargs.reasoning_effort must be one of " + ", ".join(EFFORT))
        level = EFFORT[ke.lower()]
    for name, v in (("enable_thinking", (kw or {}).get("enable_thinking")), ("think", d.get("think"))):
        if isinstance(v, str) and name == "think":  # Ollama: think: "low" | "medium" | "high"
            if v.lower() not in EFFORT:
                raise HTTPError(400, "think must be true, false or one of " + ", ".join(EFFORT))
            level = EFFORT[v.lower()]
        elif v is not None:
            if _bool(v, name):
                level = level if level != "off" else "model"
            else:
                level = "off"
    r = d.get("reasoning") if isinstance(d.get("reasoning"), dict) else {}
    for k, src in (("reasoning_budget_tokens", d), ("thinking_budget", d), ("thinking_budget_tokens", d),
                   ("thinking_token_budget", d), ("max_tokens", r)):
        v = src.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not -1 <= v <= 1 << 30:
            raise HTTPError(400, f"{k} must be a whole number of tokens (0 or -1: no limit)")
        budget = int(v) if v > 0 else None
        break
    v = _num(d, "reasoning_time_s", 0, 1e7)
    if v is not None:
        secs = v or None
    return g.Think(level, budget, secs)


def parse_chat(d, model_id, defaults, think_default=None):
    """Validate a /v1/chat/completions body -> dict(messages, max_tokens, sampling, stop, stream, usage)."""
    if not isinstance(d, dict):
        raise HTTPError(400, "the body must be a JSON object")
    # one model per server: any model name is this model (clients insist on their own names)
    for k in ("logprobs", "top_logprobs", "logit_bias"):
        if d.get(k):
            raise HTTPError(400, f"{k} is not supported")
    if _num(d, "n", 1, 1 << 30, True) not in (None, 1):
        raise HTTPError(400, "only n = 1 is supported")
    try:
        tools, schemas, choice = agentapi.openai_tools(d)
    except agentapi.RequestError as e:
        raise HTTPError(400, str(e)) from None
    rf = d.get("response_format")
    if rf not in (None, {"type": "text"}) and (not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema")):
        raise HTTPError(400, "response_format: text, json_object or json_schema")
    ms = d.get("messages")
    if not isinstance(ms, list) or not ms:
        raise HTTPError(400, "messages must be a non-empty list")
    messages = []
    for m in ms:
        role = m.get("role") if isinstance(m, dict) else None
        role = {"developer": "system", "function": "tool"}.get(role, role)
        if role not in ("system", "user", "assistant", "tool"):
            raise HTTPError(400, "each message needs a role: system, user, assistant or tool")
        c = m.get("content")
        msg = dict(role=role, content="" if c is None and role in ("assistant", "tool") else _content(c))
        if role == "assistant" and m.get("tool_calls"):
            try:
                msg["tool_calls"] = agentapi.assistant_calls(m["tool_calls"])
            except agentapi.RequestError as e:
                raise HTTPError(400, str(e)) from None
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
            if m.get("name"):
                msg["name"] = m["name"]
        rc = m.get("reasoning_content")
        if role == "assistant" and isinstance(rc, str) and rc:
            msg["reasoning_content"] = rc  # the chat template decides whether earlier thinking is kept
        messages.append(msg)
    messages = agentapi.late_system_to_user(messages)
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):  # asked, not enforced
        sch = (rf.get("json_schema") or {}).get("schema")
        last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] in ("user", "tool")), None)
        if last is None:
            raise HTTPError(400, "response_format json needs a user message")
        messages[last] = dict(messages[last], content=messages[last]["content"] + "\n\nAnswer with one JSON object only"
                              + (" matching this JSON schema: " + json.dumps(sch) if sch else "") + ".")
    n = [_num(d, k, 1, 1 << 30, True) for k in ("max_completion_tokens", "max_tokens")]
    stop = d.get("stop")
    stop = [] if stop is None else [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) and 0 < len(s) <= 256 for s in stop):
        raise HTTPError(400, "stop must be a string or a list of at most 4 non-empty strings (256 characters)")
    sm = dict(temperature=_num(d, "temperature", 0, 2), top_p=_num(d, "top_p", 0, 1),
              top_k=_num(d, "top_k", 0, 1 << 30, True), seed=_num(d, "seed", -(1 << 63), (1 << 64) - 1, True))
    so = d.get("stream_options")
    if so is not None and not isinstance(so, dict):
        raise HTTPError(400, "stream_options must be an object")
    return dict(messages=messages, tools=tools, schemas=schemas, tool_choice=choice,
                max_tokens=n[0] or n[1], stop=stop, stream=_bool(d.get("stream"), "stream"),
                think=parse_think(d, think_default),
                usage=_bool((so or {}).get("include_usage"), "include_usage"),
                sampling=dataclasses.replace(defaults, **{k: v for k, v in sm.items() if v is not None})
                if any(v is not None for v in sm.values()) else defaults)


class ServerRates:
    """One session, one active request. No prompt text, token buffers or timer thread."""
    interval = 2.0
    batch = 0

    @classmethod
    def attach(cls, session):
        engine = getattr(session.eng, "e", None)
        rates = session.rates = cls()
        if isinstance(session.eng, g.MLXEngine) and engine.memprof is None:
            # Reuse the existing router sync. A single 4096-token batch can take minutes.
            rates.layers = engine.L
            engine.memprof = rates.layer

    def begin(self, total, reused):
        self.total, self.reused = total, reused
        self.done, self.batch = reused, 0
        self.started = self.last = time.perf_counter()
        self.samples = 0

    def chunk(self, done, size):
        self.done, self.batch = done, size
        self._prompt(done, time.perf_counter())

    def layer(self, event, index, **_):
        if event == "sync" and self.batch and index:
            # Only earlier layers have finished. Mark the within-batch speed as an estimate.
            self._prompt(self.done + self.batch * index / self.layers, time.perf_counter(), estimate=True)

    def _prompt(self, position, now, estimate=False, final=False):
        if not final and (now - self.last < self.interval or position <= self.reused):
            return
        self.last = now
        elapsed = now - self.started
        count = position - self.reused
        rate = f"{count / elapsed:.2f} tok/s" if elapsed > 0 else "n/a"
        mark = "~" if estimate else ""
        with contextlib.suppress(OSError):
            eprint(f"[prefill] {mark}{int(count)}/{self.total - self.reused} new tokens, "
                   f"{self.reused} reused, {mark}{rate}")

    def first_token(self, now):
        self.batch = 0  # thinking wrap-up calls also use prefill
        self._prompt(self.total, now, final=True)
        self.last = 0.0

    def token(self, elapsed):
        self.samples += 1
        if elapsed - self.last >= self.interval and self.samples > 1:
            self._generation(elapsed)

    def _generation(self, elapsed, reason=None):
        self.last = elapsed
        rate = f"{(self.samples - 1) / elapsed:.2f} tok/s" if self.samples > 1 and elapsed > 0 else "n/a"
        with contextlib.suppress(OSError):
            unit = "token" if self.samples == 1 else "tokens"
            eprint(f"[generation] {self.samples} {unit} sampled, {rate}" + (f" ({reason})" if reason else ""))

    def finish(self, result):
        self._generation(result.decode_s, result.finish_reason)


class Service:
    """The session, plus: a lock (one generation at a time), and one worker thread that makes every engine call (the
    CPU kernel's OpenMP team belongs to the calling thread; HTTP threads come and go)."""

    images = None  # lowen/vision_server.py (serve --vision); None: an image is replaced by agentapi.OMITTED

    def __init__(self, load):
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="engine")
        self.lock, self.tok_lock, self.count_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self.active, self.stopping, self.created = 0, False, int(time.time())
        self.sess = self.worker.submit(load).result()
        self.conv = None

    @contextlib.contextmanager
    def place(self):
        """A place in the queue (503 when it is full)."""
        with self.count_lock:
            if self.active > MAX_WAITING:
                raise HTTPError(503, "too many requests waiting")
            self.active += 1
        try:
            yield
        finally:
            with self.count_lock:
                self.active -= 1

    def events(self, ids, req, idle):
        """Wait for our turn, then yield the session's events. idle() is called while waiting; it and the consumer may
        raise to give up: the generation is then closed before the lock is released."""
        while not self.lock.acquire(timeout=KEEPALIVE_S):
            idle()
        gen, end = None, object()
        try:
            if req.get("images"):
                gen = self.images.stream(self.sess, ids, req, cancel=lambda: self.stopping)
            else:
                gen = self.sess.stream(ids, req["max_tokens"], req["sampling"], req["stop"], cancel=lambda: self.stopping,
                                       think=req.get("think"))
            self.conv, text = None, []
            while True:
                try:
                    ev = self.worker.submit(next, gen, end).result()
                except HTTPError:  # image encoding failed; the engine was not touched
                    raise
                except Exception as e:  # noqa: BLE001
                    raise EngineError(f"{type(e).__name__}: {e}") from e
                if ev is end:
                    return
                if ev[0] == "text":
                    text.append(ev[1])
                elif ev[0] == "done" and ev[1].finish_reason == "stop" and not (ev[1].reasoning_tokens and ev[1].reasoning_s is None):
                    self.conv = None if req.get("tools") else dict(messages=req["messages"], level=(req.get("think") or g.Think()).level,
                                     text="".join(text), ids=ids + ev[1].ids)
                yield ev
        finally:
            try:
                if gen is not None:
                    self.worker.submit(gen.close).result()
            finally:
                self.lock.release()

    def tool_format(self):
        """How the model spells a tool call (json or xml), from its chat template."""
        if not hasattr(self, "_tool_fmt"):
            self._tool_fmt = agentapi.tool_format(getattr(self.sess.tok, "chat_template", ""))
        return self._tool_fmt

    def follow_up(self, req):
        """Prompt ids that continue the last conversation without re-encoding it, when this request is that
        conversation plus our answer (same text) plus one user message, at the same think level; else None. Clients
        do not send the thinking back, and re-encoding would differ from what the engine holds from the first
        thinking token on, so the whole prompt would be read again."""
        c, m = self.conv, req["messages"]
        if (not c or len(m) != len(c["messages"]) + 2 or m[:-2] != c["messages"] or c["level"] != req["think"].level
                or m[-2]["role"] != "assistant" or m[-2]["content"].strip() != c["text"].strip() or m[-1]["role"] != "user"):
            return None
        return self.sess.next_turn(c["ids"], m[-1]["content"], c["level"], images=bool(req.get("images")))

    def run_job(self, prompt, max_tokens=None):
        """One delegated task (lowen/jobs.py), through the same lock as the chat requests."""
        req = parse_chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens or JOB_MAX_TOKENS},
                         self.sess.model_id, self.sess.defaults, getattr(self.sess, "think_default", None))
        with self.tok_lock:
            ids = self.sess.encode(req["messages"], req["think"].level)
        self.sess.room(len(ids), req["max_tokens"])
        text, res, conv = [], None, self.conv

        class Stop(Exception):
            pass

        def idle():  # waiting behind a chat: give up when the server is stopping
            if self.stopping:
                raise Stop
        try:
            with contextlib.closing(self.events(ids, req, idle)) as evs:
                for kind, v in evs:
                    if kind == "text":
                        text.append(v)
                    elif kind == "done":
                        res = v
        except Stop:
            return "", "cancelled"
        finally:
            self.conv = conv  # a task must not replace the chat's reusable prompt
        return "".join(text), (res.finish_reason if res is not None else "incomplete")

    def close(self):
        self.stopping = True  # a running generation ends after its current token
        if self.lock.acquire(timeout=60):
            self.worker.submit(self.sess.close).result()
            self.worker.shutdown(wait=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "lowen", ""
    timeout = 30
    body_read = False

    @property
    def svc(self):
        return self.server.service

    def log_message(self, fmt, *a):
        if not self.server.quiet:
            super().log_message(fmt, *a)

    def _head(self, status, ctype, length=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")  # also sets close_connection
        self.end_headers()

    def _json(self, status, obj):
        b = json.dumps(obj).encode()
        try:
            self._head(status, "application/json", len(b))
            if self.command != "HEAD":
                self.wfile.write(b)
            if self.command == "POST" and not self.body_read:
                # closing with unread input resets the connection, and the client may lose the answer
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1)
                for _ in range(64):
                    if not self.connection.recv(65536):
                        break
        except OSError:
            self.close_connection = True

    @staticmethod
    def _err(status, message, code=None):
        return {"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error",
                          "param": None, "code": code}}

    def send_error(self, code, message=None, explain=None):  # the base class's own errors (bad request line, ...)
        self._json(code, self._err(code, message or "error"))

    def _route(self, fn):
        try:
            if not self.server.host_ok(self.headers.get("Host", "localhost")):
                raise HTTPError(403, "unexpected Host header")
            if not self.server.key_ok(self.path, self.headers):
                raise HTTPError(401, "missing or wrong API key (send it as 'Authorization: Bearer <key>' or 'x-api-key')")
            fn(self.path.split("?", 1)[0])
        except HTTPError as e:
            if self.path.startswith("/v1/messages"):
                kind = {404: "not_found_error", 413: "request_too_large", 503: "overloaded_error"}.get(
                    e.status, "api_error" if e.status >= 500 else "invalid_request_error")
                return self._json(e.status, {"type": "error", "error": {"type": kind, "message": str(e)}})
            self._json(e.status, self._err(e.status, str(e), e.code))
        except (Disconnected, OSError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001
            eprint(f"internal error: {type(e).__name__}: {e}")
            if self.path.startswith("/v1/messages"):
                return self._json(500, {"type": "error", "error": {"type": "api_error",
                                                                   "message": "generation failed; see the server log"}})
            self._json(500, self._err(500, "generation failed; see the server log"))

    def do_GET(self):
        self._route(self._get)

    def do_POST(self):
        self._route(self._post)

    def _get(self, path):
        if path == "/health":
            return self._json(200, {"status": "ok"})
        if path in ("/v1/chat/completions", "/v1/responses"):
            raise HTTPError(405, "use POST")
        if path == "/v1/jobs" or path.startswith("/v1/jobs/"):
            from lowen import jobs as J
            d = J.jobs_dir()
            if path == "/v1/jobs":
                return self._json(200, {"object": "list", "data": [J.public(j) for j in J.load_all(d)[-J.LIST_LIMIT:]]})
            j = J.load(d, path[len("/v1/jobs/"):])
            if j is None:
                raise HTTPError(404, "no such task")
            return self._json(200, J.public(j, with_answer=True))
        if path != "/v1/models":
            raise HTTPError(404, "not found")
        self._json(200, {"object": "list", "data": [{"id": self.svc.sess.model_id, "object": "model",
                                                     "created": self.svc.created, "owned_by": "local"}]})

    def _body(self):
        ct = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ct != "application/json":  # also stops cross-site form posts from a browser
            raise HTTPError(415, "Content-Type must be application/json")
        cl = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not cl:
            raise HTTPError(411, "Content-Length is required")
        if not (cl.isascii() and cl.isdigit()):
            raise HTTPError(400, "bad Content-Length")
        if len(cl) > 12 or int(cl) > MAX_BODY:
            raise HTTPError(413, f"body larger than {MAX_BODY} bytes")
        raw = self.rfile.read(int(cl))
        self.body_read = True
        if len(raw) != int(cl):
            raise Disconnected
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise HTTPError(400, "the body is not valid JSON") from None

    def _post(self, path):
        if path == "/v1/models":
            raise HTTPError(405, "use GET")
        if path == "/v1/jobs":
            from lowen import jobs as J
            body = self._body()
            task, files = body.get("task") if isinstance(body, dict) else None, (body or {}).get("files") or []
            if not isinstance(task, str) or not task.strip():
                raise HTTPError(400, "task (a non-empty string) is required")
            if not (isinstance(files, list) and all(isinstance(f, dict) and isinstance(f.get("name"), str)
                                                    and isinstance(f.get("text"), str) for f in files)):
                raise HTTPError(400, "files must be a list of {name, text}")
            if sum(len(f["text"]) for f in files) > J.MAX_JOB_CHARS:
                raise HTTPError(413, f"the files are larger than {J.MAX_JOB_CHARS} characters")
            mt = body.get("max_tokens")
            if mt is not None and not (isinstance(mt, int) and not isinstance(mt, bool) and 0 < mt <= 1 << 20):
                raise HTTPError(400, "max_tokens must be a positive integer")
            j = J.new(J.jobs_dir(), task, [dict(name=Path(f["name"]).name, text=f["text"]) for f in files],
                      max_tokens=mt, source="api")
            return self._json(200, J.public(j))
        if path not in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"):
            raise HTTPError(404, "not found")
        svc, body, meta = self.svc, self._body(), None
        anthropic = path.startswith("/v1/messages")
        taken = None
        if svc.images is not None:
            body, taken = svc.images.take(body)
        try:
            if anthropic:
                body = agentapi.anthropic_to_openai(body, need_max=path == "/v1/messages")
            elif path == "/v1/responses":
                body, meta = agentapi.responses_to_openai(body)
        except agentapi.RequestError as e:
            raise HTTPError(400, str(e)) from None
        req = parse_chat(body, svc.sess.model_id, svc.sess.defaults, getattr(svc.sess, "think_default", None))
        if taken is not None:
            taken.place(req)
        try:
            with svc.tok_lock:
                if taken is not None:
                    ids = svc.images.encode(svc, req)
                else:
                    ids = None if req["tools"] else svc.follow_up(req)
                    ids = ids or svc.sess.encode(req["messages"], req["think"].level, tools=req["tools"])
                req["forced"] = ""
                if req["tool_choice"] and not svc.sess.thinks(ids):  # the answer must start with a call
                    req["forced"] = agentapi.forced_prefix(req["tool_choice"], svc.tool_format())
                    ids = ids + svc.sess.tok.encode(req["forced"], add_special_tokens=False)
            if path == "/v1/messages/count_tokens":
                return self._json(200, {"input_tokens": len(ids)})
            svc.sess.room(len(ids), req["max_tokens"])
        except g.ContextOverflow as e:
            raise HTTPError(400, str(e), "context_length_exceeded") from None
        except UserError as e:
            raise HTTPError(400, str(e)) from None
        with svc.place():
            if anthropic:
                (self._a_stream if req["stream"] else self._a_whole)(ids, req)
            elif meta is not None:
                (self._r_stream if req["stream"] else self._r_whole)(ids, req, meta)
            else:
                (self._stream if req["stream"] else self._whole)(ids, req)

    def _turn(self, ids, req, idle):
        """The session's events, with tool calls read out of the text: ("prefill", _), ("reasoning", str),
        ("text", str), ("call", dict(id, name, arguments)), then ("done", Result, finish_reason)."""
        ts = agentapi.ToolStream(req["schemas"], req.get("forced", "")) if req["tools"] else None
        with contextlib.closing(self.svc.events(ids, req, idle)) as evs:
            for kind, v in evs:
                if kind == "text" and ts:
                    yield from ts.feed(v)
                elif kind == "done":
                    if ts:
                        yield from ts.finish()
                    reason = self._finish(v)
                    yield "done", v, ("tool_calls" if ts and ts.calls and reason == "stop" else reason)
                else:
                    yield kind, v

    @staticmethod
    def _usage(r):
        return {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "total_tokens": r.prompt_tokens + r.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": r.reused_tokens},
                "completion_tokens_details": {"reasoning_tokens": r.reasoning_tokens}}

    @staticmethod
    def _finish(r):
        if r.finish_reason == "cancelled":
            raise HTTPError(503, "the server is shutting down")
        return r.finish_reason

    def _check_client(self):
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
            raise Disconnected

    @staticmethod
    def _oa_call(c, index=None):
        out = {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
        return out if index is None else {"index": index, **out}

    def _whole(self, ids, req):
        text, thought, calls, res, reason = [], [], [], None, None
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            if ev[0] == "text":
                text.append(ev[1])
            elif ev[0] == "reasoning":
                thought.append(ev[1])
            elif ev[0] == "call":
                calls.append(self._oa_call(ev[1]))
            elif ev[0] == "done":
                res, reason = ev[1], ev[2]
        msg = {"role": "assistant", "content": "".join(text) or (None if calls else "")}
        if thought:  # the field DeepSeek, vLLM, SGLang, llama.cpp and Strata use
            msg["reasoning_content"] = "".join(thought)
        if calls:
            msg["tool_calls"] = calls
        self._json(200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                         "model": self.svc.sess.model_id, "usage": self._usage(res),
                         "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": reason}]})

    def _stream(self, ids, req):
        base = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion.chunk", "created": int(time.time()),
                "model": self.svc.sess.model_id}

        def send(obj):
            self._check_client()
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

        def chunk(delta, reason=None):
            send({**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}],
                  **({"usage": None} if req["usage"] else {})})

        def alive():  # SSE comment: clients ignore it, timeouts see traffic, a closed socket raises
            self._check_client()
            self.wfile.write(b": waiting\n\n")

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            chunk({"role": "assistant", "content": ""})
            n = 0
            for ev in self._turn(ids, req, alive):
                if ev[0] == "prefill":
                    alive()
                elif ev[0] == "text":
                    chunk({"content": ev[1]})
                elif ev[0] == "reasoning":
                    chunk({"reasoning_content": ev[1]})
                elif ev[0] == "call":
                    chunk({"tool_calls": [self._oa_call(ev[1], n)]})
                    n += 1
                else:
                    chunk({}, ev[2])
                    if req["usage"]:
                        send({**base, "choices": [], "usage": self._usage(ev[1])})
            self.wfile.write(b"data: [DONE]\n\n")
        except (HTTPError, EngineError) as e:  # the headers are gone: the error goes into the stream
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            send(self._err(500, str(e) if isinstance(e, HTTPError) else "generation failed; see the server log"))

    # Anthropic Messages API (Claude Code and other Anthropic clients)
    def _a_message(self, ids):
        return {"id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
                "model": self.svc.sess.model_id, "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": len(ids), "output_tokens": 0}}

    @staticmethod
    def _a_usage(r):
        return {"input_tokens": r.prompt_tokens - r.reused_tokens, "cache_read_input_tokens": r.reused_tokens,
                "cache_creation_input_tokens": 0, "output_tokens": r.completion_tokens}

    def _a_whole(self, ids, req):
        msg, blocks = self._a_message(ids), []
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            k = ev[0]
            if k in ("text", "reasoning"):
                t, f = ("text", "text") if k == "text" else ("thinking", "thinking")
                if not blocks or blocks[-1]["type"] != t:
                    blocks.append({"type": t, f: ""} | ({"signature": ""} if t == "thinking" else {}))
                blocks[-1][f] += ev[1]
            elif k == "call":
                blocks.append({"type": "tool_use", "id": "toolu_" + ev[1]["id"][5:], "name": ev[1]["name"],
                               "input": json.loads(ev[1]["arguments"])})
            elif k == "done":
                msg.update(stop_reason=agentapi.anthropic_stop(ev[2]), usage=self._a_usage(ev[1]))
        msg["content"] = blocks
        self._json(200, msg)

    def _a_stream(self, ids, req):
        def send(event, obj):
            self._check_client()
            self.wfile.write(f"event: {event}\ndata: ".encode() + json.dumps(obj).encode() + b"\n\n")

        def alive():
            send("ping", {"type": "ping"})

        state = {"i": -1, "open": None}

        def close():
            if state["open"]:
                send("content_block_stop", {"type": "content_block_stop", "index": state["i"]})
                state["open"] = None

        def start(block):
            close()
            state["i"] += 1
            state["open"] = block["type"]
            send("content_block_start", {"type": "content_block_start", "index": state["i"], "content_block": block})

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            send("message_start", {"type": "message_start", "message": self._a_message(ids)})
            for ev in self._turn(ids, req, alive):
                k = ev[0]
                if k == "prefill":
                    alive()
                elif k == "text":
                    if state["open"] != "text":
                        start({"type": "text", "text": ""})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "text_delta", "text": ev[1]}})
                elif k == "reasoning":
                    if state["open"] != "thinking":
                        start({"type": "thinking", "thinking": "", "signature": ""})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "thinking_delta", "thinking": ev[1]}})
                elif k == "call":
                    start({"type": "tool_use", "id": "toolu_" + ev[1]["id"][5:], "name": ev[1]["name"], "input": {}})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "input_json_delta", "partial_json": ev[1]["arguments"]}})
                    close()
                else:
                    close()
                    send("message_delta", {"type": "message_delta", "usage": self._a_usage(ev[1]),
                                           "delta": {"stop_reason": agentapi.anthropic_stop(ev[2]), "stop_sequence": None}})
                    send("message_stop", {"type": "message_stop"})
        except (HTTPError, EngineError) as e:
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            send("error", {"type": "error", "error": {"type": "api_error", "message": str(e) if isinstance(e, HTTPError)
                                                      else "generation failed; see the server log"}})


    # OpenAI Responses API (Codex CLI)
    def _r_whole(self, ids, req, meta):
        rt = agentapi.ResponseTurn(meta, self.svc.sess.model_id)
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            rt.feed(ev)
        self._json(200, rt.response)

    def _r_stream(self, ids, req, meta):
        rt = agentapi.ResponseTurn(meta, self.svc.sess.model_id)

        def send(e):
            self._check_client()
            self.wfile.write(f"event: {e['type']}\ndata: ".encode() + json.dumps(e).encode() + b"\n\n")

        def alive():
            self._check_client()
            self.wfile.write(b": waiting\n\n")

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            for e in rt.start():
                send(e)
            for ev in self._turn(ids, req, alive):
                if ev[0] == "prefill":
                    alive()
                for e in rt.feed(ev):
                    send(e)
        except (HTTPError, EngineError) as e:
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            for x in rt.fail(str(e) if isinstance(e, HTTPError) else "generation failed; see the server log"):
                send(x)


class Server(ThreadingHTTPServer):
    # Allow a burst of generation requests plus probes to connect before application admission.
    request_queue_size = max(ThreadingHTTPServer.request_queue_size, 2 * (MAX_WAITING + 1))
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share one port

    def __init__(self, host, port, quiet=False, api_key=None):
        if ":" in host:
            self.address_family = socket.AF_INET6
        self.service, self.quiet, self.local_only = None, quiet, host in ("127.0.0.1", "localhost", "::1")
        self.maintenance = None
        self.api_key = api_key or None
        if self.api_key and not self.api_key.isascii():
            raise UserError("the API key must use ASCII characters only")
        self.names = {"localhost", "host.docker.internal"}  # the second: Open WebUI and other apps in Docker Desktop
        if not self.local_only:
            me = socket.gethostname().lower()
            self.names |= {me, me + ".local", socket.getfqdn().lower(), host.lower()}
        super().__init__((host, port), Handler)

    def service_actions(self):
        super().service_actions()
        svc = self.service
        monitor = getattr(svc.sess, "live_memory", None) if svc is not None else None
        if monitor is None or svc.stopping or not monitor.pending or svc.lock.locked():
            return
        # The HTTP accept loop must remain available for /health and cancellation.
        # Keep at most one maintenance job and recheck ownership on the worker.
        if self.maintenance is not None and not self.maintenance.done():
            return

        def adjust_idle():
            if not svc.lock.acquire(blocking=False):
                return
            try:
                if not svc.stopping and not svc.sess.dirty:
                    monitor.apply(idle=True)
            except Exception as exc:
                eprint(f"⚠️  Idle cache adjustment failed ({type(exc).__name__})")
            finally:
                svc.lock.release()

        self.maintenance = svc.worker.submit(adjust_idle)

    def key_ok(self, path, headers):
        if not self.api_key or not path.startswith("/v1"):
            return True
        import hmac
        auth = headers.get("Authorization", "")
        got = [auth[7:].strip()] if auth.lower().startswith("bearer ") else []
        got.append(headers.get("x-api-key", ""))
        key = self.api_key.encode("utf-8", "surrogateescape")
        return any(hmac.compare_digest(g.encode("latin-1", "replace"), key) for g in got)

    def host_ok(self, header):
        """DNS rebinding: a web page whose own domain name resolves to this machine must not reach the model. So the
        Host must be a name of this machine or an IP address (loopback only, when that is all we listen on)."""
        h = header.strip().lower()
        name = h[1:].split("]")[0] if h.startswith("[") else h.rsplit(":", 1)[0]
        if name.rstrip(".") in self.names:
            return True
        try:
            ip = ipaddress.ip_address(name)
        except ValueError:
            return False
        return not self.local_only or str(ip) in ("127.0.0.1", "::1")

    def handle_error(self, request, client_address):  # dropped connections: one line, no traceback
        if not self.quiet:
            eprint(f"connection error: {sys.exc_info()[1]}")
