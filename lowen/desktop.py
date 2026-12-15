"""Private JSON-lines adapter for the native app. One process owns one chat."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import threading

from . import DEFAULT_SEARCH_PROVIDER, SEARCH_PROVIDERS, chatui, cli, generate as g, standalone
from .chat_sessions import admission
from .local_files import Workspace
from .command_ui import MemoryShortfall


class Bridge:
    def __init__(self, source, output):
        self.source = source
        self.output = output
        self._write_lock = threading.Lock()

    def send(self, kind, text="", **fields):
        # Model text is always a JSON string inside the data field.
        message = json.dumps(dict(type=kind, text=text, **fields), ensure_ascii=True)
        with self._write_lock:
            self.output.write(message + "\n")
            self.output.flush()

    def receive(self):
        line = self.source.readline()
        if not line:
            raise EOFError
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError("Invalid app request.")
        if data.get("type") == "quit":
            raise EOFError
        return data

    def approve(self, root, name, args, provider):
        if name not in ("read_file", "create_file", "run_command") or set(args) != set(standalone.SPEC[name]):
            return False
        key = secrets.token_hex(16)
        details = dict(operation=name, folder=str(root), arguments=args)
        self.send("approval", standalone.safe(json.dumps(details, indent=2, ensure_ascii=name == "run_command")), id=key, operation=name)
        response = self.receive()
        return (response.get("type") == "approve" and response.get("id") == key
                and response.get("allow") is True)

    def chat(self, sess, options, workspace=None, *, search=False, files=True, commands=False):
        from .desktop_tools import CacheFeed
        feed = CacheFeed(self.send)
        try:
            feed.start(sess)
            self._chat(sess, options, workspace, search, files, commands, feed)
        finally:
            feed.close()

    def _chat(self, sess, options, workspace, search, files, commands, feed):
        commands = commands and workspace is not None
        tools = standalone.chat_tools(search=search, files=files and workspace is not None, commands=commands)

        def initial():
            prompt = standalone.chat_policy(search, commands)
            return [dict(role="system", content=prompt)] if tools else []

        messages, history, web = initial(), None, standalone.WebState()
        show = not options.hide_thinking
        footer = "Send a message to see speed and memory."
        self.send("ready", f"{sess.max_ctx:,} tokens · " + ("Web search on" if search else "Web search off"))
        from .live_memory import waiting
        while True:
            try:
                with waiting(sess):
                    request = self.receive()
                kind = request.get("type")
                text = request.get("text") if kind == "send" else "/new" if kind == "new" else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Enter a message.")
                level = request.get("thinking", options.think)
                if level not in g.THINK_LEVELS:
                    raise ValueError("Invalid thinking level.")
                if level != options.think:
                    # Re-encode the transcript with the new template, keeping the model loaded.
                    options.think, history = level, None
                command = text.strip().split()
                if command[0] in ("/new", "/reset"):
                    messages, history, web = initial(), None, standalone.WebState()
                    footer = "Send a message to see speed and memory."
                elif command[0] == "/stats":
                    self.send("stats", footer)
                    if getattr(sess, "live_memory", None):
                        self.send("stats", "Expert cache · " + sess.live_memory.summary())
                elif command[0] == "/thinking":
                    arg = command[1] if len(command) == 2 else None
                    if arg in ("hide", "show"):
                        show = arg == "show"
                        if show and options.think == "off":
                            options.think, history = "low", None
                    elif arg == "on" or arg in g.THINK_LEVELS:
                        arg = "low" if arg == "on" else arg
                        options.think, history = arg, None
                    elif len(command) > 1:
                        raise ValueError("Use /thinking low, high, max, model, off, show or hide.")
                    self.send("stats", f"Thinking · {options.think} · {'shown' if show else 'hidden'}")
                elif command[0] in ("/help", "/?"):
                    self.send("stats", "/new · /stats · /thinking low | high | max | model | off | show | hide · /exit")
                elif command[0].startswith("/"):
                    self.send("stats", f"Unknown command {command[0]} · /help lists the commands")
                else:
                    if search:
                        today = initial()[0]
                        if messages[0] != today:
                            messages[0], history = today, None
                    trial = messages + [dict(role="user", content=text)]
                    think = cli.think_of(options)
                    self.send("status", "Reading message…")
                    if tools:
                        try:
                            result, history, _, _ = standalone.turn(
                                sess, trial, workspace, think, cli.sampling(options, sess.defaults), options.max_tokens,
                                approve=self.approve, emit=lambda value: self.send("tool", value),
                                history=history, web=web, show=show, event=self.send, tools=tools,
                                provider=options.search_provider or DEFAULT_SEARCH_PROVIDER)
                        finally:
                            if trial[-1]["role"] == "tool":
                                # A failed follow-up cannot undo an already completed action.
                                messages, history = trial, None
                        used = len(history)
                    else:
                        result, history, used = self.offline_turn(sess, trial, history, think, options.max_tokens, show)
                    messages = trial
                    footer = chatui.footer(sess, result, used)
                    self.send("stats", footer)
            except (EOFError, BrokenPipeError):
                return
            except Exception as exc:
                history = None
                self.send("error", standalone.safe(str(exc)) or "The request failed. Try a new chat.")
            if search:
                self.send("web_paused" if web.private else "web_enabled")
            feed.publish()
            self.send("done", thinking=options.think)

    def offline_turn(self, sess, messages, history, think, limit, show):
        ids = sess.next_turn(history, messages[-1]["content"], think.level) if history else None
        if ids:
            try:
                sess.room(len(ids), limit)
            except g.ContextOverflow:
                ids = None
        ids = ids or sess.encode(messages, think.level)
        answer, thought, result = [], [], None
        for kind, value in sess.stream(ids, limit, sess.defaults, think=think):
            if kind == "text":
                answer.append(value)
                self.send("answer", standalone.safe(value))
            elif kind == "reasoning":
                thought.append(value)
                if show:
                    self.send("thinking", standalone.safe(value))
            elif kind == "done":
                result = value
        if result is None or result.finish_reason == "cancelled":
            raise ValueError("Generation interrupted.")
        if not answer and not thought:
            raise ValueError("No visible answer. Try /thinking off.")
        messages.append(dict(role="assistant", content="".join(answer),
                             **({"reasoning_content": "".join(thought)} if thought else {})))
        history = ids + result.ids
        used = len(history)
        if sess.think_ids and result.reasoning_tokens and result.reasoning_s is None:
            history = None
        return result, history, used


def run(bridge, *, search=False, files=False, provider=DEFAULT_SEARCH_PROVIDER):
    os.environ["LOWEN_PROMPT_STORE"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    model = Path(os.environ.get("LOWEN_MODEL") or "~/models/Qwen4-35B-A3B-GSQ").expanduser()
    if not (model / "gsq.json").is_file():
        raise g.UserError("No model found. Choose Set Up Model in Settings first.")
    commands = os.getenv("LOWEN_COMMANDS") == "1"
    args = cli.build_parser().parse_args(["--model", str(model)] + (["--offline"] if not (search or files or commands) else []))
    args.desktop = True
    args.search_provider = provider
    with admission() as allowed:
        if not allowed:
            raise g.UserError("Another Lowen session is active. Close the other chat, benchmark or API server first.")
        bridge.send("status", "Checking memory and loading Qwen4…")
        try:
            sess = cli.prepare(args)
        except MemoryShortfall as exc:
            missing = max(1, round(1000 * (exc.needed - exc.available)))
            raise g.UserError(f"Free about {missing:,} MB of RAM and try again. "
                              f"{exc.available:.2f} GB available · {exc.needed:.2f} GB needed.") from None
        try:
            if getattr(args, "startup_ram", None):
                from .hardware import startup_memory
                startup_memory(args.startup_ram, record=True)
            workspace = None
            if search or files or commands:
                standalone.markers(sess.tok)
            if files or commands:
                root = Path(os.environ.get("LOWEN_HOME") or Path.home() / ".lowen") / "files"
                root.mkdir(parents=True, exist_ok=True, mode=0o700)
                workspace = Workspace(root)
            bridge.chat(sess, args, workspace, search=search, files=files, commands=commands)
        finally:
            sess.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--search-provider", choices=SEARCH_PROVIDERS, default=DEFAULT_SEARCH_PROVIDER)
    parser.add_argument("--files", action="store_true")
    args = parser.parse_args()
    if args.web:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    # Reserve the original stdout exclusively for protocol events, including
    # when compiled dependencies write directly to fd 1 during model loading.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        bridge = Bridge(sys.stdin, output)
        try:
            run(bridge, search=args.web, files=args.files, provider=args.search_provider)
        except (BrokenPipeError, EOFError):
            return 0
        except Exception as exc:
            bridge.send("error", standalone.safe(str(exc)) or "Unable to load the model.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
