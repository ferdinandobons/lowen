"""Keyless Parallel search only. No generic MCP tools, credentials or background sessions."""
import http.client
import json
import re
import time

from .web_search import (_BAD_PAGE, _BLOCKED, _MAX_BODY, _MAX_CANDIDATES,
                         _UNAVAILABLE, _render, _result_url, _tls_context)

_PROTOCOL = "2025-06-18"
_HOST = "mcp.parallel.ai"


def _reply(data, mime, request_id):
    """Only accept the response to our request, never server requests or notifications."""
    if mime == "application/json":
        events = (data,)
    elif mime == "text/event-stream":
        events = (b"\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith(b"data:"))
                  for block in data.replace(b"\r\n", b"\n").split(b"\n\n"))
    else:
        return _BAD_PAGE
    for event in events:
        if not event:
            continue
        msg = json.loads(event.decode("utf-8"))
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" in msg
                or type(msg.get("id")) is not int or msg["id"] != request_id):
            continue
        if "error" in msg:
            return _UNAVAILABLE
        if isinstance(msg.get("result"), dict):
            return msg["result"]
    return _BAD_PAGE


def _results(result, query):
    if result.get("isError"):
        return "Parallel could not complete this search. Free access is rate limited."
    data = result.get("structuredContent")
    items = data.get("results") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return _BAD_PAGE
    entries = []
    for item in items[:_MAX_CANDIDATES]:
        if not isinstance(item, dict):
            continue
        url, title = item.get("url"), item.get("title")
        if not (isinstance(url, str) and url and _result_url(url) == url and isinstance(title, str)):
            continue
        excerpts = item.get("excerpts")
        text = " ".join(s for s in excerpts if isinstance(s, str)) if isinstance(excerpts, list) else ""
        # Keep visible labels, not navigation URLs embedded in page text. Only
        # the provider's structured URL can become a clickable search source.
        text = re.sub(r"\[([^\]\n]{0,256})\]\([^\s)]{0,1024}\)", r"\1", text)
        text = re.sub(r"https?://\S+", " ", text)
        title = re.sub(r"https?://\S+", " ", title)
        entries.append((url, [title], [text]))
    return _render("Parallel", entries, not items, query)


def search(query, deadline):
    """One bounded MCP session per search, with a fixed destination and operation."""
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
               "User-Agent": "Lowen (standalone chat search)"}
    conn = http.client.HTTPSConnection(_HOST, context=_tls_context(), timeout=max(.1, deadline - time.monotonic()))

    def rpc(method, params, request_id=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        conn.timeout = remaining
        if conn.sock:
            conn.sock.settimeout(remaining)
        body = dict(jsonrpc="2.0", method=method, params=params)
        if request_id is not None:
            body["id"] = request_id
        conn.request("POST", "/mcp", json.dumps(body).encode(), headers=dict(headers))
        response = conn.getresponse()
        if response.status in (401, 403, 429):
            return _BLOCKED
        if response.status not in ((202, 204) if request_id is None else (200,)):
            return _UNAVAILABLE
        raw = response.read(_MAX_BODY + 1)
        if len(raw) > _MAX_BODY:
            return "Web search page exceeded the size limit. No results available."
        if request_id is None:
            return None
        if method == "initialize":
            session = response.getheader("Mcp-Session-Id")
            if session is not None:
                if not re.fullmatch(r"[!-~]{1,512}", session):
                    return _BAD_PAGE
                headers["Mcp-Session-Id"] = session
        return _reply(raw, response.headers.get_content_type(), request_id)

    try:
        init = rpc("initialize", dict(protocolVersion=_PROTOCOL, capabilities={},
                                      clientInfo=dict(name="Lowen", version="1")), 1)
        if isinstance(init, str):
            return init
        if init.get("protocolVersion") != _PROTOCOL:
            return _BAD_PAGE
        headers["MCP-Protocol-Version"] = _PROTOCOL
        error = rpc("notifications/initialized", {})
        if error:
            return error
        arguments = dict(objective="Find primary and authoritative sources directly relevant to: " + query,
                         search_queries=[query])
        result = rpc("tools/call", dict(name="web_search", arguments=arguments), 2)
        return result if isinstance(result, str) else _results(result, query)
    except (ValueError, RecursionError):
        return _BAD_PAGE
    finally:
        # A session ID is ephemeral. End it on this connection only, without retrying.
        if "Mcp-Session-Id" in headers and conn.sock and time.monotonic() < deadline:
            try:
                conn.sock.settimeout(.25)
                conn.request("DELETE", "/mcp", headers=headers)
                conn.getresponse().close()
            except (OSError, http.client.HTTPException):
                pass
        conn.close()
