"""Read one public HTTPS page as inert text for standalone chat."""
import http.client
from html.parser import HTMLParser
import ipaddress
import re
import socket
import zlib
from urllib.parse import quote, urljoin, urlsplit

from lowen.web_search import _MAX_BODY, _TIMEOUT, _passage, _result_url, _run_web, _tls_context

_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
_BLOCKED = "Tool failed: only public HTTPS pages on port 443 are supported."


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = []
        self.parts = []
        self.main = []
        self.in_main = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "template", "svg", "noscript", "iframe", "nav", "footer", "form"):
            self.skip.append(tag)
        elif tag == "main" and not self.skip:
            self.in_main = True

    def handle_endtag(self, tag):
        if self.skip and self.skip[-1] == tag:
            self.skip.pop()
        elif tag == "main" and not self.skip:
            self.in_main = False

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data)
            if self.in_main:
                self.main.append(data)


def _public(ip):
    addr = ipaddress.ip_address(ip)
    if addr.version == 6 and (addr.ipv4_mapped or addr.sixtofour or addr.teredo
                              or addr in ipaddress.ip_network("64:ff9b::/96")):
        return False
    return addr.is_global and not (addr.is_multicast or addr.is_reserved or addr.is_unspecified)


class _BlockedAddress(ValueError):
    pass


class _Connection(http.client.HTTPSConnection):
    def connect(self):
        # Check the whole DNS answer and connect to the checked sockaddr without resolving again.
        # TLS still verifies the original hostname and sends it as SNI.
        addresses = socket.getaddrinfo(self.host + ".", 443, type=socket.SOCK_STREAM)
        if not addresses or any(not _public(a[4][0]) for a in addresses):
            raise _BlockedAddress(_BLOCKED)
        error = None
        for family, kind, proto, _, address in addresses[:4]:
            raw = socket.socket(family, kind, proto)
            try:
                raw.settimeout(self.timeout)
                raw.connect(address)
                self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
                return
            except OSError as exc:
                error = exc
                raw.close()
        raise error


def _fetch(url, focus=""):
    original = None
    for _ in range(3):
        if _result_url(url) != url:
            return _BLOCKED
        parts = urlsplit(url)
        host = parts.hostname.encode("idna").decode("ascii").lower()
        if (parts.scheme != "https" or parts.port not in (443, None)
                or not re.fullmatch(r"[a-z0-9.-]+\.[a-z][a-z0-9-]*", host)
                or parts.path.startswith("//")):
            return _BLOCKED
        if original is None:
            original = host
        elif host.removeprefix("www.") != original.removeprefix("www."):
            return "Tool failed: cross-site redirect refused."
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="/?%:@!$&'()*+,;=-._~")
        conn = _Connection(host, timeout=_TIMEOUT, context=_tls_context())
        try:
            conn.request("GET", path, headers={"Accept": ", ".join(_TYPES), "Accept-Encoding": "gzip, identity",
                                               "User-Agent": "Lowen/0.1 (page reader)"})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status != 200:
                return f"Tool failed: page returned HTTP {response.status}."
            mime = response.headers.get_content_type()
            encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
            if mime not in _TYPES or encoding not in ("identity", "gzip"):
                return "Tool failed: expected HTML or plain text (identity or gzip)."
            raw = response.read(_MAX_BODY + 1)
            if len(raw) > _MAX_BODY:
                return "Tool failed: page exceeds 512 KiB."
            if encoding == "gzip":
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
                try:
                    raw = decoder.decompress(raw, _MAX_BODY + 1)
                except zlib.error:
                    return "Tool failed: invalid gzip page."
                if len(raw) > _MAX_BODY:
                    return "Tool failed: page exceeds 512 KiB."
                if not decoder.eof or decoder.unused_data:
                    return "Tool failed: incomplete or unsupported gzip page."
            charset = response.headers.get_content_charset() or "utf-8"
            if charset not in ("utf-8", "utf8", "iso-8859-1", "windows-1252", "us-ascii"):
                charset = "utf-8"
            text = raw.decode(charset, errors="replace")
        except _BlockedAddress:
            return _BLOCKED
        finally:
            conn.close()
        if mime != "text/plain":
            page = _Page()
            page.feed(text)
            page.close()
            text = " ".join(page.main or page.parts)
        text = _passage(" ".join(text.split()), focus, 4096)
        if not text:
            return "Tool failed: no readable text found."
        return f"Page extract from {url}\n{text}"
    return "Tool failed: too many redirects."


def web_fetch(url, *, focus=""):
    """Use the same single network slot and wall-clock timeout as search."""
    return _run_web(lambda: _fetch(url, focus), "fetch")
