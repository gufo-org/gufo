"""A local server that answers like Hugging Face, and extensions that pin
models on it, for the tests of `gufo model` and `gufo serve`: /resolve
redirects to a CDN host that serves byte ranges."""
import hashlib
import http.server
import json
import random
import re
import threading

from http_fixtures import listen

REVISION = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_fixture_token"

# Two ranges of the downloader's 64 MiB chunks; the first breaks once.
FILES = {
    "weights/big.bin": random.Random(1).randbytes(70 << 20),
    "weights/config.json": b'{"fixture": true}\n',
    "extra.json": b'{"extra": true}\n',
    "gated.bin": b"gated\n",
}
BY_SHA = {hashlib.sha256(data).hexdigest(): data for data in FILES.values()}
requests = []  # (path, authorization, range)
broken = set()
# While clear, the first range of a file larger than 1 MiB waits.
gate = threading.Event()
gate.set()
# JSON answers of /api by path, for models a source resolves.
api = {}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        requests.append((self.path, self.headers.get("Authorization"), self.headers.get("Range")))
        if self.path.startswith("/api/"):
            answer = api.get(self.path.removeprefix("/api/"))
            return self.reply(404 if answer is None else 200, json.dumps(answer).encode())
        resolve = re.fullmatch(rf"/[^/]+/[^/]+/resolve/{REVISION}/(.+)", self.path)
        if resolve:
            name = resolve[1]
            if name not in FILES:
                return self.reply(404, b"")
            if name == "gated.bin" and self.headers.get("Authorization") != f"Bearer {TOKEN}":
                return self.reply(401, b"")
            sha = hashlib.sha256(FILES[name]).hexdigest()
            # Another host name: the token must not follow the redirect.
            port = self.server.server_address[1]
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{port}/cdn/{sha}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path.startswith("/cdn/"):
            data = BY_SHA.get(self.path[5:])
            if data is None:
                return self.reply(404, b"")
            begin, end = 0, len(data) - 1
            if (value := self.headers.get("Range")):
                first, last = value.removeprefix("bytes=").split("-")
                begin, end = int(first), min(int(last), len(data) - 1)
            body = data[begin:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {begin}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            first_range = begin == 0 and end > 1 << 20
            if first_range:
                gate.wait()
            if first_range and "big" not in broken:
                broken.add("big")
                self.wfile.write(body[:1 << 20])
                self.close_connection = True
                return None
            self.wfile.write(body)
            return None
        return self.reply(404, b"")

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def component(role, option, install, include, entry=None):
    item = {"role": role, "option": option, "install": install,
            "source": {"hf": "owner/repo", "revision": REVISION}, "include": include}
    if entry:
        item["entry"] = entry
    return item


def lock_entry(item):
    paths = sorted(p for p in FILES if any(
        p == g or (g.endswith("*") and p.startswith(g[:-1])) for g in item["include"]))
    return {"source": item["source"], "include": item["include"], "exclude": [],
            "files": [{"path": p, "size": len(FILES[p]),
                       "sha256": hashlib.sha256(FILES[p]).hexdigest()} for p in paths]}


def extension(store, name, models, lock):
    source = store / name / "source"
    source.mkdir(parents=True)
    (source / "extension.json").write_text(json.dumps({"schema": 1, "name": name, "version": "1.0.0",
                                                       "models": models}))
    (source / "models.lock.json").write_text(json.dumps({"schema": 1, "models": lock}))
    return {"name": name, "version": "1.0.0", "digest": "",
            "source": {"kind": "path", "location": str(source), "revision": ""}}


class Hub(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """A client that was stopped drops its connections."""


def start():
    """Serves the hub on a loopback port; returns the port and the servers.

    The redirect names localhost, which clients try on [::1] first, so the
    server answers on both loopback addresses of one port."""
    port, sockets = listen()
    servers = []
    for sock in sockets:
        server = Hub(sock.getsockname()[:2], Handler, False)
        server.socket.close()
        server.socket = sock
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return port, servers
