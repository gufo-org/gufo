#!/usr/bin/env python3
"""Checks `gufo model` downloads and the extension registry download against
results recorded from the curl implementation #1510 replaced.

model_download_driver runs the Hugging Face exports of the Rust extension
manager (src/ext/extension_manager/src/transfer): the Hub GET, the ranged,
resumable download and the path escape; the registry case runs
`gufo extension list`. Fixtures answer like Hugging Face: /resolve
redirects through a relative hop to a CDN on another host with a signed-like
query. Each case records its result and every request head, ports replaced
by names. --record writes the expected file from a build of the curl
implementation; otherwise results must match it, except for the documented
differences in KNOWN. Unknown differences fail. `fetch expired.bin` and
`fetch corrupt.bin` were recorded from this implementation: when two chunks met
an expired CDN location, the curl one failed with HTTP 410 for the second, and
after a SHA-256 mismatch it fetched every range twice."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "support"))
from http_fixtures import Server, header, proxy, read_head, tls

REVISION = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_fixture_token"
CHUNK = 1 << 20
FILES = {name: random.Random(name).randbytes(size) for name, size in (
    ("big.bin", 5 * CHUNK // 2), ("short.bin", 5 * CHUNK // 2), ("gone.bin", 5 * CHUNK // 2),
    ("whole.bin", 5 * CHUNK // 2), ("nope.bin", 5 * CHUNK // 2), ("expired.bin", 5 * CHUNK // 2),
    ("corrupt.bin", 5 * CHUNK // 2), ("small.bin", 1000),
    ("gated.bin", 100), ("wrongsize.bin", 3 * CHUNK))}
# The query of a signed CDN location: escapes in both cases, '+', '|', '{}', a space.
SIGNED = "?X-Sig=a%2fb%2F+c|{}&e= x"
INDEX = json.dumps({"schema": 1, "extensions": {"demo": {
    "source": "https://example.invalid/demo", "description": "Demo", "releases": []}}}).encode()
# case -> (key, the value this implementation gives, why it differs).
KNOWN = {
    "get limit": ("error", "cannot read https://127.0.0.1:{E}/api/big: response_too_large",
                  "error texts are the client's code names instead of curl's messages"),
    "get https downgrade": ("error", "cannot read https://127.0.0.1:{E}/api/downgrade: redirect_refused",
                            "error texts are the client's code names"),
    "get 31 redirects": ("error", "cannot read https://127.0.0.1:{E}/api/hop/31: too_many_redirects",
                         "error texts are the client's code names"),
    "registry downgrade": ("warning", "Warning: cannot fetch the extension registry "
                           "https://127.0.0.1:{E}/registry/down: redirect_refused",
                           "error texts are the client's code names"),
    "registry 404": ("warning", "Warning: cannot fetch the extension registry "
                     "https://127.0.0.1:{E}/registry/404: HTTP 404", "error texts are the client's code names"),
    "registry too large": ("warning", "Warning: cannot fetch the extension registry "
                           "https://127.0.0.1:{E}/registry/big: response_too_large",
                           "error texts are the client's code names"),
}
lock = threading.Lock()
once = set()
signed = {}  # name -> CDN locations handed out


def sign(name):
    """A new location per resolve, as signed URLs are."""
    with lock:
        signed[name] = signed.get(name, 0) + 1
        return f"{SIGNED}&n={signed[name]}"


def first(key):
    with lock:
        seen = key in once
        once.add(key)
    return not seen


def reply(conn, status, body=b"", extra=""):
    # Each connection serves one request, so curl must not reuse it.
    extra += f"Connection: close\r\nContent-Length: {len(body)}\r\n"
    conn.sendall(f"HTTP/1.1 {status} X\r\n{extra}\r\n".encode() + body)


def hub(server, conn):
    """The Hub API, /resolve, the registry index and the CDN, by path."""
    head, _ = read_head(conn)
    if head is None:
        return None
    server.records.append(head)
    path = head[0].split(" ")[1]
    route = path.split("?")[0]
    if route.startswith("/api/hop/"):
        hops = int(route[9:])
        return reply(conn, 302, extra=f"Location: {hops - 1}\r\n") if hops else reply(conn, 200, b"[]")
    simple = {"/api/ok": (200, b'{"ok":true}'), "/api/404": (404, b"no"), "/api/big": (200, b"x" * 2000),
              "/index.json": (200, INDEX), "/registry/404": (404, b"no"),
              "/registry/big": (200, b" " * (17 << 20))}
    if route in simple:
        return reply(conn, *simple[route])
    moved = {"/api/away": f"{server.peer}/api/back", "/api/back": f"{server.peer}/api/ok",
             "/api/downgrade": f"http://127.0.0.1:{server.plain}/api/ok",
             "/api/upgrade": f"{server.secure}/api/ok", "/registry/ok": "../index.json",
             "/registry/down": f"http://127.0.0.1:{server.plain}/index.json"}
    if route in moved:
        return reply(conn, 302, extra=f"Location: {moved[route]}\r\n")
    prefix = f"/owner/repo/resolve/{REVISION}/"
    if route.startswith(prefix) or route.startswith("/hop/"):
        name = route.rsplit("/", 1)[1]
        if name not in FILES:
            return reply(conn, 404)
        if name == "gated.bin" and header(head, "authorization") != f"Bearer {TOKEN}":
            return reply(conn, 401)
        if name == "wrongsize.bin":
            return reply(conn, 206, b"x", f"Content-Range: bytes 0-0/{len(FILES[name]) + 1}\r\n")
        if route.startswith(prefix):
            return reply(conn, 302, extra=f"Location: /hop/{name}\r\n")
        query = sign(name) if name == "expired.bin" else SIGNED
        location = f"{server.cdn}/cdn/{name}{query}"
        return reply(conn, 302, extra=f"Location: {location}\r\n")
    if route.startswith("/cdn/") and route[5:] in FILES:
        name, data = route[5:], FILES[route[5:]]
        begin, end = 0, len(data) - 1
        if value := header(head, "range"):
            begin, end = (int(x) for x in value.removeprefix("bytes=").split("-"))
        chunk = end > 0
        if name == "nope.bin" and chunk:
            return reply(conn, 416)
        # Both later chunks meet the first location expired.
        if name == "expired.bin" and chunk and begin > 0 and path.endswith("&n=1"):
            return reply(conn, 410)
        if name == "gone.bin" and chunk and begin == CHUNK and first(name):
            return reply(conn, 410)
        if name == "small.bin" or (name == "whole.bin" and chunk and begin == 0 and first(name)):
            return reply(conn, 200, data)
        body = data[begin:end + 1]
        # The first download of each range is damaged; the hash check refetches.
        if name == "corrupt.bin" and chunk and first(f"{name}{begin}"):
            body = bytes(len(body))
        extra = f"Content-Range: bytes {begin}-{end}/{len(data)}\r\n"
        if name == "short.bin" and chunk and begin == 0 and first(name):
            conn.sendall(f"HTTP/1.1 206 X\r\n{extra}Connection: close\r\n"
                         f"Content-Length: {len(body)}\r\n\r\n".encode())
            return conn.sendall(body[:len(body) // 2])
        return reply(conn, 206, body, extra)
    return reply(conn, 404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--gufo", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    web, secure = Server(hub), Server(hub, tls(args.fixtures, "server.pem"))
    cdn, prox = Server(hub, tls(args.fixtures, "server.pem")), Server(proxy)
    names = {"E": secure, "W": web, "C": cdn, "P": prox}
    for server in (web, secure, cdn):
        server.plain, server.secure = web.port, f"https://127.0.0.1:{secure.port}"
        server.cdn = f"https://localhost:{cdn.port}"
    # The token leaves the endpoint for another host, then comes back to it.
    web.peer, secure.peer = f"http://localhost:{web.port}", f"https://localhost:{cdn.port}"
    cdn.peer = f"https://127.0.0.1:{secure.port}"
    endpoint, plain = f"https://127.0.0.1:{secure.port}", f"http://127.0.0.1:{web.port}"
    cases = []

    def case(name, command, env=None):
        cases.append((name, command, env or {}))

    def fetch(name, connections=4):
        data = FILES[name]
        return ["fetch", "{store}", str(connections), str(CHUNK), "owner/repo", REVISION, name,
                str(len(data)), hashlib.sha256(data).hexdigest()]

    token = {"HF_TOKEN": TOKEN}
    case("get token", ["get", f"{endpoint}/api/ok", "1000"], token)
    case("get relative hops", ["get", f"{endpoint}/api/hop/3", "1000"], token)
    case("get token leaves and returns", ["get", f"{endpoint}/api/away", "1000"], token)
    case("get 404", ["get", f"{endpoint}/api/404", "1000"])
    case("get limit", ["get", f"{endpoint}/api/big", "1000"])
    case("get https downgrade", ["get", f"{endpoint}/api/downgrade", "1000"])
    case("get http endpoint upgrade", ["get", f"{plain}/api/upgrade", "1000"],
         {"HF_ENDPOINT": plain, **token})
    case("get http endpoint downgrade", ["get", f"{endpoint}/api/downgrade", "1000"],
         {"HF_ENDPOINT": plain})
    case("get 30 redirects", ["get", f"{endpoint}/api/hop/30", "1000"])
    case("get 31 redirects", ["get", f"{endpoint}/api/hop/31", "1000"])
    case("get https_proxy", ["get", f"{endpoint}/api/ok", "1000"],
         {"https_proxy": f"127.0.0.1:{prox.port}", **token})
    case("get http_proxy", ["get", f"{plain}/api/ok", "1000"],
         {"HF_ENDPOINT": plain, "http_proxy": f"127.0.0.1:{prox.port}", **token})
    case("get NO_PROXY", ["get", f"{endpoint}/api/ok", "1000"],
         {"https_proxy": f"127.0.0.1:{prox.port}", "NO_PROXY": "127.0.0.1"})
    for name in ("big.bin", "small.bin", "short.bin", "gone.bin", "whole.bin", "nope.bin", "expired.bin", "corrupt.bin",
                 "wrongsize.bin", "gated.bin"):
        case(f"fetch {name}", fetch(name), token if name != "gated.bin" else {})
    case("fetch missing", fetch("big.bin")[:6] + ["missing.bin", "1", "0" * 64])
    case("fetch http endpoint through http_proxy", fetch("big.bin", 2),
         {"HF_ENDPOINT": plain, "http_proxy": f"127.0.0.1:{prox.port}", **token})
    case("escape every byte", ["escape", bytes(range(256)).hex()])
    for name in ("ok", "404", "down", "big"):
        case(f"registry {name}".replace("big", "too large").replace("down", "downgrade"),
             ["registry", f"{endpoint}/registry/{name}"])
    base_env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
                and k not in ("SSL_CERT_DIR", "NIX_SSL_CERT_FILE", "CURL_CA_BUNDLE", "HF_TOKEN")}
    results, failures = {}, []

    def label(text):
        for key, server in names.items():
            for host in ("127.0.0.1", "localhost"):
                text = text.replace(f"{host}:{server.port}", f"{host}:{{{key}}}")
        return text

    with tempfile.TemporaryDirectory() as tmp:
        for index, (name, command, env) in enumerate(cases):
            once.clear()
            signed.clear()
            for server in names.values():
                server.records = []
            root = os.path.join(tmp, str(index))
            os.makedirs(os.path.join(root, "hub"))
            env = {**base_env, "HF_ENDPOINT": endpoint, "HF_HOME": root, "SSL_CERT_FILE":
                   os.path.join(args.fixtures, "ca.pem"), "GUFO_EXTENSIONS_DIR": os.path.join(root, "x"),
                   "HF_HUB_CACHE": os.path.join(root, "hub"), **env}
            if command[0] == "registry":
                env["GUFO_EXTENSION_REGISTRY"] = command[1]
                run = subprocess.run([args.gufo, "extension", "list"], env=env, capture_output=True,
                                     text=True, timeout=120)
                row = next((" ".join(line.split()) for line in run.stdout.splitlines() if "demo" in line), None)
                warning = next((line for line in run.stderr.splitlines() if "registry" in line), None)
                result = {"code": run.returncode, "row": row, "warning": warning and label(warning)}
            else:
                command = [part.replace("{store}", os.path.join(root, "store")) for part in command]
                run = subprocess.run([args.driver, *command], env=env, capture_output=True, text=True,
                                     timeout=300)
                result = json.loads(label(run.stdout))
            requests = sorted(label(f"{key} {head[0]} " + json.dumps(sorted(
                (k.lower(), v) for k, v in head[1] if k.lower() != "proxy-connection")))
                for key, server in names.items() for head in server.records)
            results[name] = {"result": result, "requests": requests}
            if args.record:
                print(f"recorded {name}: {result}")
    if args.record:
        with open(args.expected, "w", encoding="utf-8") as out:
            json.dump(results, out, indent=1, sort_keys=True)
            out.write("\n")
        return 0
    with open(args.expected, encoding="utf-8") as source:
        expected = json.load(source)
    for name, got in results.items():
        want = json.loads(json.dumps(expected.get(name)))
        notes = []
        if name in KNOWN and want:
            key, value, reason = KNOWN[name]
            notes.append(f"{key}: {want['result'][key]!r} -> {value!r} ({reason})")
            want["result"][key] = value
        problems = [] if got == want else [f"expected {want}, got {got}"]
        print(f"{'FAIL' if problems else 'ok':4} {name} {'; '.join(notes + problems)}")
        failures += [name] if problems else []
    print(f"{len(results)} cases; " + ("FAILED: " + ", ".join(failures) if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
