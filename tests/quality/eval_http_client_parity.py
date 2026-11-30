#!/usr/bin/env python3
"""Compares the Rust eval client with the frozen curl client it replaced.

Each case runs eval_http_client_parity once, with its own environment, against
local HTTP, HTTPS and HTTP proxy fixtures that record every request head. Both
clients must give the expected result (curl codes mapped to the Rust names) and
send the same heads, ignoring (and reporting) header order and case,
Proxy-Connection and Expect. Unknown differences fail."""

import argparse
import json
import os
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time

# curl's CURLcode -> the Rust client's names (docs/cli.md).
CURL_CODES = {
    1: "invalid_request", 3: "invalid_request", 43: "invalid_request", 5: "resolve_failed",
    6: "resolve_failed", 7: "connect_failed", 8: "protocol_error", 18: "response_incomplete",
    23: "response_too_large", 35: "tls_failed", 52: "response_incomplete", 55: "transfer_failed",
    56: "transfer_failed", 60: "certificate_invalid", 77: "tls_roots_unavailable",
    97: "proxy_failed"}
# CONNECT refusals: curl 8.22 reports a connect failure.
CONNECT_CODES = {7: "proxy_failed", 56: "proxy_failed"}
IGNORED = {"proxy-connection", "expect"}
CLEARED = ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy",
           "ALL_PROXY", "no_proxy", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
           "NIX_SSL_CERT_FILE", "CURL_CA_BUNDLE")
BIG = 64 * 1024 * 1024 + 1


def read_head(conn):
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return None, b""
        data += chunk
    head, rest = data.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    headers = [tuple(part.strip() for part in line.split(":", 1)) for line in lines[1:]]
    return (lines[0], headers), rest


def header(head, name):
    return next((v for k, v in head[1] if k.lower() == name), None)


def close_hard(conn):
    linger = struct.pack("HH" if sys.platform == "win32" else "ii", 1, 0)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
    conn.close()


class Server:
    """A loopback listener; each connection runs `handle` on its own thread."""

    def __init__(self, handle, context=None):
        self.handle, self.context, self.records, self.mode = handle, context, [], "ok"
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            conn, _ = self.sock.accept()
            threading.Thread(target=self.run, args=(conn,), daemon=True).start()

    def run(self, conn):
        try:
            if self.context:
                conn = self.context.wrap_socket(conn, server_side=True)
            self.handle(self, conn)
        except (OSError, ssl.SSLError):
            pass
        finally:
            conn.close()


def origin(server, conn):
    head, rest = read_head(conn)
    if head is None:
        return
    server.records.append(head)
    path = head[0].split(" ")[1]
    if path == "/close-during-post":
        return close_hard(conn)
    if header(head, "expect"):
        conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
    length = int(header(head, "content-length") or 0)
    while len(rest) < length:
        chunk = conn.recv(65536)
        if not chunk:
            return
        rest += chunk
    fixed = {
        "/close-before-head": b"",
        "/early-close": b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"partial\"",
        "/malformed": b"HTTP/1.1 200 OK\r\nNo colon\r\nContent-Length: 2\r\n\r\n{}",
        "/redirect": b"HTTP/1.1 302 Found\r\nLocation: /status/200\r\nContent-Length: 0\r\n\r\n"}
    if path in fixed:
        conn.sendall(fixed[path])
    elif path == "/stall":
        time.sleep(2)
    elif path == "/trickle":
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
        for _ in range(20):
            conn.sendall(b"x")
            time.sleep(0.05)
    elif path.startswith("/big-"):
        chunked, block = path == "/big-chunked", b"x" * 1048576
        framing = b"Transfer-Encoding: chunked" if chunked else b"Content-Length: %d" % BIG
        conn.sendall(b"HTTP/1.1 200 OK\r\n%s\r\n\r\n" % framing)
        for sent in range(0, BIG, len(block)):
            part = block[:BIG - sent]
            conn.sendall(b"%x\r\n%s\r\n" % (len(part), part) if chunked else part)
        conn.sendall(b"0\r\n\r\n" if chunked else b"")
    else:
        status = int(path.rsplit("/", 1)[1]) if path.startswith("/status/") else 200
        body = rest if path == "/echo" else json.dumps({"path": path}).encode()
        conn.sendall(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (status, len(body), body))


def pipe(source, target):
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    for sock in (source, target):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def proxy(server, conn):
    """CONNECT or absolute-form forwarding to the fixture origins; any target
    host goes to 127.0.0.1. `server.mode` refuses or stalls CONNECT."""
    head, rest = read_head(conn)
    if head is None:
        return
    server.records.append(head)
    method, target, version = head[0].split(" ")
    if method == "CONNECT":
        if server.mode == "stall":
            return time.sleep(2)
        if server.mode in ("403", "407"):
            return conn.sendall(b"HTTP/1.1 %s No\r\nContent-Length: 0\r\n\r\n" % server.mode.encode())
        port = int(target.rsplit(":", 1)[1])
        conn.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
    else:
        authority, _, path = target.split("://", 1)[1].partition("/")
        port = int(authority.rsplit(":", 1)[1]) if ":" in authority else 80
        lines = [f"{method} /{path} {version}"] + [f"{k}: {v}" for k, v in head[1]]
        rest = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + rest
    upstream = socket.create_connection(("127.0.0.1", port))
    upstream.sendall(rest)
    back = threading.Thread(target=pipe, args=(upstream, conn))
    back.start()
    pipe(conn, upstream)
    back.join()
    upstream.close()


def normalized(head):
    return head[0], sorted((k.lower(), v) for k, v in head[1] if k.lower() not in IGNORED)


def ignored(heads):
    """The differences the comparison ignored."""
    names = [[k for k, _ in head[1] if k.lower() not in IGNORED] for head in heads]
    found = {k.lower() for k, _ in heads[0][1]} ^ {k.lower() for k, _ in heads[1][1]}
    return (found & IGNORED) | ({"header order or case"} if names[0] != names[1] else set())


def outcome(result, connect_refusal=False):
    if result["transport_ok"]:
        return f"status:{result['status_code']}"
    code = result["transport_code"]
    if code.startswith("curl_"):
        number = int(code[5:])
        mapped = (CONNECT_CODES if connect_refusal else {}).get(number, CURL_CODES.get(number))
        return mapped or f"unmapped:{code}"
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--fixtures", required=True)
    args = parser.parse_args()
    fx = lambda name: os.path.join(args.fixtures, name)

    def tls(cert):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(fx(cert), fx("server.key"))
        return context

    web = Server(origin)
    secure, untrusted, wrong = (Server(origin, tls(c)) for c in
                                ("server.pem", "self-signed.pem", "wrong-name.pem"))
    prox = Server(proxy)
    http = f"http://127.0.0.1:{web.port}"
    https = f"https://127.0.0.1:{secure.port}"
    p = f"127.0.0.1:{prox.port}"
    ca = {"SSL_CERT_FILE": fx("ca.pem")}
    chat = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
    cases = []

    def case(name, expected="status:200", path="/status/200", base=http, method="GET",
             body="", env=None, **opt):
        """opt: via (proxy requests per client), mode (proxy CONNECT reply),
        timeout (ms), token, rust_only, ref (the reference's expected result)."""
        cases.append((name, base, path, method, body, env or {}, expected, opt))

    token = {"token": "secret-token"}
    case("get 200")
    case("get 404", "status:404", "/status/404")
    case("get 500", "status:500", "/status/500")
    case("302 not followed", "status:302", "/redirect")
    case("post echo", path="/echo", method="POST", body=chat)
    case("post empty", path="/echo", method="POST")
    case("post token", path="/echo", method="POST", body=chat, **token)
    case("get token", path="/models", **token)
    case("base path", path="models", base=http + "/v1/")
    case("https SSL_CERT_FILE", base=https, env=ca)
    case("https localhost", path="/echo", method="POST", body=chat, env=ca,
         base=f"https://localhost:{secure.port}")
    case("https NIX_SSL_CERT_FILE over SSL_CERT_FILE", base=https,
         env={"NIX_SSL_CERT_FILE": fx("ca.pem"), "SSL_CERT_FILE": fx("self-signed.pem")})
    case("https untrusted", "certificate_invalid", base=f"https://127.0.0.1:{untrusted.port}",
         env=ca)
    case("https name mismatch", "certificate_invalid", base=f"https://127.0.0.1:{wrong.port}",
         env=ca)
    # libcurl leaves an empty bundle to OpenSSL's default paths.
    case("https no roots", "tls_roots_unavailable", base=https,
         env={"SSL_CERT_FILE": os.devnull}, ref="certificate_invalid")
    case("http_proxy", env={"http_proxy": p}, via=1)
    case("http_proxy post", path="/echo", method="POST", body=chat,
         env={"http_proxy": f"http://{p}"}, via=1, **token)
    case("HTTP_PROXY ignored", env={"HTTP_PROXY": p})
    case("HTTPS_PROXY", base=https, env={**ca, "HTTPS_PROXY": p}, via=1)
    case("https_proxy", path="/echo", method="POST", body=chat, base=https,
         env={**ca, "https_proxy": f"http://{p}"}, via=1, **token)
    case("https_proxy over HTTPS_PROXY", base=https, via=1,
         env={**ca, "https_proxy": p, "HTTPS_PROXY": "http://127.0.0.1:9"})
    case("ALL_PROXY", env={"ALL_PROXY": p}, via=1)
    case("all_proxy over ALL_PROXY", env={"all_proxy": p, "ALL_PROXY": "127.0.0.1:9"}, via=1)
    case("empty http_proxy", env={"http_proxy": "", "all_proxy": p}, via=1)
    case("empty all_proxy", env={"all_proxy": "", "ALL_PROXY": p}, via=1)
    case("unreachable proxy", "connect_failed", env={"http_proxy": "127.0.0.1:9"})
    case("proxy user:pass", env={"http_proxy": f"http://user:pass@{p}"}, via=1)
    case("proxy user only", env={"http_proxy": f"http://user@{p}"}, via=1)
    case("proxy percent-encoded", base=https, via=1,
         env={**ca, "https_proxy": f"http://us%40er:p%3As%20s@{p}"})
    case("CONNECT 403", "proxy_failed", base=https, env={**ca, "https_proxy": p}, via=1,
         mode="403")
    case("CONNECT 407", "proxy_failed", base=https, via=1, mode="407",
         env={**ca, "https_proxy": f"http://user:bad@{p}"})
    case("CONNECT stall", "request_timeout", base=https, env={**ca, "https_proxy": p}, via=1,
         mode="stall", timeout=300)
    case("socks5 proxy", "proxy_unsupported", env={"http_proxy": f"socks5://{p}"},
         rust_only=True)
    case("socks5h proxy", "proxy_unsupported", env={"all_proxy": f"socks5h://{p}"},
         rust_only=True)
    case("https proxy", "proxy_unsupported", base=https,
         env={**ca, "https_proxy": f"https://{p}"}, rust_only=True)
    case("stall", "request_timeout", "/stall", timeout=300)
    case("stall post", "request_timeout", "/stall", method="POST", body=chat, timeout=300)
    case("trickle", "request_timeout", "/trickle", timeout=300)
    case("early close", "response_incomplete", "/early-close")
    case("close before head", "response_incomplete", "/close-before-head")
    case("malformed head", "protocol_error", "/malformed")
    case("close during post", "transfer_failed", "/close-during-post", method="POST",
         body="x" * (8 << 20))
    case("body cap by length", "response_too_large", "/big-length")
    case("body cap chunked", "response_too_large", "/big-chunked")
    for no_proxy, host, via in (
            ("*", "127.0.0.1", 0), ("127.0.0.1", "127.0.0.1", 0), ("127.0.0.0/8", "127.0.0.1", 0),
            ("10.0.0.0/8,127.0.0.2", "127.0.0.1", 1), ("localhost", "localhost", 0),
            (".localhost", "localhost", 0), ("LOCALHOST.", "localhost", 0),
            ("calhost", "localhost", 1), ("other.invalid, localhost", "localhost", 0),
            ("other.invalid localhost", "localhost", 1), ("example.invalid", "sub.example.invalid", 0),
            (".example.invalid", "sub.example.invalid", 0), ("ample.invalid", "sub.example.invalid", 1),
            ("sub.example.invalid", "example.invalid", 1), ("", "127.0.0.1", 1)):
        expected = "status:200" if via or "invalid" not in host else "resolve_failed"
        case(f"NO_PROXY={no_proxy!r} for {host}", expected, base=f"http://{host}:{web.port}",
             env={"http_proxy": p, "NO_PROXY": no_proxy}, via=via)
    case("no_proxy over NO_PROXY", env={"http_proxy": p, "no_proxy": "127.0.0.1", "NO_PROXY": "x"})
    base_env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    failures, notes, compared = [], set(), 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, base, path, method, request_body, env, expected, opt in cases:
            if sys.platform == "win32" and ("HTTP_PROXY" in env or len({*map(str.lower, env)}) < len(env)):
                continue  # Windows variable names ignore case.
            rust_only = opt.get("rust_only") or (sys.platform == "win32" and base.startswith("https"))
            with open(body_file := os.path.join(tmp, "body"), "w", encoding="utf-8") as f:
                f.write(request_body)
            for server in (web, secure, untrusted, wrong, prox):
                server.records = []
            prox.mode = opt.get("mode", "ok")
            command = [args.driver, base, path, method, body_file, str(opt.get("timeout", 10000)),
                       opt.get("token", "")] + (["rust-only"] if rust_only else [])
            started = time.monotonic()
            run = subprocess.run(command, env={**base_env, **env}, capture_output=True, text=True,
                                 timeout=60, check=True)
            seconds = time.monotonic() - started
            time.sleep(0.05)  # Let the fixtures record any late head.
            problems, got, line = [], {}, json.loads(run.stdout)
            clients = [("rust", line["rust"])] + ([] if rust_only else [("reference", line["reference"])])
            for client, result in clients:
                got[client] = outcome(result, client == "reference" and "mode" in opt)
                want = opt.get("ref", expected) if client == "reference" else expected
                if got[client] != want:
                    problems.append(f"{client} {got[client]} != {want}")
            if not rust_only and line["rust"]["transport_ok"] and line["reference"]["transport_ok"]:
                for key in ("body_sha256", "body_length"):
                    if line["rust"][key] != line["reference"][key]:
                        problems.append(f"{key} differs")
            if len(prox.records) != opt.get("via", 0) * len(clients):
                problems.append(f"proxy saw {len(prox.records)} requests")
            for server in (web, secure, untrusted, wrong, prox):
                heads = server.records
                if len(heads) == 2 and not rust_only:
                    compared += 1
                    if normalized(heads[0]) != normalized(heads[1]):
                        problems.append(f"heads differ: {heads[0]} vs {heads[1]}")
                    notes |= ignored(heads)
                if server is prox and base.startswith("https") and "secret-token" in str(heads):
                    problems.append("the bearer token reached the proxy")
            if "timeout" in opt and seconds > 5:
                problems.append(f"took {seconds:.1f} s")
            print(f"{'FAIL' if problems else 'ok':4} {name}: {got} {'; '.join(problems)}")
            failures += [f"{name}: {'; '.join(problems)}"] if problems else []
    print(f"{len(cases)} cases, {compared} request-head pairs compared")
    print("ignored head differences: " + (", ".join(sorted(notes)) or "none"))
    print("\n".join(["FAILED:"] + failures) if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
