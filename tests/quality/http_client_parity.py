#!/usr/bin/env python3
"""Compares the Rust HTTP client with the frozen curl clients it replaced.

Each case runs http_client_parity once, with its own environment, against
local HTTP, HTTPS, HTTP proxy and SOCKS5 proxy fixtures that record every
request head: `eval` cases through the eval client, `image` cases through the
image URL download (addresses limited to 127.0.0.1). Both clients must give the
expected result (curl codes mapped to the Rust names) and send the same heads,
ignoring (and reporting) header order and case, Proxy-Connection and Expect.
Unknown differences fail."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

from http_fixtures import Server, close_hard, header, proxy, read_head, socks5, tls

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
IMAGE_FAILED = "cannot download image within size/time limits"


def origin(server, conn):
    head, rest = read_head(conn)
    if head is None:
        return None
    server.records.append(head)
    path = head[0].split(" ")[1]
    route = path.split("?")[0]
    if path == "/close-during-post":
        return close_hard(conn)
    if header(head, "expect"):
        conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
    length = int(header(head, "content-length") or 0)
    while len(rest) < length:
        chunk = conn.recv(65536)
        if not chunk:
            return None
        rest += chunk
    fixed = {
        "/close-before-head": b"",
        "/early-close": b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"partial\"",
        "/malformed": b"HTTP/1.1 200 OK\r\nNo colon\r\nContent-Length: 2\r\n\r\n{}",
        "/redirect": b"HTTP/1.1 302 Found\r\nLocation: /status/200\r\nContent-Length: 0\r\n\r\n",
        "/empty": b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        "/no-location": b"HTTP/1.1 302 Found\r\nContent-Length: 2\r\n\r\n{}"}
    status, extra, body = 200, b"", json.dumps({"path": path}).encode()
    if path in fixed:
        return conn.sendall(fixed[path])
    if path == "/stall":
        return time.sleep(2)
    if path == "/trickle":
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
        for _ in range(20):
            conn.sendall(b"x")
            time.sleep(0.05)
        return None
    if path.startswith("/big-"):
        chunked, block = path == "/big-chunked", b"x" * 1048576
        framing = b"Transfer-Encoding: chunked" if chunked else b"Content-Length: %d" % BIG
        conn.sendall(b"HTTP/1.1 200 OK\r\n%s\r\n\r\n" % framing)
        for sent in range(0, BIG, len(block)):
            part = block[:BIG - sent]
            conn.sendall(b"%x\r\n%s\r\n" % (len(part), part) if chunked else part)
        return conn.sendall(b"0\r\n\r\n" if chunked else b"")
    if path.startswith("/r/"):  # /r/<status>/<hex Location>
        _, _, code, location = path.split("/", 3)
        status, extra = int(code), b"Location: %s\r\n" % bytes.fromhex(location)
    elif path.startswith("/hop/") and int(path[5:]) > 0:
        status, extra = 302, b"Location: /hop/%d\r\n" % (int(path[5:]) - 1)
    elif route.startswith("/status/"):
        status = int(route.rsplit("/", 1)[1])
    elif path == "/echo":
        body = rest
    conn.sendall(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\n%s"
                 b"Content-Length: %d\r\n\r\n%s" % (status, extra, len(body), body))
    return None


def normalized(head):
    return head[0], sorted((k.lower(), v) for k, v in head[1] if k.lower() not in IGNORED)


def ignored(heads):
    """The differences the comparison ignored."""
    names = [[k for k, _ in head[1] if k.lower() not in IGNORED] for head in heads]
    found = {k.lower() for k, _ in heads[0][1]} ^ {k.lower() for k, _ in heads[1][1]}
    return (found & IGNORED) | ({"header order or case"} if names[0] != names[1] else set())


def outcome(result, connect_refusal=False):
    if "ok" in result:  # image
        return f"ok:{result['body_length']}" if result["ok"] else f"error:{result['error']}"
    if result["transport_ok"]:
        return f"status:{result['status_code']}"
    code = result["transport_code"]
    if code.startswith("curl_"):
        number = int(code[5:])
        mapped = (CONNECT_CODES if connect_refusal else {}).get(number, CURL_CODES.get(number))
        return mapped or f"unmapped:{code}"
    return code


def eval_cases(case, http, https, p, socks, fx, secure_port):
    ca = {"SSL_CERT_FILE": fx("ca.pem")}
    chat = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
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
         base=f"https://localhost:{secure_port}")
    case("https NIX_SSL_CERT_FILE over SSL_CERT_FILE", base=https,
         env={"NIX_SSL_CERT_FILE": fx("ca.pem"), "SSL_CERT_FILE": fx("self-signed.pem")})
    for name, cert in (("untrusted", "untrusted"), ("name mismatch", "wrong")):
        case(f"https {name}", "certificate_invalid", base=cert, env=ca)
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
    case("socks5 proxy", env={"http_proxy": f"socks5://{socks}"}, socks=1)
    case("socks5h proxy", path="/echo", method="POST", body=chat, base=https,
         env={**ca, "all_proxy": f"socks5h://u:p@{socks}"}, socks=1, **token)
    case("socks4 proxy", "proxy_unsupported", env={"http_proxy": f"socks4://{socks}"},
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
        port = http.rsplit(":", 1)[1]
        case(f"NO_PROXY={no_proxy!r} for {host}", expected, base=f"http://{host}:{port}",
             env={"http_proxy": p, "NO_PROXY": no_proxy}, via=via)
    case("no_proxy over NO_PROXY", env={"http_proxy": p, "no_proxy": "127.0.0.1", "NO_PROXY": "x"})


def image_cases(case, https, http, secure_port, p):
    """Image URLs go to the TLS origin; the filter allows 127.0.0.1 only."""
    def to(status, location):
        return f"/r/{status}/{location.encode().hex()}"
    ok = f"ok:{len(json.dumps({'path': '/status/200'}))}"
    case("image 200", ok, "/status/200")
    case("image 404", "error:" + IMAGE_FAILED, "/status/404")
    case("image 500", "error:" + IMAGE_FAILED, "/status/500")
    case("image empty body", "error:" + IMAGE_FAILED, "/empty")
    case("image 302 without Location", "ok:2", "/no-location")
    for status in (300, 301, 302, 303, 304, 307, 308):
        case(f"image {status} followed", ok, to(status, "/status/200"))
    for name, location in (("absolute", f"{https}/status/200"), ("relative", "../../status/200"),
                           ("dot segments", "/x/../status/./200"), ("query", "/status/200?q=a b"),
                           ("authority", f"//127.0.0.1:{secure_port}/status/200"),
                           ("localhost", f"https://localhost:{secure_port}/status/200"),
                           ("space", "/sp ace"), ("escapes", "/a%2fb?c=%2f+|{}")):
        case(f"image Location {name}", "ok", to(302, location))
    case("image 3 redirects", "ok", "/hop/3")
    case("image 4 redirects", "error:" + IMAGE_FAILED, "/hop/4")
    case("image downgrade to http", "error:" + IMAGE_FAILED, to(302, f"{http}/status/200"))
    case("image redirect to 127.0.0.2", "error:" + IMAGE_FAILED,
         to(302, f"https://127.0.0.2:{secure_port}/status/200"))
    case("image literal 127.0.0.2", "error:" + IMAGE_FAILED, "/",
         base=f"https://127.0.0.2:{secure_port}")
    case("image decimal 127.0.0.2", "error:" + IMAGE_FAILED, "/",
         base=f"https://2130706434:{secure_port}")
    case("image userinfo", "error:" + IMAGE_FAILED, "/status/200",
         base=f"https://user@127.0.0.1:{secure_port}")
    case("image http", "error:image URL must use HTTPS or a base64 data URL", "/", base=http)
    # curl sent these bytes raw; Rust percent-encodes them, as both do for redirects.
    case("image non-ASCII path", "ok", "/caf\u00e9 x", rust_only=True)
    case("image proxy ignored", ok, "/status/200", env={"https_proxy": p, "all_proxy": p})
    size = int(ok[3:])
    case("image budget exact", ok, "/status/200", budget=size)
    case("image budget by length", "error:" + IMAGE_FAILED, "/status/200", budget=size - 1)
    case("image budget chunked", "error:" + IMAGE_FAILED, "/big-chunked", budget=1 << 20)
    case("image stall", "error:" + IMAGE_FAILED, "/stall", timeout=300)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--profile", choices=("eval", "image"), action="append")
    args = parser.parse_args()
    fx = lambda name: os.path.join(args.fixtures, name)
    web = Server(origin)
    secure, untrusted, wrong = (Server(origin, tls(args.fixtures, c)) for c in
                                ("server.pem", "self-signed.pem", "wrong-name.pem"))
    prox, sox = Server(proxy), Server(socks5)
    servers = (web, secure, untrusted, wrong, prox, sox)
    http, https = f"http://127.0.0.1:{web.port}", f"https://127.0.0.1:{secure.port}"
    bases = {"untrusted": f"https://127.0.0.1:{untrusted.port}",
             "wrong": f"https://127.0.0.1:{wrong.port}"}
    cases = []

    def case(name, expected="status:200", path="/status/200", base=None, method="GET",
             body="", env=None, **opt):
        """opt: via (proxy requests per client), socks (SOCKS5 connections per
        client), mode (proxy CONNECT reply), timeout (ms), token, rust_only,
        ref (the reference's expected result), budget (image bytes)."""
        image = name.startswith("image")
        base = bases.get(base, base) or (https if image else http)
        env = env or {}
        if image:
            env = {"SSL_CERT_FILE": fx("ca.pem"), **env}
        cases.append((name, base, path, method, body, env, expected, opt))

    profiles = args.profile or ["eval", "image"]
    if "eval" in profiles:
        eval_cases(case, http, https, f"127.0.0.1:{prox.port}", f"127.0.0.1:{sox.port}", fx,
                   secure.port)
    if "image" in profiles:
        image_cases(case, https, http, secure.port, f"127.0.0.1:{prox.port}")
    base_env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    failures, notes, compared = [], set(), 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, base, path, method, request_body, env, expected, opt in cases:
            if sys.platform == "win32" and ("HTTP_PROXY" in env or len({*map(str.lower, env)}) < len(env)):
                continue  # Windows variable names ignore case.
            rust_only = opt.get("rust_only") or (sys.platform == "win32" and base.startswith("https"))
            with open(body_file := os.path.join(tmp, "body"), "w", encoding="utf-8") as f:
                f.write(request_body)
            for server in servers:
                server.records = []
            prox.mode = opt.get("mode", "ok")
            timeout = str(opt.get("timeout", 10000))
            if name.startswith("image"):
                command = [args.driver, "image", base + path, str(opt.get("budget", 1 << 20)), timeout]
            else:
                command = [args.driver, "eval", base, path, method, body_file, timeout,
                           opt.get("token", "")]
            command += ["rust-only"] if rust_only else []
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
                if got[client] != want and not (want == "ok" and got[client].startswith("ok:")):
                    problems.append(f"{client} {got[client]} != {want}")
            if not rust_only and all(r.get("ok", r.get("transport_ok")) for _, r in clients):
                for key in ("body_sha256", "body_length"):
                    if line["rust"].get(key) != line["reference"].get(key):
                        problems.append(f"{key} differs")
            for server, count in ((prox, opt.get("via", 0)), (sox, opt.get("socks", 0))):
                if len(server.records) != count * len(clients):
                    problems.append(f"proxy saw {len(server.records)} requests")
            for server in servers:
                heads = server.records
                if heads and not rust_only and server is not sox:
                    half = len(heads) // 2
                    if len(heads) % 2:
                        problems.append(f"{len(heads)} heads: {heads}")
                    for first, second in zip(heads[:half], heads[half:]):
                        compared += 1
                        if normalized(first) != normalized(second):
                            problems.append(f"heads differ: {first} vs {second}")
                        notes |= ignored([first, second])
                if server in (prox, sox) and "secret-token" in str(heads) and base.startswith("https"):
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
