#!/usr/bin/env python3
"""Pinned contract: measure_overhead's reuse-mode retry may never re-send a
request the server already began serving.

`interface_bench.measure_overhead` retries once when a *reused* keep-alive
socket fails, because such a socket may have died between responses (the
idle-close race): the server demonstrably never accepted that request, so
re-sending it is safe. The TimeoutError branch states the binding invariant
that governs the retry - "retrying would send the request twice" - and the
fresh branch re-raises instead of retrying. A response whose head parsed but
whose body ended at EOF proves the opposite about the failed request: the
server received it and had started serving it (read_body raises
"connection closed inside response body" after read_head succeeded). Under
the documented no-double-send invariant such a truncation must surface as an
error on a reused socket exactly like the identical truncation on a fresh
socket, and the server must observe one parsed HTTP request line per
reported request.

The oracle is deliberately server-side and independent of the client's
bookkeeping: a loopback HTTP/1.1 test server counts every request line it
parses and decides, per connection, whether a delivery is complete or
truncated after its announced `Content-Length` head.

Controls pin the surrounding contract so a fix must gate the retry on
delivery state rather than tinker with counts or disable retrying outright:

* healthy keep-alive reuse completes with exactly one delivery per request;
* a truncated *first* delivery (fresh socket) already raises today and must
  keep raising - the parity reference for the defect;
* the idle-close race (full response, socket then closed without announcing
  `Connection: close`) must still reconnect and succeed, as
  interface_bench_test.py pins;
* the defect case: a delivery truncated after its head on a reused socket
  must raise, and the server must have parsed exactly `requests` lines.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import signal
import socketserver
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import interface_bench

CHECK_ID = "GF0009"
WATCHDOG_SECONDS = 110

CONTRACT = json.dumps({
    "candidate": "GF0009",
    "function": "gufo.interface_bench.measure_overhead",
    "invariants": [
        "one server-side delivery per reported request: the count of HTTP "
        "request lines parsed by the server equals the requests parameter",
        "a response truncated after its head (Content-Length N, fewer than "
        "N body bytes, then close) surfaces as an error on a reused socket, "
        "in parity with the same truncation on a fresh socket",
        "the documented idle-close race still reconnects and succeeds: a "
        "full response followed by a silent close does not fail the run",
    ],
    "parameters": {
        "defect": {"path": "/v1/models", "requests": 2, "reuse": True,
                   "timeout": 5.0,
                   "server": "first response complete, second truncated"},
        "control_healthy": {"requests": 2, "reuse": True,
                            "server": "complete keep-alive responses"},
        "control_fresh_truncated": {"requests": 1, "reuse": True,
                                    "server": "first response truncated"},
        "control_idle_close": {"requests": 3, "reuse": True,
                               "server": "complete response then silent close"},
    },
}, sort_keys=True)
CONTRACT_SHA256 = hashlib.sha256(CONTRACT.encode("utf-8")).hexdigest()

MODELS_BODY = b'{"object":"list","data":[{"id":"test-model"}]}'

_record_emitted = False


def emit(status: str) -> None:
    """Print the single check record for this run, exactly once."""
    global _record_emitted
    if _record_emitted:
        return
    _record_emitted = True
    print("GUFO_CHECK " + json.dumps({
        "case_id": CHECK_ID,
        "status": status,
        "contract_sha256": CONTRACT_SHA256,
        "executed": True,
    }, sort_keys=True), flush=True)


class DeliveryServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, truncate: str) -> None:
        super().__init__(("127.0.0.1", 0), _DeliveryHandler)
        # never | silent | first | second, interpreted per connection.
        self.truncate = truncate
        self.parsed: list[str] = []
        self.lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def record(self, path: str) -> None:
        with self.lock:
            self.parsed.append(path)

    def parsed_snapshot(self) -> list[str]:
        with self.lock:
            return list(self.parsed)

    def handle_error(self, request, client_address):
        # A failed delivery makes the client close early; the reset that
        # follows is expected, not a server failure.
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


class _DeliveryHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server = self.server
        assert isinstance(server, DeliveryServer)
        buffer = bytearray()
        served = 0
        while True:
            while b"\r\n\r\n" not in buffer:
                chunk = self.request.recv(4096)
                if not chunk:
                    return
                buffer.extend(chunk)
            end = buffer.find(b"\r\n\r\n")
            request_line = bytes(buffer[:end]).split(b"\r\n")[0]
            del buffer[:end + 4]
            path = request_line.split(b" ")[1].decode("ascii")
            server.record(path)
            served += 1
            head = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(MODELS_BODY)}\r\n"
                "Connection: keep-alive\r\n\r\n"
            ).encode("ascii")
            truncated = (
                (server.truncate == "first" and served == 1)
                or (server.truncate == "second" and served == 2)
            )
            if truncated:
                # Announce the head, deliver half the promised body, then
                # close: the request demonstrably reached the server and was
                # being served when its delivery broke.
                self.request.sendall(head + MODELS_BODY[:len(MODELS_BODY) // 2])
                return
            self.request.sendall(head + MODELS_BODY)
            if server.truncate == "silent":
                # The idle-close race the retry branch exists for: closing
                # without announcing `Connection: close`.
                return


@contextlib.contextmanager
def running(truncate: str):
    server = DeliveryServer(truncate)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def overhead(server: DeliveryServer, *, requests: int, reuse: bool):
    return interface_bench.measure_overhead(
        interface_bench.Endpoint.parse(server.url),
        path="/v1/models",
        requests=requests,
        reuse=reuse,
        timeout=5.0,
    )


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def control_healthy_reuse() -> None:
    with running("never") as server:
        result = overhead(server, requests=2, reuse=True)
        parsed = server.parsed_snapshot()
    expect(parsed == ["/v1/models", "/v1/models"],
           f"healthy reuse deliveries: {parsed}")
    expect(result["requests"] == 2, f"requests field: {result}")
    expect(result["reconnects"] == 0, f"healthy keep-alive reconnected: {result}")
    expect(result["connectionReused"], f"healthy keep-alive not reused: {result}")


def control_fresh_truncated_raises() -> None:
    # Parity reference: today a truncation on the first (fresh) request
    # already raises. The reused-socket case must behave the same.
    with running("first") as server:
        try:
            overhead(server, requests=1, reuse=True)
        except ConnectionError as exception:
            parsed = server.parsed_snapshot()
            expect(parsed == ["/v1/models"],
                   f"fresh truncation deliveries: {parsed}")
            print("  fresh-socket truncation surfaced as "
                  f"{type(exception).__name__}: {exception}")
            return
        raise AssertionError("a truncated response on a fresh socket was accepted")


def control_idle_close_retries() -> None:
    # Counterweight to the defect: with only the pre-delivery idle race the
    # retry is desired (pinned by interface_bench_test.py) and must succeed.
    with running("silent") as server:
        result = overhead(server, requests=3, reuse=True)
        parsed = server.parsed_snapshot()
    expect(parsed == ["/v1/models"] * 3, f"idle-close deliveries: {parsed}")
    expect(not result["connectionReused"], f"idle-close reused: {result}")
    expect(result["reconnects"] == 2, f"idle-close reconnects: {result}")


def defect_reused_truncation() -> None:
    problems: list[str] = []
    raised: ConnectionError | None = None
    result = None
    with running("second") as server:
        try:
            result = overhead(server, requests=2, reuse=True)
        except ConnectionError as exception:
            raised = exception
        parsed = server.parsed_snapshot()
    print(f"  defect case: raised={type(raised).__name__ if raised else None}"
          f" report={result}")
    print(f"  defect case: server parsed {parsed}")
    if raised is None:
        problems.append(
            "a response truncated after its head on a reused socket was "
            "silently absorbed by a second send instead of surfacing as an "
            "error (a fresh socket raises for the same response)"
        )
    if len(parsed) != 2:
        problems.append(
            f"server parsed {len(parsed)} request lines for requests=2; "
            "expected exactly one delivery per reported request"
        )
    if problems:
        raise AssertionError("; ".join(problems))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("defect", "control"),
                        default="defect")
    args = parser.parse_args(argv)
    cases = [
        control_healthy_reuse,
        control_fresh_truncated_raises,
        control_idle_close_retries,
    ]
    if args.case == "defect":
        cases.append(defect_reused_truncation)
    failures = 0
    for case in cases:
        try:
            case()
        except AssertionError as exception:
            failures += 1
            print(f"FAILED {case.__name__}: {exception}")
    if failures:
        print(f"{failures} of {len(cases)} cases failed")
        emit("fail")
        return 1
    print(f"{len(cases)} of {len(cases)} cases passed")
    emit("pass")
    return 0


def _watchdog(signum, frame):
    raise TimeoutError(f"check exceeded its {WATCHDOG_SECONDS}s watchdog")


if __name__ == "__main__":
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _watchdog)
        signal.alarm(WATCHDOG_SECONDS)
    try:
        status = main(sys.argv[1:])
    except BaseException:
        traceback.print_exc()
        emit("fail")
        status = 1
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
    raise SystemExit(status)
