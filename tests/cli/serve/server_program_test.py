#!/usr/bin/env python3
"""How `gufo serve` starts and ends as a process, whatever model it serves.

`server_program.golden` holds what a server with a rerank model that needs no
weights (services_program.cpp) prints, answers and exits with on SIGINT and
SIGTERM, idle and with requests running, after a second signal, with a taken
port, after a device loss while another request does not end, and when a launch
fails. `--record` prints a new one. A changed section is a changed behavior.

Usage: server_program_test.py <program> [--record]
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import os
from pathlib import Path
import re
import signal
import socket
import sys
import tempfile
import time

from services_program_test import Server, command, compare, masked

GOLDEN = Path(__file__).with_name("server_program.golden")
SIGNALS = {"SIGINT": signal.SIGINT, "SIGTERM": signal.SIGTERM}


def signalled(server, *numbers):
    """Sends the first signal once the server handles signals, and the others
    after it logged the first."""
    status = Path(f"/proc/{server.process.pid}/status")
    mask = 1 << (numbers[0] - 1)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        caught = re.search(r"SigCgt:\s*(\w+)", status.read_text())
        if caught is None or int(caught[1], 16) & mask:
            break
        time.sleep(0.001)
    server.process.send_signal(numbers[0])
    for number in numbers[1:]:
        server.wait("event=shutdown_requested")
        server.process.send_signal(number)


def settled(text):
    """Without what depends on which of two threads is first."""
    return re.sub(r"(status=499 .*outcome=|request=r1 .*status=503 .*outcome=)"
                  r"(completed|disconnected)",
                  r"\1<either>", text)


def started(program, directory, *options):
    server = Server(program, "rerank", directory, *options)
    server.listening()
    return server


def idle(program, directory, name):
    server = started(program, directory)
    signalled(server, SIGNALS[name])
    return server.end(stop=False)


def busy(program, directory, name, tasks, again=()):
    """A signal while requests run, one after the other began."""
    server = started(program, directory)
    clients = []
    for number, task in enumerate(tasks, 1):
        clients.append(server.send(task))
        deadline = time.monotonic() + 30
        while sum("began" in line for line in server.lines) < number:
            assert time.monotonic() < deadline, server.lines
            time.sleep(0.001)
    signalled(server, SIGNALS[name], *again)
    out = ""
    for task, client in zip(tasks, clients):
        with contextlib.closing(client):
            try:
                answer = client.recv(1 << 16).split(b"\r\n", 1)[0].decode()
            except OSError as error:
                answer = type(error).__name__
        out += f"the client of '{task}' reads: {answer!r}\n"
    return out + settled(server.end(stop=False))


def refused_after(program, directory):
    """A connection that arrives while the last request ends."""
    server = started(program, directory)
    with contextlib.closing(server.send("hold")):
        server.wait("began")
        signalled(server, signal.SIGTERM)
        server.wait("event=shutdown_requested")
        time.sleep(0.05)
        try:
            with contextlib.closing(socket.create_connection(
                    ("127.0.0.1", server.port), 5)) as late:
                late.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                answer = repr(late.recv(1 << 16))
        except OSError as error:
            answer = type(error).__name__
        text = settled(server.end(stop=False))
    return f"a late client reads: {answer}\n{text}"


def taken_port(program, directory):
    with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as owner:
        port = str(owner.getsockname()[1])
        return command(program, directory, "serve", "rerank", "--model",
                       f"{directory}/model", "--host", "127.0.0.1", "--port",
                       port).replace(port, "<port>")


def during_unload(program, directory):
    """The server no longer handles signals while its model unloads."""
    server = started(program, directory)
    out = f"answer: {server.post('unload slowly')}\n"
    signalled(server, signal.SIGTERM)
    server.wait("unloading")
    server.process.send_signal(signal.SIGTERM)
    return out + server.end(stop=False)


def lost(program, directory, task, options=()):
    """A device loss while another request runs. One that does not end holds
    the server until the forced exit."""
    server = started(program, directory, *options)
    with contextlib.closing(server.send(task)):
        server.wait("began")
        client = server.send("lose")
        with contextlib.closing(client):
            begin = time.monotonic()
            text = server.end(stop=False)
            took = time.monotonic() - begin
    return (f"{'at the time limit' if took > 9 else 'at once'}\n"
            + settled(text))


def failed(program, directory):
    model = ("serve", "rerank", "--model")
    return "".join(command(program, directory, *line) for line in (
        ("serve", "rerank"), (*model, f"{directory}/refused"),
        (*model, f"{directory}/unknown"),
        (*model, f"{directory}/model", "--host", "192.0.2.1"),
        (*model, f"{directory}/model", "--max-connections", "0"),
        (*model, f"{directory}/broken")))


def no_thread(program, directory):
    """No memory for the stack of the thread that watches for signals."""
    return command(program, directory, "serve", "rerank", "--model",
                   f"{directory}/model", "--host", "127.0.0.1", "--port", "0",
                   env={"RUST_MIN_STACK": str(1 << 60)})


def scenarios(program, directory):
    here = (program, directory)
    for name in SIGNALS:
        yield f"{name}, idle", idle, (*here, name)
        yield f"{name}, a request waits", busy, (*here, name, ["wait"])
        yield f"{name}, a request holds", busy, (*here, name, ["hold"])
    yield ("SIGTERM twice", busy,
           (*here, "SIGTERM", ["hold"], [signal.SIGTERM]))
    yield ("SIGTERM, then SIGINT", busy,
           (*here, "SIGTERM", ["hold"], [signal.SIGINT]))
    yield "SIGTERM while the model unloads", during_unload, here
    yield "a late client", refused_after, here
    yield "a taken port", taken_port, here
    yield "device lost, a request waits", lost, (*here, "wait")
    yield "device lost, a request hangs", lost, (*here, "hang")
    yield "failed launches", failed, here
    yield "no thread for signals", no_thread, here


def main():
    if os.name != "posix":
        return 0
    program = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        for name in ("model", "refused", "unknown", "broken"):
            Path(directory, name).mkdir()
        with ThreadPoolExecutor(6) as pool:
            results = [(name, pool.submit(run, *args))
                       for name, run, args in scenarios(program, directory)]
            try:
                actual = {name: masked(result.result(), directory)
                          for name, result in results}
            finally:
                for process in Server.running:
                    process.kill()
    return compare(actual, GOLDEN)


if __name__ == "__main__":
    sys.exit(main())
