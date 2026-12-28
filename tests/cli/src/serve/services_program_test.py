#!/usr/bin/env python3
"""`gufo serve embedding|rerank|decision` and `gufo decide` from the outside.

`services_program.golden` holds what processes with models that need no
weights (services_program.cpp) print, answer and exit with: loads, requests,
clients that leave, a stop while a request runs, a lost device and a restart.
`--record` prints a new one. A changed section is a changed behavior. Without
HIP no embedding model loads, so a CPU build compares only how that fails.

Usage: services_program_test.py <program> [--hip] [--record]
"""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import difflib
import http.client
import itertools
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

GOLDEN = Path(__file__).with_name("services_program.golden")
ENV = {key: value for key, value in os.environ.items()
       if key not in ("HOST", "PORT", "GPU_MAX_HW_QUEUES")}
# Prompts of an embedding checkpoint, by directory; the first ones are wrong.
WRONG_PROMPTS = {
    "malformed": '{"prompts":', "empty": "",
    "duplicate": '{"prompts":{"a":"1","a":"2"}}',
    "trailing": '{"prompts":{}} x)', "array": '{"prompts":["q: "]}',
    "number": '{"prompts":{"fine":"x","query":3}}'}
PROMPTS = {"null": '{"prompts":null}', "list": '[{"prompts":3}]',
           "prompts": '{"prompts":{"query":"q: ","caf\\u00e9":"c: "}}'}
LONG = ("a-served-name-longer-than-an-inline-buffer",
        "an-alias-longer-than-an-inline-buffer")
PATHS = {"embedding": "/v1/embeddings", "rerank": "/v1/rerank",
         "decision": "/v1/systemone"}
POSIX = os.name == "posix"
QUIET_PORTS = itertools.count(random.randrange(20000, 30000))


def body(kind, task):
    if kind == "embedding":
        return json.dumps({"input": task})
    if kind == "rerank":
        return json.dumps({"query": task, "documents": ["a", "abc"]})
    return json.dumps({"do": task})


def masked(text, directory):
    for old, new in (
            (directory, "<dir>"),
            (r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", ""),
            (r"[^\n]*event=queue_budget[^\n]*\n", ""),
            (r"[^\n]*cannot pin host memory[^\n]*\n", ""),
            (r"127\.0\.0\.1:\d+", "<address>"), (r"port=\d+", "port=N"),
            (r"req[-_][0-9a-f-]+", "<id>"),
            (r" (?:gpu|gtt)_\w+=\d+", ""),
            (r'"created":\d+', '"created":N'),
            (r"(\w+_(?:mib|ms|us|seconds))=[\d.]+", r"\1=N"),
            (r"\d+(?:\.\d+)?(?:e-\d+)? ?ms\b", "N ms")):
        text = re.sub(re.escape(old) if old == directory else old, new, text)
    return text if POSIX else as_posix(text)


def as_posix(text):
    """What Windows writes in another way, and nothing else of a line: the
    separator before a file of a model directory, and one error of bind()."""
    text = re.sub(r"(<dir>/\w+)\\(\w+\.json: )", r"\1/\2", text)
    return re.sub(r"(bind\(\) failed on [\d.:]+) \([^\n]* \(os error 10049\)\)",
                  r"\1 (Cannot assign requested address (os error 99))", text)


def counts(metrics):
    """The status, and the samples that are not zero and do not depend on the
    clock."""
    status, text = metrics.split(" ", 1)
    return f"metrics: {status}\n" + "".join(
        f"  {line}\n" for line in text.splitlines()
        if line and not line.startswith("#") and not line.endswith(" 0")
        and "_seconds_bucket" not in line and "_seconds_sum" not in line)


def quiet_port():
    """A free port that the system does not choose for port 0, so that no
    test which runs at the same time has it."""
    while True:
        port = next(QUIET_PORTS)
        with contextlib.suppress(OSError):
            socket.create_server(("127.0.0.1", port)).close()
            return port


class Server:
    """One `gufo serve` process; its log arrives line by line."""

    running = []

    def __init__(self, program, kind, directory, *options, model="model",
                 environment=()):
        # The log tells the port that the system chose; a quiet server gets one.
        self.logs = "--log-level" not in options
        self.port = 0 if self.logs else quiet_port()
        self.kind = kind
        self.directory = directory
        self.lines = []
        self.changed = threading.Condition()
        self.process = subprocess.Popen(
            [program, "serve", kind, "--model", f"{directory}/{model}",
             "--host", "127.0.0.1", "--port", str(self.port), *options],
            env={**ENV, **dict(environment)}, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        Server.running.append(self.process)
        self.reader = threading.Thread(target=self.read)
        self.reader.start()

    def read(self):
        for line in self.process.stdout:
            with self.changed:
                self.lines.append(line.decode("utf-8", "backslashreplace"))
                self.changed.notify_all()

    def wait(self, text):
        with self.changed:
            if not self.changed.wait_for(
                    lambda: any(text in line for line in self.lines), 30):
                raise AssertionError(f"no '{text}' in:\n{''.join(self.lines)}")

    def settled(self):
        """Until every request so far has logged its end, which a client can
        be ahead of."""
        def open_requests():
            ids = {event: {found[1] for line in self.lines if (
                found := re.search(rf"request=(\S+) event={event}", line))}
                for event in ("received", "completed")}
            return ids["received"] - ids["completed"]

        with self.changed:
            if not self.changed.wait_for(lambda: not open_requests(), 30):
                raise AssertionError(
                    f"no end of {open_requests()} in:\n{''.join(self.lines)}")

    def listening(self):
        self.wait("event=listening")
        self.port = next(int(found[1]) for line in self.lines if (
            found := re.search(r"event=listening.*127\.0\.0\.1:(\d+)", line)))

    def first(self, ask):
        """The first answer of a server whose log may not tell when it
        listens."""
        if self.port == 0:
            self.listening()
        deadline = time.monotonic() + 30
        while True:
            try:
                return ask()
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.01)

    def polled(self, method, path, status):
        """Whether an answer has no line in the log."""
        return status != 404 and path in ("/health", "/ready", "/metrics")

    def ask(self, method, path, data=None, headers=(), shown=()):
        """The status, the `shown` headers and the body."""
        logged = f"event=completed method={method} path={path} "
        before = sum(logged in line for line in self.lines)
        connection = http.client.HTTPConnection("127.0.0.1", self.port,
                                                timeout=30)
        with contextlib.closing(connection):
            connection.request(method, path, data,
                               {"Connection": "close", **dict(headers)})
            response = connection.getresponse()
            answer = " ".join((str(response.status), *(
                f"{name}={response.headers[name]}" for name in shown
                if name in response.headers),
                response.read().decode("utf-8", "backslashreplace")))
        if self.logs and not self.polled(method, path, response.status):
            # The reply can be here before its line, and the next line first.
            with self.changed:
                assert self.changed.wait_for(lambda: before < sum(
                    logged in line for line in self.lines), 30), logged
        return answer

    def post(self, task):
        return self.ask("POST", PATHS[self.kind], body(self.kind, task))

    def send(self, task):
        """Sends a request whose answer nobody has read yet."""
        data = body(self.kind, task).encode()
        client = socket.create_connection(("127.0.0.1", self.port), 30)
        client.sendall(
            f"POST {PATHS[self.kind]} HTTP/1.1\r\nHost: x\r\n"
            f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        return client

    def stop(self):
        """Asks the server to stop. It answers before it handles signals, so
        wait for that where the system tells."""
        status = Path(f"/proc/{self.process.pid}/status")
        mask = 1 << (signal.SIGTERM - 1)
        deadline = time.monotonic() + 30
        while status.exists() and time.monotonic() < deadline:
            caught = re.search(r"SigCgt:\s*(\w+)", status.read_text())
            if caught is None or int(caught[1], 16) & mask:
                break
            time.sleep(0.001)
        self.process.send_signal(signal.SIGTERM)

    def end(self, stop=True):
        """The exit status and the log."""
        if stop:
            self.stop()
        status = self.process.wait(30)
        self.reader.join()
        self.process.stdout.close()
        return f"exit={status}\n" + "".join(
            "  | " + line for line in self.lines)


def lifecycle(program, kind, directory):
    server = Server(program, kind, directory)
    server.listening()
    out = []
    for method, path in (("GET", "/health"), ("GET", "/ready"),
                         ("GET", "/v1/models"), ("GET", PATHS[kind]),
                         ("GET", "/v1/nothing"), ("POST", "/v1/completions")):
        out.append(f"{method} {path}: {server.ask(method, path)}\n")
    for task in ("answer", "fail", "throw", "refuse"):
        out.append(f"{task}: {server.post(task)}\n")
    out.append(f"not JSON: {server.ask('POST', PATHS[kind], '{')}\n")
    out.append(counts(server.ask("GET", "/metrics")))
    return "".join(out) + server.end()


def named(program, kind, directory):
    server = Server(program, kind, directory, "--served-model-name", "first",
                    "--served-model-name", "second", "--log-level", "error",
                    "--fake-size", "3")
    models = server.first(lambda: server.ask("GET", "/v1/models"))
    request = json.loads(body(kind, "answer"))
    out = [f"models: {models}\n"]
    for name in ("first", "second", "third"):
        answer = server.ask("POST", PATHS[kind],
                            json.dumps({**request, "model": name}))
        out.append(f"{name}: {answer}\n")
    return "".join(out) + server.end()


def at_once(program, kind, directory):
    server = Server(program, kind, directory, "--log-level", "error")
    expected = server.first(lambda: server.post("answer"))
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: server.post("answer"), range(64)))
    same = sum(answer == expected for answer in answers)
    metrics = counts(server.ask("GET", "/metrics"))
    status = server.end().split("\n", 1)[0]
    began = sum("began answer" in line for line in server.lines)
    return f"same answers={same} began={began}\n{metrics}{status}\n"


def client_leaves(program, kind, directory):
    server = Server(program, kind, directory)
    server.listening()
    client = server.send("hold" if kind == "decision" else "wait")
    server.wait("began")
    client.close()
    server.wait("finished" if kind == "decision" else "cancelled")
    server.wait("event=completed")
    out = f"after: {server.post('answer')}\n"
    out += counts(server.ask("GET", "/metrics"))
    return out + server.end()


def stop_while_running(program, kind, directory, task):
    server = Server(program, kind, directory)
    server.listening()
    with contextlib.closing(server.send(task)) as client:
        server.wait("began")
        server.stop()
        with contextlib.suppress(OSError):
            answer = client.recv(1 << 16).split(b"\r\n", 1)[0].decode()
            out = f"the client reads: {answer!r}\n"
    return out + server.end(stop=False)


def device_lost(program, kind, directory):
    server = Server(program, kind, directory)
    server.listening()
    answer = server.post("lose")
    log = server.end(stop=False)
    # The request reports the lost device before it logs its end, unless the
    # listener's regular check was first: then either line can come first. List
    # the end after the report.
    end = re.search(r".* event=completed .*\n", log)
    if end:
        log = re.sub(r".* event=device_lost_shutdown .*\n",
                     lambda report: report[0] + end[0],
                     log.replace(end[0], "", 1))
    return f"lose: {answer}\n" + log


def restart(program, kind, directory):
    """The same model twice, one process after the other."""
    out = ""
    for _ in range(2):
        server = Server(program, kind, directory)
        server.listening()
        out += f"answer: {server.post('answer')}\n" + server.end()
    return out


def command(program, directory, *args, data="", posix=False, env=None):
    """What a program that ends by itself does. With `posix`, its text or
    status is of the system; the recording marks it, and Windows skips it."""
    if posix and not POSIX:
        return ""
    result = subprocess.run([program, *args], env={**ENV, **(env or {})}, input=data.encode(),
                            capture_output=True, timeout=30)
    streams = "".join(
        f"  {name}| {line}\n"
        for name, stream in (("out", result.stdout), ("err", result.stderr))
        for line in stream.decode("utf-8", "backslashreplace").splitlines())
    shown = " ".join(arg.replace(directory, "<dir>") for arg in args)
    mark = "[POSIX] " if posix else ""
    return f"{mark}{shown}\nexit={result.returncode}\n{streams}"


def loads(program, kind, directory):
    """Launches that end without a server."""
    serve = ("serve", kind)
    model = (*serve, "--model")
    lines = [serve, (*model, f"{directory}/refused"),
             (*model, f"{directory}/unknown"),
             (*model, f"{directory}/model", "--host", "bad"),
             (*model, f"{directory}/model", "--port", "70000")]
    lines += [(*model, f"{directory}/refused", "--fake-size", "x"),
              (*model, f"{directory}/refused", "--fake-size", "3"),
              (*model, f"{directory}/model", "--host", "192.0.2.1"),
              (*model, f"{directory}/broken")]
    if kind != "embedding":
        # An embedding provider has no check of its own for missing files.
        lines.append((*model, f"{directory}/incomplete"))
    else:
        lines += [(*model, f"{directory}/{name}") for name in WRONG_PROMPTS]
        lines += [(*model, f"{directory}/{name}", "--default-prompt-name",
                   "nope") for name in ("model", "prompts")]
    if kind == "decision":
        lines.append((*model, f"{directory}/model", "--context", "0"))
    return "".join(command(program, directory, *line) for line in lines)


def starts(program, kind, directory):
    """Launches that end with a server: what it is called and logs."""
    def names(*given):
        return [text for name in given
                for text in ("--served-model-name", name)]

    lines = [("model",), ("unnamed",), ("unnamed", "--log-level", "error"),
             ("unnamed", *names("first", "second", "third")),
             ("model", *names("", "second")), ("model", *names(*LONG)),
             ("model", "--fake-size", "3")]
    if kind == "embedding":
        lines += [("null",), ("list",),
                  ("prompts", "--default-prompt-name", "query")]
    if kind == "decision":
        lines.append(("model", "--mmproj", "side.gguf", "--context", "4096"))
        # A model with a default context of its own.
        lines += [("long",), ("long", "--context", "4096")]
    out = ""
    for name, *options in lines:
        server = Server(program, kind, directory, *options, model=name)
        models = server.first(lambda: server.ask("GET", "/v1/models"))
        out += f"{' '.join((name, *options))}: {models}\n{server.end()}"
    return out


def decide(program, directory):
    model = ("decide", "--model", f"{directory}/model")
    lines = '{"do":"print"}\n{"do":"list"}\n{"do":"print"}\n{"do":"null"}\n'
    jsonl = '{"q":1}\n\n{"q":"caf\u00e9"}\n{"do":"refuse"}\n{"q":2}\n'
    return "".join(
        command(program, directory, *args, data=data) for args, data in (
            (("decide",), ""), ((*model, "--context", "0"), ""),
            (model, '{"q":1,"model":"mine"}'), ((*model, "--jsonl"), jsonl),
            ((*model, "--fake-size", "3"), '{"q":1}'),
            ((*model, "--fake-size", "x"), "{}"),
            (model, "{"), (model, ""), (model, '{"do":"refuse"}'),
            (model, '{"do":"throw"}'), (model, '{"do":"silent"}'),
            ((*model, "--jsonl"), lines),
            ((*model, "--request", f"{directory}/missing.json"), ""),
            (("decide", "--model", f"{directory}/refused"), "{}"),
            (("decide", "--model", f"{directory}/unknown"), "{}"),
            (("decide", "--model", f"{directory}/incomplete"), "{}"),
            ((*model, "--mmproj", "side.gguf", "--context", "77"), "{}"),
            (("decide", "--model", f"{directory}/long"), "{}"),
            (("decide", "--model", f"{directory}/long", "--context", "77"),
             "{}"),
            (model, '{"text":"caf\\u00e9","n":[1,2.5,-0.0,1e300],"o":{"a":null}}'),
            (("decide", "--model", f"{directory}/broken"), "{}")))


def scenarios(program, directory, hip):
    build = "HIP" if hip else "CPU"
    yield (f"embedding loads ({build})", loads,
           (program, "embedding", directory))
    for kind in ("embedding", "rerank", "decision"):
        if kind != "embedding":
            yield f"{kind} loads", loads, (program, kind, directory)
        elif not hip:
            continue
        if not POSIX:
            # No signal asks a server to stop there.
            continue
        yield f"{kind} starts", starts, (program, kind, directory)
        yield f"{kind} lifecycle", lifecycle, (program, kind, directory)
        yield f"{kind} names", named, (program, kind, directory)
        yield f"{kind} requests at once", at_once, (program, kind, directory)
        yield (f"{kind} client leaves", client_leaves,
               (program, kind, directory))
        for task in ("hold",) if kind == "decision" else ("wait", "hold"):
            yield (f"{kind} stop during '{task}'", stop_while_running,
                   (program, kind, directory, task))
        yield f"{kind} restart", restart, (program, kind, directory)
        if kind != "decision":
            yield (f"{kind} device lost", device_lost,
                   (program, kind, directory))
    yield "decide", decide, (program, directory)


def sections(text):
    """Of a recording; off POSIX without what it marks."""
    if not POSIX:
        text = re.sub(r"(?m)^\[POSIX\] .*\nexit=.*\n(?:  .*\n)*", "", text)
    parts = re.split(r"(?m)^=== (.*) ===\n", text)[1:]
    return dict(zip(parts[::2], parts[1::2]))


def compare(actual, golden):
    """Prints the sections, or how they differ from the recorded ones."""
    if "--record" in sys.argv:
        sys.stdout.write("".join(
            f"=== {name} ===\n{text}" for name, text in actual.items()))
        return 0
    expected = sections(golden.read_text(encoding="utf-8"))
    failed = [name for name, text in actual.items()
              if expected.get(name) != text]
    for name in failed:
        sys.stdout.writelines(difflib.unified_diff(
            expected.get(name, "").splitlines(True),
            actual[name].splitlines(True), f"{name} (recorded)", name))
    print(f"{len(actual) - len(failed)} of {len(actual)} sections match")
    return 1 if failed else 0


def main():
    program = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        for name in ("model", "unnamed", "long", "refused", "unknown", "incomplete",
                     "broken"):
            Path(directory, name).mkdir()
        for name, text in (*WRONG_PROMPTS.items(), *PROMPTS.items()):
            Path(directory, name).mkdir()
            Path(directory, name, "config_sentence_transformers.json"
                 ).write_text(text)
        jobs = list(scenarios(program, directory, "--hip" in sys.argv))
        # Each has processes and a port of its own.
        with ThreadPoolExecutor(4) as pool:
            results = [(name, pool.submit(run, *args))
                       for name, run, args in jobs]
            try:
                actual = {name: masked(result.result(), directory)
                          for name, result in results}
            finally:
                # A failed scenario leaves its server, which holds a thread.
                for process in Server.running:
                    process.kill()
    return compare(actual, GOLDEN)


if __name__ == "__main__":
    sys.exit(main())
