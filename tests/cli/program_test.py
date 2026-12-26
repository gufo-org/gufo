#!/usr/bin/env python3
"""The gufo program from the outside: exit status, stdout and stderr.

`program.golden` holds one section per command line, recorded from the C++
`main`. `--record` prints a new one. A changed section is a changed behavior.
What extensions decide is masked, so one recording serves CPU and HIP builds.
The process checks below the command lines cover what a recording cannot:
closed pipes, signals and argument bytes.

Usage: program_test.py <path-to-gufo> [--record]
"""

import difflib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "functional"))
import own_runtime  # noqa: E402,F401

GOLDEN = Path(__file__).with_name("program.golden")
POSIX = os.name == "posix"
COMMANDS = ("serve", "prompt", "chat", "bench", "eval", "video", "transcribe",
            "speak", "decide", "diagnose", "extension", "model", "probe")
MODALITIES = ("llm", "tts", "asr", "video", "image", "embedding", "rerank",
              "decision", "audio-generation", "frame-postprocess",
              "object-generation")

# The command lines of the recording. A tuple's first item is the program
# name when it starts with "=".
COMMAND_LINES = [
    (), ("--help",), ("-h",), ("--help", "serve"), ("help",),
    ("--version",), ("-v",), ("-v", "ignored"),
    ("nope",), ("--nope",), ("",), ("help", "nope"), ("help", ""),
    ("--port", "1"), ("caffè",), ("help", "caffè"),
    *((command, "--help") for command in COMMANDS),
    *(("help", command) for command in COMMANDS),
    *((command, "--no-such-option") for command in COMMANDS),
    *((command,) for command in COMMANDS
      if command not in ("chat", "diagnose", "probe", "model", "extension")),
    *(("serve", modality, "--help") for modality in MODALITIES),
    *(("serve", modality) for modality in MODALITIES),
    *(("serve", modality, "--model", "missing.gguf")
      for modality in MODALITIES),
    ("serve", "help", "llm"), ("serve", "nope"),
    ("serve", "--port", "65536"), ("serve", "--log-level"),
    ("prompt", "--model", "missing.gguf", "hello"),
    ("prompt", "--model", "missing.gguf", ""),
    ("prompt", "--temperature", "x", "hello"),
    ("prompt", "--temperature", "0x1p-1", "--model", "missing.gguf", "a"),
    ("chat", "--model", "missing.gguf"),
    ("bench", "--model", "missing.gguf"), ("bench", "-p", "x"),
    ("video", "--model", "missing", "a cat"), ("video", "--frames", "x"),
    ("transcribe", "missing.wav"),
    ("transcribe", "--model", "missing", "missing.wav"),
    ("transcribe", "--model", "missing", "a.wav", "b.wav"),
    ("transcribe", "--model", "missing", "--format", "xml", "a.wav"),
    ("speak", "--model", "missing", "--output", "out.wav", "hello"),
    ("decide", "--model", "missing", "--request", "{}"),
    ("diagnose", "--section", "nope"), ("diagnose", "unexpected"),
    ("diagnose", "--validate-artifact", "missing.gguf"),
    ("probe", "unexpected"),
    ("extension", "nope"), ("extension", "install", "/missing", "--yes"),
    ("extension", "remove", "nope"),
    ("model", "nope"), ("model", "remove", "nope"),
    ("=gufo-server", "--help"), ("=gufo-server", "--no-such-option"),
    ("=gufo-server", "--model", "missing.gguf"), ("=/opt/caffè/gufo",),
    ("=", "--help"),
]


def environment(directory):
    """Nothing from the user's: no installed modules, models or settings."""
    keep = ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT", "SystemRoot", "TEMP",
            "TMP", "ASAN_OPTIONS", "LSAN_OPTIONS", "UBSAN_OPTIONS")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    env.update(HOME=directory, USERPROFILE=directory, LOCALAPPDATA=directory,
               XDG_DATA_HOME=directory, XDG_CACHE_HOME=directory,
               GUFO_EXTENSIONS_DIR=os.path.join(directory, "extensions"),
               GUFO_MODELS_DIR=os.path.join(directory, "models"),
               GUFO_EXTENSION_REGISTRY=os.path.join(directory, "index.json"),
               LC_ALL="C.UTF-8")
    return env


class Program:
    def __init__(self, binary, directory):
        self.binary = os.path.abspath(binary)
        self.directory = directory
        self.env = environment(directory)

    def options(self, **options):
        return dict(executable=self.binary, env=self.env, cwd=self.directory,
                    **options)

    def run(self, args, **options):
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE,
                   "stderr": subprocess.PIPE, "timeout": 60, **options}
        return subprocess.run(args, **self.options(**options))

    def start(self, args, **options):
        return subprocess.Popen(args, **self.options(**options))


def masked(data, directory):
    """What does not depend on the version, the machine or the build."""
    text = data.decode("utf-8", "backslashreplace").replace("\r\n", "\n")
    text = text.replace(directory, "<dir>")
    text = re.sub(r"(?m)^gufo version .*\n(?:.*\n)*", "gufo version <...>\n", text)
    text = re.sub(r"(?m)^(\[Model Load\]: )\S+ s", r"\1<n> s", text)
    # A provider's options and its reason to refuse a model differ with HIP.
    text = re.sub(r"\nProvider options:\n(?: .*\n)+", "", text)
    text = re.sub(r"(?m)^(Error (?:loading|enabling) [^:\n]+: ).*$", r"\1<...>",
                  text)
    # Other processes' GPU queues can add this warning.
    text = re.sub(r"(?m)^.*event=queue_budget_exceeded.*\n", "", text)
    # Depends on the locked-memory limit of the machine.
    text = re.sub(r"(?m)^.*cannot pin host memory.*\n", "", text)
    # Of a log line the event and its kind.
    return re.sub(r"(?m)^[\d-]+ [\d:]+ (\[[A-Z]+\] \[\w+\] event=\w+(?: kind=\w+)?).*$",
                  r"<time> \1", text)


def record(program):
    sections, seen = [], {}
    for line in COMMAND_LINES:
        name, args = "gufo", line
        if line and line[0].startswith("="):
            name, args = line[0][1:], line[1:]
        result = program.run([name, *args])
        body = f"exit {result.returncode}\n"
        for stream in ("stdout", "stderr"):
            text = masked(getattr(result, stream), program.directory)
            if text:
                end = "" if text.endswith("\n") else "<no newline>\n"
                body += f"--- {stream}\n{text}{end}"
        title = " ".join([name or "''", *(arg or "''" for arg in args)])
        first = seen.setdefault(body, title)
        sections.append(f"=== {title}\n"
                        + (body if first == title else f"as {first}\n"))
    return "".join(sections)


def closed_pipe(program, args):
    """The status of a run whose reader has left before the first byte."""
    reader, writer = os.pipe()
    os.close(reader)
    try:
        return program.run(args, stdout=writer).returncode
    finally:
        os.close(writer)


def check_streams(program):
    # Python starts children with the default SIGPIPE action, as a shell does.
    for args in (["--help"], ["--version"], ["serve", "--help"],
                 ["diagnose", "--section", "extensions"]):
        status = closed_pipe(program, ["gufo", *args])
        assert status == -signal.SIGPIPE, (args, status)
    # A parent that ignores SIGPIPE keeps it ignored.
    ignore = lambda: signal.signal(signal.SIGPIPE, signal.SIG_IGN)  # noqa: E731
    reader, writer = os.pipe()
    os.close(reader)
    status = program.run(["gufo", "--help"], stdout=writer,
                         preexec_fn=ignore).returncode
    os.close(writer)
    assert status == 0, status
    # No standard streams at all.
    closed = lambda: [os.close(fd) for fd in (0, 1, 2)]  # noqa: E731
    for args, expected in ((["gufo", "--help"], 0), (["gufo", "nope"], 2)):
        status = program.run(args, stdin=None, stdout=None, stderr=None,
                             preexec_fn=closed).returncode
        assert status == expected, (args, status)


def check_arguments(program):
    # argv reaches the commands byte for byte, also when it is not UTF-8.
    raw = b"no-\xff\xfe-such.gguf"
    result = program.run([b"gufo", b"prompt", b"--model", raw, b"hi"])
    assert result.returncode == 1 and raw in result.stderr, result
    long = "x" * 100_000
    result = program.run(["gufo", "prompt", "--model", long, "hi"])
    assert result.returncode == 1 and long.encode() in result.stderr
    result = program.run(["gufo", "prompt", "--model", "a b\n'\"c", "hi"])
    assert b"a b\n'\"c" in result.stderr, result.stderr


def check_signals(program):
    # `gufo eval` waits for a server that never answers; no handler is
    # installed, so the signal ends the process.
    for number in (signal.SIGINT, signal.SIGTERM):
        with socket.create_server(("127.0.0.1", 0)) as server:
            server.settimeout(60)
            port = server.getsockname()[1]
            process = program.start(
                ["gufo", "eval", "--base-url", f"http://127.0.0.1:{port}/v1",
                 "--output", "report.json"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            try:
                connection, _ = server.accept()
                process.send_signal(number)
                assert process.wait(60) == -number, process.returncode
                connection.close()
            finally:
                process.kill()
                process.wait()


def check_pinning(program):
    # The recording leaves this line out, which depends on the machine.
    if sys.platform != "linux":
        return
    import resource
    limit = 1 << 20
    hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    lower = lambda: resource.setrlimit(  # noqa: E731
        resource.RLIMIT_MEMLOCK, (limit, hard))
    serve = ["gufo", "serve", "llm", "--model", "missing.gguf"]
    result = program.run(serve, preexec_fn=lower)
    lines = re.findall(r"(?m)^.*cannot pin host memory.*$",
                       (result.stdout + result.stderr).decode())
    # CAP_IPC_LOCK lifts the limit; a sandbox can refuse io_uring.
    if lines or os.geteuid() != 0:
        assert len(lines) == 1, result
        level = "INFO" if "the system refuses it" in lines[0] else "WARN"
        assert f"[{level}] [memory]" in lines[0], lines
    result = program.run([*serve, "--log-level", "error"], preexec_fn=lower)
    assert b"cannot pin" not in result.stdout + result.stderr, result
    result = program.run(["gufo", "diagnose", "--section", "gpu", "--json"],
                         preexec_fn=lower)
    check, = (check for check in json.loads(result.stdout)["checks"]
              if check["name"] == "pinning")
    assert check["status"] == ("WARN" if lines else "PASS"), check


def main():
    with tempfile.TemporaryDirectory() as directory:
        directory = os.path.realpath(directory)
        Path(directory, "index.json").write_text('{"schema": 1, "extensions": {}}')
        program = Program(sys.argv[1], directory)
        if not POSIX:
            # The recording has POSIX system error texts and program names.
            for args, status in ((["--help"], 0), (["nope"], 2)):
                assert program.run(["gufo", *args]).returncode == status, args
            return
        recorded = record(program)
        if "--record" in sys.argv[2:]:
            sys.stdout.buffer.write(recorded.encode())
            return
        expected = GOLDEN.read_bytes().decode().replace("\r\n", "\n")
        if recorded != expected:
            sys.stdout.writelines(difflib.unified_diff(
                expected.splitlines(True), recorded.splitlines(True),
                "recorded from main", "this build"))
            raise SystemExit("the program's output changed")
        check_streams(program)
        check_arguments(program)
        check_signals(program)
        check_pinning(program)
    print("Program checks passed.")


if __name__ == "__main__":
    main()
