#!/usr/bin/env python3
"""`gufo transcribe` of the actual program, with the model of fixture/, which
needs no weights: exit codes, output and signals as recorded.

    program_test.py <gufo> [--record]
"""
import difflib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
# A cache in the source tree would be a directory without a component.
sys.dont_write_bytecode = True
import program_test as program_checks  # noqa: E402

GOLDEN = HERE / "program.golden"
AUDIO = HERE.parents[2] / "functional/fixtures/audio/clear-english-voice.wav"
JSON = ("--format", "json")


def model(behavior):
    return ("--model", f"fixture-{behavior}")


TEXT = model("text")
COMMAND_LINES = [
    # The order of the checks.
    (), ("a.wav",), ("--fixture=maybe",), ("--fixture", "--fixture", *TEXT),
    ("--fixture=maybe", "--no-such-option"), TEXT, (*TEXT, "a.wav", "b.wav"),
    (*TEXT, "--audio", "a.wav", "b.wav"), (*TEXT, "--audio", "", "a.wav"),
    (*TEXT, ""), (*TEXT, "missing.wav", "--context", "31"),
    (*TEXT, "missing.wav", "--context", "32"),
    (*TEXT, "missing.wav", "--context", "18446744073709551615"),
    (*TEXT, "missing.wav", "--max-tokens", "0"),
    (*TEXT, "missing.wav", "--max-tokens", "1024"),
    (*TEXT, "missing.wav", "--max-tokens", "1023"),
    (*TEXT, "missing.wav", "--repeat", "0"),
    (*TEXT, "missing.wav", "--repeat", "101"),
    (*TEXT, "missing.wav", "--repeat", "100", "--warmup", "100"),
    (*TEXT, "missing.wav", "--warmup", "101"),
    (*TEXT, "missing.wav", "--format", "srt"),
    (*TEXT, "missing.wav", "--format", ""),
    (*TEXT, "empty.wav"), (*TEXT, "directory"), (*TEXT, "locked.wav"),
    (*TEXT, "huge.wav"), (*TEXT, "caff\u00e8 a.wav"),
    ("--model", "plain-text", "--mmproj", "p.gguf", "missing.wav"),
    ("--model", "plain-text", "--mmproj", "p.gguf", "a.wav"),
    ("--model", "plain-text", "a.wav"),
    (*model("broken"), "a.wav"), ("--model", "plain-broken", "a.wav"),
    # One transcription and its report.
    (*TEXT, "a.wav"), (*TEXT, "-f", "a.wav"), (*TEXT, "voice.wav"),
    (*TEXT, "a.wav", "-l", "French", "--prompt", "Gufo \"x\"", "-n", "7",
     "-c", "64", "--mmproj", "p.gguf", "--fixture"),
    (*TEXT, "a.wav", "-l", "", "--prompt", ""), (*TEXT, "a.wav", *JSON),
    (*TEXT, "a.wav", *JSON, "--repeat", "3", "--warmup", "2"),
    (*model("raw"), "a.wav"), (*model("raw"), "a.wav", *JSON),
    (*model("timed"), "a.wav"), (*model("timed"), "a.wav", *JSON),
    (*model("mistimed"), "a.wav", *JSON),
    (*model("changing"), "a.wav", "--warmup", "2"),
    (*model("changing"), "a.wav", "--repeat", "2"),
    (*model("failing"), "a.wav"), (*model("failing"), "a.wav", "--warmup", "1"),
    (*model("failing-later"), "a.wav"),
    (*model("failing-later"), "a.wav", "--repeat", "3", *JSON),
    # Live transcription.
    (*TEXT, "a.wav", "--live"), (*model("live"), "a.wav", "--live"),
    (*model("live"), "voice.wav"), (*model("live"), "voice.wav", "--live"),
    (*model("live"), "voice.wav", "--live", *JSON),
    (*model("live"), "voice.wav", "--live", *JSON, "-l", "French",
     "--prompt", "Gufo", "-n", "7", "--repeat", "3", "--warmup", "2"),
    (*model("live-short"), "voice.wav", "--live"),
    (*model("live-refused"), "voice.wav", "--live"),
    (*model("live-failing"), "voice.wav", "--live"),
    (*model("live-failing"), "voice.wav", "--live", *JSON),
    (*model("live-unfinished"), "voice.wav", "--live"),
    (*model("live-interrupted"), "voice.wav", "--live"),
    (*model("live-interrupted"), "voice.wav", "--live", *JSON),
]


def masked(data, directory):
    """Measured times are masked; the model's own are fixed."""
    text = data.decode("utf-8", "backslashreplace").replace(directory, "<dir>")
    text = re.sub(r'("timings":\{"load_ms":)[\d.e+-]+', r"\1<ms>", text)
    return re.sub(r'("slowest_piece_ms":)[\d.e+-]+(,"finish_ms":)[\d.e+-]+'
                  r'(,"total_ms":)[\d.e+-]+', r"\1<ms>\2<ms>\3<ms>", text)


def record(program):
    sections = []
    for line in COMMAND_LINES:
        result = program.run(["gufo", "transcribe", *line])
        body = f"exit {result.returncode}\n"
        for stream in ("stdout", "stderr"):
            text = masked(getattr(result, stream), program.directory)
            if stream == "stdout" and "\nOptions:\n" in text:
                text = "<help>\n"
            if text:
                end = "" if text.endswith("\n") else "<no newline>\n"
                body += f"--- {stream}\n{text}{end}"
        title = " ".join(arg or "''" for arg in line)
        sections.append(f"=== {title}\n{body}")
    return "".join(sections)


def check_interrupt(program):
    """Ctrl-C asks the model to stop; the command then ends with 130."""
    for behavior, options in (("wait", ()), ("wait", ("--warmup", "1")),
                              ("live-wait", ("--live",))):
        process = program.start(
            ["gufo", "transcribe", *model(behavior), "voice.wav", *options],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        try:
            for line in process.stderr:
                if line == b"fixture: waiting\n":
                    break
            process.send_signal(signal.SIGINT)
            _, error = process.communicate(timeout=60)
        finally:
            process.kill()
            process.wait()
        expected = (b"Error transcribing audio: fixture cancelled\n"
                    b"fixture: freed\n")
        assert process.returncode == 130 and error == expected, (
            behavior, process.returncode, error)
    # SIGTERM keeps its default action.
    process = program.start(
        ["gufo", "transcribe", *model("wait"), "a.wav"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE)
    try:
        for line in process.stderr:
            if line == b"fixture: waiting\n":
                break
        process.terminate()
        assert process.wait(60) == -signal.SIGTERM, process.returncode
    finally:
        process.kill()
        process.communicate()


def files(directory):
    Path(directory, "index.json").write_text('{"schema": 1, "extensions": {}}')
    for name in ("a.wav", "caff\u00e8 a.wav", "locked.wav"):
        Path(directory, name).write_bytes(b"not audio")
    Path(directory, "locked.wav").chmod(0)
    Path(directory, "voice.wav").write_bytes(AUDIO.read_bytes())
    Path(directory, "empty.wav").touch()
    Path(directory, "directory").mkdir()
    with open(Path(directory, "huge.wav"), "wb") as huge:
        huge.truncate((256 << 20) + 1)


def main():
    if os.name != "posix":
        # The recording has POSIX error texts and signals.
        print("SKIP: the recording is made on Linux")
        return
    with tempfile.TemporaryDirectory() as directory:
        directory = os.path.realpath(directory)
        files(directory)
        program = program_checks.Program(sys.argv[1], directory)
        # Building the model needs the user's compiler settings and caches.
        subprocess.run(
            [program.binary, "extension", "install", str(HERE / "fixture"),
             "--yes"], check=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            env={**os.environ, **{name: program.env[name] for name in (
                "GUFO_EXTENSIONS_DIR", "GUFO_EXTENSION_REGISTRY")}})
        recorded = record(program)
        if "--record" in sys.argv[2:]:
            sys.stdout.buffer.write(recorded.encode())
            return
        expected = GOLDEN.read_bytes().decode().replace("\r\n", "\n")
        if recorded != expected:
            sys.stdout.writelines(difflib.unified_diff(
                expected.splitlines(True), recorded.splitlines(True),
                "recorded from main", "this build"))
            raise SystemExit("the output of gufo transcribe changed")
        check_interrupt(program)
    print("gufo transcribe checks passed.")


if __name__ == "__main__":
    main()
