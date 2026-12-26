#!/usr/bin/env python3
"""`gufo prompt`, `gufo chat` and `gufo bench` with the models of
text_program.cpp, which need no weights: exit codes and output as recorded.

    program_test.py <gufo_text_program> [--record]
"""
from concurrent.futures import ThreadPoolExecutor
import difflib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
# A cache in the source tree would be a directory without a component.
sys.dont_write_bytecode = True
import program_test as program_checks  # noqa: E402

GOLDEN = HERE / "program.golden"
LORA = ("--lora", "a.gguf", "--lora-scaled", "b.gguf:0.5")


def model(name):
    return ("-m", f"{name}.gguf")


DRIVEN, RUN, ONLY = model("driven"), model("run"), model("drivers-only")

# What `prompt` and `chat` share: the checks and the choice of the model.
SHARED = [
    (), DRIVEN, (*DRIVEN, "--context", "0"), (*DRIVEN, "-c", "4096"),
    (*RUN, "-c", "4096"), (*ONLY, "-c", "1"),
    ("-m", "missing.gguf"), ("-m", "text.gguf"), ("-m", "empty.gguf"),
    ("-m", "folder"), ("-m", "run-folder"), ("-m", "run-folder", *LORA),
    model("unknown"), model("nothing"), (*model("nothing"), *LORA),
    model("unsized"), model("unsized-unknown"), ("-m", "caff\u00e8.gguf"),
    model("invalid"), (*model("invalid"), "--think", "off"), model("silent"),
    model("refused"), model("broken"), (*DRIVEN, *LORA), (*ONLY, *LORA),
    (*RUN, *LORA), (*RUN, "-v"),
    (*model("invalid"), *LORA), (*model("silent"), *LORA),
    (*DRIVEN, "--lora-init-without-apply"),
    # Provider options.
    (*DRIVEN, "--fixture-flag", "--fixture-count", "0", "--fixture-scale=0.5"),
    (*DRIVEN, "--fixture-flag=false"), (*DRIVEN, "--fixture-flag=yes"),
    (*DRIVEN, "--fixture-count", "x"),
    (*DRIVEN, "--fixture-count=1", "--fixture-count=2"),
    (*DRIVEN, "--run-only", "x"), (*RUN, "--run-only", "x"),
    (*RUN, "--fixture-flag"), (*ONLY, "--fixture-count", "1"),
    ("-m", "run-folder", "--run-only", "x"),
    ("-m", "run-folder", "--fixture-flag"),
    (*model("unknown"), "--fixture-flag"),
    ("--fixture-count", "x"),
    # Sampling.
    (*DRIVEN, "-t", "0.5", "--top-k", "3", "--top-p", "0.25", "--min-p",
     "0.125", "--min-keep", "2", "-s", "9", "--repeat-penalty", "1.5",
     "--repeat-last-n", "8", "--frequency-penalty", "0.5",
     "--presence-penalty", "-0.5", "-n", "7"),
    (*DRIVEN, "-t", "-1"), (*DRIVEN, "-t", "nan"), (*DRIVEN, "--top-p", "2"),
    (*DRIVEN, "--top-k", "-1"), (*DRIVEN, "-s", "-2"),
    (*DRIVEN, "--repeat-penalty", "0"), (*RUN, "-t", "0.5", "-n", "7"),
    ("-t", "-1", "--fixture-count", "x"),
    # Reasoning.
    *((*name, "--think", mode) for name in (DRIVEN, RUN)
      for mode in ("on", "off", "auto")),
    (*DRIVEN, "--think", "yes"), (*DRIVEN, "--think", ""),
    *((*RUN, "--reasoning-effort", effort) for effort in
      ("auto", "minimal", "low", "medium", "high", "xhigh", "max", "most")),
    (*DRIVEN, "--reasoning-effort", "low"),
    (*DRIVEN, "--think", "off", "--reasoning-effort", "low"),
    (*DRIVEN, "--think", "off", "--reasoning-effort", "auto"),
    *((*RUN, "--preserve-thinking", mode) for mode in ("on", "off", "auto")),
    (*DRIVEN, "--preserve-thinking", "maybe"),
    ("--think", "x", "--reasoning-effort", "x", "--preserve-thinking", "x"),
    # Speculative decoding.
    *((*name, *draft) for name in (DRIVEN, RUN, ONLY) for draft in (
        ("--speculative", "off"), ("--speculative", "none"),
        ("--speculative", "mtp"), ("--mtp-model", "m"),
        ("--dflash-model", "f"), ("--dspark-model", "s"),
        ("--dspark-model", "s", "--dflash-model", "f", "--mtp-model", "m"),
        ("--speculative", "mtp", "--dspark-model", "s"),
        ("--speculative", "dflash2"), ("--speculative", "dspark"),
        ("--speculative", "off", "--mtp-model", "m"))),
    (*model("mtp"), "--speculative", "mtp"),
    (*model("mtp"), "--speculative", "mtp", "--mtp-model", "m"),
    model("mtp"), (*model("mtp"), "--speculative", "mtp", *LORA),
    (*model("mtp-late"), "--speculative", "mtp"),
    (*model("mtp-run"), "--speculative", "mtp"),
    (*DRIVEN, "--draft-tokens", "9", "--min-draft-tokens", "3",
     "--draft-policy", "fixed"),
    ("--draft-tokens", "9", "--think", "x"),
    ("--draft-tokens", "9", "-t", "-1"),
    (*DRIVEN, "--cpu"), (*DRIVEN, "--cpu", "--speculative", "off"),
    (*DRIVEN, "--cpu", "--mtp-model", "m"),
    (*DRIVEN, "--cpu", "--speculative", "dspark", "--draft-tokens", "9"),
    # What the drivers and the runner are asked.
    (*DRIVEN, "-v", "--mmproj", "v.gguf", "--image", "a.png", "--image",
     "caff\u00e8.png", "--add-vision-id", "--system", "Be brief"),
    (*RUN, "-v", "--mmproj", "v.gguf", "--image", "a.png", "--image",
     "b.png", "--add-vision-id", "--system", "Be brief"),
    (*RUN, "--image", "missing.png"), (*RUN, "--image", "folder"),
    (*RUN, "--image", "empty.png"),
    (*RUN, "--image", "a.png", "--image", "missing.png"),
]

ANSWERS = ("think", "think split", "think twice", "only think", "unfinished", "unopened",
           "late", "other", "plain", "nothing", "bytes", "fail", "large")

PROMPT = [
    # The C++ command aborted on a directory; every other line is as recorded
    # from it.
    ("hello",), ("-p", "a", "b"), ("-f", "missing.txt"), ("-f", "folder"),
    ("-f", "text.txt"),
    ("-f", "text.txt", "hello", "you"), ("-f", "empty.txt"),
    ("-f", "empty.txt", "hello"), ("-f", "missing.txt", *DRIVEN),
    ("-f", "missing.txt", "-t", "-1"),
    (*DRIVEN, "hello", "you"), (*DRIVEN, "-f", "text.txt", "hello"),
    (*DRIVEN, "-f", "bytes.txt"), (*RUN, "-f", "bytes.txt"),
    (*DRIVEN, "--raw", "hello"), (*DRIVEN, "--no-display-prompt", "hello"),
    (*DRIVEN, "--raw", "--image", "a.png", "hello"),
    ("--raw", "--image", "a.png", "-t", "-1"),
    (*RUN, "--raw", "hello", "-n", "7", "-v"),
    (*RUN, "--raw", "--system", "Be brief", "hello"),
    *((*RUN, answer) for answer in ("hello", *ANSWERS)),
    *((*RUN, "-v", answer) for answer in ("hello", *ANSWERS)),
    # Ctrl-C in the middle of an answer.
    (*RUN, "interrupt"), (*RUN, "--raw", "interrupt"),
    ("-m", "run-folder", "hello", "-v"), (*DRIVEN, *LORA, "hello", "-v"),
    (*RUN, *LORA, "--raw", "hello"),
    (*RUN, *LORA, "--raw", "--system", "x", "hello"),
]

# `chat`: the options, and what the user types.
CHATS = [
    ((), b""), ((), b"\n"), ((), b"/exit\nhello\n"), ((), b"/quit"),
    ((), b"hello"), ((), b"hello\n\nagain\n/quit\n"), ((), b" /exit\n"),
    ((), b"/exit \n"), ((), b"hello\r\n"), ((), b"a\0b\n"),
    ((), b"caf\xc3\xa9 \xff\n"),
    (("-v",), "\n".join([*ANSWERS[:11], "large", "bye"]).encode()),
    ((), b"think split\nhello\n"), ((), b"bytes\nhello\n"),
    ((), b"hello\ninterrupt\nhello\n"),
    ((), b"think\nfail\nhello\n"), ((), b"hello\nrefuse\nhello\n"),
    (("--system", "Be brief", "--image", "a.png", "--add-vision-id"),
     b"\nlook\nand then\n"),
    (("--image", "missing.png"), b""), (("--image", "missing.png"), b"hi\n"),
    (("--system", ""), b"hi\n"),
    (("--think", "on", "--preserve-thinking", "on", "-t", "0.5", "-n", "7"),
     b"think\nthink twice\n"),
    (LORA, b"think\nhello\n"), (("-v", "--mtp-model", "m"), b"think\n"),
    ((), b"long " * 20000 + b"\nhello\n"),
]

BENCH = [
    (), DRIVEN, ONLY, RUN, ("-r", "0"), (*DRIVEN, "-r", "0"),
    (*DRIVEN, "-p", "0"), (*DRIVEN, "-n", "0"), (*DRIVEN, "-p", "0", "-n", "0"),
    (*DRIVEN, "-p", "0", "--validate-prefill", "8"),
    (*DRIVEN, "-p", "1,2"), (*DRIVEN, "-n", "3,4"),
    (*DRIVEN, "-p", "1,2", "-n", "3,4", "-d", "0,5", "-r", "2",
     "--validate-prefill", "8", "--enable-yarn", "-v"),
    (*DRIVEN, "-c", "2"), (*DRIVEN, "-c", "1,1"), (*ONLY, "-c", "1,2,8"),
    (*RUN, "-c", "2"), ("-m", "run-folder", "-c", "1,2"),
    (*model("nothing"), "-c", "2"),
    ("-m", "missing.gguf"), ("-m", "text.gguf"), ("-m", "empty.gguf"),
    ("-m", "folder"), ("-m", "run-folder"), ("-m", "run-folder", *LORA),
    model("unknown"), model("nothing"), (*model("nothing"), *LORA),
    model("unsized"), model("unsized-unknown"), ("-m", "caff\u00e8.gguf"),
    model("refused"), model("broken"), (*DRIVEN, *LORA), (*ONLY, *LORA),
    (*DRIVEN, "--lora-init-without-apply"),
    (*DRIVEN, "--fixture-flag", "--fixture-count", "0"),
    (*DRIVEN, "--fixture-scale", "0.5"), (*DRIVEN, "--fixture-count", "x"),
    (*DRIVEN, "--run-only", "x"), (*RUN, "--run-only", "x"),
    (*RUN, "--fixture-flag"), ("-m", "run-folder", "--fixture-flag"),
    (*DRIVEN, "-c", "2", "--run-only", "x"),
    ("-m", "run-folder", "-c", "2", "--fixture-flag"),
    (*DRIVEN, "--temperature", "0.5", "--top-k", "3", "--seed", "9"), (*DRIVEN, "--temperature", "-1"),
    (*DRIVEN, "--seed", "-1"), (*DRIVEN, "--seed", "-2"), (*RUN, "--seed", "0"),
    ("--temperature", "-1", "--fixture-count", "x"), ("-r", "0", "--fixture-count", "x"),
    *((*name, *draft) for name in (DRIVEN, RUN, ONLY) for draft in (
        ("--speculative", "off"), ("--speculative", "none"),
        ("--speculative", "mtp"), ("--mtp-model", "m"),
        ("--dflash-model", "f"), ("--dspark-model", "s"),
        ("--dspark-model", "s", "--dflash-model", "f", "--mtp-model", "m"),
        ("--speculative", "dflash2"), ("--speculative", "dspark"),
        ("--speculative", "off", "--mtp-model", "m"))),
    (*model("mtp"), "--speculative", "mtp"), model("mtp"),
    (*model("mtp"), "--speculative", "mtp", *LORA),
    (*model("mtp-run"), "--speculative", "mtp"),
    (*model("mtp-late"), "--speculative", "mtp"),
    (*DRIVEN, "--draft-tokens", "9", "--min-draft-tokens", "3",
     "--draft-policy", "fixed"),
    ("--draft-tokens", "9", "--temperature", "-1"),
    # The workloads on the shared runner.
    (*RUN, "-p", "1"), (*RUN, "-p", "2,3,100", "-r", "3"),
    (*RUN, "-n", "1"), (*RUN, "-n", "1,2,16", "-r", "2"),
    (*RUN, "-p", "2,32768", "-n", "1,4", "-r", "4"),
    (*RUN, "-p", "11,12,13", "-n", "0"), (*RUN, "-p", "0", "-n", "4"),
    (*RUN, *LORA, "-n", "1"), (*RUN, *LORA, "-p", "5", "-n", "4", "-r", "2"),
    (*RUN, "-p", "2", "-n", "1,99"),
    (*RUN, "-p", "5", "--validate-prefill", "8", "-n", "0"),
    # Depths: contexts in the prompt cache, and caches that lose some of it.
    (*RUN, "-d", "0"), (*RUN, "-d", "7", "-p", "3", "-n", "4", "-r", "1"),
    (*RUN, "-d", "0,1000,2", "-p", "4,5", "-n", "5", "-r", "2"),
    (*RUN, *LORA, "-d", "0,600", "-p", "4", "-n", "1,5", "-r", "3"),
    (*RUN, "-d", "600", "-p", "4", "-n", "0"),
    (*RUN, "-d", "600", "-p", "0", "-n", "4"), (*RUN, "-r", "7", "-n", "9"),
    *((*model(name), "-d", depth, "-p", "4", "-n", "5", "-r", "1")
      for name in ("early", "earlier", "forgetful") for depth in ("600", "512")),
    (*model("forgetful"), "-d", "600", "-p", "0", "-n", "5"),
    (*model("capped"), "-d", "0,600", "-n", "16", *LORA),
    (*RUN, "-v"), (*DRIVEN, "-v"),
    (*model("capped"), "-n", "16"), (*model("capped"), "-n", "8,16", *LORA),
]


def gguf(architecture, numbers=(), tensors=()):
    """A GGUF file: metadata, and one-element tensors by name and type."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1 + len(numbers))
    data += text("general.architecture") + struct.pack("<I", 8)
    data += text(architecture)
    for name, value in numbers:
        data += text(name) + struct.pack("<II", 4, value)
    for index, (name, kind) in enumerate(tensors):
        data += text(name) + struct.pack("<IQIQ", 1, 32, kind, index * 128)
    return data + bytes(-len(data) % 32) + bytes(128 * len(tensors))


def files(directory):
    def write(name, data):
        Path(directory, name).write_bytes(data)

    Path(directory, "index.json").write_text('{"schema": 1, "extensions": {}}')
    for name in ("driven", "drivers-only", "run", "nothing", "unknown"):
        write(f"{name}.gguf", gguf(name))
    write("caff\u00e8.gguf", gguf("driven"))
    for name in ("invalid", "silent"):
        write(f"{name}.gguf", gguf("driven", [(f"fixture.{name}", 1)]))
    for name in ("refused", "broken", "capped"):
        write(f"{name}.gguf", gguf("run", [(f"fixture.{name}", 1)]))
    for name, lost in (("early", 512), ("earlier", 513), ("forgetful", 1 << 20)):
        write(f"{name}.gguf", gguf("run", [("fixture.lost", lost)]))
    for name, architecture, head in (("mtp", "driven", 3),
                                     ("mtp-late", "driven", 2),
                                     ("mtp-run", "run", 3)):
        numbers = [(f"{architecture}.block_count", 4),
                   (f"{architecture}.nextn_predict_layers", 1)]
        write(f"{name}.gguf", gguf(
            architecture, numbers, [(f"blk.{head}.nextn.eh_proj.weight", 0)]))
    # A tensor type core does not know.
    write("unsized.gguf", gguf("unsized", [], [("odd", 200)]))
    write("unsized-unknown.gguf", gguf("driven", [], [("odd", 200)]))
    write("text.gguf", b"not a model, but long enough to have a header")
    write("empty.gguf", b"")
    Path(directory, "folder").mkdir()
    Path(directory, "run-folder").mkdir()
    write("run-folder/run", b"")
    write("a.png", b"not a picture")
    write("b.png", b"\0\1\2")
    write("caff\u00e8.png", b"")
    write("empty.png", b"")
    write("text.txt", b"from the file\nsecond line\n")
    write("bytes.txt", b"a\r\nb\0c\xff\n")
    write("empty.txt", b"")


def masked(data, directory):
    """Measured times are masked; the engine's own are fixed."""
    text = data.decode("utf-8", "backslashreplace").replace(directory, "<dir>")
    text = re.sub(r"(?m)^(\[Model Load\]: )[\d.e+-]+ s", r"\1<time> s", text)
    text = re.sub(r"(?m)^(Model loaded in )[\d.e+-]+ s$", r"\1<time> s", text)
    # The file system gives an empty directory a size or none, so either the
    # size check or the mapping refuses it.
    text = re.sub(r"(image 'folder': )(file is empty|cannot mmap: .*)",
                  r"\1<not a file>", text)
    text = re.sub(r"(long ){20000}", "<20000 times long> ", text)
    # Control characters, so that the recording is a text file.
    return re.sub(r"[\0-\x08\x0b-\x1f\x7f]",
                  lambda match: f"\\x{ord(match[0]):02x}", text)


def runs():
    """The arguments, what the user types and the environment of each run."""
    for line in SHARED:
        yield ("prompt", *line, *(("hello",) if line else ())), b"", {}
        yield ("chat", *line), b"hello\n", {}
    for line in PROMPT:
        yield ("prompt", *line), b"", {}
    for options, typed in CHATS:
        yield ("chat", *RUN, *options), typed, {}
    for line in BENCH:
        yield ("bench", *line), b"", {}
    for command in ("prompt", "chat", "bench"):
        for line in (RUN, DRIVEN, model("refused"), ("-m", "run-folder")):
            words = ("hello",) if command == "prompt" else ()
            yield ((command, *line, *words), b"hello\n",
                   {"FIXTURE_NO_ENGINE": "1"})


def record(program):
    def one(run):
        line, typed, environment = run
        result = subprocess.run(
            ["gufo", *line], input=typed, capture_output=True, timeout=60,
            **{**program.options(), "env": {**program.env, **environment}})
        body = f"exit {result.returncode}\n"
        for stream in ("stdout", "stderr"):
            text = masked(getattr(result, stream), program.directory)
            text = re.sub(r"(?s)Usage: gufo .*", "<help>\n", text)
            if text:
                end = "" if text.endswith("\n") else "<no newline>\n"
                body += f"--- {stream}\n{text}{end}"
        title = " ".join(arg or "''" for arg in line)
        if typed not in (b"", b"hello\n"):
            shown = repr(typed) if len(typed) < 300 else f"{len(typed)} bytes"
            title += f" < {shown}"
        if environment:
            title += " (no engine)"
        return f"=== {title}\n{body}"

    with ThreadPoolExecutor(2) as pool:
        return "".join(pool.map(one, runs()))


def main():
    if os.name != "posix":
        # The recording has POSIX error texts.
        print("SKIP: the recording is made on Linux")
        return
    with tempfile.TemporaryDirectory() as directory:
        directory = os.path.realpath(directory)
        files(directory)
        recorded = record(program_checks.Program(sys.argv[1], directory))
    if "--record" in sys.argv[2:]:
        sys.stdout.buffer.write(recorded.encode())
        return
    expected = GOLDEN.read_bytes().decode().replace("\r\n", "\n")
    if recorded != expected:
        sys.stdout.writelines(difflib.unified_diff(
            expected.splitlines(True), recorded.splitlines(True),
            "recorded from C++", "this build"))
        raise SystemExit("the output of the text commands changed")
    print("gufo prompt, chat and bench checks passed.")


if __name__ == "__main__":
    main()
