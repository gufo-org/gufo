#!/usr/bin/env python3
"""`gufo serve <kind> --model <id>` installs a missing model from a local
server that answers like Hugging Face, then loads it. The fixture models hold
no real weights, so each start ends with the load error that names the
installed path; a real server needs a GPU."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "support"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "functional"))
import own_runtime  # noqa: E402,F401
from model_hub import (BY_SHA, FILES, REVISION, api, broken, component, extension, gate, lock_entry,
                       requests, start)

binary = sys.argv[1]
# The Loom provider needs no GPU runtime, so every build can load its models.
PROVIDER = "loom-text"
WINDOWS = os.name == "nt"
BIG = hashlib.sha256(FILES["weights/big.bin"]).hexdigest()
SMALL = {"draft.gguf": b"draft\n", "mtp.gguf": b"mtp\n", "mmproj.gguf": b"mmproj\n"}


def add_files(files):
    FILES.update(files)
    BY_SHA.update({hashlib.sha256(data).hexdigest(): data for data in files.values()})


def launch(*args, **extra):
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
    return subprocess.Popen([binary, "serve", *args], text=True, encoding="utf-8",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**env, **extra}, **flags)


def finish(process):
    out, err = process.communicate(timeout=60)
    return process.returncode, out, err


def serve(*args, **extra):
    """The exit code, stdout and stderr, and the requests the hub got."""
    requests.clear()
    return *finish(launch(*args, **extra)), list(requests)


def started(result, path):
    """Asserts that the server went on to load the model at `path`."""
    code, _, err, _ = result
    assert code == 1 and f"Error loading model '{path}'" in err, result


def refused(result, code, message):
    """Asserts an error before any request."""
    assert result[0] == code and message in result[2], result
    assert result[3] == [], result


def wait_for(condition, process):
    deadline = time.monotonic() + 15
    while not condition():
        assert process.poll() is None, finish(process)
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def read_until(process, prefix):
    """The first line of stderr that starts with `prefix`."""
    for line in process.stderr:
        if line.startswith(prefix):
            return line
    raise AssertionError((prefix, finish(process)))


def new_store(name):
    store = root / name
    env["GUFO_MODELS_DIR"] = str(store)
    return store


def loom_package():
    """A loom-fun text package that installs but has nothing to run."""
    cmake = Path(__file__).resolve().parents[3] / "src" / "models" / "loom" / "runtime.cmake"
    sdk = re.search(r"set\(GUFO_LOOM_HRX_VERSION (\S+)\)", cmake.read_text())[1]
    files = {"model.json": json.dumps({"schema_version": 1, "programs": {}, "services":
                                       {"text": {"kind": "text"}}}).encode(),
             "llm_config.json": json.dumps({"sdk": {"hrx_loom": sdk}}).encode()}
    add_files(files)
    repo = "models/loom-fun/fixture"
    api[f"{repo}/refs"] = {"tags": [{"name": f"v{sdk}", "targetCommit": REVISION}]}
    api[repo] = {"sha": REVISION}
    api[f"{repo}/tree/{REVISION}?recursive=true"] = [
        {"type": "file", "path": path, "size": len(data),
         "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
        for path, data in files.items()]


port, servers = start()
broken.add("big")  # model_cli_test.py covers a dropped connection.
add_files(SMALL)
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    weights = component("weights", "--model", "required", ["weights/config.json"])
    draft = component("dflash", "--dflash-model", "default", ["draft.gguf"])
    mtp = component("mtp", "--mtp-model", "optional", ["mtp.gguf"])
    mmproj = component("mmproj", "--mmproj", "default", ["mmproj.gguf"])
    large = component("weights", "--model", "required", ["weights/big.bin"])
    gated = component("weights", "--model", "required", ["gated.bin"])
    huge_lock = lock_entry(large)
    huge_lock["files"][0]["size"] = 1 << 50
    models = {"drafting": [weights, draft, mtp, mmproj], "large": [large], "gated": [gated],
              "huge": [large]}
    locks = {name: {c["role"]: lock_entry(c) for c in parts} for name, parts in models.items()}
    locks["huge"] = {"weights": huge_lock}
    entries = [{"id": name, "provider": PROVIDER, "license": "mit", "components": parts}
               for name, parts in models.items()]
    entries.append({"id": "unbuilt", "provider": "fixture", "components": [weights]})
    entries.append({"id": "manual", "provider": PROVIDER, "automatic_download": False,
                    "components": [weights]})
    locks["unbuilt"] = locks["manual"] = {"weights": lock_entry(weights)}
    extensions = root / "extensions"
    installed = [extension(extensions, "fixture_models", entries, locks)]
    (extensions / "installed.json").write_text(json.dumps({"schema": 1, "extensions": installed}))
    env = {**os.environ, "GUFO_EXTENSIONS_DIR": str(extensions),
           "HF_ENDPOINT": f"http://127.0.0.1:{port}", "HF_HOME": str(root / "hf"), "HF_TOKEN": ""}
    for name in ("HF_HUB_CACHE", "HOST", "PORT"):
        env.pop(name, None)

    # Nothing is downloaded for a refused, mistyped or wrong command line.
    store = new_store("refused")
    missing = "Error: model drafting is not installed; run gufo model install drafting\n"
    refused(serve("llm", "--model", "drafting", "--no-download"), 1, missing)
    refused(serve("--no-download", "llm", "--model", "drafting"), 1, missing)
    refused(serve("llm", "--model", "manual"), 1,
            "Error: model manual is not installed; run gufo model install manual\n")
    refused(serve("llm", "--model", "draftin"), 1, "Error loading model 'draftin'")
    refused(serve("llm", "--model", "owner/repo"), 1, "Error loading model 'owner/repo'")
    refused(serve("llm", "--model", "drafting", "--port", "65536"), 2, "--port must be between")
    refused(serve("llm", "--model", "drafting", "--think", "maybe"), 2, "--think must be")
    refused(serve("llm", "--model", "drafting", "--nope"), 2, "unexpected argument '--nope'")
    refused(serve("asr", "--model", "drafting"), 2, "'loom-text' serves another kind")
    refused(serve("asr", "--model", "loom-fun/fixture"), 2, "'loom' serves another kind")
    refused(serve("llm", "--model", "unbuilt"), 2, "'fixture' is not built or not loaded")
    code, out, _, seen = serve("llm", "--model", "drafting", "--help")
    assert code == 0 and "--no-download" in out and not seen, out
    assert not store.exists()

    # The model comes with its default draft model and projector, and both run.
    store = new_store("models")
    directory = store / "drafting"
    model = directory / "weights" / "config.json"
    result = serve("llm", "--model", "drafting")
    started(result, model)
    _, out, err, seen = result
    assert out.startswith(
        f"Model drafting is not installed; downloading it to {store} (--no-download turns this off)\n"
        "Installing drafting from fixture_models 1.0.0, license mit: weights, dflash, mmproj (0 MB)\n"
        "Installed drafting\n"), out
    assert "Downloading 0.0 MB over 16 connections\n" in err and "\x1b" not in err, err
    assert f"Passing the installed --dflash-model {directory / 'draft.gguf'} (--speculative off" in err, err
    assert f"Passing the installed --mmproj {directory / 'mmproj.gguf'} (--mmproj= passes none)" in err, err
    assert err.count("event=queue_budget kind=") <= 1, "the check planned the GPU queues"
    assert seen and not (directory / "mtp.gguf").exists(), seen

    # Installed: no request, and never an update or another component.
    result = serve("llm", "--model=drafting", "--speculative", "off")
    started(result, model)
    assert result[3] == [] and "--dflash-model" not in result[2] and "--mmproj" in result[2], result
    started(serve("llm", "--model", "drafting", "--no-download"), model)
    result = serve("llm", "--model", "drafting", "--speculative", "mtp")
    assert result[0] == 1 and result[3] == [] and not (directory / "mtp.gguf").exists(), result

    # `--speculative mtp` on a missing model also installs its optional head,
    # which runs; without it the default draft model does.
    store = new_store("mtp")
    directory = store / "drafting"
    model = directory / "weights" / "config.json"
    for arguments, option, file in ((["--speculative", "mtp"], "--mtp-model", "mtp.gguf"),
                                    ([], "--dflash-model", "draft.gguf")):
        result = serve("llm", "--model", "drafting", *arguments)
        started(result, model)
        passed = re.findall(r"Passing the installed (--(?:dflash|mtp)-model) (\S+)", result[2])
        assert passed == [(option, str(directory / file))], result

    # A repository its extension's source resolves.
    loom_package()
    result = serve("llm", "--model", "loom-fun/fixture")
    started(result, store / "fixture")
    assert "Resolving loom-fun/fixture\n" in result[1], result
    result = serve("llm", "--model", "loom-fun/fixture")
    started(result, store / "fixture")
    assert result[3] == [], result
    result = serve("llm", "--model", "loom-fun/typo")
    assert result[0] == 1 and "HTTP 404" in result[2] and not (store / "typo").exists(), result

    # What stops a download is an error, not a server without a model.
    store = new_store("errors")
    result = serve("llm", "--model", "gated")
    assert result[0] == 1 and "set HF_TOKEN" in result[2], result
    result = serve("llm", "--model", "huge")
    assert result[0] == 1 and re.search(r"Error: downloading needs .* GB, but .* free", result[2]), result
    (root / "file").write_text("")
    new_store("file")
    refused(serve("llm", "--model", "drafting"), 1, f"Error: cannot write to {root / 'file'}")

    # A signal ends a download at once; the next start continues it.
    store = new_store("resumed")
    progress = store / "downloads" / f"{BIG}.progress"
    signals = [signal.CTRL_BREAK_EVENT] if WINDOWS else [signal.SIGINT, signal.SIGTERM]
    for number in signals:
        gate.clear()
        process = launch("llm", "--model", "large")
        read_until(process, "Downloading ")
        # The second range is on disk; the first waits at the gate.
        wait_for(progress.exists, process)
        process.send_signal(number)
        code, _, err = finish(process)
        assert code == 0 and "The next start resumes the download.\n" in err, (code, err)
        assert not (store / "large").exists() and progress.exists()
    if not WINDOWS:
        # A crash names its signal in the log, from the start of the command.
        import resource

        gate.clear()
        process = launch("llm", "--model", "large")
        resource.prlimit(process.pid, resource.RLIMIT_CORE, (0, 0))
        read_until(process, "Resuming ")
        process.send_signal(signal.SIGSEGV)
        code, _, err = finish(process)
        assert code == -signal.SIGSEGV, (code, err)
        assert "event=fatal_signal signal=11\n" in err, err
    gate.set()
    result = serve("llm", "--model", "large")
    started(result, store / "large" / "weights" / "big.bin")
    assert "Resuming weights/big.bin\n" in result[2], result
    ranges = [bytes_ for path, _, bytes_ in result[3] if path.startswith("/cdn/")]
    assert ranges.count("bytes=0-67108863") == 1 and "bytes=67108864-73400319" not in ranges, ranges

    # Two servers at once: one downloads, the other waits and uses the result.
    store = new_store("shared")
    progress = store / "downloads" / f"{BIG}.progress"
    requests.clear()
    gate.clear()
    first = launch("llm", "--model", "large")
    wait_for(progress.exists, first)
    second = launch("llm", "--model", "large")
    waiting = f"Waiting for another gufo process to finish in {store}\n"
    assert read_until(second, "Waiting ") == waiting
    gate.set()
    model = store / "large" / "weights" / "big.bin"
    started((*finish(first), None), model)
    result = finish(second)
    started((*result, None), model)
    assert "Installing" not in result[1], result
    ranges = [bytes_ for path, _, bytes_ in requests if path.startswith("/cdn/")]
    assert len(ranges) == len(set(ranges)), ranges

    # Without a network the first failure says why nothing moves.
    env["HF_ENDPOINT"] = "http://127.0.0.1:9"
    new_store("offline")
    process = launch("llm", "--model", "drafting")
    line = read_until(process, "Retrying: ")
    assert line.startswith("Retrying: cannot reach http://127.0.0.1:9: "), line
    process.send_signal(signals[-1])
    assert finish(process)[0] == 0
    started(serve("llm", "--model", "drafting", GUFO_MODELS_DIR=str(root / "models")),
            root / "models" / "drafting" / "weights" / "config.json")
for server in servers:
    server.shutdown()
print("serve download test passed")
