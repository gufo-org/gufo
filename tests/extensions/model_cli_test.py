#!/usr/bin/env python3
"""Manage extension-provided model weights with `gufo model`, against the
actual executable, a private store and a local server that answers like
Hugging Face: /resolve redirects to a CDN host that serves byte ranges."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from http_fixtures import listen

binary = sys.argv[1]
REVISION = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_fixture_token"

# Two ranges of the downloader's 64 MiB chunks; the first breaks once.
FILES = {
    "weights/big.bin": random.Random(1).randbytes(70 << 20),
    "weights/config.json": b'{"fixture": true}\n',
    "extra.json": b'{"extra": true}\n',
    "gated.bin": b"gated\n",
}
BY_SHA = {hashlib.sha256(data).hexdigest(): data for data in FILES.values()}
requests = []  # (path, authorization)
broken = set()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        requests.append((self.path, self.headers.get("Authorization")))
        prefix = f"/owner/repo/resolve/{REVISION}/"
        if self.path.startswith(prefix):
            name = self.path[len(prefix):]
            if name not in FILES:
                return self.reply(404, b"")
            if name == "gated.bin" and self.headers.get("Authorization") != f"Bearer {TOKEN}":
                return self.reply(401, b"")
            sha = hashlib.sha256(FILES[name]).hexdigest()
            # Another host name: the token must not follow the redirect.
            port = self.server.server_address[1]
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{port}/cdn/{sha}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path.startswith("/cdn/"):
            data = BY_SHA.get(self.path[5:])
            if data is None:
                return self.reply(404, b"")
            begin, end = 0, len(data) - 1
            if (value := self.headers.get("Range")):
                first, last = value.removeprefix("bytes=").split("-")
                begin, end = int(first), min(int(last), len(data) - 1)
            body = data[begin:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {begin}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if len(data) > 1 << 20 and begin == 0 and end > 1 << 20 and "big" not in broken:
                broken.add("big")
                self.wfile.write(body[:1 << 20])
                self.close_connection = True
                return None
            self.wfile.write(body)
            return None
        return self.reply(404, b"")

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def component(role, option, install, include, entry=None):
    item = {"role": role, "option": option, "install": install,
            "source": {"hf": "owner/repo", "revision": REVISION}, "include": include}
    if entry:
        item["entry"] = entry
    return item


def lock_entry(item):
    paths = sorted(p for p in FILES if any(
        p == g or (g.endswith("*") and p.startswith(g[:-1])) for g in item["include"]))
    return {"source": item["source"], "include": item["include"], "exclude": [],
            "files": [{"path": p, "size": len(FILES[p]),
                       "sha256": hashlib.sha256(FILES[p]).hexdigest()} for p in paths]}


def extension(store, name, models, lock):
    source = store / name / "source"
    source.mkdir(parents=True)
    (source / "extension.json").write_text(json.dumps({"schema": 1, "name": name, "version": "1.0.0",
                                                       "models": models}))
    (source / "models.lock.json").write_text(json.dumps({"schema": 1, "models": lock}))
    return {"name": name, "version": "1.0.0", "digest": "",
            "source": {"kind": "path", "location": str(source), "revision": ""}}


def gufo(*args, check=True, encoding="utf-8"):
    result = subprocess.run([binary, *args], text=True, encoding=encoding,
                            capture_output=True, env=env)
    if check and result.returncode != 0:
        raise AssertionError(f"gufo {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}")
    return result


def exactly(result, code, stdout, stderr=None):
    """The exit code and stdout, and stderr unless a download wrote to it.
    The module loader's warnings about the unbuilt fixture extensions are
    not the command's, but it loads each extension once."""
    loader = r"Warning: extension (\S+) is not built for this gufo; run 'gufo extension update \1'\n"
    lines = result.stderr.splitlines(keepends=True)
    warnings = [line for line in lines if re.fullmatch(loader, line)]
    own = "".join(line for line in lines if not re.fullmatch(loader, line))
    assert len(set(warnings)) == len(warnings), result
    assert result.returncode == code, (code, result)
    assert result.stdout == stdout, (stdout, result.stdout)
    assert stderr is None or own == stderr, (stderr, result.stderr)


def row(text, id):
    """The table row of `id`, its cells separated by one space."""
    for line in text.splitlines():
        if line.split()[:1] == [id]:
            return " ".join(line.split())
    raise AssertionError(f"no row {id}:\n{text}")


def loaded(result):
    """The path a model command was handed, from its load error."""
    for line in result.stderr.splitlines():
        if line.startswith("Error loading GGUF model '"):
            return line.split("'")[1]
    raise AssertionError(result)


# The redirect names localhost, which clients try on [::1] first, so the
# server answers on both loopback addresses of one port.
port, sockets = listen()
servers = []
for sock in sockets:
    server = http.server.ThreadingHTTPServer(sock.getsockname()[:2], Handler, False)
    server.socket.close()
    server.socket = sock
    servers.append(server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    weights = component("weights", "--model", "required", ["weights/*"], "weights/big.bin")
    extra = component("extra", "--extra-model", "optional", ["extra.json"])
    gated = component("weights", "--model", "required", ["gated.bin"])
    stale = component("weights", "--model", "required", ["extra.json"])
    extensions = root / "extensions"
    entries = [
        extension(extensions, "fixture_models",
                  [{"id": "fixture-model", "provider": "fixture", "license": "mit",
                    "description": "Fixture model", "components": [weights, extra]},
                   {"id": "gated-model", "provider": "fixture", "components": [gated]}],
                  {"fixture-model": {"weights": lock_entry(weights), "extra": lock_entry(extra)},
                   "gated-model": {"weights": lock_entry(gated)}}),
        extension(extensions, "fixture_stale",
                  [{"id": "stale-model", "provider": "fixture", "components": [stale]}],
                  {"stale-model": {"weights": {**lock_entry(stale), "include": ["other"]}}}),
    ]
    (extensions / "installed.json").write_text(json.dumps({"schema": 1, "extensions": entries}))
    store = root / "models"
    env = {**os.environ, "GUFO_EXTENSIONS_DIR": str(extensions), "GUFO_MODELS_DIR": str(store),
           "HF_ENDPOINT": f"http://127.0.0.1:{port}",
           "HF_HOME": str(root / "hf"), "HF_TOKEN": ""}
    env.pop("HF_HUB_CACHE", None)
    # Plain listings never read the registry.
    registry = root / "index.json"
    registry.write_text("invalid registry")
    env["GUFO_EXTENSION_REGISTRY"] = str(registry)

    listing = json.loads(gufo("model", "list", "--json").stdout)
    rows = {m["id"]: m for m in listing["models"]}
    source = f"owner/repo@{REVISION}"
    big = len(FILES["weights/big.bin"]) + len(FILES["weights/config.json"])
    assert rows["fixture-model"] == {
        "id": "fixture-model", "extension": "fixture_models", "description": "Fixture model",
        "status": "available", "downloadable": True, "extensionStatus": "installed",
        "extensionVersion": "1.0.0", "provider": "fixture", "license": "mit", "defaultBytes": big,
        "components": [
            {"role": "weights", "option": "--model", "install": "required", "source": source,
             "bytes": big, "installed": False},
            {"role": "extra", "option": "--extra-model", "install": "optional", "source": source,
             "bytes": len(FILES["extra.json"]), "installed": False}]}, rows["fixture-model"]
    assert "stale-model" not in rows, rows
    assert listing["store"] == str(store), listing
    assert listing["problems"] == [
        "fixture_stale: model stale-model: component weights: models.lock.json is stale; "
        "run tools/models/lock.py"], listing
    table = gufo("model", "list")
    assert table.stdout.startswith(f"Models (installed in {store}):\n"), table.stdout
    assert row(table.stdout, "fixture-model") == "fixture-model fixture_models 73 MB available Fixture model"
    # Then the module loader's warnings about the fixture extensions.
    assert table.stderr.startswith("Warning: " + listing["problems"][0] + "\n"), table.stderr
    usage = gufo("model", check=False)
    assert usage.returncode == 2 and usage.stderr.startswith(
        "error: 'gufo model' requires a subcommand"), usage
    help_text = gufo("model", "--help")
    assert help_text.returncode == 0 and "Usage: gufo model <COMMAND>" in help_text.stdout, help_text
    for args, message in [
            (["list", "x"], "error: unexpected argument 'x' found"),
            (["install", "--json"], "error: unexpected argument '--json' found"),
            (["update", "--connections", "65"],
             "error: invalid value '65' for '--connections <N>': takes a number from 1 to 64"),
            (["bogus"], "error: unrecognized subcommand 'bogus'")]:
        failed = gufo("model", *args, check=False)
        assert failed.returncode == 2 and failed.stdout == "", failed
        assert failed.stderr.startswith(message), failed
    exactly(gufo("model", "verify", "fixture-model", check=False), 1, "",
            "Error: model fixture-model is not installed\n")

    # --registry reads models from each reviewed commit, without installing
    # or building extension code.
    api = json.loads(gufo("diagnose", "--section", "extensions", "--json").stdout)["extensionApiVersion"]
    remote = {"id": "registry-model", "provider": "remote", "description": "Registry weights",
              "components": [gated]}
    repository = root / "registry_fixture"
    repository.mkdir()
    (repository / "extension.json").write_text(json.dumps({
        "schema": 1, "name": "registry_fixture", "version": "1.0.0",
        "models": [remote, {**remote, "id": "fixture-model"}],
        "providers": [{"id": "remote", "model_ids": ["Legacy-Recognition", "legacy-recognition"]}]}))
    (repository / "models.lock.json").write_text(json.dumps({"schema": 1, "models": {
        name: {"weights": lock_entry(gated)} for name in ("registry-model", "fixture-model")}}))
    git = ["git", "-C", str(repository), "-c", "user.name=fixture", "-c", "user.email=fixture@invalid"]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "--quiet", "-m", "fixture"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, text=True,
                            capture_output=True).stdout.strip()
    release = {"version": "1.0.0", "revision": commit, "digest": "sha256:" + "a" * 64,
               "api_version": ">= " + api, "platforms": ["linux", "windows"]}
    unreachable = "file://" + str(root / "missing")
    registry.write_text(json.dumps({"schema": 1, "extensions": {
        "registry_fixture": {"source": repository.as_uri(), "description": "Registry fixture",
                             "releases": [{**release, "version": "2.0.0", "api_version": ">= 99.0.0",
                                           "revision": "f" * 40}, release]},
        # Neither an installed extension nor an incompatible one is fetched.
        "fixture_models": {"source": unreachable, "releases": [{**release, "revision": "e" * 40}]},
        "unsupported_fixture": {"source": unreachable,
                                "releases": [{**release, "api_version": ">= 99.0.0"}]},
    }}))
    listing = json.loads(gufo("model", "list", "--json", "--registry").stdout)
    rows = {row["id"]: row for row in listing["models"]}
    assert rows["registry-model"]["extensionStatus"] == "not installed", rows
    assert rows["registry-model"]["status"] == "extension not installed", rows
    assert rows["registry-model"]["downloadable"] is True, rows
    assert rows["registry-model"]["extensionVersion"] == "1.0.0", rows
    assert rows["fixture-model"]["extension"] == "fixture_models", rows
    assert any("already provided by fixture_models" in p for p in listing["problems"]), listing
    legacy = [row for row in listing["models"] if row["id"].lower() == "legacy-recognition"]
    assert len(legacy) == 1 and legacy[0]["downloadable"] is False, legacy
    assert legacy[0]["description"] == "Registry fixture", legacy
    assert not any(row["extension"] == "unsupported_fixture" for row in listing["models"]), rows
    assert not any("cannot read" in p for p in listing["problems"]), listing
    table = gufo("model", "list", "--registry").stdout
    assert "extension not installed" in table and "gufo extension install" in table, table
    assert "gufo extension install" not in gufo("model", "list").stdout
    assert not store.exists() and not (extensions / "registry_fixture").exists()
    # Reviewed commits are immutable: the second listing reads the cache.
    assert (extensions / ".registry-metadata" / f"{commit}.json").is_file()
    # Git marks objects read-only, which Windows refuses to delete.
    repository.rename(root / "moved_registry_fixture")
    cached = json.loads(gufo("model", "list", "--json", "--registry").stdout)
    assert any(row["id"] == "registry-model" for row in cached["models"]), cached
    registry.write_text("invalid registry")
    offline = json.loads(gufo("model", "list", "--json", "--registry").stdout)
    assert any("extension registry" in problem for problem in offline["problems"]), offline
    assert any(row["id"] == "fixture-model" for row in offline["models"]), offline

    missing = gufo("prompt", "--model", "fixture-model", check=False)
    exactly(missing, 1, "", "Error: model fixture-model is not installed; "
            "run gufo model install fixture-model\n")

    # Without a token the gated file is refused, with a hint.
    denied = gufo("model", "install", "gated-model", check=False)
    assert denied.returncode == 1 and "HF_TOKEN" in denied.stderr, denied.stderr
    assert denied.stdout == f"Installing gated-model from fixture_models 1.0.0: weights (0 MB)\n", denied
    # Its partial download is all a remove finds.
    (store / "downloads").mkdir(exist_ok=True)
    (store / "downloads" / (hashlib.sha256(FILES["gated.bin"]).hexdigest() + ".part")).write_bytes(b"x")
    exactly(gufo("model", "remove", "gated-model"), 0, "Removed the partial download of gated-model\n", "")
    exactly(gufo("model", "remove", "gated-model", check=False), 1, "",
            "Error: model gated-model is not installed\n")

    env["HF_TOKEN"] = TOKEN
    requests.clear()
    installed = gufo("model", "install", "fixture-model", "--connections", "4")
    directory = store / "fixture-model"
    exactly(installed, 0, "Installing fixture-model from fixture_models 1.0.0, license mit: weights (73 MB)\n"
            f"Installed fixture-model in {directory}\nUse it with --model fixture-model\n")
    for path in ("weights/big.bin", "weights/config.json"):
        assert (directory / path).read_bytes() == FILES[path], path
    assert not (directory / "extra.json").exists()
    assert "big" in broken, "the interrupted range was not exercised"
    # The token reaches the endpoint only, never the CDN host.
    assert all(auth == f"Bearer {TOKEN}" for path, auth in requests if "/resolve/" in path), requests
    assert all(auth is None for path, auth in requests if path.startswith("/cdn/")), requests
    partials = {p.name.split(".")[0] for p in (store / "downloads").iterdir()}
    assert partials <= {hashlib.sha256(FILES["gated.bin"]).hexdigest()}, partials

    # A Hugging Face cache whose blob is a relative symlink into a shared
    # store (as deduplicating tools leave it) is reused through its target.
    extra_sha = hashlib.sha256(FILES["extra.json"]).hexdigest()
    shared = root / "hf" / "hub" / "blobs" / extra_sha[:2] / extra_sha
    shared.parent.mkdir(parents=True)
    shared.write_bytes(FILES["extra.json"])
    cached = root / "hf" / "hub" / "models--owner--repo" / "blobs" / extra_sha
    cached.parent.mkdir(parents=True)
    cached.symlink_to(Path("..", "..", "blobs", extra_sha[:2], extra_sha))
    requests.clear()
    extra = gufo("model", "install", "fixture-model", "--component", "extra")
    assert "Reusing 1 files" in extra.stderr, extra.stderr
    assert not any("extra.json" in path or extra_sha in path for path, _ in requests), requests
    assert (directory / "extra.json").read_bytes() == FILES["extra.json"]
    assert cached.is_symlink() and shared.read_bytes() == FILES["extra.json"]
    assert extra.stdout == ("Installing fixture-model from fixture_models 1.0.0, license mit: weights, extra "
                            f"(73 MB)\nInstalled fixture-model in {directory}\n"
                            "Use it with --model fixture-model, which also passes\n"
                            f"  --extra-model {directory / 'extra.json'}\n"), extra.stdout
    assert (directory / "extra.json").read_bytes() == FILES["extra.json"]
    entry = {m["id"]: m for m in json.loads(gufo("model", "list", "--json").stdout)["models"]}["fixture-model"]
    assert entry["status"] == "installed" and entry["path"] == str(directory / "weights" / "big.bin"), entry
    assert [c["installed"] for c in entry["components"]] == [True, True], entry
    text = gufo("model", "list").stdout
    assert row(text, "fixture-model") == ("fixture-model fixture_models 73 MB installed (weights, extra) "
                                          "Fixture model"), text

    unknown = gufo("model", "install", "fixture-model", "--component", "nope", check=False)
    exactly(unknown, 1, "", "Error: fixture-model has no component nope; it has weights (required), "
            "extra (optional)\n")

    exactly(gufo("model", "verify"), 0, "fixture-model: ok\n", "")
    exactly(gufo("model", "update"), 0, "fixture-model is up to date\n", "")
    # Commands get the installed path, for --model and --model=.
    path = str(directory / "weights" / "big.bin")
    assert loaded(gufo("prompt", "--model", "fixture-model", check=False)) == path
    assert loaded(gufo("prompt", "--model=fixture-model", check=False)) == path
    # A damaged file fails verify and loses its blob; install repairs it.
    config = directory / "weights" / "config.json"
    config.unlink()
    config.write_bytes(b"damaged\n")
    exactly(gufo("model", "verify", "fixture-model", check=False), 1,
            "fixture-model: weights/config.json: wrong size\n"
            "Run gufo model install <ID> again to repair a model.\n", "")
    blob = store / "blobs" / hashlib.sha256(FILES["weights/config.json"]).hexdigest()
    assert not blob.exists()
    gufo("model", "install", "fixture-model")
    assert config.read_bytes() == FILES["weights/config.json"]
    exactly(gufo("model", "verify"), 0, "fixture-model: ok\n", "")
    gufo("model", "install", "gated-model")
    exactly(gufo("model", "clean"), 0, "Nothing to clean\n", "")
    (store / "fixture-model.staging").mkdir()
    listed = gufo("model", "clean", "--keep", "gated-model").stdout.splitlines()
    assert listed[:2] == ["fixture-model.staging  directory  left by an interrupted install",
                          "fixture-model/  73 MB  installed, not kept"], listed
    assert directory.exists(), "clean without --delete deletes nothing"
    exactly(gufo("model", "clean", "--delete"), 0, "Deleted fixture-model.staging\nDeleted 1 entry, 0 MB. "
            "Running gufo processes keep open files until they exit.\n", "")
    exactly(gufo("model", "remove", "fixture-model"), 0,
            "Removed fixture-model. Running gufo processes keep its files until they exit.\n", "")
    assert not directory.exists()
    remaining = [p.name for p in (store / "blobs").iterdir()]
    assert remaining == [hashlib.sha256(FILES["gated.bin"]).hexdigest()], remaining
    gufo("model", "remove", "gated-model")
    assert not list((store / "blobs").iterdir())

    # A store path with a character the Windows code page can represent.
    env["GUFO_MODELS_DIR"] = str(root / "modèles")
    gufo("model", "install", "gated-model")
    accented = root / "modèles" / "gated-model" / "gated.bin"
    assert accented.read_bytes() == FILES["gated.bin"]
    prompt_encoding = "mbcs" if os.name == "nt" else "utf-8"
    assert loaded(gufo("prompt", "--model", "gated-model", check=False,
                       encoding=prompt_encoding)) == str(accented)
for server in servers:
    server.shutdown()
print("model CLI test passed")
