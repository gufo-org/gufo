"""Companion and studio categories: ASR, TTS, image, embedding, reranking and decisions, over HTTP.

`model-bench run` measures each table of a non-LLM model's bench.json with
a fresh Gufo server (one model process on the host) and files the results the
way `model-bench record` does: one run per table, validated against the
registry, replacing the stored results of the same cells. A table whose
suite changed shape (other fixed settings, axes or metrics) replaces that
suite, since every cell it keeps was re-measured.

Tables also write the category's samples (a transcript with live caption
times, generated speech, generated images) under the model's `samples/`
directory, compressed, with `samples.json` listing them; see
docs/internal/benchmarks.md#samples.
"""

from __future__ import annotations

import base64
import datetime as dt
import functools
import json
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from typing import Any, Callable

from gufo import benchmarks as bench
from gufo.benchmarks.record import RECORD_SCHEMA, apply_record
from gufo.benchmarks.samples import EXAMPLE_FIELDS, MAX_CUSTOM_EXAMPLES, example_problems

from . import cpu_load, store
from .config import BenchConfig, TableSpec
from .servers import HipMemory, Server, drop_file_cache, wait_process_exit

print = functools.partial(print, flush=True)

MODEL_ALIAS = "bench"
CLIENT_ID = "model-bench"
REQUEST_TIMEOUT = 1800.0
SAMPLES_SCHEMA = bench.SAMPLES_SCHEMA
# The English recording the repository may publish (tests/functional/fixtures/audio/README.md).
SPEECH_FIXTURE = Path("tests/functional/fixtures/audio/clear-english-voice.wav")
# The decision requests' text, questions and picture (README.md there).
DECISION_INPUTS = Path("tools/gufo/model_bench/decision")


# ----- HTTP -----------------------------------------------------------------

class Response:
    def __init__(self, status: int, headers: dict[str, str], body: bytes, started: float,
                 first: float | None, ended: float):
        self.status, self.headers, self.body = status, headers, body
        self.wall_s = ended - started
        self.first_s = None if first is None else first - started
        self.started, self.ended = started, ended

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class Connection(HTTPConnection):
    """Connects without a timeout: with one, Python waits up to 25 ms on Windows, even on loopback."""

    def connect(self) -> None:
        timeout, self.timeout = self.timeout, None
        super().connect()
        self.sock.settimeout(timeout)


class ConnectionHandler(urllib.request.HTTPHandler):
    def http_open(self, request: urllib.request.Request) -> HTTPResponse:
        return self.do_open(Connection, request)


OPENER = urllib.request.build_opener(ConnectionHandler)


def http(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None,
         first: Callable[[bytes], bool] | None = None) -> Response:
    """One request; `first` marks the time of the first body chunk it accepts (streams)."""
    request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                     headers={"X-Client-ID": CLIENT_ID, **(headers or {})})
    started = time.perf_counter()
    first_at: float | None = None
    chunks: list[bytes] = []
    try:
        with OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
            status, response_headers = response.status, {k.lower(): v for k, v in response.headers.items()}
            pending = b""
            while True:
                chunk = response.read1(65536) if first else response.read()
                if not chunk:
                    break
                chunks.append(chunk)
                if first and first_at is None:
                    pending += chunk
                    if first(pending):
                        first_at = time.perf_counter()
                if not first:
                    break
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url}: HTTP {error.code}: {error.read()[:400]!r}") from error
    return Response(status, response_headers, b"".join(chunks), started, first_at, time.perf_counter())


def post_json(url: str, payload: dict[str, Any], **kwargs: Any) -> Response:
    return http(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, **kwargs)


def multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, (filename, payload, kind) in files.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                     f"Content-Type: {kind}\r\n\r\n".encode() + payload + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def server_timing(headers: dict[str, str]) -> dict[str, float]:
    """`Server-Timing: name;dur=ms, ...` as {name: seconds}."""
    out: dict[str, float] = {}
    for part in headers.get("server-timing", "").split(","):
        match = re.match(r"\s*([\w.-]+);dur=([\d.]+)", part)
        if match:
            out[match.group(1)] = float(match.group(2)) / 1000
    return out


class WebSocket:
    """A minimal RFC 6455 client: text frames out (masked), text and binary frames in."""

    def __init__(self, base_url: str, path: str, timeout: float = 600):
        url = urllib.parse.urlsplit(base_url)
        self.socket = socket.create_connection((url.hostname, url.port))
        self.socket.settimeout(timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        self.socket.sendall((f"GET {path} HTTP/1.1\r\nHost: {url.netloc}\r\nUpgrade: websocket\r\n"
                             f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                             "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        self.buffer = b""
        while b"\r\n\r\n" not in self.buffer:
            self._fill()
        head, self.buffer = self.buffer.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket upgrade refused: {head[:200]!r}")

    def _fill(self) -> None:
        chunk = self.socket.recv(65536)
        if not chunk:
            raise ConnectionError("WebSocket closed by the server")
        self.buffer += chunk

    def _take(self, size: int) -> bytes:
        while len(self.buffer) < size:
            self._fill()
        out, self.buffer = self.buffer[:size], self.buffer[size:]
        return out

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        size = len(payload)
        header = bytes([0x81]) + (bytes([0x80 | size]) if size < 126 else
                                  bytes([0x80 | 126]) + struct.pack(">H", size) if size < 65536 else
                                  bytes([0x80 | 127]) + struct.pack(">Q", size))
        self.socket.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def receive(self) -> tuple[int, bytes]:
        first, second = self._take(2)
        size = second & 0x7F
        if size == 126:
            size = struct.unpack(">H", self._take(2))[0]
        elif size == 127:
            size = struct.unpack(">Q", self._take(8))[0]
        return first & 0x0F, self._take(size)

    def receive_json(self) -> dict[str, Any]:
        while True:
            opcode, payload = self.receive()
            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by the server")
            if opcode == 0x1:
                return json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        try:
            self.socket.close()
        except OSError:
            pass


# ----- audio ----------------------------------------------------------------

def read_wav(path: Path) -> tuple[bytes, int]:
    """Mono PCM16 frames and their rate."""
    with wave.open(str(path)) as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected mono PCM16")
        return handle.readframes(handle.getnframes()), handle.getframerate()


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    out = tempfile.SpooledTemporaryFile()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    out.seek(0)
    return out.read()


def resample(pcm: bytes, rate: int, target: int) -> bytes:
    """Linear resampling of PCM16 mono; enough for feeding a recognizer, never for published audio."""
    if rate == target:
        return pcm
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    count = int(len(samples) * target / rate)
    out = []
    for i in range(count):
        position = i * rate / target
        j = int(position)
        frac = position - j
        a = samples[min(j, len(samples) - 1)]
        b = samples[min(j + 1, len(samples) - 1)]
        out.append(int(a + (b - a) * frac))
    return struct.pack(f"<{len(out)}h", *out)


def ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def encode(source: Path, target: Path, args: list[str]) -> None:
    binary = ffmpeg()
    if binary is None:
        raise SystemExit("samples need ffmpeg on PATH (run in `nix develop`), or pass --no-samples")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([binary, "-v", "error", "-y", "-i", str(source), *args, "-map_metadata", "-1",
                    "-fflags", "+bitexact", str(target)], check=True)


# ----- memory ---------------------------------------------------------------

def gtt_used() -> int | None:
    """GTT bytes in use on the first amdgpu device, or None without the counter."""
    for path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used")):
        try:
            return int(path.read_text())
        except (OSError, ValueError):
            continue
    return None


def resident_bytes(pid: int) -> int | None:
    """Anonymous and shared resident bytes of a process: its host memory, without file-backed pages."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    values = dict(re.findall(r"^(RssAnon|RssShmem):\s+(\d+) kB", status, re.M))
    return sum(int(v) for v in values.values()) * 1024 if values else None


class Sampler:
    """Polls memory counters on a thread and keeps their peaks."""

    def __init__(self, hip: HipMemory | None, pid: int | None = None, period: float = 0.1,
                 device_base: float | None = None):
        self.hip, self.pid, self.period = hip, pid, period
        self.device_peak: float | None = None  # GiB, device-global used
        self.gtt_peak: int | None = None
        self.resident_peak: int | None = None  # host resident + device delta over `device_base`
        # The device-global use the process's share is counted over: by default now, so a
        # sampler over one request counts its growth; pass the value before the server started
        # to count the whole server.
        self.device_base = device_base if device_base is not None else (hip.used_gib() if hip else None)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        used = self.hip.used_gib() if self.hip else None
        if used is not None and (self.device_peak is None or used > self.device_peak):
            self.device_peak = used
        gtt = gtt_used()
        if gtt is not None and (self.gtt_peak is None or gtt > self.gtt_peak):
            self.gtt_peak = gtt
        if self.pid is not None:
            host = resident_bytes(self.pid)
            if host is not None:
                device = 0 if used is None or self.device_base is None else max(0.0, used - self.device_base)
                total = host + int(device * 2 ** 30)
                if self.resident_peak is None or total > self.resident_peak:
                    self.resident_peak = total

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.period)

    def __enter__(self) -> "Sampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def server_pid(server: Server) -> int | None:
    return server.process.pid if server.process is not None else None


# ----- session --------------------------------------------------------------

def median(values: list[float]) -> float:
    return statistics.median(values)


def metric(value: float | None, digits: int | None = None) -> dict[str, Any] | None:
    if value is None:
        return None
    out: dict[str, Any] = {"value": round(value, 6)}
    if digits is not None:
        out["digits"] = digits
    return out


class Session:
    """One `model-bench run --target gufo` of a companion or studio model."""

    def __init__(self, config: BenchConfig, *, gufo_binary: Path, source: dict[str, Any],
                 fingerprint: dict[str, Any] | None, log_dir: Path, patch_id: str | None,
                 repetitions: int | None, warmup: int | None, drop_caches: str | None,
                 samples: bool, asr_weights: Path | None):
        self.config = config
        self.gufo_binary = gufo_binary
        self.source = source
        self.fingerprint = fingerprint
        self.log_dir = log_dir
        self.patch_id = patch_id
        self.repetitions = repetitions
        self.warmup = warmup
        self.drop_caches = drop_caches
        self.samples = samples
        self.asr_weights = asr_weights
        self.hip = HipMemory.for_binary(gufo_binary)
        self.root = config.root
        self.manifest_path = config.model_dir / "samples" / "samples.json"

    @property
    def data(self) -> dict[str, Any]:
        return self.config.data

    def reps(self, spec: dict[str, Any], default: int = 3) -> int:
        return self.repetitions or int(spec.get("repetitions", default))

    def warmups(self, spec: dict[str, Any]) -> int:
        return self.warmup if self.warmup is not None else int(spec.get("warmup", 1))

    def command(self, variant: str | None, port: int, service: str | None = None,
                weights: Path | None = None, extra: list[str] | None = None) -> list[str]:
        gufo = self.data["gufo"]
        args = self.config.substitute(list(gufo.get("args", [])), variant)
        variant_args = self.config.substitute(list(self.config.variants[variant or "default"].get("args", [])), variant)
        model = weights or self.config.file("weights", variant)
        args, variant_args = self.rooted(args), self.rooted(variant_args)
        return [str(self.gufo_binary), "serve", "--port", str(port), *gufo.get("serve", []),
                service or gufo["service"], "--model", str(model), "--served-model-name", MODEL_ALIAS,
                *args, *variant_args, *(extra or [])]

    def rooted(self, args: list[str]) -> list[str]:
        """Repository paths in arguments (`NAME=tests/...`) made absolute, so any working directory works."""
        out = []
        for arg in args:
            name, sep, value = arg.rpartition("=")
            candidate = self.root / (value if sep else arg)
            if not arg.startswith("-") and (value if sep else arg).startswith(("tests/", "docs/")) and candidate.exists():
                arg = f"{name}{sep}{candidate}" if sep else str(candidate)
            out.append(arg)
        return out

    def server(self, table: TableSpec, variant: str | None, tag: str, **kwargs: Any) -> Server:
        log = self.log_dir / f"{table.id}-gufo-{tag}.log"
        server = Server([], self.data["gufo"].get("readiness", "/ready"), log)
        server.command = self.command(variant, server.port, **kwargs)
        return server

    def new_extension_document(self) -> dict[str, Any] | None:
        """An extension's first benchmarks.json, with every table of bench.json as an empty suite, so
        one table can be filed before the others; None for Gufo's own models, whose file needs
        `model` fields (summary, sources) written by hand first."""
        if getattr(self.config, "extension", None) is None:
            return None
        document = store.new_document(self.config)
        document["engines"]["gufo"] = {"name": "Gufo", "role": "subject"}
        document["suites"] = [{**suite_of(table), "results": []} for table in self.config.tables()]
        print(f"new {store.path(self.config)}; fill in model.name, class, summary and format")
        return document

    def record(self, table: TableSpec, suite: dict[str, Any], results: list[dict[str, Any]],
               command: list[str], notes: list[str]) -> str | None:
        """File one table's results as `model-bench record` does; returns the run id."""
        path = store.path(self.config)
        evidence_dir = self.config.evidence_dir
        document = bench.read(path, evidence_dir) if path.exists() else self.new_extension_document()
        if document is not None:
            stored = next((s for s in document["suites"] if s["id"] == suite["id"]), None)
            if stored is not None and any(stored.get(k) != suite.get(k) for k in ("fixed", "axes", "metrics")):
                print(f"{suite['id']}: suite shape changed; its stored results are replaced")
                document["suites"] = [s for s in document["suites"] if s["id"] != suite["id"]]
            elif stored is not None:
                for key in ("title", "description", "variant", "display"):
                    if key in suite:
                        stored[key] = suite[key]
                # Placeholders of this suite's cells give way to the measurement (a renamed workload too).
                stored["results"] = [r for r in stored["results"] if r.get("status") != "todo" or r.get("engine") != "gufo"]
        record = {
            "schema": RECORD_SCHEMA, "engine": "gufo", "label": table.id,
            "run": {"command": command, "notes": notes, "build": self.source.get("buildMode", "nix-release")},
            "suites": [suite],
            "results": [{"suite": suite["id"], **r} for r in results],
        }
        document, run_id = apply_record(
            document, record, bench.load_registry(bench.registry_path(self.root)), model_id=self.config.model,
            source=self.source, fingerprint=self.fingerprint, patch_id=self.patch_id,
            extension=getattr(self.config, "extension", None),
            today=dt.date.today().isoformat(), check_dir=self.config.model_dir_override is None)
        bench.write(path, document, evidence_dir)
        print(f"{table.id}: {len(results)} results in {path} (run {run_id})")
        return run_id

    # ----- samples ----------------------------------------------------------

    def manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"schema": SAMPLES_SCHEMA, "samples": []}

    def save_sample(self, sample: dict[str, Any]) -> None:
        """Add or replace one sample (by id) in samples.json; files it no longer names are removed."""
        self.save_samples([sample], lambda s: s["id"] == sample["id"])

    def save_samples(self, samples: list[dict[str, Any]], replaced: Callable[[dict[str, Any]], bool]) -> None:
        """Write `samples` in place of the stored ones `replaced` accepts."""
        manifest = self.manifest()
        manifest["samples"] = [s for s in manifest["samples"] if not replaced(s)] + samples
        manifest["samples"].sort(key=lambda s: s["id"])
        named = {s[k] for s in manifest["samples"] for k in ("audio", "image") if k in s}
        for path in self.manifest_path.parent.glob("*"):
            if path.name != "samples.json" and path.name not in named:
                path.unlink()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for sample in samples:
            print(f"sample {sample['id']}: {self.manifest_path}")

    def captions(self, pcm: bytes, rate: int, tag: str) -> dict[str, Any]:
        """Live captions of a recording: realtime deltas, timed as a listener sees them.

        The audio streams over `/v1/realtime?intent=transcription` at its own
        pace in 100 ms chunks; each word takes the time its delta arrived,
        from the start of the audio. A recognition model captions its own
        recording; other models need Qwen3-ASR (`--asr PATH`).
        """
        log = self.log_dir / f"captions-{tag}.log"
        server = Server([], "/ready", log)
        if self.config.category == "asr":
            # A recognition model captions its own sample, with its own arguments.
            server.command = self.command(None, server.port)
        elif self.asr_weights is not None:
            server.command = [str(self.gufo_binary), "serve", "--port", str(server.port), "asr", "--model",
                              str(self.asr_weights), "--served-model-name", MODEL_ALIAS]
        else:
            raise SystemExit("captions need Qwen3-ASR: pass --asr PATH")
        audio = resample(pcm, rate, 24000)
        words: list[dict[str, Any]] = []
        with server:
            ws = WebSocket(server.base_url, "/v1/realtime?intent=transcription")
            try:
                ws.send_text(json.dumps({"type": "session.update", "session": {
                    "type": "transcription", "audio": {"input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": MODEL_ALIAS, "language": "en"}, "turn_detection": None}}}}))
                done = threading.Event()
                final: dict[str, str] = {}
                start = time.perf_counter()

                def listen() -> None:
                    while not done.is_set():
                        event = ws.receive_json()
                        kind = event.get("type", "")
                        if kind.endswith("input_audio_transcription.delta"):
                            at = time.perf_counter() - start
                            for word in event.get("delta", "").split():
                                words.append({"text": word, "t": round(at, 3)})
                        elif kind.endswith("input_audio_transcription.completed"):
                            final["text"] = event.get("transcript", "")
                            final["t"] = f"{time.perf_counter() - start:.3f}"
                            done.set()
                        elif kind == "error":
                            final["error"] = json.dumps(event)
                            done.set()

                listener = threading.Thread(target=listen, daemon=True)
                listener.start()
                chunk = 24000 * 2 // 10  # 100 ms
                for i, offset in enumerate(range(0, len(audio), chunk)):
                    target = start + i * 0.1
                    time.sleep(max(0.0, target - time.perf_counter()))
                    ws.send_text(json.dumps({"type": "input_audio_buffer.append",
                                             "audio": base64.b64encode(audio[offset:offset + chunk]).decode()}))
                ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
                done.wait(120)
            finally:
                ws.close()
        wait_process_exit(server)
        if "error" in final:
            raise RuntimeError(f"captions: {final['error']}")
        # Words sent only after the commit arrive together; they keep the order the transcript gives.
        return {"text": final.get("text", " ".join(w["text"] for w in words)), "words": words,
                "audio_s": round(len(pcm) / 2 / rate, 3), "commit_s": round(len(audio) / 2 / 24000, 3)}


# ----- shared tables --------------------------------------------------------

def suite_of(table: TableSpec) -> dict[str, Any]:
    spec = table.spec
    suite = {"id": spec.get("suite", table.id), "title": spec["title"], "fixed": dict(spec.get("fixed", {})),
             "axes": list(spec["axes"]), "metrics": list(spec["metrics"])}
    for key in ("description", "display"):
        if key in spec:
            suite[key] = spec[key]
    if table.spec.get("variant"):
        suite["variant"] = table.spec["variant"]
    return suite


def variants_of(session: Session, table: TableSpec) -> list[str]:
    wanted = table.spec.get("variants") or list(session.config.variants)
    have = [v for v in wanted if all(role in session.config.files and
                                     (v in session.config.files[role] or "*" in session.config.files[role] or
                                      "default" in session.config.files[role])
                                     for role in session.config.variants[v].get("requires", []))]
    skipped = [v for v in wanted if v not in have]
    if skipped:
        print(f"{table.id}: skipping variants without weights: {', '.join(skipped)}")
    return have


def run_loading(session: Session, table: TableSpec) -> None:
    results = []
    command: list[str] = []
    for variant in variants_of(session, table):
        samples = []
        for repetition in range(session.reps(table.spec, 1)):
            try:
                drop_file_cache(session.drop_caches)
            except SystemExit as reason:
                print(f"{table.id}: skipped; {reason}")
                return
            server = session.server(table, variant, f"{variant}-{repetition}")
            command = server.command
            with server:
                samples.append(server.ready_seconds)
            wait_process_exit(server)
        results.append({"params": {"model_variant": variant}, "status": "measured",
                        "metrics": {"load_ready_s": metric(median(samples), 2)}})
        print(f"{table.id} {variant}: ready {median(samples):.2f} s")
    if results:
        session.record(table, suite_of(table), results, command, [
            "file cache dropped before each launch; readiness = HTTP 200 on "
            f"{session.data['gufo'].get('readiness', '/ready')}"])


def peak_memory(session: Session, table: TableSpec, workload: Callable[[str], None], variant: str | None,
                tag: str = "memory") -> tuple[float, float, list[str]]:
    """(peak, use before the server started) of device-global memory in GiB over one workload, and the
    command of the server started for it."""
    if session.hip is None:
        raise SystemExit("memory needs hipMemGetInfo from the Gufo binary's libamdhip64 (Linux)")
    idle = session.hip.used_gib()
    server = session.server(table, variant, tag)
    with server:
        with Sampler(session.hip, server_pid(server)) as sampler:
            workload(server.base_url)
    wait_process_exit(server)
    peak = sampler.device_peak
    if peak is None or idle is None:
        raise SystemExit(f"{table.id}: hipMemGetInfo returned nothing")
    return peak, idle, server.command


def run_memory(session: Session, table: TableSpec, workload: Callable[[str], None], variant: str | None) -> None:
    """Peak device-global memory over one workload, from a server started for it."""
    peak, idle, command = peak_memory(session, table, workload, variant)
    label = table.spec["workload"]
    # The server's own footprint: a small model's peak is otherwise mostly what else uses the GPU.
    session.record(table, suite_of(table), [{
        "params": {"workload": label}, "status": "measured",
        "metrics": {"peak_device_memory_bytes": metric(round((peak - idle) * 2 ** 30))}}],
        command, [f"peak device-global hipMemGetInfo used (total - free), sampled every 100 ms, minus the "
                         f"{idle:.2f} GiB in use before the server started"])


def burst(count: int, job: Callable[[int], Response]) -> tuple[list[Response], float]:
    """`count` requests at once; their responses and the burst's wall time."""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=count) as pool:
        responses = list(pool.map(job, range(count)))
    return responses, time.perf_counter() - start


# ----- ASR ------------------------------------------------------------------

def asr_clip(session: Session) -> tuple[bytes, int]:
    return read_wav(session.root / SPEECH_FIXTURE)


def asr_request(base_url: str, wav: bytes, *, stream: bool) -> Response:
    body, kind = multipart({"model": MODEL_ALIAS, "response_format": "json", "language": "en",
                            **({"stream": "true"} if stream else {})},
                           {"file": ("clip.wav", wav, "audio/wav")})
    return http(base_url + "/v1/audio/transcriptions", data=body, headers={"Content-Type": kind},
                first=(lambda seen: b"transcript.text.delta" in seen) if stream else None)


def run_asr_single(session: Session, table: TableSpec) -> None:
    pcm, rate = asr_clip(session)
    wav = wav_bytes(pcm, rate)
    audio_s = len(pcm) / 2 / rate
    server = session.server(table, None, "single")
    walls, firsts, encode, text = [], [], [], []
    background = []
    with server:
        for index in range(session.warmups(table.spec) + session.reps(table.spec, 5)):
            streamed = asr_request(server.base_url, wav, stream=True)
            measured = index >= session.warmups(table.spec)
            before = cpu_load.sample(server_pid(server)) if measured else None
            plain = asr_request(server.base_url, wav, stream=False)
            if not measured:
                continue
            load = cpu_load.other_cpus(before, cpu_load.sample(server_pid(server)))
            if load is not None:
                background.append(load)
            timing = server_timing(plain.headers)
            walls.append(plain.wall_s)
            firsts.append(streamed.first_s)
            encode.append(timing.get("audio_encoder", 0) + timing.get("features", 0))
            text.append(timing.get("text_decoder", 0))
        transcript = plain.json().get("text", "")
    wait_process_exit(server)
    wall = median(walls)
    load_notes = []
    if background:
        load_notes.append(f"Logical CPUs busy outside the server during JSON requests (including client), "
                          f"median {median(background):.2f}, range {min(background):.2f} to {max(background):.2f} "
                          f"({len(background)}/{len(walls)} samples)")
        print(f"{table.id}: {load_notes[0]}")
    print(f"{table.id}: {wall:.3f} s, first text {median(firsts):.3f} s, {audio_s / wall:.1f}x real time")
    session.record(table, suite_of(table), [{
        "params": {"audio_s": round(audio_s, 3)}, "status": "measured", "metrics": {
            "request_median_s": metric(wall), "rtf": metric(wall / audio_s, 4),
            "realtime_speed_x": metric(audio_s / wall, 1), "first_text_s": metric(median(firsts)),
            "audio_encode_s": metric(median(encode)), "text_generation_s": metric(median(text))}}],
        server.command, [
            f"{SPEECH_FIXTURE.name}, {audio_s:g} s English speech, language en; median of "
            f"{len(walls)} warm requests after {session.warmups(table.spec)} warm-up",
            "wall time of a JSON response; first text from a separate streamed request "
            "(`stream=true`, first transcript.text.delta); stage times from Server-Timing, "
            "encode = features + audio encoder", f"transcript: {transcript.strip()}", *load_notes])
    if session.samples:
        asr_sample(session, pcm, rate, transcript)


def asr_sample(session: Session, pcm: bytes, rate: int, transcript: str) -> None:
    captions = session.captions(pcm, rate, "asr")
    target = session.manifest_path.parent / "transcription.opus"
    encode(session.root / SPEECH_FIXTURE, target, ["-c:a", "libopus", "-b:a", "32k", "-ac", "1"])
    session.save_sample({
        "id": "transcription", "kind": "transcription", "title": "Transcribing a recording live",
        "audio": target.name, "audio_s": captions["audio_s"],
        "source": "tests/functional/fixtures/audio/clear-english-voice.wav, published with the maintainer's "
                  "permission",
        "text": transcript.strip(), "words": captions["words"],
        "captions": "Words as Gufo's live transcription sent them while the recording streamed at its own "
                    "pace over /v1/realtime, timed from the start of the audio.",
    })


def asr_multi(session: Session, table: TableSpec) -> None:
    pcm, rate = asr_clip(session)
    wav = wav_bytes(pcm, rate)
    audio_s = len(pcm) / 2 / rate
    levels = [int(c) for c in table.spec["concurrency"]]
    server = session.server(table, None, "multi")
    results = []
    with server:
        idle_gtt = gtt_used()
        for count in levels:
            rounds = []
            gtt_peak = None
            for index in range(session.warmups(table.spec) + session.reps(table.spec, 3)):
                with Sampler(None) as sampler:
                    responses, wall = burst(count, lambda _: asr_request(server.base_url, wav, stream=True))
                if index >= session.warmups(table.spec):
                    rounds.append((responses, wall))
                    gtt_peak = max(gtt_peak or 0, sampler.gtt_peak or 0)
            after = gtt_used()
            walls = [r.wall_s for responses, _ in rounds for r in responses]
            firsts = [r.first_s for responses, _ in rounds for r in responses if r.first_s is not None]
            aggregate = median([count * audio_s / wall for _, wall in rounds])
            result = {"params": {"concurrency": count}, "status": "measured", "metrics": {
                "request_median_s": metric(median(walls)), "first_text_s": metric(median(firsts)),
                "request_realtime_speed_x": metric(audio_s / median(walls), 1),
                "realtime_speed_x": metric(aggregate, 1)}}
            if idle_gtt is not None and gtt_peak:
                result["metrics"]["gtt_peak_extra_bytes"] = metric(max(0, gtt_peak - idle_gtt), 0)
                result["metrics"]["gtt_idle_extra_bytes"] = metric(max(0, (after or idle_gtt) - idle_gtt), 0)
            results.append(result)
            print(f"{table.id} C{count}: request {median(walls):.3f} s, first text {median(firsts):.3f} s, "
                  f"{aggregate:.1f}x real time together")
    wait_process_exit(server)
    suite = suite_of(table)
    if not any("gtt_peak_extra_bytes" in r["metrics"] for r in results):
        suite["metrics"] = [m for m in suite["metrics"] if not m.startswith("gtt_")]
    note = "first text = first transcript.text.delta; real-time speed together = C x audio / burst wall time"
    if idle_gtt is not None:
        note += "; GTT extra = mem_info_gtt_used over the warm server's"
    session.record(table, suite, results, server.command, [
        f"C identical streamed requests of {SPEECH_FIXTURE.name} ({audio_s:g} s) per burst; "
        f"{session.warmups(table.spec)} warm-up burst then {session.reps(table.spec, 3)} timed per level", note])


def run_asr(session: Session, table: TableSpec) -> None:
    if table.base == "single-request":
        return run_asr_single(session, table)
    if table.base == "multi-request":
        return asr_multi(session, table)
    if table.base == "memory":
        pcm, rate = asr_clip(session)
        wav = wav_bytes(pcm, rate)
        return run_memory(session, table, lambda url: [asr_request(url, wav, stream=False) for _ in range(3)], None)
    raise SystemExit(f"{table.id}: no ASR runner for {table.base!r}")


# ----- TTS ------------------------------------------------------------------

def tts_payload(session: Session, variant: str, text: str, *, frames: int | None, pcm: bool,
                seed: int = 42) -> dict[str, Any]:
    sampling = dict(session.data.get("sampling", {}))
    payload = {"model": MODEL_ALIAS, "input": text, "seed": seed, **sampling,
               **session.config.variants[variant].get("request", {})}
    if frames is not None:
        payload["max_new_tokens"] = frames
    payload["response_format"] = "pcm" if pcm else "wav"
    return payload


def tts_request(session: Session, base_url: str, variant: str, text: str, *, frames: int | None,
                pcm: bool = True, seed: int = 42) -> Response:
    return post_json(base_url + "/v1/audio/speech", tts_payload(session, variant, text, frames=frames, pcm=pcm, seed=seed),
                     first=(lambda seen: len(seen) > 0) if pcm else None)


def audio_seconds(response: Response, pcm: bool) -> float:
    size = len(response.body) - (44 if not pcm else 0)
    return size / 2 / 24000


def run_tts_requests(session: Session, table: TableSpec) -> None:
    """Single and concurrent requests per variant: first audio, wall time and real-time speed."""
    spec = table.spec
    text = spec["text"]
    frames = int(spec["fixed"]["frames"])
    levels = [int(c) for c in spec.get("concurrency", [1])]
    # A buffered WAV table times whole responses; streamed PCM also times the first audio.
    pcm = spec["fixed"].get("transport") != "WAV"
    results = []
    command: list[str] = []
    for variant in variants_of(session, table):
        server = session.server(table, variant, variant)
        command = server.command
        with server:
            for count in levels:
                rounds = []
                for index in range(session.warmups(spec) + session.reps(spec, 3)):
                    responses, wall = burst(count, lambda i: tts_request(session, server.base_url, variant, text,
                                                                         frames=frames, pcm=pcm, seed=42 + i))
                    if index >= session.warmups(spec):
                        rounds.append((responses, wall))
                walls = [r.wall_s for responses, _ in rounds for r in responses]
                firsts = [r.first_s for responses, _ in rounds for r in responses if r.first_s is not None]
                audio = [audio_seconds(r, pcm) for responses, _ in rounds for r in responses]
                audio_s = median(audio)
                params = {"model_variant": variant, **({"concurrency": count} if "concurrency" in spec["axes"] else {})}
                values = {
                    "wall_s": metric(median(walls), 3), "first_audio_s": metric(median(firsts), 3) if firsts else None,
                    "rtf": metric(median(walls) / audio_s, 3),
                    "request_realtime_speed_x": metric(audio_s / median(walls), 2),
                    "realtime_speed_x": metric(median([sum(audio_seconds(r, pcm) for r in responses) / wall
                                                       for responses, wall in rounds]), 2)}
                results.append({"params": params, "status": "measured",
                                "metrics": {k: v for k, v in values.items() if k in spec["metrics"]}})
                print(f"{table.id} {variant} C{count}: first audio {median(firsts) if firsts else float('nan'):.3f} s, "
                      f"request {median(walls):.3f} s for {audio_s:.2f} s of audio")
        wait_process_exit(server)
        if session.samples and spec.get("sample"):
            tts_sample(session, table, variant)
    if results:
        transport = "streamed PCM over HTTP" if spec["fixed"].get("transport") != "WAV" else "buffered WAV"
        session.record(table, suite_of(table), results, command, [
            f"{frames} codec frames per request (max_new_tokens), {transport}, seed 42 + request "
            f"index, sampling {json.dumps(session.data.get('sampling', {}))}; {session.warmups(spec)} warm-up "
            f"burst then {session.reps(spec, 3)} timed per level",
            "first audio = first PCM bytes, client side; real-time speed together = audio of the burst / its "
            "wall time" if transport != "buffered WAV" else "wall time = the complete WAV response, client side"])


def tts_sample(session: Session, table: TableSpec, variant: str) -> None:
    text = table.spec["sample"]
    server = session.server(table, variant, f"{variant}-sample")
    with server:
        tts_request(session, server.base_url, variant, text, frames=None, pcm=True)  # warm-up
        response = tts_request(session, server.base_url, variant, text, frames=None, pcm=True)
    wait_process_exit(server)
    with tempfile.TemporaryDirectory() as scratch:
        wav = Path(scratch) / "speech.wav"
        wav.write_bytes(wav_bytes(response.body, 24000))
        target = session.manifest_path.parent / f"speech-{variant}.opus"
        encode(wav, target, ["-c:a", "libopus", "-b:a", "48k", "-ac", "1"])
    captions = session.captions(response.body, 24000, f"tts-{variant}")
    session.save_sample({
        "id": f"speech-{variant}", "kind": "speech", "variant": variant,
        "title": f"{session.config.variant_label(variant)} reading a text",
        "audio": target.name, "audio_s": captions["audio_s"], "input": text,
        "voice": session.config.variants[variant].get("voice_note", ""),
        "first_audio_s": round(response.first_s or 0, 3), "wall_s": round(response.wall_s, 3),
        "text": captions["text"], "words": captions["words"],
        "captions": "Words as Qwen3-ASR's live transcription heard the generated speech, streamed at its own "
                    "pace over /v1/realtime; they also check that the speech says the input.",
    })


def run_tts(session: Session, table: TableSpec) -> None:
    if table.base in ("single-request", "multi-request", "streaming", "concurrent-streaming"):
        return run_tts_requests(session, table)
    if table.base == "memory":
        variant = variants_of(session, table)[0]
        text = table.spec["text"]
        return run_memory(session, table, lambda url: [
            tts_request(session, url, variant, text, frames=int(table.spec["frames"])) for _ in range(3)], variant)
    raise SystemExit(f"{table.id}: no TTS runner for {table.base!r}")


# ----- image ----------------------------------------------------------------

def image_stages(log: Path, offset: int) -> dict[str, float]:
    """The last request's stage times from the server log line after `offset` bytes."""
    text = log.read_bytes()[offset:].decode("utf-8", "replace")
    found = re.findall(r"prompt_ms=([\d.]+) denoise_ms=([\d.]+) vae_ms=([\d.]+) total_ms=([\d.]+)", text)
    if not found:
        return {}
    prompt, denoise, vae, total = (float(v) / 1000 for v in found[-1])
    return {"prompt_encode_s": prompt, "denoise_s": denoise, "vae_s": vae, "server_total_s": total}


def run_image(session: Session, table: TableSpec) -> None:
    spec = table.spec
    variant = spec.get("variant") or variants_of(session, table)[0]
    if variant not in variants_of(session, table):
        return
    prompt = spec["prompt"]
    seed = int(spec.get("seed", 42))
    steps = spec.get("steps")
    sizes = [tuple(int(v) for v in size.split("x")) for size in spec["sizes"]]
    idle = session.hip.used_gib() if session.hip else None  # before the server holds anything
    server = session.server(table, variant, variant)
    results, memory, images = [], [], {}
    with server:
        log = server.log_path
        for width, height in sizes:
            runs = []
            sampler_peak = None
            for index in range(session.warmups(spec) + session.reps(spec, 3)):
                offset = log.stat().st_size if log.exists() else 0
                payload = {"model": MODEL_ALIAS, "prompt": prompt, "size": f"{width}x{height}", "seed": seed,
                           "n": 1, **({"steps": steps} if steps else {})}
                with Sampler(session.hip, server_pid(server), device_base=idle) as sampler:
                    response = post_json(server.base_url + "/v1/images/generations", payload)
                time.sleep(0.2)  # the log line follows the response
                if index < session.warmups(spec):
                    continue
                runs.append((response.wall_s, image_stages(log, offset)))
                sampler_peak = max(sampler_peak or 0, sampler.resident_peak or 0)
                images[(width, height)] = response.json()["data"][0]["b64_json"]
            wall = median([w for w, _ in runs])
            stage = {k: median([s[k] for _, s in runs if k in s]) for k in ("prompt_encode_s", "denoise_s", "vae_s")
                     if any(k in s for _, s in runs)}
            params = {"task": "Generation", "width": width, "height": height,
                      **({"steps": steps} if "steps" in spec["axes"] else {})}
            results.append({"params": params, "status": "measured",
                            "metrics": {"wall_s": metric(wall, 2), **{k: metric(v, 3) for k, v in stage.items()}}})
            memory.append({"params": {"width": width, "height": height}, "status": "measured",
                           "metrics": {"peak_resident_bytes": metric(round(sampler_peak))}})
            print(f"{table.id} {width}x{height}: {wall:.2f} s, peak {sampler_peak / 2 ** 30 if sampler_peak else 0:.1f} GiB")
    wait_process_exit(server)
    notes = [f"prompt {prompt!r}, seed {seed}, {steps or 'the default'} steps, one image per request over HTTP; "
             f"{session.warmups(spec)} warm-up then {session.reps(spec, 3)} timed per size",
             "stage times from the server's request log line; total is client wall time"]
    # Memory first: the profile requires a memory suite, so the timings validate only beside it.
    memory_spec = spec.get("memory")
    if memory_spec:
        memory_table = TableSpec(memory_spec["suite"], "memory", variant, memory_spec)
        session.record(memory_table, suite_of(memory_table), memory, server.command, [
            *notes[:1], "peak of the server's anonymous and shared resident memory plus the device-global memory "
            "in use over the value before the server started, sampled every 100 ms during the request; file-backed pages (mapped weights) are left "
            "out, and host memory the device also maps may be counted twice"])
    session.record(table, suite_of(table), results, server.command, notes)
    if session.samples:
        with tempfile.TemporaryDirectory() as scratch:
            for (width, height), b64 in images.items():
                png = Path(scratch) / f"{width}x{height}.png"
                png.write_bytes(base64.b64decode(b64))
                target = session.manifest_path.parent / f"image-{variant}-{width}x{height}.webp"
                encode(png, target, ["-c:v", "libwebp", "-quality", "82", "-frames:v", "1"])
                wall = next(r["metrics"]["wall_s"]["value"] for r in results
                            if r["params"]["width"] == width and r["params"]["height"] == height)
                session.save_sample({
                    "id": f"image-{variant}-{width}x{height}", "kind": "image", "variant": variant,
                    "title": f"{width} × {height}", "image": target.name, "width": width, "height": height,
                    "prompt": prompt, "seed": seed, "steps": steps, "wall_s": wall})


# ----- embedding and reranking ----------------------------------------------

def embedding_inputs(inputs: int, words: int) -> list[str]:
    """tools/models/embedding_gemma2/http_bench.py's inputs: distinct `word<N>` words, the same every request."""
    return [" ".join(f"word{(i * 7 + j) % 997}" for j in range(words)) for i in range(inputs)]


def corpus_documents(root: Path, corpus: dict[str, Any]) -> list[str]:
    """`corpus.words`-word sections of the Markdown files under `corpus.path` at `corpus.revision`, in order."""
    listing = subprocess.run(["git", "-C", str(root), "ls-tree", "--name-only", corpus["revision"], corpus["path"] + "/"],
                             capture_output=True, text=True, check=True).stdout.split()
    words: list[str] = []
    for name in sorted(n for n in listing if n.endswith(".md")):
        words += subprocess.run(["git", "-C", str(root), "show", f"{corpus['revision']}:{name}"],
                                capture_output=True, text=True, check=True).stdout.split()
    size = int(corpus["words"])
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + 1, size)]


def run_embedding(session: Session, table: TableSpec) -> None:
    spec = table.spec
    if table.base == "memory":
        return run_memory(session, table, lambda url: [post_json(url + "/v1/embeddings", {
            "model": MODEL_ALIAS, "input": embedding_inputs(32, 128)}) for _ in range(3)], None)
    server = session.server(table, None, "requests")
    results = []
    with server:
        for point in spec["points"]:
            count, inputs, words = int(point["concurrency"]), int(point["inputs"]), int(point["input_words"])
            walls, tokens, rounds = [], 0, []
            for index in range(session.warmups(spec) + session.reps(spec, 20)):
                texts = embedding_inputs(inputs, words)

                def job(i: int) -> Response:
                    return post_json(server.base_url + "/v1/embeddings", {"model": MODEL_ALIAS, "input": texts})
                responses, wall = burst(count, job)
                if index < session.warmups(spec):
                    continue
                rounds.append(wall)
                walls += [r.wall_s for r in responses]
                tokens = responses[0].json().get("usage", {}).get("prompt_tokens", 0)
            ordered = sorted(walls)
            p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
            results.append({"params": {**point, "input_tokens": tokens},
                            "status": "measured", "metrics": {
                                "request_median_s": metric(median(walls)), "request_p95_s": metric(p95),
                                "input_tok_s": metric(median([count * tokens / w for w in rounds]), 0)}})
            print(f"{table.id} C{count} x{inputs} {words} words: {median(walls) * 1000:.1f} ms, "
                  f"{median([count * tokens / w for w in rounds]):.0f} tok/s")
    wait_process_exit(server)
    session.record(table, suite_of(table), results, server.command, [
        "inputs are tools/models/embedding_gemma2/http_bench.py's runs of distinct `word<N>` words; tokens per "
        "request are the server's usage.prompt_tokens, `<bos>` and `<eos>` included; "
        f"{session.warmups(spec)} warm-up then {session.reps(spec, 20)} timed rounds per cell",
        "input throughput = C x tokens of one request / round wall time"])


def run_rerank(session: Session, table: TableSpec) -> None:
    spec = table.spec
    query = spec["query"]
    corpus = corpus_documents(session.root, spec["corpus"])

    def request(url: str, documents: int, seed: int) -> Response:
        if documents > len(corpus):
            raise SystemExit(f"{table.id}: the corpus has {len(corpus)} sections, not {documents}")
        return post_json(url + "/v1/rerank", {"model": MODEL_ALIAS, "query": query, "documents": corpus[:documents]})

    if table.base == "memory":
        return run_memory(session, table, lambda url: [request(url, int(spec["documents"]), i) for i in range(2)], None)
    server = session.server(table, None, "requests")
    results = []
    with server:
        for point in spec["points"]:
            documents, count = int(point["documents"]), int(point["concurrency"])
            walls, rounds, tokens = [], [], 0
            for index in range(session.warmups(spec) + session.reps(spec, 3)):
                responses, wall = burst(count, lambda i: request(server.base_url, documents, 10 * index + i))
                if index < session.warmups(spec):
                    continue
                walls += [r.wall_s for r in responses]
                rounds.append(wall)
                usage = responses[0].json().get("usage", {})
                tokens = usage.get("prompt_tokens") or usage.get("total_tokens") or 0
            results.append({"params": dict(point), "status": "measured", "metrics": {
                "wall_s": metric(median(walls), 3),
                **({"input_tok_s": metric(median([count * tokens / w for w in rounds]), 0)} if tokens else {})}})
            print(f"{table.id} {documents} documents C{count}: {median(walls):.3f} s, {tokens} prompt tokens")
    wait_process_exit(server)
    session.record(table, suite_of(table), results, server.command, [
        f"query {query!r} and the first N {spec['corpus']['words']}-word sections of "
        f"{spec['corpus']['path']}/*.md at {spec['corpus']['revision']}; {session.warmups(spec)} warm-up then "
        f"{session.reps(spec, 3)} timed rounds per cell"])


# ----- decisions ------------------------------------------------------------

def decision_request(root: Path, inputs: dict[str, Any], point: dict[str, Any], case: int,
                     media: bool = True) -> dict[str, Any]:
    """The `/v1/systemone` body of a canonical point: `input_words` words of the ticket and the first
    `questions` questions, or the picture or recording with its own question.

    The case number opens the text and differs per request, so no server can answer from the
    previous request's state. `media=False` leaves the picture or recording out.
    """
    workload, words, count = point["workload"], int(point["input_words"]), int(point["questions"])
    text = f"Ticket {100000 + case}.".split()
    ticket = " ".join(inputs["sentences"]).split()
    while len(text) < words:
        text += ticket[:words - len(text)]
    questions = inputs["questions"] if workload == "text" else inputs["media_questions"][workload]
    if count > len(questions):
        raise SystemExit(f"decision inputs have {len(questions)} {workload} questions, not {count}")
    body: dict[str, Any] = {"model": MODEL_ALIAS, "state": " ".join(text),
                            "questions": dict(list(questions.items())[:count])}
    if media and workload == "image":
        data = (root / DECISION_INPUTS / "receipt.jpg").read_bytes()
        body["images"] = ["data:image/jpeg;base64," + base64.b64encode(data).decode()]
    if media and workload == "audio":
        data = (root / SPEECH_FIXTURE).read_bytes()
        body["files"] = ["data:audio/wav;base64," + base64.b64encode(data).decode()]
    return body


def decide(url: str, body: dict[str, Any]) -> tuple[Response, int]:
    """One request with an answer to every question (`response.json()["answers"]`), and its input tokens."""
    response = post_json(url + "/v1/systemone", body)
    reply = response.json()
    answers = reply.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(body["questions"]):
        raise RuntimeError(f"/v1/systemone: expected answers to {sorted(body['questions'])}, got {reply!r:.400}")
    return response, int(reply.get("usage", {}).get("input_tokens", 0))


def ignores_media(url: str, root: Path, inputs: dict[str, Any], point: dict[str, Any], case: int, tokens: int) -> bool:
    """Whether the point's picture or recording added no input tokens: a server may ignore a field it does not know."""
    if point["workload"] == "text":
        return False
    return tokens <= decide(url, decision_request(root, inputs, point, case, media=False))[1]


def check_unsupported(url: str, root: Path, inputs: dict[str, Any], point: dict[str, Any], case: int) -> None:
    """Send a point marked `unsupported` once: the server must refuse it (HTTP 4xx) or ignore its picture or
    recording. A failure (HTTP 5xx) or an answer is no missing feature, and stops the run."""
    try:
        _, tokens = decide(url, decision_request(root, inputs, point, case))
    except RuntimeError as error:
        if 400 <= getattr(error.__cause__, "code", 0) < 500:
            return
        raise
    if not ignores_media(url, root, inputs, point, case, tokens):
        raise SystemExit(f"the model answers {point}; remove its `unsupported` reason from bench.json")


def decision_points(table: TableSpec) -> list[tuple[dict[str, Any], str | None]]:
    """The table's points as (params, why the model does not support it or None)."""
    return [({k: v for k, v in point.items() if k != "unsupported"}, point.get("unsupported"))
            for point in table.spec["points"]]


# Example files a server is sent: their type, and the largest one.
EXAMPLE_MEDIA = {"image": {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"},
                 "audio": {".wav": "audio/wav"}}
EXAMPLE_MEDIA_LIMIT = 2 << 20


def decision_examples(session: Session) -> list[tuple[dict[str, Any], Path | None]]:
    """The standard examples and the model's own (`examples` in bench.json), each with its media file.

    A standard file is relative to the repository, an author's to the model
    directory, which it cannot leave.
    """
    standard = json.loads((session.root / DECISION_INPUTS / "examples.json").read_text(encoding="utf-8"))
    custom = session.data.get("examples", [])
    if not isinstance(custom, list) or len(custom) > MAX_CUSTOM_EXAMPLES:
        raise SystemExit(f"bench.json examples: a list of at most {MAX_CUSTOM_EXAMPLES}")
    out: list[tuple[dict[str, Any], Path | None]] = []
    seen: set[str] = set()
    for kind, base, examples in (("standard", session.root, standard), ("custom", session.config.model_dir, custom)):
        for index, example in enumerate(examples):
            at = f"bench.json examples[{index}]" if kind == "custom" else f"standard example {index}"
            problems = example_problems(example)
            if not problems and set(example) - EXAMPLE_FIELDS:
                problems = [f"unknown fields {sorted(set(example) - EXAMPLE_FIELDS)}; the runner writes the answers"]
            if not problems and example["id"] in seen:
                problems = [f"id: {example['id']!r} is taken"]
            if problems:
                raise SystemExit(f"{at}: " + "; ".join(problems))
            seen.add(example["id"])
            path = None
            for field in EXAMPLE_MEDIA.keys() & example.keys():
                path = (base / str(example[field])).resolve()
                if not path.is_relative_to(base.resolve()) or not path.is_file():
                    raise SystemExit(f"{at}.{field}: {example[field]!r} is no file inside the benchmark directory")
                if path.suffix.lower() not in EXAMPLE_MEDIA[field] or path.stat().st_size > EXAMPLE_MEDIA_LIMIT:
                    raise SystemExit(f"{at}.{field}: one of {', '.join(EXAMPLE_MEDIA[field])}, "
                                     f"at most {EXAMPLE_MEDIA_LIMIT >> 20} MiB")
            out.append(({"kind": "decision", "set": kind, **example}, path))
    return out


def answer_example(url: str, example: dict[str, Any], path: Path | None) -> dict[str, Any]:
    """The example with the answers the server returns; it never sees `expected`."""
    body: dict[str, Any] = {"model": MODEL_ALIAS, "state": example["input"], "questions": example["questions"]}
    if path is not None:
        field = "image" if "image" in example else "audio"
        data = base64.b64encode(path.read_bytes()).decode()
        body["images" if field == "image" else "files"] = [
            f"data:{EXAMPLE_MEDIA[field][path.suffix.lower()]};base64,{data}"]
    response, _ = decide(url, body)
    return {**example, "answers": response.json()["answers"]}


def check_declined(url: str, example: dict[str, Any]) -> None:
    """Send a text example of a model that takes no text request once: the server must refuse it (HTTP 4xx)."""
    try:
        answer_example(url, example, None)
    except RuntimeError as error:
        if 400 <= getattr(error.__cause__, "code", 0) < 500:
            return
        raise
    raise SystemExit(f"the model answers example {example['id']!r}; remove the `unsupported` reasons of the "
                     "text points from bench.json")


def save_examples(session: Session, answered: list[tuple[dict[str, Any], Path | None]], run_id: str | None) -> None:
    """Store the answered examples as samples of `run_id`, with a compressed copy of each file sent."""
    samples = []
    for example, path in answered:
        sample = {**example, "run": run_id} if run_id else dict(example)
        if path is not None and "answers" in sample:
            field, suffix, args = (("image", ".webp", ["-c:v", "libwebp", "-quality", "82", "-frames:v", "1"])
                                   if "image" in sample else ("audio", ".opus", ["-c:a", "libopus", "-b:a", "32k"]))
            sample[field] = f"decision-{sample['id']}{suffix}"
            encode(path, session.manifest_path.parent / sample[field], args)
        elif path is not None:  # not sent: nothing to show
            sample = {k: v for k, v in sample.items() if k not in EXAMPLE_MEDIA}
        samples.append(sample)
    session.save_samples(samples, lambda s: s["kind"] == "decision")
    if problems := bench.samples_problems(session.config.model_dir):
        raise SystemExit("\n".join(problems))


def decision_base(table: TableSpec) -> str:
    """The table without the variant it is pinned to: `memory` for `memory-q8`."""
    return table.base.removesuffix(f"-{table.spec.get('variant')}")


def run_decision(session: Session, table: TableSpec) -> None:
    inputs = json.loads((session.root / DECISION_INPUTS / "inputs.json").read_text(encoding="utf-8"))
    variant = table.spec.get("variant")
    if decision_base(table) == "memory":
        return run_decision_memory(session, table, inputs, variant)
    spec = table.spec
    warmups, repetitions = session.warmups(spec), session.reps(spec, 10)
    examples = decision_examples(session) if session.samples else []
    if examples and ffmpeg() is None:
        raise SystemExit("the examples need ffmpeg on PATH (run in `nix develop`), or pass --no-samples")
    media = {params["workload"]: reason for params, reason in decision_points(table) if params["workload"] != "text"}
    text = [reason for params, reason in decision_points(table) if params["workload"] == "text"]
    no_text = text[0] if text and all(text) else None  # a model with a request format of its own
    for example, path in examples:
        kind = next((k for k in EXAMPLE_MEDIA if k in example), None)
        if kind and kind not in media:  # its point shows that the server reads the file
            raise SystemExit(f"example {example['id']!r}: the {table.id} table has no {kind} point")
        if kind and media[kind]:
            if example["set"] == "custom":
                raise SystemExit(f"example {example['id']!r} has an input the model does not take: {media[kind]}")
            example["unsupported"] = media[kind]
        if not kind and no_text:
            if example["set"] == "custom":
                raise SystemExit(f"example {example['id']!r} has an input the model does not take: {no_text}")
            example["unsupported"] = no_text
    server = session.server(table, variant, "requests")
    results, sizes, answered, case = [], [], [], 0
    with server:
        for params, unsupported in decision_points(table):
            if unsupported:
                case += 1
                check_unsupported(server.base_url, session.root, inputs, params, case)
                results.append({"params": params, "status": "unsupported", "reason": unsupported})
                continue
            walls, tokens = [], 0
            for index in range(warmups + repetitions):
                case += 1
                response, tokens = decide(server.base_url, decision_request(session.root, inputs, params, case))
                if index >= warmups:
                    walls.append(response.wall_s)
            workload, questions = params["workload"], params["questions"]
            if not tokens:
                raise SystemExit(f"{table.id}: the response has no usage.input_tokens")
            if ignores_media(server.base_url, session.root, inputs, params, case, tokens):
                raise SystemExit(f"{table.id}: the server ignored the {workload} input; give its point "
                                 "an `unsupported` reason in bench.json")
            wall = median(walls)
            results.append({"params": params, "status": "measured", "metrics": {
                "request_median_s": metric(wall), "decisions_per_s": metric(questions / wall, 1),
                "input_tok_s": metric(tokens / wall, 0)}})
            label = f"{workload}, {params['input_words']} words, {questions} question{'s' if questions > 1 else ''}"
            sizes.append(f"{label}: {tokens}")
            print(f"{table.id} {label}: {wall * 1000:.1f} ms, {tokens} input tokens")
        for example, path in examples:  # after every timed request
            if "unsupported" in example and path is None:
                check_declined(server.base_url, example)
            answered.append((example if "unsupported" in example else
                             answer_example(server.base_url, example, path), path))
    wait_process_exit(server)
    run_id = session.record(table, suite_of(table), results, server.command, [
        f"requests of {DECISION_INPUTS}, a different ticket number in each; one at a time, median of "
        f"{repetitions} after {warmups} warm-up per row",
        "input tokens per request (usage.input_tokens): " + "; ".join(sizes)])
    if examples:
        save_examples(session, answered, run_id)


def run_decision_memory(session: Session, table: TableSpec, inputs: dict[str, Any], variant: str | None) -> None:
    shapes = {"text": [(4096, 1), (512, 16)], "image": [(32, 1)], "audio": [(32, 1)]}
    # A text request the model cannot take (a short context) is left out; the other one fills the row.
    skipped = {(p["input_words"], p["questions"]) for t in session.config.tables() if decision_base(t) == "requests"
               for p, reason in decision_points(t) if reason and p["workload"] == "text"}
    shapes["text"] = [s for s in shapes["text"] if s not in skipped]
    if not shapes["text"] and any(p["workload"] == "text" and not reason for p, reason in decision_points(table)):
        raise SystemExit(f"{table.id}: the requests table marks both text requests of this row unsupported")
    results, before, command = [], [], []
    for params, unsupported in decision_points(table):
        workload = params["workload"]
        if unsupported:
            results.append({"params": params, "status": "unsupported", "reason": unsupported})
            continue

        def requests(url: str) -> None:
            for case in range(3):
                for words, questions in shapes[workload]:
                    decide(url, decision_request(session.root, inputs, {
                        "workload": workload, "input_words": words, "questions": questions}, case))

        peak, idle, command = peak_memory(session, table, requests, variant, f"memory-{workload}")
        results.append({"params": params, "status": "measured",
                        "metrics": {"peak_device_memory_bytes": metric(round((peak - idle) * 2 ** 30))}})
        before.append(f"{workload} {idle:.2f}")
        print(f"{table.id} {workload}: {peak - idle:.2f} GiB")
    session.record(table, suite_of(table), results, command, [
        "peak device-global hipMemGetInfo used (total - free), sampled every 100 ms, minus the use before each "
        f"row's server started (GiB: {', '.join(before)})",
        f"text is three rounds of {' and '.join(f'{w:,} words with {q} question' + 's' * (q > 1) for w, q in shapes['text'])}"
        "; image and audio are three requests each"])


RUNNERS: dict[str, Callable[[Session, TableSpec], None]] = {
    "asr": run_asr, "tts": run_tts, "image": run_image, "embedding": run_embedding, "reranker": run_rerank,
    "decision": run_decision,
}


def run_table(session: Session, table: TableSpec) -> None:
    if table.base == "loading":
        return run_loading(session, table)
    runner = RUNNERS.get(session.config.category)
    if runner is None:
        raise SystemExit(f"category {session.config.category!r} has no runner")
    runner(session, table)
