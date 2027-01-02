"""LLM category: loading, single-user depth sweeps, concurrency, memory."""

from __future__ import annotations

import base64
import contextlib
import copy
import datetime as dt
import functools
import hashlib
import json
import struct
import zlib
import random
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gufo.serving_bench import (
    PromptCase,
    RequestObservation,
    benchmark_sampling,
    load_prompt_suite,
    reference_report,
    run_corpus_benchmark,
    run_request,
)

from gufo import benchmarks as bench

from . import store
from .artifacts import TP2_TARGET, new_artifact, public_command
from .config import BenchConfig, TableSpec
from .servers import HipMemory, PairServer, Server, drop_file_cache, wait_process_exit

print = functools.partial(print, flush=True)  # progress must reach redirected logs immediately

MODEL_ALIAS = "bench"
# Discarded warm-up requests per depth (single user) and rounds per concurrency level (multi):
# the first request at a new depth, or the first decode after load, runs cold (DeepSeek V4.1
# streams experts from disk: up to 30% slow at a new depth, 15-23% on the first decode).
DEFAULT_WARMUP = 1
# Warm-up requests use their own turn text, so they never prefill a timed turn.
WARMUP_REPETITION = -1
CLIENT_ID = "model-bench"
REQUEST_TIMEOUT = 3600.0

WORDS = (
    "the river bends past a quiet town where old mills once ground wheat for "
    "every family along the valley and children still climb the stone bridge "
    "to watch boats carry timber salt and wool toward distant markets while "
    "farmers mend fences count sheep and argue about rain clouds that gather "
    "over the western hills each autumn evening before the harvest festival "
    "brings music lanterns and long tables of bread cheese apples and cider "
    "shared by neighbours who remember older winters when snow closed the "
    "road for weeks and stories were traded by firelight instead of coins"
).split()


@dataclass(frozen=True)
class Pair:
    """A TP=2 pair: rank 0 runs here, rank 1 on `peer_host` over ssh.

    Both ranks run the same command with the same model paths; `extra` holds
    the options both need (token file, RDMA device, GID index).
    """

    peer_host: str
    bind: str
    extra: tuple[str, ...] = ()

    def args(self, rank: int) -> list[str]:
        place = ["--tp-bind", self.bind] if rank == 0 else ["--tp-peer", self.bind]
        return ["--tp-world-size", "2", "--tp-rank", str(rank), *place, *self.extra]


class Session:
    """Shared run state: config, target, server factory and identities."""

    def __init__(
        self,
        config: BenchConfig,
        target: str,
        *,
        gufo_binary: Path,
        reference_binary: str,
        source: dict[str, Any],
        fingerprint: dict[str, Any] | None,
        log_dir: Path,
        document: str,
        todo_only: bool,
        drop_caches: str | None = None,
        repetitions: int | None = None,
        warmup: int | None = None,
        fresh: bool = False,
        depths: list[int] | None = None,
        modes: list[str] | None = None,
        context: int | None = None,
        pair: Pair | None = None,
        artifact_target: str | None = None,
        patch_id: str | None = None,
    ):
        self.config = config
        self.target = target
        if pair is not None and target != "gufo":
            raise ValueError("a TP=2 pair runs Gufo only")
        self.pair = pair
        self._artifact_target = artifact_target
        self.gufo_binary = gufo_binary
        self.reference_binary = reference_binary
        self.source = source
        self.fingerprint = fingerprint
        self.log_dir = log_dir
        self.document = document
        self.todo_only = todo_only
        self.drop_caches = drop_caches
        self.repetitions = repetitions
        if warmup is not None and warmup < 0:
            raise ValueError("--warmup must be zero or more")
        self.warmup = warmup
        self.fresh = fresh
        self.depths = depths
        self.modes = modes
        self.context = context
        self.patch_id = patch_id if target == "gufo" else None
        self.tokenizer_calibration: dict[str | None, tuple[int, float]] = {}

    def reps(self, spec: dict[str, Any], default: int = 1) -> int:
        return self.repetitions or int(spec.get("repetitions", default))

    def warmups(self, spec: dict[str, Any]) -> int:
        """Discarded warm-up requests (single user, per depth) or rounds (per concurrency level)."""
        return self.warmup if self.warmup is not None else int(spec.get("warmup", DEFAULT_WARMUP))

    def for_table(self, table: TableSpec) -> "Session":
        """This session with the config `table` measures (its drafter's block)."""
        config = self.config.for_table(table)
        if config is self.config:
            return self
        view = copy.copy(self)
        view.config = config
        return view

    @property
    def profile(self) -> str:
        return "gufo" if self.target == "gufo" else self.config.data["reference"]["endpoint_profile"]

    @property
    def cache_prompt(self) -> bool | None:
        return None if self.target == "gufo" else True

    @property
    def request_model(self) -> str:
        return MODEL_ALIAS

    @property
    def artifact_target(self) -> str:
        """The artifacts' target name: a pair's sit beside the one-host ones."""
        if self._artifact_target:
            return self._artifact_target
        return TP2_TARGET if self.pair else self.target

    def spec_value(self, spec: dict[str, Any], key: str) -> Any:
        """A table setting, or its `tp2_` override when measuring a pair."""
        if self.pair and f"tp2_{key}" in spec:
            return spec[f"tp2_{key}"]
        return spec[key]

    # ----- server commands -------------------------------------------------

    def gufo_command(self, table: TableSpec, *, mode: str | None, context: int, sessions: int, port: int) -> list[str]:
        cfg = self.config
        gguf = cfg.file("gguf", table.variant)
        llm_args = list(cfg.data["gufo"].get("llm", []))
        command = [str(self.gufo_binary), "serve", "--port", str(port), "--sessions", str(sessions),
                   *cfg.data["gufo"].get("serve", []), "llm", "--model", str(gguf),
                   "--context", str(context), "--served-model-name", MODEL_ALIAS, *llm_args]
        if table.kind == "image-encoder":
            command += ["--mmproj", str(cfg.file("mmproj", table.variant)), "--max-request-bytes", str(64 << 20)]
        elif any("mmproj" in spec.get("requires", []) for name, spec in cfg.variants.items()
                 if table.variant in (None, name)):
            # a model that serves only with its projector (LFM3-VL): every table loads it; a
            # table of no variant (shared `*` files) loads it when any variant requires it
            command += ["--mmproj", str(cfg.file("mmproj", table.variant))]
        if mode and mode != "ar":
            command += cfg.substitute(cfg.speculative["gufo_args"], table.variant)
        return command

    def reference_binary_for(self, mode: str | None) -> str:
        """The reference executable; a speculative mode may name its own build."""
        if mode and mode != "ar":
            override = self.config.speculative.get("reference", {}).get("server")
            if override:
                return override
        return self.reference_binary

    def reference_command(self, table: TableSpec, *, mode: str | None, context: int, parallel: int, port: int) -> list[str]:
        cfg = self.config
        gguf = cfg.file("gguf", table.variant)
        args = list(cfg.data["reference"]["args"])
        command = [self.reference_binary_for(mode), "-m", str(gguf), "-c", str(context), "-np", str(parallel),
                   "--port", str(port), "--host", "127.0.0.1", "--alias", MODEL_ALIAS, *args]
        if table.kind == "image-encoder":
            command += ["--mmproj", str(cfg.file("mmproj", table.variant))]
        if mode and mode != "ar":
            args = cfg.reference_speculative
            if args is None:
                raise RuntimeError(f"{cfg.reference_name} has no configured {mode} mode")
            command += cfg.substitute(args, table.variant)
        return command

    def server(self, table: TableSpec, *, mode: str | None, context: int, sessions: int, tag: str) -> Server:
        readiness = self.config.data["gufo"]["readiness"] if self.target == "gufo" else self.config.data["reference"]["readiness"]
        log = self.log_dir / f"{table.id}-{self.target}-{tag}.log"
        placeholder = Server([], readiness, log)
        if self.target == "gufo" and self.pair:
            command = self.gufo_command(table, mode=mode, context=context, sessions=sessions, port=placeholder.port)
            pair = PairServer(command + self.pair.args(0), command + self.pair.args(1), self.pair.peer_host,
                              readiness, log)
            pair.port = placeholder.port  # the port the command names
            return pair
        if self.target == "gufo":
            command = self.gufo_command(table, mode=mode, context=context, sessions=sessions, port=placeholder.port)
        else:
            command = self.reference_command(table, mode=mode, context=context, parallel=sessions, port=placeholder.port)
            if shutil.which(command[0]) is None:
                raise RuntimeError(
                    f"{command[0]} not on PATH; select its optional Nix reference package "
                    "(see docs/internal/benchmarks.md)"
                )
            self.reference_version(mode)
        placeholder.command = command
        return placeholder

    def reference_version(self, mode: str | None = None) -> str | None:
        if self.target != "reference":
            return None
        binary = self.reference_binary_for(mode)
        cache = self.__dict__.setdefault("_reference_versions", {})
        if binary not in cache:
            completed = subprocess.run([binary, "--version"], capture_output=True, text=True)
            lines = (completed.stdout + completed.stderr).splitlines()
            versions = [line.strip() for line in lines if line.strip().startswith("version:")]
            cache[binary] = f"{Path(binary).name} {versions[0] if versions else 'version unknown'}"
        return cache[binary]

    def artifact(self, table: TableSpec, *, mode: str | None, command: list[str], notes: list[str]) -> dict[str, Any]:
        version = self.reference_version(mode)
        if version:
            notes = [f"{self.config.reference_name}: {version}", *notes]
        if self.pair:
            notes = [*notes, "TP=2 pair: rank 0 serves HTTP here, rank 1 runs the same command "
                             "on a second host; the rank options' addresses and token are not recorded"]
        artifact = new_artifact(self.config, table, self.artifact_target, mode=mode, command=command,
                                source=self.source, fingerprint=self.fingerprint, notes=notes)
        if self.pair:
            artifact["topology"] = {"tpWorldSize": 2}
        return artifact

    def store(self, table: TableSpec, artifact: dict[str, Any]) -> None:
        """File the table's rows into benchmarks.json; rows this run did not measure keep theirs."""
        store.save_table(self.config, table, self.artifact_target, artifact, fresh=self.fresh,
                         patch_id=self.patch_id)

    def request(self, base_url: str, prompt: str, max_tokens: int, *, index: int = 0,
                messages: list[dict[str, Any]] | None = None,
                cache_prompt: bool | None = "default",  # type: ignore[assignment]
                extra_body: dict[str, Any] | None = None, raw: bool = False) -> RequestObservation:
        return run_request(
            base_url=base_url, model=self.request_model, prompt=prompt, max_tokens=max_tokens,
            temperature=float(self.config.data["sampling"]["temperature"]),
            timeout_seconds=REQUEST_TIMEOUT, client_id=CLIENT_ID, concurrency=1,
            repetition=1, request_index=index, endpoint_profile=self.profile,
            cache_prompt=self.cache_prompt if cache_prompt == "default" else cache_prompt, messages=messages,
            extra_body=extra_body, raw=raw,
        )

    def chat_text(self, base_url: str, messages: list[dict[str, str]], max_tokens: int,
                  extra_body: dict[str, Any] | None = None) -> str:
        """Non-streaming completion text, used to build a reusable conversation prefix."""
        payload = {"model": self.request_model, "messages": messages, "max_tokens": max_tokens,
                   **benchmark_sampling(float(self.config.data["sampling"]["temperature"]), self.profile),
                   "stream": False}
        if self.cache_prompt is not None:
            payload["cache_prompt"] = self.cache_prompt
        if extra_body:
            payload.update(extra_body)
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json", "X-Client-ID": CLIENT_ID}, method="POST")
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            reply = json.loads(response.read().decode("utf-8"))
        content = reply["choices"][0]["message"].get("content")
        return content if isinstance(content, str) else ""


# ----- synthetic prompts ---------------------------------------------------


def synthetic_text(seed: int, words: int) -> str:
    """Deterministic prose-like text with a fixed vocabulary."""
    rng = random.Random(seed)
    out: list[str] = []
    count = 0
    while count < words:
        sentence_len = min(rng.randint(6, 14), words - count)
        sentence = [rng.choice(WORDS) for _ in range(sentence_len)]
        sentence[0] = sentence[0].capitalize()
        out.append(" ".join(sentence) + ".")
        count += sentence_len
        if rng.random() < 0.2:
            out.append("\n\n")
    return " ".join(out).replace(" \n\n ", "\n\n").strip()


def prefix_text(seed: int, words: int) -> str:
    """Deterministic prose-like text whose shorter lengths are prefixes of the longer ones.

    Whole sentences of one seeded stream are taken until `words` is reached, so the
    prefix of a deeper depth starts with the text of every shallower one: a sweep
    from shallow to deep extends the server's cached prefix instead of prefilling a
    new one at every depth.
    """
    rng = random.Random(seed)
    out: list[str] = []
    count = 0
    while count < words:
        sentence = [rng.choice(WORDS) for _ in range(rng.randint(6, 14))]
        sentence[0] = sentence[0].capitalize()
        out.append(" ".join(sentence) + ".")
        count += len(sentence)
        if rng.random() < 0.2:
            out.append("\n\n")
    return " ".join(out).replace(" \n\n ", "\n\n").strip()


class Tokenizer:
    """Estimates token counts for synthetic text from server-reported usage."""

    def __init__(self, session: Session, base_url: str, variant: str | None = None):
        self.session = session
        self.base_url = base_url
        # Template tokens of a turn that continues a cached prefix, once a miss showed they are not
        # `overhead`: turns the template always writes (a default system prompt) are in the prefix.
        self.turn_overhead: float | None = None
        if variant in session.tokenizer_calibration:
            self.overhead, self.ratio = session.tokenizer_calibration[variant]
            return
        overhead = session.request(base_url, "Hi", 1).prompt_tokens - 1
        probe_words = 3000
        probe = session.request(base_url, synthetic_text(7777, probe_words), 1).prompt_tokens
        self.overhead = overhead
        self.ratio = (probe - overhead) / probe_words
        session.tokenizer_calibration[variant] = (self.overhead, self.ratio)

    def recalibrate(self, observation: RequestObservation, *, overhead: int, words: int,
                    turn_words: int | None = None) -> None:
        """Correct the ratio from a request of `words` words, and the turn's template tokens from its last turn.

        `turn_words` is the length of a new turn whose cached prefix landed on its depth but which
        missed its own size: the tokens its words do not account for are the template's, a fixed
        offset that no ratio corrects. They are part of `overhead`, which bounds what one noisy
        request can move.
        """
        measured = observation.prefill_tokens + observation.cached_prompt_tokens
        self.ratio = (measured - overhead) / words
        if turn_words is not None:
            self.turn_overhead = min(max(0.0, observation.prefill_tokens - turn_words * self.ratio), overhead)

    def words_for(self, tokens: int) -> int:
        return max(1, round(tokens / self.ratio))

    def count(self, text: str) -> int | None:
        """Exact token count of `text` from the server's `/tokenize`, or None when it has none."""
        if getattr(self, "_no_tokenize", False):
            return None
        request = urllib.request.Request(self.base_url + "/tokenize", data=json.dumps({"content": text}).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return len(json.loads(response.read())["tokens"])
        except (OSError, ValueError, KeyError):
            self._no_tokenize = True
            return None

    def fit_words(self, seed: int, target: int, ratio: float, slack: int) -> int:
        """Words of `prefix_text(seed, ...)` whose exact token count is within `slack` of `target`.

        Uses the server's tokenizer, so a depth lands on its target at the first
        attempt instead of after a discarded, timed-shape turn; falls back to the
        ratio estimate when the server has no `/tokenize`.
        """
        words = max(1, round(target / ratio))
        for _ in range(6):
            tokens = self.count(prefix_text(seed, words))
            if tokens is None or abs(tokens - target) <= slack:
                break
            words = max(1, words + round((target - tokens) / ratio))
        return words


def _tolerance(target: int, fraction: float) -> int:
    return bench.depth_tolerance(target, fraction)


def _mean_sd(values: list[float]) -> tuple[float, float | None]:
    if len(values) < 2:
        return values[0], None
    return statistics.fmean(values), statistics.stdev(values)


# ----- tables ----------------------------------------------------------------


def _selected_rows(session: Session, table: TableSpec, labels: dict[Any, str],
                   display_table: TableSpec | None = None) -> list[Any]:
    """Row keys to measure, honouring --todo against the current document."""
    if not session.todo_only:
        return list(labels)
    from .render import todo_rows

    todo = todo_rows(session.config, session.document, display_table or table, session.target,
                     table.spec["label"] if display_table else None)
    if todo is None:
        return list(labels)
    return [key for key, label in labels.items() if label in todo]


def run_loading(session: Session, table: TableSpec) -> None:
    cfg = session.config
    spec = table.spec
    keys = _selected_rows(session, table, {v: cfg.variant_label(v) for v in cfg.variants})
    if not keys:
        print(f"{table.id}: nothing to do")
        return
    rows: dict[str, Any] = {}
    command: list[str] = []
    for variant in keys:
        sub = TableSpec(table.id, table.base, variant, spec)
        cfg.require_files(variant)
        samples: list[float] = []
        for repetition in range(session.reps(spec)):
            try:
                drop_file_cache(session.drop_caches)
            except SystemExit as reason:
                print(f"{table.id}: skipped; {reason}")
                return
            # Load with the speculative support files on both sides when the reference has the mode.
            mode = cfg.speculative.get("mode", "ar") if (session.target == "gufo" or cfg.reference_speculative) else None
            if session.modes and mode not in session.modes:
                mode = "ar"
            sessions = int(spec.get("sessions", 1))
            context = session.context or int(spec["context"])
            server = session.server(sub, mode=mode,
                                    context=context if session.target == "gufo" else context * sessions,
                                    sessions=sessions, tag=f"{variant}-{repetition}")
            command = server.command
            with server:
                assert server.ready_seconds is not None
                samples.append(server.ready_seconds)
            wait_process_exit(server)
        mean, sd = _mean_sd(samples)
        rows[variant] = {"ready_s": round(mean, 3), "ready_s_sd": None if sd is None else round(sd, 3),
                         "samples": len(samples), "command": " ".join(public_command(command))}
        print(f"{table.id} {variant}: ready {mean:.2f} s")
    artifact = session.artifact(table, mode=mode, command=command,
                                notes=["file cache reset before each launch with " +
                                       ("the supplied --drop-caches command" if session.drop_caches else
                                        "`echo 3 > /proc/sys/vm/drop_caches`"),
                                       f"readiness = HTTP 200 on {cfg.data['gufo' if session.target == 'gufo' else 'reference']['readiness']}"])
    artifact["rows"] = rows
    session.store(table, artifact)


# Room a single-user server keeps beyond the deepest depth, prompt and output it serves.
CONTEXT_SLACK = 512


def context_groups(depths: list[int], context: int, long_context: int | None,
                   turn: int) -> list[tuple[int, list[int]]]:
    """(server context, depths) pairs: depths that fit `context`, then the deeper ones at `long_context`."""
    fits = [d for d in depths if d + turn + CONTEXT_SLACK <= context or not long_context]
    deep = [d for d in depths if d not in fits]
    if deep and max(deep) + turn > long_context:
        raise SystemExit(f"depth {max(deep)} does not fit long_context {long_context}")
    return [(c, g) for c, g in ((context, fits), (long_context, deep)) if g]


def _run_single_group(session: Session, jobs: list[dict[str, Any]], server: Any, group: list[int], context: int,
                      *, prompt_tokens: int, output_tokens: int, fraction: float, seed: int, repetitions: int,
                      warmup: int = DEFAULT_WARMUP) -> tuple["Tokenizer", str | None]:
    """Measure `group` for every job (a table and its rows) on one server.

    Depths run shallow to deep, and every job (a workload of the table) measures
    each depth before the next, so they all extend the same cached prefix. Each
    depth first runs `warmup` discarded requests of the timed shape, so the
    first timed sample is not the first one at a new depth. Returns the
    tokenizer and why the server died, or None.
    """
    killed: str | None = None
    with server:
        tokenizer = Tokenizer(session, server.base_url, jobs[0]["table"].variant)
        for depth in group:
            if killed:
                break
            for job in jobs:
                if depth not in job["keys"]:
                    continue
                table, spec, rows, failures = job["table"], job["table"].spec, job["rows"], job["failures"]
                pps: list[float] = []
                tgs: list[float] = []
                accepts: list[float] = []
                counts: list[dict[str, Any]] = []
                task = spec.get("depth_workloads", {}).get(str(depth), spec.get("workload", "prose"))
                try:
                    for index in range(warmup):
                        _measure_depth(session, server.base_url, tokenizer, depth=depth,
                                       prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                                       fraction=fraction, seed=seed, repetition=WARMUP_REPETITION - index,
                                       task=task, warmup=True)
                    observations = [
                        _measure_depth(session, server.base_url, tokenizer, depth=depth,
                                       prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                                       fraction=fraction, seed=seed, repetition=repetition,
                                       task=task)
                        for repetition in range(repetitions)
                    ]
                except (RuntimeError, OSError) as failure:  # OSError: server died mid-request
                    exit_code = server.process.poll() if server.process else None
                    if exit_code is not None:
                        # The server was killed (SIGKILL = the kernel OOM killer on this host):
                        # this depth and every deeper one are unmeasurable here, not TODO.
                        killed = (f"server exited with {exit_code} while measuring d{depth} "
                                  f"(context {context}); {'OOM-killed' if exit_code == -9 else 'crashed'}")
                        for other in jobs:
                            for remaining in group[group.index(depth):]:
                                if remaining in other["keys"] and str(remaining) not in other["rows"]:
                                    other["rows"][str(remaining)] = {"unavailable": killed}
                                    print(f"{other['table'].id} d{remaining}: n/a, {killed}")
                            other["failures"].append(killed)
                        break
                    print(f"{table.id} d{depth}: FAILED, row left as is: {failure}")
                    failures.append(f"d{depth}: {failure}")
                    continue
                per_step: list[float] = []
                for observation in observations:
                    if observation.prefill_tokens_per_second is not None:
                        pps.append(observation.prefill_tokens_per_second)
                    if observation.decode_tokens_per_second is not None:
                        tgs.append(observation.decode_tokens_per_second)
                    if observation.draft_acceptance is not None:
                        accepts.append(observation.draft_acceptance * 100.0)
                    accepted = observation.draft_accepted_tokens
                    # Every verification step yields the accepted draft tokens plus one
                    # target token, so steps = completion - accepted.
                    if observation.draft_tokens > 0 and observation.completion_tokens > accepted:
                        per_step.append(accepted / (observation.completion_tokens - accepted))
                    counts.append({"cache_n": observation.cached_prompt_tokens,
                                   "prompt_n": observation.prefill_tokens,
                                   "predicted_n": observation.completion_tokens,
                                   "draft_n": observation.draft_tokens,
                                   "draft_n_accepted": accepted,
                                   "completion_sha256": observation.completion_sha256})
                row: dict[str, Any] = {"counts": counts, "samples": repetitions, "workload": task,
                                       "command": " ".join(public_command(server.command))}
                for name, values in (("pp", pps), ("tg", tgs), ("acceptance", accepts),
                                     ("accepted_per_step", per_step)):
                    if values:
                        mean, sd = _mean_sd(values)
                        row[name] = round(mean, 2)
                        row[f"{name}_sd"] = None if sd is None else round(sd, 2)
                rows[str(depth)] = row
                print(f"{table.id} d{depth}: pp {row.get('pp')} tg {row.get('tg')} "
                      f"accepted/step {row.get('accepted_per_step')}")
    wait_process_exit(server)
    return tokenizer, killed


def run_single(session: Session, table: TableSpec, display_table: TableSpec | None = None) -> None:
    """Measure a single-user table; a table with workloads measures them all on the same servers."""
    cfg = session.config
    workloads = table.workload_tables()
    tables = workloads or [table]
    display = table if workloads else display_table
    if session.modes and ("ar" if not table.speculative else cfg.speculative["mode"]) not in session.modes:
        print(f"{table.id}: skipped by --mode")
        return
    if table.speculative and session.target != "gufo" and cfg.reference_speculative is None:
        print(f"{table.id}: {cfg.reference_name} has no {cfg.speculative['label']} mode; the table compares against its AR column")
        return
    jobs: list[dict[str, Any]] = []
    for each in tables:
        cfg.require_files(each.variant)
        depths = [int(d) for d in session.spec_value(each.spec, "depths")]
        if session.depths:
            depths = [d for d in depths if d in session.depths]
        keys = _selected_rows(session, each, {d: f"{d:,}" for d in depths}, display)
        if not keys:
            print(f"{each.id}: nothing to do")
            continue
        jobs.append({"table": each, "keys": keys, "rows": {}, "failures": []})
    if not jobs:
        return
    spec = jobs[0]["table"].spec
    prompt_tokens = int(spec["prompt_tokens"])
    output_tokens = int(spec["output_tokens"])
    fraction = float(spec.get("depth_tolerance", bench.DEPTH_TOLERANCE))
    repetitions = session.reps(spec)
    warmup = session.warmups(spec)
    base_seed = int(spec.get("prefix", {}).get("seed", 1))
    mode = cfg.speculative["mode"] if table.speculative else "ar"
    keys = sorted({d for job in jobs for d in job["keys"]})

    base_context = session.context or int(session.spec_value(spec, "context"))
    long_context = None if session.context or session.pair else spec.get("long_context")
    if session.context:
        # --context caps every server (a reference that must fit in RAM): a deeper depth would
        # only fail on it, and a long_context server is what the cap rules out.
        deep = [d for d in keys if d + prompt_tokens + output_tokens + CONTEXT_SLACK > session.context]
        if deep:
            raise SystemExit(f"{table.id}: --context {session.context} cannot hold depth(s) "
                             f"{', '.join(map(str, deep))} with the pp{prompt_tokens}/tg{output_tokens} turn; "
                             "leave them out with --depths, or drop --context to run them on the table's "
                             "long_context server")
    groups = context_groups(keys, base_context, long_context, prompt_tokens + output_tokens)
    if session.target == "gufo" and len(groups) > 1:
        # One Gufo server sized for the deepest depth serves them all, so the cached
        # prefix keeps growing instead of restarting at `context` (the server's
        # capacity does not change the shallow depths' pp/tg).
        groups = [(groups[-1][0], keys)]
    command: list[str] | None = None  # the first server's: it serves most depths
    killed: str | None = None
    tokenizer: Tokenizer | None = None
    for context, group in groups:
        if killed:
            # A server died (the OOM killer, usually): deeper depths on a larger server are no more measurable.
            for job in jobs:
                for remaining in group:
                    if remaining in job["keys"]:
                        job["rows"][str(remaining)] = {"unavailable": killed}
                        print(f"{job['table'].id} d{remaining}: n/a, {killed}")
            continue
        server = session.server(jobs[0]["table"], mode=mode, context=context, sessions=1, tag="single")
        try:
            tokenizer, killed = _run_single_group(
                session, jobs, server, group, context, prompt_tokens=prompt_tokens,
                output_tokens=output_tokens, fraction=fraction, seed=base_seed,
                repetitions=repetitions, warmup=warmup)
        except (RuntimeError, OSError) as failure:
            if not any(job["rows"] for job in jobs):
                raise  # nothing measured yet: fail as before
            # A later (long-context) server failed to start or calibrate: keep the rows measured so far.
            wait_process_exit(server)
            print(f"{table.id}: server with context {context} failed, {len(group)} depth(s) left as is: {failure}")
            for job in jobs:
                job["failures"].append(f"context {context} server: {failure}")
            continue
        command = command or server.command
    failed = []
    for job in jobs:
        notes = [
            f"pp{prompt_tokens}/tg{output_tokens}; depth is a cached conversation prefix of synthetic text, "
            f"one text cut at every depth ({PREFIX_REPLY_TOKENS}-token reply); measured turn task is recorded "
            f"per row; tolerance max(32, {fraction:.3%}) on cache_n and prompt_n; actual counts per sample in rows",
            f"warm-up: {warmup} discarded request(s) of the timed shape at each depth before its "
            f"{repetitions} timed repetition(s)",
            *[f"not measured, {failure}" for failure in job["failures"]],
        ]
        if tokenizer is not None:
            notes.insert(1, f"synthetic text: {tokenizer.ratio:.3f} tokens/word, "
                            f"template overhead {tokenizer.overhead} tokens")
        artifact = session.artifact(job["table"], mode=(mode if table.speculative else None),
                                    command=command, notes=notes)
        artifact["rows"] = job["rows"]
        if job["rows"]:
            session.store(job["table"], artifact)
        if job["failures"]:
            failed.append(f"{job['table'].id}: {len(job['failures'])} depth(s) failed")
    if failed:
        raise SystemExit("; ".join(failed) + "; see the artifact notes")


PREFIX_REPLY_TOKENS = 8
# Asks for natural prose (not a continuation of the synthetic word salad) so the
# generated tokens resemble real use and speculative drafting is representative;
# the length request keeps greedy decoding from stopping at EOS before tg128.
TASKS = {
    # Generic prose: what a drafter sees in ordinary chat.
    "prose": ("\n\nSummarize the passage above in detail, then write a short story inspired by it. "
              "Write at least 500 words."),
    # Fully predictable output: the single-user analogue of the `repetition` corpus.
    "repetition": "\n\nRepeat the passage above word for word, from the beginning.",
    "copy": ("\n\nCopy ONLY the passage in this message verbatim. Start with its first word, "
             "preserve every word and punctuation mark, and continue until the complete "
             "passage has been copied. Do not comment, summarize, or use ellipses."),
    "story": ("\n\nUse the passage only as inspiration for an original story about a river town. "
              "Do not analyze or summarize the passage. Begin the story immediately and write "
              "at least 1000 words, with detailed scenes, dialogue, and a developing plot."),
    # Reasoning output: the generated tokens are chain-of-thought rather than prose.
    # Thinking is enabled per request so the cached prefix turn renders unchanged.
    "thinking": ("\n\nHow many distinct words appear in the passage above, and which three are "
                 "the most frequent? Work through it carefully before answering."),
    # Fully predictable output as a text completion (no chat template): chat
    # models may reason before a chat `repetition` (Inkling 2 Mini spends 256
    # tokens on whether it may repeat the text), so its timed tokens are not a
    # copy. Here the copy starts at the first generated token. (A request to
    # repeat it, as in `repetition`, was sometimes refused as copyrighted text.)
    "raw-copy": "\n\nThe passage above, repeated word for word:\n\n",
}
RAW_WORKLOADS = {"raw-copy"}
THINKING_WORKLOAD = "thinking"


def turn_prompt(new_target: float, ratio: float, *, task: str, depth: int = 0,
                repetition: int = 0, attempt: int = 0) -> str:
    """One shared prompt recipe for depth sweeps and pp-matched concurrency."""
    instruction = TASKS[task]
    words = max(1, round(new_target / ratio) - len(instruction.split()))
    return synthetic_text(100_000 + depth * 10 + repetition * 100 + attempt, words) + instruction


def _measure_depth(session: Session, base_url: str, tokenizer: Tokenizer, *, depth: int, prompt_tokens: int,
                   output_tokens: int, fraction: float, seed: int, repetition: int,
                   task: str = "prose", warmup: bool = False) -> RequestObservation:
    """Time pp/tg after a cached conversation prefix of about `depth` tokens.

    Both servers reuse a prior turn's state: the prefix is sent as its own turn
    (a short generated reply), and the measured request continues that
    conversation with a new user turn of about `prompt_tokens` tokens that asks
    for a long natural-prose answer, so greedy decoding does not stop at EOS
    before the requested output length on either server and the generated
    text is representative for speculative drafting. Every depth's prefix is a
    longer cut of one text (`prefix_text`), so the server reuses the cached
    state of the shallower depths up to its nearest checkpoint.
    """
    ratio = tokenizer.ratio
    # The template renders earlier turns differently when thinking is enabled, so the
    # prefix turn must carry the same options for its cached tokens to match.
    extra = ({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}
             if task == THINKING_WORKLOAD else None)
    short = ""
    prefix_seed = seed
    for attempt in range(4):
        if task in RAW_WORKLOADS:
            # The prefix is stored by a one-token completion of it; the measured
            # text continues it (no turns, no template).
            prefix = prefix_text(prefix_seed, max(1, round(depth / ratio))) + "\n\n" if depth > 0 else ""
            if prefix:
                session.request(base_url, prefix, 1, index=attempt, raw=True)
            new_text = turn_prompt(prompt_tokens, ratio, task=task, depth=depth,
                                   repetition=repetition, attempt=attempt)
            observation = session.request(base_url, prefix + new_text, output_tokens, index=attempt, raw=True)
            expected_words = len(prefix.split()) + len(new_text.split())
            overhead = 0
        else:
            observation, expected_words = None, 0
            overhead = tokenizer.overhead
        messages: list[dict[str, str]] = []
        if observation is None and depth > 0:
            prefix_target = depth - tokenizer.overhead - PREFIX_REPLY_TOKENS
            prefix = prefix_text(prefix_seed, tokenizer.fit_words(prefix_seed, prefix_target, ratio,
                                                                   _tolerance(depth, fraction) // 2))
            reply = session.chat_text(base_url, [{"role": "user", "content": prefix}], PREFIX_REPLY_TOKENS,
                                      extra_body=extra)
            messages = [{"role": "user", "content": prefix}, {"role": "assistant", "content": reply}]
        if observation is None:
            turn_overhead = tokenizer.turn_overhead if depth > 0 else None
            new_target = prompt_tokens - (tokenizer.overhead if turn_overhead is None else turn_overhead)
            new_text = turn_prompt(new_target, ratio, task=task, depth=depth,
                                   repetition=repetition, attempt=attempt)
            messages.append({"role": "user", "content": new_text})
            observation = session.request(base_url, new_text, output_tokens, index=attempt, messages=messages,
                                          extra_body=extra)
            expected_words = sum(len(m["content"].split()) for m in messages if m["role"] == "user")
        cache_ok = abs(observation.cached_prompt_tokens - depth) <= _tolerance(depth, fraction)
        prefill_ok = abs(observation.prefill_tokens - prompt_tokens) <= _tolerance(prompt_tokens, fraction)
        # Only a miss of the turn alone: a prefix that was not cached is prefilled with the turn.
        turn_missed = depth > 0 and task not in RAW_WORKLOADS and cache_ok and not prefill_ok
        turn_words = len(new_text.split()) if turn_missed else None
        if warmup:
            # A discarded warm-up takes what it got: retrying one that stopped at EOS or
            # missed the tolerance would prefill another prefix (minutes at deep depths).
            if observation.cached_prompt_tokens + observation.prefill_tokens and expected_words:
                tokenizer.recalibrate(observation, overhead=overhead, words=expected_words, turn_words=turn_words)
            return observation
        if observation.completion_tokens < output_tokens:
            # Greedy decoding can still stop at EOS before the requested length: the next
            # attempt uses another prefix and turn text of the same size (this depth then
            # prefills its whole prefix instead of extending the cached one).
            short = (f"depth {depth}: server generated {observation.completion_tokens} of {output_tokens} tokens "
                     f"(cache_n {observation.cached_prompt_tokens}, prompt_n {observation.prefill_tokens}); "
                     "either the model stopped at EOS despite the continuation request, or prefix + prompt + "
                     "output exceed the table's `context`")
            print(f"  d{depth} attempt {attempt}: {observation.completion_tokens} of {output_tokens} tokens; "
                  "retrying with another prefix and turn text")
            prefix_seed = seed + 7919 * (attempt + 1)
            continue
        if cache_ok and prefill_ok:
            return observation
        print(f"  d{depth} attempt {attempt}: cache_n {observation.cached_prompt_tokens} prompt_n "
              f"{observation.prefill_tokens}; recalibrating")
        # Long texts tokenize slightly differently from the 3000-word probe; keep the
        # corrections so later (deeper) points do not repeat the miss.
        tokenizer.recalibrate(observation, overhead=overhead, words=expected_words, turn_words=turn_words)
        ratio = tokenizer.ratio
    if short:
        raise RuntimeError(f"{short}, in all 4 attempts")
    raise RuntimeError(f"depth {depth}: cached prefix outside tolerance after 4 attempts")


def _stored_reference(report: dict[str, Any]) -> dict[str, Any] | None:
    """The C1 completion hashes of a stored report; None when they are not in the local evidence.

    Evidence is never committed, so a report measured on another machine or
    before a fresh checkout carries no per-case completions.
    """
    try:
        return reference_report(report)
    except ValueError:
        return None


def run_multi(session: Session, table: TableSpec, display_table: TableSpec | None = None) -> None:
    workloads = table.workload_tables()
    if workloads:
        for workload in workloads:
            run_multi(session, workload, display_table=table)
        return
    cfg = session.config
    spec = table.spec
    cfg.require_files(table.variant)
    levels = [int(c) for c in spec["concurrency"]]
    keys = _selected_rows(session, table, {c: str(c) for c in levels}, display_table)
    if not keys:
        print(f"{table.id}: nothing to do")
        return
    matched_prompt = spec.get("prompt_tokens")
    prefill_first = bool(spec.get("prefill_first", False))
    warmup = session.warmups(spec)
    if matched_prompt:
        task = spec["workload"]
        case_ids = {f"synthetic_{task}_pp{matched_prompt}"}
        cases: list[PromptCase] = []
        suite_bytes = b""
    else:
        suite = (cfg.model_dir / "artifacts" / spec["suite"]).resolve()
        cases = load_prompt_suite(suite, selected=set(spec["cases"]))
        case_ids = {case.identifier for case in cases}
        suite_bytes = suite.read_bytes()
    modes = list(spec.get("modes", ["ar"]))
    if session.target != "gufo":
        modes = [m for m in modes if m == "ar" or cfg.reference_speculative is not None]
    if session.modes:
        modes = [m for m in modes if m in session.modes]
    runs = [(mode, keys) for mode in modes]
    if (session.target == "gufo" and session.modes and "ar" in session.modes
            and "ar" not in spec.get("modes", ["ar"])):
        # The isolated C1 AR control a speculative-only table checks its
        # completions against, for a new build or topology.
        runs = [("ar", [1]), *runs]
    for mode, keys in runs:
        target = session.artifact_target
        reference = None
        # Gufo's speculative modes check against the same topology's AR.
        ar_target = target if session.target == "gufo" else "gufo"
        own_ar = (target, mode) == (ar_target, "ar")
        ar_report = store.legacy_artifact(cfg, table, ar_target, "ar")
        missing_hint = (f"qualify C1 AR once on this machine (run --table {table.base or table.id} --mode ar) "
                        f"so its local evidence (--log-dir) holds the C1 completions")
        if not own_ar and ar_report is not None:
            reference = _stored_reference(ar_report)
            if reference is None:
                raise RuntimeError(f"{table.id}: no isolated AR completion hashes in the local evidence; "
                                   f"{missing_hint}")
        if mode != "ar":
            missing = case_ids - set((reference or {}).get("hashes", {}))
            if missing:
                raise RuntimeError(
                    f"{table.id}: missing isolated AR completion hashes for {', '.join(sorted(missing))}; "
                    f"{missing_hint}"
                )
        if session.fresh:
            store.clear(cfg, table, target, mode)
        combined = store.legacy_artifact(cfg, table, target, mode)
        # AR levels share one Gufo server (measured identical to a fresh server per level, within
        # 0.3% at C1-C8); speculative levels do not: drafter state carried across levels cost
        # 2-7% at C2-C8 with DFlash2.
        shared = session.target == "gufo" and mode == "ar"
        shared_server = None
        try:
            for users in keys:
                if own_ar and reference is None and combined is not None and "c1" in combined.get("results", {}):
                    # Gufo AR C2+ compares against this same slot's C1 completions.
                    reference = _stored_reference(combined)
                    if reference is None and users != 1:
                        raise RuntimeError(f"{table.id}: C{users} has no C1 completion hashes in the local "
                                           f"evidence to compare against; {missing_hint}")
                context = int(spec["context"])
                if shared:
                    # One Gufo server with a session per user of the largest level serves every AR level.
                    if shared_server is None:
                        shared_server = session.server(table, mode=mode, context=context, sessions=max(keys),
                                                       tag=f"{mode or 'ref'}-shared")
                        shared_server.__enter__()
                    server = shared_server
                else:
                    server = session.server(table, mode=mode, context=context if session.target == "gufo" else context * users,
                                            sessions=users, tag=f"{mode or 'ref'}-c{users}")
                try:
                    with (contextlib.nullcontext(server) if shared else server):
                        if matched_prompt:
                            tokenizer = Tokenizer(session, server.base_url, table.variant)
                            prompt = turn_prompt(int(matched_prompt) - tokenizer.overhead,
                                                 tokenizer.ratio, task=task)
                            cases = [PromptCase(next(iter(case_ids)), task, prompt)]
                            suite_bytes = json.dumps(
                                {"recipe": "single-user-d0", "task": task, "prompt": prompt},
                                sort_keys=True).encode()
                        report = run_corpus_benchmark(
                            base_url=server.base_url, model=session.request_model, cases=cases,
                            workload_id=f"{cfg.model}-{table.id}-{session.target}-{mode}",
                            max_tokens=int(spec["output_tokens"]),
                            temperature=float(cfg.data["sampling"]["temperature"]),
                            concurrency_levels=[users], warmup_rounds=warmup,
                            repetitions=session.reps(spec), timeout_seconds=REQUEST_TIMEOUT,
                            fingerprint=session.fingerprint or {}, source_revision=session.source["revision"],
                            source_dirty=session.source["dirty"], suite_bytes=suite_bytes,
                            corpus_layout=spec.get("corpus_layout", "distinct"), endpoint_profile=session.profile,
                            cache_prompt=(True if prefill_first else
                                          (False if not spec.get("cache_prompt", False) else None)),
                            prefill_first=prefill_first,
                            pin_slots=prefill_first and session.target == "reference",
                            preparation_tokens=1,
                            reference=reference,
                            notes=[note for note in (
                                session.reference_version(mode), " ".join(public_command(server.command)),
                                ("one server for every concurrency level" if shared
                                 else "fresh server per concurrency level"),
                                f"warm-up: {warmup} discarded round(s) of C{users} on this server before timing"
                                + (", each prepared like the timed cohort" if prefill_first and warmup else ""))
                                if note],
                        )
                except (RuntimeError, OSError):
                    exit_code = server.failure_exit_code
                    if shared:
                        shared_server.__exit__(None, None, None)
                        shared_server = None
                    wait_process_exit(server)
                    if exit_code is None:
                        raise
                    # Killed mid-cohort (SIGKILL = the kernel OOM killer): this level and the
                    # larger ones are unmeasurable on this host.
                    reason = f"server exited with {exit_code} at C{users}; {'OOM-killed' if exit_code == -9 else 'crashed'}"
                    unavailable: dict[str, Any] = {"artifactType": "model-bench-unavailable", "results": {}}
                    for remaining in keys[keys.index(users):]:
                        unavailable["results"][f"c{remaining}"] = {"unavailable": reason}
                        print(f"{table.id} {session.target} {mode} C{remaining}: n/a, {reason}")
                    unavailable["modelBench"] = {"table": table.id, "target": session.target, "mode": mode,
                                                 "measuredOn": dt.datetime.now(dt.timezone.utc).date().isoformat()}
                    store.save_report(cfg, table, target, mode, unavailable)
                    break
                if not shared:
                    wait_process_exit(server)
                if matched_prompt:
                    result = report["results"][f"c{users}"]
                    for sample in result["samples"]:
                        actual = sample["prompt_tokens"] if prefill_first else sample["prefill_tokens"]
                        if abs(actual - int(matched_prompt)) > _tolerance(int(matched_prompt), 0.005):
                            raise RuntimeError(
                                f"{table.id}: expected pp{matched_prompt}, got {actual}; recalibrate the prompt")
                        if sample["completion_tokens"] != int(spec["output_tokens"]):
                            raise RuntimeError(f"{table.id}: incomplete generated output at C{users}")
                    if session.target == "gufo" and reference and result["completionExactness"]["exactRate"] != 1.0:
                        raise RuntimeError(f"{table.id}: C{users} output differs from its isolated AR reference")
                    report["workload"]["promptGenerator"] = {
                        "recipe": "single-user-d0", "task": task,
                        "requestedTokens": int(matched_prompt),
                        "templateOverhead": tokenizer.overhead,
                        "tokensPerWord": tokenizer.ratio,
                        "promptSha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    }
                    result["promptPreparation"] = "concurrent preparation" if prefill_first else "cold prompts"
                report["modelBench"] = {"table": table.id, "target": session.target, "mode": mode,
                                        "measuredOn": dt.datetime.now(dt.timezone.utc).date().isoformat()}
                from .render import WALL_RATE, _serving_rate

                if target not in ("gufo", "reference"):  # a pair's tables, its one host included
                    report["modelBench"]["rate"] = WALL_RATE
                store.save_report(cfg, table, target, mode, report, patch_id=session.patch_id)
                combined = store.legacy_artifact(cfg, table, target, mode)

                rate = _serving_rate(report, users)
                formatted = f"{rate:.2f}" if rate is not None else "unavailable"
                print(f"{table.id} {session.target} {mode} C{users}: {formatted} decode tok/s -> benchmarks.json")

        finally:
            if shared_server is not None:
                shared_server.__exit__(None, None, None)
                wait_process_exit(shared_server)

class MemoryPoller:
    """Samples device-global HIP memory use on a thread and keeps the peak."""

    def __init__(self, hip: HipMemory) -> None:
        self.hip = hip
        self.peak: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            used = self.hip.used_gib()
            if used is not None and (self.peak is None or used > self.peak):
                self.peak = used
            time.sleep(0.25)

    def __enter__(self) -> "MemoryPoller":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()


def run_memory(session: Session, table: TableSpec) -> None:
    cfg = session.config
    spec = table.spec
    cfg.require_files(table.variant)
    workloads = {w["id"]: w for w in spec["workloads"]}
    keys = _selected_rows(session, table, {k: k for k in workloads})
    if not keys:
        print(f"{table.id}: nothing to do")
        return
    hip = HipMemory.for_binary(session.gufo_binary)
    if hip is None:
        raise SystemExit("memory table needs a device-global hipMemGetInfo: libamdhip64 resolved through "
                         "`ldd` of the Gufo binary on Linux (on Windows it only counts the calling process)")
    idle = hip.used_gib()
    mode = spec.get("mode", "ar")
    server = session.server(table, mode=mode, context=int(spec["context"]), sessions=1, tag="memory")
    rows: dict[str, Any] = {}
    with server:
        tokenizer = Tokenizer(session, server.base_url, table.variant)
        for key in keys:
            workload = workloads[key]
            depth = int(workload["depth"])
            with MemoryPoller(hip) as poller:
                _measure_depth(session, server.base_url, tokenizer, depth=depth,
                               prompt_tokens=int(workload["prompt_tokens"]),
                               output_tokens=int(workload["output_tokens"]), fraction=0.02, seed=1, repetition=0)
            rows[key] = {"gib": None if poller.peak is None else round(poller.peak, 2),
                         "idle_gib": None if idle is None else round(idle, 2),
                         "command": " ".join(public_command(server.command))}
            print(f"{table.id} {key}: {rows[key]['gib']} GiB")
    wait_process_exit(server)
    artifact = session.artifact(table, mode=None, command=server.command,
                                notes=["peak device-global hipMemGetInfo used bytes (total - free), sampled every 250 ms "
                                       "during the request; idle_gib is the same counter before the server started",
                                       f"server mode: {mode}"])
    artifact["rows"] = rows
    session.store(table, artifact)


def _png(size: int, seed: int) -> bytes:
    """A deterministic RGB gradient PNG (compresses well, differs per seed)."""
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # filter: none
        for x in range(size):
            rows += bytes((((x + seed) * 255 // size) & 0xFF, ((y + 3 * seed) * 255 // size) & 0xFF,
                           ((x ^ y) + 7 * seed) & 0xFF))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


def run_image_encoder(session: Session, table: TableSpec) -> None:
    """Prefill time of a request carrying one image: encoder plus the image tokens' prefill.

    Both servers are timed on the same scope (`prompt_ms` of the request); the
    projector's encode alone is not separable over HTTP.
    """
    cfg = session.config
    spec = table.spec
    cfg.require_files(table.variant)
    cfg.file("mmproj", table.variant)
    sizes = [int(v) for v in spec["sizes"]]
    keys = _selected_rows(session, table, {v: f"{v}×{v}" for v in sizes})
    if not keys:
        print(f"{table.id}: nothing to do")
        return
    warmup = int(spec.get("warmup", 1))
    repetitions = session.reps(spec, int(spec.get("repetitions", 3)))
    context = session.context or int(spec.get("context", 8192))
    server = session.server(table, mode="ar", context=context, sessions=1, tag="image")
    rows: dict[str, Any] = {}
    with server:
        for size in keys:
            samples: list[float] = []
            tokens: list[int] = []
            for index in range(warmup + repetitions):
                image = base64.b64encode(_png(size, index)).decode("ascii")
                messages = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                    {"type": "text", "text": "Describe this image in one word."}]}]
                observation = session.request(server.base_url, "", 1, index=index, messages=messages, cache_prompt=False)
                if index >= warmup and observation.prefill_ms is not None:
                    samples.append(observation.prefill_ms)
                    tokens.append(observation.prefill_tokens)
            mean, sd = _mean_sd(samples)
            rows[str(size)] = {"ms": round(mean, 1), "ms_sd": None if sd is None else round(sd, 1),
                               "prompt_n": tokens, "samples": len(samples),
                               "command": " ".join(public_command(server.command))}
            print(f"{table.id} {size}×{size}: {mean:.1f} ms prefill ({tokens[0]} prompt tokens)")
    wait_process_exit(server)
    artifact = session.artifact(table, mode=None, command=server.command, notes=[
        "prompt_ms of a request with one gradient PNG and a one-line text turn, max_tokens 1, cache_prompt=false, "
        f"{warmup} warm-up then {repetitions} timed samples per size; includes the projector encode and the "
        "prefill of the image and text tokens on both servers"])
    artifact["rows"] = rows
    session.store(table, artifact)


RUNNERS = {
    "loading": run_loading,
    "single": run_single,
    "multi": run_multi,
    "memory": run_memory,
    "image-encoder": run_image_encoder,
}


def run_table(session: Session, table: TableSpec) -> None:
    if session.pair and table.kind in {"loading", "memory", "image-encoder"}:
        # They read one host's GPU memory, encoder or file cache alone: a
        # pair's rank 1 would load from a page cache this host never reset.
        print(f"{table.id}: skipped; not measured on a TP=2 pair")
        return
    if (session.target == "reference" and table.kind != "loading"
            and not session.config.data["reference"].get("stage_timings", True)):
        raise RuntimeError(
            f"{session.config.reference_name} does not expose qualified per-request stage timings; "
            "qualify timing and prepared-session reuse before running its throughput/memory tables. "
            "Whole-request wall time cannot substitute for decode time."
        )
    RUNNERS[table.kind](session.for_table(table), table)
