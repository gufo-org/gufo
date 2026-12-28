#!/usr/bin/env python3
"""Run SDK and continuation checks against an isolated Gufo text server.

Pass the production server command after --. Only loopback requests are made.
The runner owns its process and cache directory, and restarts it for disk checks.
No weights are downloaded. Model checks are manual, not hosted CI workloads.
"""

import argparse
import ast
import contextlib
import http.client
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
import own_runtime  # noqa: F401
from metrics import compare, comparison_status, join_server_timings, timing_measurement
from suites import INCLUDED_IN, MIN_CONTEXT, NEEDS_CACHE_RAM, NOT_IN_ALL, SUITES, VISION

TESTS = Path(__file__).resolve().parent
DEFAULT_CONTEXT = 8192
SAMPLING = {
    "--temperature": ("temperature", float), "--top-p": ("top_p", float),
    "--top-k": ("top_k", int), "--min-p": ("min_p", float),
    "--min-keep": ("min_keep", int), "--seed": ("seed", int),
    "--presence-penalty": ("presence_penalty", float),
    "--frequency-penalty": ("frequency_penalty", float),
    "--repeat-penalty": ("repeat_penalty", float),
    "--repeat-last-n": ("repeat_last_n", int),
}
COMPARISON_FIELDS = ("comparison_command", "sampling_preset", "sampling_overrides", "request_timeout",
                     "vision", "speculative", "environment", "harness_sha256", "build_inputs_sha256",
                     "expected_input_modalities")


HARNESS_ROOTS = ("run.py", "metrics.py", "progress.py", "stream_start.py", "prefill_scheduling.py", "server_metrics.py", "openai_sdk.py", "continuation.py",
                 "tool_reasoning.py", "tool_streaming.py", "tool_agent.py", "tool_native.py", "discovery.py", "image_inputs.py", "cache_edits.py", "cache_growth.py", "cache_depth.py", "cache_rotation.py", "cache_concurrency.py", "cache_shared_prefix.py", "cache_bridge.py", "system_injection.py",
                 "cache_compaction.py", "cache_workloads.py", "cache_messages_loop.py", "cache_stalls.py",
                 "cache_disk_spacing.py", "cache_persist.py", "tool_images.py",
                 "reasoning_budget.py")


def harness_files():
    """The harness modules and every local module they import, transitively."""
    search = (TESTS, TESTS.parents[1] / "tools")
    pending, found = [TESTS / name for name in HARNESS_ROOTS], set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                for base in search:
                    candidate = base.joinpath(*module.split(".")).with_suffix(".py")
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    return sorted(found)


def provenance():
    source = hashlib.sha256()
    for path in harness_files():
        source.update(path.read_bytes())
    lock = TESTS.parents[1] / "flake.lock"
    kernel_command = Path("/proc/cmdline")
    return {
        "harness_sha256": source.hexdigest(),
        "build_inputs_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "environment": {"host": platform.node(), "kernel": platform.release(),
                        "kernel_command_line": (kernel_command.read_text().strip()
                                                if kernel_command.is_file() else None), **{
            key: os.environ.get(key) for key in (
                "GPU_MAX_HW_QUEUES", "HSA_ENABLE_SDMA", "HSA_ENABLE_INTERRUPT",
                "HSA_USERPTR_FOR_PAGED_MEM", "HSA_USE_SVM",
                "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                "LD_LIBRARY_PATH", "LD_PRELOAD")}},
    }


def debug_log_options(command, selected):
    """Server options that make the cache suite's debug-level events visible.

    disk-spacing counts `persistence_refused reason=min_step`, which the
    server logs only at debug level.
    """
    if "cache" not in selected or {"-v", "--verbose"} & set(command):
        return []
    level = option(command, "--log-level")
    if level not in (None, "debug"):
        raise ValueError("cache needs --log-level debug, or no --log-level, in the server command")
    return [] if level else ["--log-level", "debug"]


def option(command, name, default=None):
    values = []
    for index, arg in enumerate(command):
        if arg == name:
            if index + 1 == len(command):
                raise ValueError(f"{name} needs a value")
            values.append(command[index + 1])
        elif arg.startswith(name + "="):
            values.append(arg.split("=", 1)[1])
    if len(values) > 1:
        raise ValueError(f"duplicate {name}")
    return values[0] if values else default


def sampling_overrides(command):
    return {field: convert(option(command, flag))
            for flag, (field, convert) in SAMPLING.items()
            if option(command, flag) is not None}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


# Where each engine counts its memory need, by the model name at load.
MEMORY_NEED_FILES = (
    (r"nemochonk", "src/models/nemochonk_nano/nemochonk_runner.cpp"),
    (r"inkling", "src/models/inkling2/runner.cpp"),
    (r"deepseek", "src/models/deepseek41flash/runtime/model_data.cpp"),
    (r"qwen3\.8-27b", "src/models/qwen/runner.cpp"),
    (r"qwen(4|3\.8)", "src/families/qwen/qwen4exp_engine/engine.cpp"),
    # Services log no model name, so the kind of the server stands for it.
    (r"^kind:embedding_gemma2$", "src/models/embedding_gemma2/hip/encoder_runtime.cpp"),
    (r"^kind:embedding_gemma2 --npu$", "src/models/embedding_gemma2/npu/encoder_npu.cpp"),
    (r"^kind:asr --npu$", "src/models/qwen3_asr/npu/runtime.cpp"),
    (r"^kind:tts --npu$", "src/models/qwen3_tts/npu/talker_npu.cpp"),
    (r"^kind:rerank$", "src/models/qwen3_reranker/runner.cpp"),
    (r"^kind:asr$", "src/models/qwen3_asr/hip/transcription_runtime.cpp"),
    (r"^kind:tts$", "src/models/qwen3_tts/hip/synthesis_runtime.cpp"),
    (r"^kind:qwen_image_21$", "src/models/qwen_image_21/hip/pipeline.cpp"),
    (r"^kind:video_inventory$", "src/models/minimax_h3/generation.cpp"),
    (r"^kind:audio_generation$", "src/models/yue2/provider.cpp"),
)


def memory_need_fields(line):
    return {key: int(value) for key, value in
            re.findall(r"\b(\w+)_mib=(-?\d+)", line)}


def drm_bytes(pid, driver="amdgpu", figure="drm-total-gtt"):
    """What a DRM driver holds for a process, each client counted once."""
    clients = {}
    for path in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            text = path.read_text()
        except OSError:
            continue  # Closed since the listing.
        fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        if fields.get("drm-driver", "").strip() == driver:
            clients[fields.get("drm-client-id", path.name).strip()] = (
                int(fields.get(figure, "0").split()[0]) * 1024)
    return sum(clients.values())


class PeakMemory:
    """The most GPU memory a server holds while the block runs, in MiB.

    `npu`: with the buffers of the NPU driver, which are its shared memory.
    """

    def __init__(self, pid, npu=False):
        self.pid, self.npu, self.mib = pid, npu, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        while not self._stop.wait(.02):
            held = drm_bytes(self.pid)
            if self.npu:
                status = Path(f"/proc/{self.pid}/status").read_text()
                held += int(re.search(r"RssShmem:\s+(\d+)", status)[1]) * 1024
            self.mib = max(self.mib, held >> 20)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def check_memory_peak(name, lines, peak_mib, at_most=False, optional_mib=0):
    """The announced peak of a default request against the one of the first.

    For a model that loads on demand (later_mib). Its first request holds
    nothing yet that an earlier one left, so the peak is the request's own.
    `at_most`: the need is for the longest output of a default request, which
    this one did not have. `optional_mib`: a part the need leaves out, because it
    is held beside the peak only while memory is free. The peak shows whether
    it was.
    """
    need = next((memory_need_fields(line) for line in lines
                 if "event=model_need" in line), {})
    if not need.get("later") or "error" not in need:
        raise ValueError(f"{name}: no announced peak of a request")
    announced = need["announced"] + need["later"]
    held_mib = min(peak_mib, peak_mib - optional_mib, key=lambda held: abs(held - announced))
    beyond = held_mib - announced
    if 2 * (beyond if at_most else abs(beyond)) > need["error"]:
        raise ValueError(
            f"{name}: announced a peak of {announced} MiB for a default request, "
            f"which held {held_mib} MiB. The difference may be {need['error'] // 2} MiB")
    return {"announced_peak_mib": announced, "held_peak_mib": held_mib}


def check_memory_need(name, lines):
    """The need a model counts before it loads against what it holds at ready.

    Both numbers are the server's own: the kernel's count for its process,
    without the pages that follow the free memory. Other processes, the page
    cache and the context's length change neither. The server gives no error for
    a load that could not go as planned, and such a load is not checked.
    ext::kCountedNeedErrorBytes stands on measured loads within half of it; a
    model beyond that has a buffer nobody counts.
    """
    model = ""
    for line in lines:
        if "event=load_completed" in line and "kind=text" in line:
            model = (re.findall(r"\bmodel=(\S+)", line) or [""])[0]
        if "event=model_need" not in line:
            continue
        need = memory_need_fields(line)
        if "kind=text" not in line:
            model = "kind:" + (re.findall(r"\bkind=(\S+)", line) or [""])[0]
            if need.get("npu"):
                model += " --npu"
        if "error" in need and 2 * abs(need["difference"]) > need["error"]:
            source = next((path for pattern, path in MEMORY_NEED_FILES
                           if re.search(pattern, model, re.IGNORECASE)),
                          "the caller of ext::AnnounceNeed")
            raise ValueError(
                f"{name}: {model or 'the model'} announced {need['announced']} MiB "
                f"of memory and holds {need['held']} MiB at ready. The "
                f"difference may be {need['error'] // 2} MiB: correct the count in "
                f"{source}")


def execution_coverage(directory, requested):
    """Verify the loaded mode and actual draft work, including after restart."""
    logs = [directory / "server.log"]
    if (directory / "server-restarted.log").is_file():
        logs.append(directory / "server-restarted.log")
    # A runner that verifies grammar forced tokens without a drafter says so
    # at load (event=runner_capability, #1774); every load must say it.
    forced_spans = True
    for path in logs:
        lines = path.read_text().splitlines()
        modes = [match.group(1) for line in lines
                 if "event=load_completed" in line and "kind=text" in line
                 for match in [re.search(r"\bspeculative=(\w+)", line)] if match]
        if modes != [requested]:
            raise ValueError(f"{path.name}: requested {requested}, loaded modes {modes}")
        check_memory_need(path.name, lines)
        forced_spans = forced_spans and any(
            "event=runner_capability" in line
            and "constrained_multi_token_decode=on" in line for line in lines)
    proposed, accepted = 0, 0
    for path in directory.glob("*.requests.json"):
        for row in json.loads(path.read_text())["requests"]:
            metrics = row.get("metrics", {})
            if "draft_tokens" not in metrics and not metrics.get("completion_tokens"):
                continue  # Rejected requests perform no model work.
            p, a = metrics.get("draft_tokens"), metrics.get("draft_tokens_accepted")
            if type(p) is not int or type(a) is not int or not 0 <= a <= p:
                raise ValueError(f"{path.name}: missing/invalid speculative counters")
            # Without a drafter, only a constrained request's grammar forced
            # tokens are verified (#1774).
            forced = forced_spans and row.get("constrained")
            if requested == "off" and p and not forced:
                raise ValueError(f"{path.name}: AR request executed speculative drafts")
            proposed += p
            accepted += a
    return {"loaded_mode": requested, "draft_tokens": proposed,
            "draft_tokens_accepted": accepted, "draft_execution_observed": proposed > 0}


def compare_lifecycle(comparison, baseline, candidate):
    for key in ("startup_ms", "restart_ms"):
        if key == "restart_ms" and key not in baseline and key not in candidate \
                and not any(label.endswith("-disk") for report in (baseline, candidate)
                            for label in report.get("suites", {})):
            continue
        old, new = baseline.get(key), candidate.get(key)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in (old, new)):
            raise ValueError(f"missing/invalid server {key}")
        comparison["measurements"].append(timing_measurement("server", key, old, new))
    comparison["status"] = comparison_status(
        comparison["measurements"], comparison.get("quality_or_coverage_changes", []))


def compare_runs(baseline_dir, candidate_dir):
    baseline = json.loads((baseline_dir / "report.json").read_text())
    candidate = json.loads((candidate_dir / "report.json").read_text())
    for report in (baseline, candidate):
        if report.get("functional_status", report["status"]) != "passed":
            raise ValueError("functional checks did not pass")
    for key in (*COMPARISON_FIELDS, "through_case"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"unmatched baseline {key}")
    if list(baseline["suites"]) != list(candidate["suites"]):
        raise ValueError("unmatched baseline suites")
    comparison = compare(baseline_dir, candidate_dir)
    compare_lifecycle(comparison, baseline, candidate)
    comparison["runs"] = [str(baseline_dir.resolve()), str(candidate_dir.resolve())]
    return comparison


# Windows Popen cannot deliver SIGINT. A server started in its own process
# group receives CTRL_BREAK_EVENT instead, which gufo handles like SIGINT.
SERVER_POPEN = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt" else {})


def interrupt_server(process):
    """Requests the graceful shutdown that Ctrl+C starts."""
    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)


@contextlib.contextmanager
def server(command, log_path, startup_timeout, environment=None):
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    with log_path.open("w") as log:
        process = None
        previous_handlers = {}
        try:
            stop_signals = [signal.SIGTERM]
            if hasattr(signal, "SIGHUP"):
                stop_signals.append(signal.SIGHUP)
            previous_handlers = {signum: signal.signal(signum, interrupt)
                                 for signum in stop_signals}
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, **SERVER_POPEN)
            deadline = time.perf_counter() + startup_timeout
            while time.perf_counter() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited {process.returncode}; see {log_path}")
                connection = http.client.HTTPConnection(
                    "127.0.0.1", int(option(command, "--port")), timeout=1)
                try:
                    connection.request("GET", "/health")
                    if connection.getresponse().status == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    connection.close()
                time.sleep(.1)
            else:
                raise TimeoutError(f"server startup timed out; see {log_path}")
            yield process
        finally:
            if process is not None and process.poll() is None:
                interrupt_server(process)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def image_fixture(path):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    pixels = b"".join(b"\0" + bytes((255, 0, 0)) * 64 for _ in range(64))
    path.write_bytes(b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New report directory; existing results are never overwritten")
    parser.add_argument("--thinking-off-reasons", action="store_true",
                        help="The model still thinks with thinking off (tests/functional/thinking.py)")
    parser.add_argument("--sampling-preset", choices=("qwen38", "deepseek41", "provider"), required=True,
                        help="Expected text defaults; provider reads the served model's own from /props")
    parser.add_argument("--suite", action="append", choices=("all", *SUITES), required=True,
                        help="Repeat to select affected suites; use all for an explicit full run")
    parser.add_argument("--expected-input-modalities", choices=("text", "text,image"),
                        help="Expected loaded inputs for the discovery suite")
    parser.add_argument("--startup-timeout", type=float, default=240)
    parser.add_argument("--suite-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=120,
                        help="SDK request deadline in seconds; recorded separately from timing qualification")
    qualification = parser.add_mutually_exclusive_group(required=True)
    qualification.add_argument("--baseline", type=Path,
                               help="Matched previous run directory; compare every HTTP request")
    qualification.add_argument("--record-baseline", action="store_true",
                               help="Explicitly capture the reference; no regression claim yet")
    parser.add_argument("--through-case", metavar="SUITE:CASE",
                        help="Replay preceding suites/cases, then stop; focused investigation only")
    parser.add_argument("--order-seed", type=int,
                        help="Shuffle the selected suites with this seed; suites must not depend on order")
    parser.add_argument("--allow-missing-progress", action="store_true",
                        help="Baseline only: older revisions without progress events")
    parser.add_argument("--cache-disk-bytes", type=int, default=8 * 1024**3,
                        help="Disk budget for the cache restart checks; size it so one "
                             "cache run's checkpoints fit (see README)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="-- ./result/bin/gufo serve llm --model PATH [server options]")
    args = parser.parse_args()
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("--request-timeout must be finite and positive")
    if args.cache_disk_bytes <= 0:
        parser.error("--cache-disk-bytes must be positive")
    if set(args.suite) & {"discovery", "openai-count-tokens", "messages-image-counts", "all"} and args.expected_input_modalities is None:
        parser.error("discovery, openai-count-tokens and messages-image-counts require --expected-input-modalities text or text,image")
    if args.allow_missing_progress and not args.record_baseline:
        parser.error("--allow-missing-progress is only for --record-baseline")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1] != "serve" or "llm" not in command:
        parser.error("pass a gufo serve llm command after --")
    for reserved in ("--host", "--port", "--cache-disk", "--cache-disk-bytes",
                     "--cache-disk-staging-bytes"):
        if option(command, reserved) is not None:
            parser.error(f"the test runner owns {reserved}; omit it from the server command")
    if set(args.suite) & set(VISION) and option(command, "--mmproj") is None:
        parser.error("image-inputs, image-count, tool-images, and image-detail require --mmproj in the server command")
    selected = args.suite
    if "all" in selected:
        if len(selected) != 1:
            parser.error("all cannot be combined with other suites")
        selected = [suite for suite in SUITES if suite not in (*INCLUDED_IN, *NOT_IN_ALL)
                    and (suite not in VISION or option(command, "--mmproj") is not None)]
    selected = [suite for suite in dict.fromkeys(selected) if INCLUDED_IN.get(suite) not in selected]
    if args.order_seed is not None:
        random.Random(args.order_seed).shuffle(selected)
    disk_enabled = bool(set(selected) & {"cache", "image-count"})
    context_needed = max([DEFAULT_CONTEXT, *(MIN_CONTEXT.get(suite, 0) for suite in selected)])
    try:
        pressure = [suite for suite in NEEDS_CACHE_RAM if suite in selected]
        if pressure and option(command, "--cache-ram-bytes") is None:
            raise ValueError(f"{' and '.join(pressure)} require --cache-ram-bytes in the server "
                             "command, small enough that their background requests fill it")
        if option(command, "--context") is not None and \
                int(option(command, "--context")) < context_needed:
            raise ValueError(", ".join(f"{suite} needs --context {MIN_CONTEXT[suite]}"
                                       for suite in selected
                                       if MIN_CONTEXT.get(suite, 0) > int(option(command, "--context"))))
        overrides = sampling_overrides(command)
        sessions = int(option(command, "--sessions", "4"))
        if not 1 <= sessions <= 8:
            raise ValueError("use --sessions 1 through 8 for functional checks")
        if args.startup_timeout <= 0 or args.suite_timeout <= 0:
            raise ValueError("timeouts must be positive")
        through_suite, through_case = (args.through_case.split(":", 1)
                                      if args.through_case else (None, None))
        if args.through_case:
            if through_suite not in selected or through_suite == "cache" or not through_case:
                raise ValueError("--through-case requires a selected SDK suite and case name")
            selected = selected[:selected.index(through_suite) + 1]
            selected = [suite for suite in selected if suite != "cache"]
        log_options = debug_log_options(command, selected)
        if args.baseline and not (args.baseline / "report.json").is_file():
            raise ValueError("--baseline must contain report.json")
        args.output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output = args.output.resolve()
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    command = [command[0], "serve", "--host", "127.0.0.1", "--port", str(port),
               *command[2:]]
    for flag, default in (("--sessions", "4"), ("--context", str(context_needed)),
                          ("--served-model-name", "functional-test"),
                          ("--max-pending-per-client", str(max(4, sessions)))):
        if option(command, flag) is None:
            command += [flag, default]
    command += log_options
    if disk_enabled:
        command += ["--cache-disk", str(output / "disk"),
                    "--cache-disk-bytes", str(args.cache_disk_bytes),
                    "--cache-disk-staging-bytes", str(1024**3)]
    model = option(command, "--served-model-name")
    vision = option(command, "--mmproj") is not None
    speculative = option(command, "--speculative",
                         "dspark" if option(command, "--dspark-model") else "off")
    base_url = f"http://127.0.0.1:{port}"
    comparison_command = list(command[1:])
    for flag in ("--port", "--cache-disk", "--trace"):
        if flag in comparison_command:
            comparison_command[comparison_command.index(flag) + 1] = "<runner-owned>"
    report = {**provenance(), "command": command, "comparison_command": comparison_command,
              "binary": str(Path(command[0]).resolve()),
              "mode": "baseline" if args.record_baseline else "qualification",
              "sampling_preset": args.sampling_preset, "sampling_overrides": overrides,
              "request_timeout": args.request_timeout,
              "vision": vision, "speculative": speculative,
              "suites": {}, "through_case": args.through_case, "order_seed": args.order_seed,
              "order": selected,
              "allow_missing_progress": args.allow_missing_progress,
              "started_ns": time.time_ns(), "status": "running"}
    report["expected_input_modalities"] = args.expected_input_modalities
    report_path = output / "report.json"
    write_json(report_path, report)

    def run(label, script, arguments):
        started = time.perf_counter()
        row = {"status": "running", "report": label + ".json"}
        report["suites"][label] = row
        write_json(report_path, report)
        try:
            with (output / (label + ".log")).open("w") as log:
                # openai_sdk.py receives the flag with its own arguments.
                extra = (["--thinking-off-reasons"] if args.thinking_off_reasons
                         and script != "openai_sdk.py" else [])
                result = subprocess.run([sys.executable, str(TESTS / script), *arguments,
                                         *extra],
                    stdout=log, stderr=subprocess.STDOUT, timeout=args.suite_timeout)
            if result.returncode:
                raise RuntimeError(f"exit {result.returncode}; see {label}.log")
            payload = json.loads((output / (label + ".json")).read_text())
            if script == "openai_sdk.py":
                passed = isinstance(payload, dict) and payload.get("status") == "passed"
            elif script == "continuation.py":
                passed = (isinstance(payload, list) and bool(payload)
                          and all(isinstance(row, dict) and row.get("status") == "passed"
                                  for row in payload))
            else:
                passed = (isinstance(payload, list) and bool(payload)
                          and all(isinstance(row, dict) and row.get("exact") is True
                                  for row in payload))
            if not passed:
                raise RuntimeError(f"test did not report success: {label}.json")
            measurements = json.loads((output / (label + ".requests.json")).read_text())
            rows = measurements.get("requests", [])
            if measurements.get("version") != 1 or not rows or any(
                    row.get("status") not in ("complete", "disconnected")
                    or type(row.get("wall_ms")) not in (int, float)
                    or not math.isfinite(row["wall_ms"]) or row["wall_ms"] < 0
                    or not row.get("endpoint")
                    or not row.get("request_sha256") for row in rows):
                raise RuntimeError(f"missing/invalid per-request measurements: {label}")
            row["status"] = "passed"
        except Exception as error:
            row.update(status="failed", error=str(error), traceback=traceback.format_exc())
        row["seconds"] = round(time.perf_counter() - started, 3)
        write_json(report_path, report)
        print(f"{label}: {row['status']} ({row['seconds']}s)", flush=True)
        return row["status"] == "passed"

    cache_cases = [
        ("text-cancel", ["--case", "content-preserve0-sampled0", "--discard-assistant"]),
        ("thinking-tool-cancel", ["--case", "reasoning_content-preserve1-sampled1",
                                 "--reasoning-effort", "high", "--tools"]),
        ("legacy-tool-cancel", ["--case", "content-preserve1-sampled0",
                               "--tools", "--legacy-tool-history"]),
    ]
    if vision:
        image_fixture(output / "red.png")
        cache_cases += [
            ("image-cancel", ["--case", "content-preserve0-sampled0", "--discard-assistant",
                             "--image", str(output / "red.png"), "--append-image"]),
            ("image-thinking-cancel", ["--case", "reasoning_content-preserve1-sampled1",
                                      "--reasoning-effort", "low",
                                      "--image", str(output / "red.png")]),
        ]
    ready_to_restore = []
    spacing = False
    persist = False
    try:
        if "cache-rotation" in selected:
            from cache_rotation import check_snapshot_budget, host_available_memory
            available_before_load = host_available_memory()
        startup_started = time.perf_counter()
        with server(command, output / "server.log", args.startup_timeout):
            report["startup_ms"] = (time.perf_counter() - startup_started) * 1000
            if "cache-rotation" in selected:
                report["snapshot_budget"] = check_snapshot_budget(
                    (output / "server.log").read_text(), available_before_load,
                    int(option(command, "--cache-ram-bytes", "0")), sessions)
            configured = bool(set(selected) & {"cache-bridge", "cache-pressure"}) and re.search(
                r"event=configured .*?\bcapacity_bytes=(\d+)\b",
                (output / "server.log").read_text())
            for suite in selected:
                if suite == "cache":
                    continue
                sdk_args = ["--base-url", base_url + "/v1", "--model", model,
                            "--suite", suite, "--output", str(output / (suite + ".json")),
                            "--sampling-preset", args.sampling_preset,
                            "--sampling-overrides", json.dumps(overrides),
                            "--request-timeout", str(args.request_timeout),
                            "--concurrency", str(sessions), "--speculative", speculative,
                            "--context", option(command, "--context"),
                            "--server-log", str(output / "server.log")]
                if vision:
                    sdk_args += ["--vision"]
                if args.expected_input_modalities is not None:
                    sdk_args += ["--expected-input-modalities", args.expected_input_modalities]
                if option(command, "--think") is not None:
                    sdk_args += ["--server-thinking", option(command, "--think")]
                if args.thinking_off_reasons:
                    sdk_args += ["--thinking-off-reasons"]
                if suite in ("cache-bridge", "cache-pressure") and configured:
                    sdk_args += ["--snapshot-capacity-bytes", configured[1]]
                if suite == through_suite:
                    sdk_args += ["--through-case", through_case]
                if args.allow_missing_progress:
                    sdk_args += ["--allow-missing-progress"]
                run(suite, "openai_sdk.py", sdk_args)
            if "image-count" in selected and not through_case:
                label = "image-count-cancel"
                if run(label, "continuation.py", [
                        "--url", base_url, "--model", model,
                        "--prefix-repetitions", "2",
                        "--case", "content-preserve0-sampled0", "--discard-assistant",
                        "--image", str(output / "red.png"), "--image-count", "17",
                        "--output", str(output / (label + ".json"))]):
                    ready_to_restore.append(label)
            if "cache" in selected:
                for label, extra in cache_cases:
                    if run(label, "continuation.py", [
                            "--url", base_url, "--model", model, "--prefix-repetitions", "16",
                            "--output", str(output / (label + ".json")), *extra,
                            # Only here: a wait in every group would leave
                            # disk-spacing no write queue to build on.
                            *(["--server-log", str(output / "server.log")]
                              if disk_enabled and label == "text-cancel" else [])]):
                        ready_to_restore.append(label)
                persist = run("cache-persist", "cache_persist.py", [
                    "--url", base_url, "--model", model,
                    "--output", str(output / "cache-persist.json")])
                # Write spacing last: disk evicts the oldest unreused entries
                # first, so its newest checkpoint outlives the restores' writes
                # after the restart. Its bound measures spacing, not how long
                # a checkpoint survives other suites' disk turnover (#1244).
                # Retain the window; checkpoint IDs identify fixture-owned writes.
                spacing_offset = (output / "server.log").stat().st_size
                spacing = run("disk-spacing", "cache_disk_spacing.py", [
                    "--url", base_url, "--model", model,
                    "--output", str(output / "disk-spacing.json")])
        if ready_to_restore or spacing or persist:
            startup_started = time.perf_counter()
            with server(command, output / "server-restarted.log", args.startup_timeout):
                report["restart_ms"] = (time.perf_counter() - startup_started) * 1000
                for label in ready_to_restore:
                    run(label + "-disk", "continuation.py", [
                        "--url", base_url, "--model", model,
                        "--restore", str(output / (label + ".json")),
                        "--output", str(output / (label + "-disk.json"))])
                if persist:
                    run("cache-persist-disk", "cache_persist.py", [
                        "--url", base_url, "--model", model,
                        "--restore", str(output / "cache-persist.json"),
                        "--output", str(output / "cache-persist-disk.json")])
                if spacing:
                    spacing = run("disk-spacing-disk", "cache_disk_spacing.py", [
                        "--url", base_url, "--model", model,
                        "--restore", str(output / "disk-spacing.json"),
                        "--output", str(output / "disk-spacing-disk.json")])
        if spacing:
            from cache_disk_spacing import check_disk_spacing
            with (output / "server.log").open() as log:
                log.seek(spacing_offset)
                grown_log = log.read()
            report["disk_spacing"] = check_disk_spacing(
                grown_log, (output / "server-restarted.log").read_text(),
                json.loads((output / "disk-spacing.json").read_text())[0],
                json.loads((output / "disk-spacing-disk.json").read_text())[0])
    except Exception as error:
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        write_json(report_path, report)
        raise
    finally:
        # The servers have exited. Each run's snapshots can fill the whole
        # disk budget, and the restart checks were their only reader.
        if disk_enabled:
            shutil.rmtree(output / "disk", ignore_errors=True)
    report["status"] = ("passed" if report["suites"] and "error" not in report
                        and all(row["status"] == "passed" for row in report["suites"].values())
                        else "failed")
    try:
        join_server_timings(output)
        report["execution"] = execution_coverage(output, speculative)
        if ("metrics" in selected and through_suite != "metrics"
                and report["suites"]["metrics"]["status"] == "passed"):
            from server_metrics import validate_metrics_report
            report["metric_accounting"] = validate_metrics_report(output)
    except (ValueError, OSError, KeyError, AssertionError) as error:
        report.update(status="failed", measurements_error=str(error))
    report["functional_status"] = report["status"]
    report["completed_ns"] = time.time_ns()
    write_json(report_path, report)
    if args.baseline:
        try:
            comparison = compare_runs(args.baseline, output)
            write_json(output / "comparison.json", comparison)
            report["comparison"] = comparison["status"]
            report["status"] = comparison["status"]
        except (ValueError, KeyError, OSError) as error:
            report.update(status="failed", comparison_error=str(error))
    write_json(report_path, report)
    print(f"{report['mode']} {report['status']}: {report_path}", flush=True)
    return {"passed": 0, "failed": 1, "inconclusive": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
