#!/usr/bin/env python3
"""Flash-Next shadow prefetch preserves output and cancels background I/O.

Runs the same uncached greedy requests against fresh servers with shadow
prefetch disabled and enabled. Text, finish reasons, tokens and every returned
logprob must match exactly. The enabled server also aborts a streaming request,
must report its cancellation, then serve the comparisons and shut down cleanly.

  python3 tests/functional/shadow_prefetch_qwen38.py --output DIR \
    -- build/release/gufo serve llm --model MODEL.gguf --speculative mtp \
    --mtp-model MTP.gguf --memory-budget-gb 36
"""

import argparse
import hashlib
import http.client
import json
import re
from pathlib import Path
import shutil
import socket
import sys
import time

from run import option, provenance, server, write_json

PROMPTS = (
    "Continue this exact pattern with eight more colors: red blue green red blue green",
    "Write a short function that returns the sum of the first twelve squares.",
)


def post(port, body, artifact, timeout=900):
    raw = json.dumps(body).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", raw,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read())
        headers = dict(response.getheaders())
    finally:
        connection.close()
    write_json(artifact, {"request": body, "status": response.status,
                          "headers": headers, "response": payload})
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {payload}")
    return payload, headers


def comparison(payload):
    choice = payload["choices"][0]
    message = choice["message"]
    probabilities = choice.get("logprobs")
    if not probabilities or not probabilities.get("content"):
        raise RuntimeError("comparison response has no generated-token logprobs")
    return {"content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "finish_reason": choice["finish_reason"],
            "logprobs": probabilities}


def abort_stream(port, log_path):
    body = {"model": "shadow-prefetch", "temperature": 0, "seed": 731,
            "max_tokens": 512, "stream": True,
            "cache_prompt": False, "cache_persist": False,
            "messages": [{"role": "user", "content": PROMPTS[1]}]}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    request_id = None
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"abort stream HTTP {response.status}: {response.read()}")
        request_id = response.getheader("X-Request-ID")
        if not request_id:
            raise RuntimeError("stream did not return an X-Request-ID")
        while True:
            chunk = response.read1(4096)
            if not chunk:
                raise RuntimeError("stream ended before it could be aborted")
            if b"data:" in chunk:
                break
    finally:
        connection.close()
    deadline = time.perf_counter() + 30
    while time.perf_counter() < deadline:
        text = log_path.read_text()
        if any(f"request={request_id} " in line and "event=completed " in line
               and "finish=cancelled" in line for line in text.splitlines()):
            return request_id
        time.sleep(.1)
    raise TimeoutError(f"{request_id} did not cancel actual server inference")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--streak", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1:3] != ["serve", "llm"]:
        parser.error("pass a production gufo serve llm command after --")
    if not 1 <= args.streak <= 32 or not 1 <= args.max_tokens <= 512:
        parser.error("streak must be 1..32 and max-tokens must be 1..512")
    owned = ("--host", "--port", "--served-model-name", "--ssd-stats",
             "--shadow-prefetch-streak", "--shadow-prefetch-max-rank",
             "--cache-router-bonus", "--cache-router-bonus-core",
             "--cache-router-bonus-skip-layers")
    for flag in owned:
        if option(command, flag) is not None:
            parser.error(f"the test owns {flag}")
    command += ["--served-model-name", "shadow-prefetch", "--ssd-stats",
                "--shadow-prefetch-max-rank", "1"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = Path(shutil.which(command[0]) or command[0]).resolve()
    report = {**provenance(), "command": command, "status": "running",
              "binary": str(binary), "streak": args.streak,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "shadow_prefetch_harness_sha256": hashlib.sha256(
                  Path(__file__).read_bytes()).hexdigest(), "cases": {}}

    def save():
        write_json(output / "report.json", report)

    def serve(label, streak, bonus):
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        full = command + ["--shadow-prefetch-streak", str(streak),
                          "--cache-router-bonus", str(bonus),
                          "--host", "127.0.0.1", "--port", str(port)]
        return port, server(full, output / f"{label}.log", 600)

    failures = []
    try:
        save()
        for label, streak in (("disabled", 0), ("enabled", args.streak)):
            port, context = serve(label, streak, 0.0)
            with context as process:
                actual = []
                for index, prompt in enumerate(PROMPTS):
                    payload, _ = post(port, {
                        "model": "shadow-prefetch", "temperature": 0, "seed": 731,
                        "max_tokens": args.max_tokens, "logprobs": True,
                        "top_logprobs": 3, "cache_prompt": False,
                        "cache_persist": False,
                        "messages": [{"role": "user", "content": prompt}]},
                        output / f"{label}-request-{index}.json")
                    actual.append(comparison(payload))
                # Cancel after the measured comparisons: the warm-up request
                # changes expert residency, which the residency bonus is
                # allowed to reflect, so it must not precede the parity cases.
                if streak:
                    report["cancelled_request"] = abort_stream(
                        port, output / f"{label}.log")
                report["cases"][label] = actual
            report[f"{label}_exit_code"] = process.returncode
            if process.returncode != 0:
                failures.append(f"{label} server did not shut down cleanly: "
                                f"{process.returncode}")
        disabled = report["cases"]["disabled"]
        enabled = report["cases"]["enabled"]
        report["output_equivalent"] = disabled == enabled
        if disabled != enabled:
            failures.append("shadow prefetch changed text, finish reasons or logprobs")
        # A nonzero residency bonus makes routing depend on cache residency,
        # so run it separately from the exact-output parity pair above.
        port, context = serve("bonus", args.streak, 0.75)
        with context as process:
            payload, _ = post(port, {
                "model": "shadow-prefetch", "temperature": 0, "seed": 731,
                "max_tokens": min(args.max_tokens, 32), "logprobs": True,
                "top_logprobs": 0, "cache_prompt": False,
                "cache_persist": False,
                "messages": [{"role": "user", "content": PROMPTS[0]}]},
                output / "bonus-request.json")
            if not payload["choices"][0]["message"].get("reasoning_content"):
                failures.append("bonus run produced no reasoning tokens")
            report["bonus_cancelled_request"] = abort_stream(
                port, output / "bonus.log")
            recovery, _ = post(port, {
                "model": "shadow-prefetch", "temperature": 0, "seed": 731,
                "max_tokens": min(args.max_tokens, 32), "logprobs": False,
                "cache_prompt": False, "cache_persist": False,
                "messages": [{"role": "user", "content": PROMPTS[1]}]},
                output / "bonus-recovery.json")
            if not (recovery["choices"][0]["message"].get("content") or
                    recovery["choices"][0]["message"].get("reasoning_content")):
                failures.append(
                    "bonus run did not recover after cancellation")
        report["bonus_exit_code"] = process.returncode
        if process.returncode != 0:
            failures.append(
                f"bonus server did not shut down cleanly: {process.returncode}")
        bonus_log = (output / "bonus.log").read_text()
        match = re.search(r"shadow_submitted:\s*(\d+)", bonus_log)
        report["shadow_bonus"] = 0.75
        report["shadow_submitted"] = int(match.group(1)) if match else 0
        if not match or report["shadow_submitted"] == 0:
            failures.append(
                "nonzero-bonus run submitted no shadow-prefetch work")
        report["failures"] = failures
        report["status"] = "failed" if failures else "passed"
        save()
        if failures:
            print("\n".join(failures), file=sys.stderr)
            return 1
        print(f"PASS: {len(PROMPTS)} outputs and all logprobs are identical; "
              "cancellation and clean shutdown passed")
        return 0
    except BaseException as error:
        report["status"] = "error"
        report["error"] = repr(error)
        save()
        raise


if __name__ == "__main__":
    sys.exit(main())
