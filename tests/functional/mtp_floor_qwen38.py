#!/usr/bin/env python3
"""MTP acceptance-floor and anchor-only cycle regressions for Flash-Next.

Starts isolated production servers with streamed experts and:
  * sampled MTP, floor 1.0: HTTP 200, aligned logprobs, deterministic replay;
  * greedy MTP, floor 1.0: HTTP 200, clean deterministic output;
  * DFlash2, floor 0.15: HTTP 200, warning, and output equal to no floor.

  python3 tests/functional/mtp_floor_qwen38.py --output DIR \
    --binary build/release/gufo --model MODEL.gguf --mtp-model MTP.gguf \
    --dflash-model DFLASH2.gguf
"""

import argparse
import hashlib
import http.client
import json
import shutil
import socket
import sys
from pathlib import Path

from run import provenance, server, write_json

PROMPT = ("Explain how a household refrigerator moves heat from its interior "
          "to the kitchen, using distinct technical vocabulary and no repeated "
          "phrases.")


def free_port():
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        return reserve.getsockname()[1]


def post(port, body, artifact, timeout=900):
    raw = json.dumps(body).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", raw,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read())
    finally:
        connection.close()
    write_json(artifact, {"request": body, "status": response.status,
                          "response": payload})
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {payload}")
    return payload


def digest(payload):
    choice = payload["choices"][0]
    message = choice["message"]
    probabilities = choice.get("logprobs")
    if not probabilities or not probabilities.get("content"):
        raise RuntimeError("response has no generated-token logprobs")
    tokens = probabilities["content"]
    if any(entry.get("token") is None or entry.get("logprob") is None
           or len(entry.get("top_logprobs") or []) > 5 for entry in tokens):
        raise RuntimeError("malformed logprob entry")
    return {"content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "finish": choice.get("finish_reason"),
            "tokens": [entry["token"] for entry in tokens],
            "logprobs": [entry["logprob"] for entry in tokens],
            "logprobs_valid": True,
            "usage": {key: payload.get("usage", {}).get(key)
                      for key in ("prompt_tokens", "completion_tokens",
                                  "total_tokens", "draft_tokens",
                                  "draft_tokens_accepted")}}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _draft_counters(log):
    import re
    match = re.search(r"draft_proposed=(\d+) .*draft_verified=(\d+)", log)
    require(match is not None, "server log has no draft counters")
    return {"proposed": int(match.group(1)), "verified": int(match.group(2))}


def run_case(binary, args, label, draft, floor, request):
    output = args.output
    port = free_port()
    command = [str(binary), "serve", "llm", "--model", args.model,
               "--memory-budget-gb", str(args.memory_budget_gb),
               "--context", str(args.context),
               "--cache-ram-bytes", "off", "--cache-slot-profile", "skewed",
               "--ssd-stats", "--served-model-name", "mtp-floor",
               "--host", "127.0.0.1", "--port", str(port), *draft]
    if floor is not None:
        command += ["--mtp-verify-acceptance-floor", str(floor)]
    log = output / f"{label}.log"
    artifact = output / f"{label}.json"
    with server(command, log, 600) as process:
        payload = post(port, request, artifact)
        require(process.poll() is None, f"{label}: server exited early")
        result = digest(payload)
        text = log.read_text()
        require("invalid MTP block length" not in text,
                f"{label}: invalid MTP block length in server log")
        return result, text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", default="build/release/gufo")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mtp-model", required=True)
    parser.add_argument("--dflash-model", required=True)
    parser.add_argument("--memory-budget-gb", type=float, default=36.0)
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = Path(shutil.which(args.binary) or args.binary).resolve()
    require(binary.is_file(), f"binary not found: {binary}")

    report = {**provenance(), "binary": str(binary),
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "status": "running", "cases": {}}
    write_json(output / "report.json", report)

    def sampled_request():
        return {"model": "mtp-floor", "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0.6, "seed": 42, "max_tokens": 64,
                "top_p": 1.0, "top_k": 0,
                "logprobs": True, "top_logprobs": 5, "stream": False}

    def greedy_request():
        return {"model": "mtp-floor", "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0.0, "seed": 42, "max_tokens": 64,
                "logprobs": True, "top_logprobs": 5, "stream": False}

    mtp = ["--speculative", "mtp", "--mtp-model", args.mtp_model]
    dflash = ["--speculative", "dflash2", "--dflash-model", args.dflash_model]

    try:
        sampled_a, _ = run_case(binary, args, "sampled-a", mtp, 1.0,
                                sampled_request())
        sampled_b, _ = run_case(binary, args, "sampled-b", mtp, 1.0,
                                sampled_request())
        require(sampled_a == sampled_b,
                "sampled MTP floor 1.0 changed across fresh servers")
        require(sampled_a["tokens"] and sampled_a["logprobs_valid"],
                "sampled MTP floor 1.0 returned no aligned logprobs")
        sampled_text = (output / "sampled-a.log").read_text()
        counters = _draft_counters(sampled_text)
        require(counters["verified"] < counters["proposed"],
                "sampled floor test did not gate any drafts")
        usage = sampled_a["usage"]
        require(len(sampled_a["tokens"]) == usage.get("completion_tokens"),
                "sampled MTP logprobs are not aligned with completion tokens")
        report["cases"]["sampled"] = sampled_a
        report["cases"]["sampled_replay_equal"] = True

        greedy_a, _ = run_case(binary, args, "greedy-a", mtp, 1.0,
                               greedy_request())
        greedy_b, _ = run_case(binary, args, "greedy-b", mtp, 1.0,
                               greedy_request())
        require(greedy_a == greedy_b,
                "greedy MTP floor 1.0 changed across fresh servers")
        require(greedy_a["tokens"] and
                all(isinstance(token, str) and token
                    for token in greedy_a["tokens"]),
                "greedy MTP floor 1.0 produced no valid tokens")
        counters = _draft_counters((output / "greedy-a.log").read_text())
        require(counters["verified"] < counters["proposed"],
                "greedy floor test did not gate any drafts")
        require("\ufffd" not in greedy_a["content"] and
                "\ufffd" not in greedy_a["reasoning"],
                "greedy MTP floor 1.0 produced corrupted text")
        report["cases"]["greedy"] = greedy_a
        report["cases"]["greedy_replay_equal"] = True

        dflash_floor, log = run_case(binary, args, "dflash-floor", dflash, 0.15,
                                     sampled_request())
        require("ignoring it for dflash2" in log,
                "DFlash2 floor test did not report the ignored floor warning")
        dflash_plain, _ = run_case(binary, args, "dflash-plain", dflash, None,
                                   sampled_request())
        require(dflash_floor == dflash_plain,
                "DFlash2 floor 0.15 changed output instead of being ignored")
        report["cases"]["dflash2_floor_ignored"] = True
        report["cases"]["dflash2"] = dflash_floor

        report["status"] = "passed"
        write_json(output / "report.json", report)
        print("PASS: sampled/greedy MTP anchor-only cycles and DFlash2 floor "
              "ignoring are clean and deterministic")
        return 0
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        write_json(output / "report.json", report)
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
