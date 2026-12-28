#!/usr/bin/env python3
"""Steering vectors keep each request's rows to itself (#1923, #1978).

Starts a production text server with two sessions, one ablation and one
addition vector (random unit directions written for the model's trunk), and
checks with greedy decoding:

- each steering kind changes some output (tokens or logprob bits) relative
  to stock;
- toggling stock and steered requests one after another reproduces each
  request's solo tokens and logprob bits;
- concurrent pairs (stock beside steered, two steered requests, ablation
  beside addition) reproduce the same solo bits, and each pair overlapped;
- a sole steering registration mixes stock and steered requests (and distinct
  scales) in shared decode passes on qwen4exp while preserving solo bits (#2458).

With speculative decoding, steered requests must accept drafts.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import http.client
from pathlib import Path
import random
import re
import socket
import struct
import time
import traceback

from run import execution_coverage, option, provenance, server, write_json

PROMPTS = (
    "steering_batches: Write a short story about a lighthouse keeper.\n",
    "steering_batches: def merge_sort(xs):\n    \"\"\"Sort xs.\"\"\"\n",
    "steering_batches: List facts about Mars, one per line:\n",
)
MAX_TOKENS = 48
ABLATION, ADDITION = 0, 1
SELECTIONS = {
    "stock": [{"id": ABLATION, "scale": 0}, {"id": ADDITION, "scale": 0}],
    "ablation": [{"id": ABLATION, "scale": 2}],
    "addition": [{"id": ADDITION, "scale": 4}],
}
TOGGLE = ("stock", "ablation", "stock", "addition", "ablation", "stock")
# Concurrent pairs; the second request uses the next prompt.
PAIRS = (("stock", "ablation"), ("ablation", "stock"), ("ablation", "ablation"),
         ("addition", "stock"), ("ablation", "addition"))


def gguf_trunk(path):
    """Architecture, hidden width and trunk layer count from a GGUF header."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
               10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _, _, count = struct.unpack("<IQQ", f.read(20))

        def string():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode()

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                inner, n = struct.unpack("<IQ", f.read(12))
                for _ in range(n):
                    value(inner)
                return None
            return struct.unpack("<" + formats[kind], f.read(sizes[kind]))[0]

        meta = {}
        for _ in range(count):
            key = string()
            (kind,) = struct.unpack("<I", f.read(4))
            meta[key] = value(kind)
    arch = meta["general.architecture"]
    layers = meta[f"{arch}.block_count"] - meta.get(f"{arch}.nextn_predict_layers", 0)
    return arch, meta[f"{arch}.embedding_length"], layers


def write_control_vector(path, arch, width, layers, seed):
    """A llama.cpp control-vector GGUF with one random unit direction per layer."""
    rng = random.Random(seed)

    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    directions = []
    for _ in range(layers):
        v = [rng.gauss(0.0, 1.0) for _ in range(width)]
        norm = sum(x * x for x in v) ** 0.5
        directions.append(struct.pack(f"<{width}f", *(x / norm for x in v)))
    stride = (width * 4 + 31) // 32 * 32
    header = b"GGUF" + struct.pack("<IQQ", 3, layers, 3)
    header += string("general.architecture") + struct.pack("<I", 8) + string("controlvector")
    header += string("controlvector.model_hint") + struct.pack("<I", 8) + string(arch)
    header += string("controlvector.layer_count") + struct.pack("<II", 4, layers)
    for layer in range(layers):
        header += string(f"direction.{layer}") + struct.pack("<IQIQ", 1, width, 0, layer * stride)
    header += b"\0" * (-len(header) % 32)
    path.write_bytes(header + b"".join(d + b"\0" * (stride - len(d)) for d in directions))


def mismatches(results, solo):
    """Tags whose tokens or logprob bits differ from their solo reference."""
    return [r["tag"] for r in results
            if (r["tokens"], r["logprobs"]) != solo[(r["kind"], r["prompt"])]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1:3] != ["serve", "llm"]:
        parser.error("pass a production gufo serve llm command after --")
    for flag in ("--host", "--port", "--sessions", "-j", "--lora", "--lora-scaled",
                 "--steering-ablation", "--steering-addition"):
        if option(command, flag) is not None:
            parser.error(f"the test owns {flag}")
    model = option(command, "--model") or option(command, "-m")
    if model is None:
        parser.error("pass --model")
    mode = option(command, "--speculative", "off")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    arch, width, layers = gguf_trunk(model)
    vector = output / "directions.gguf"
    write_control_vector(vector, arch, width, layers, seed=1923)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    base_command = list(command)
    command += ["--host", "127.0.0.1", "--port", str(port), "--sessions", "2",
                "--steering-ablation", f"{vector}:0", "--steering-addition", f"{vector}:0"]
    report = {**provenance(), "command": command, "speculative": mode,
              "vector": {"architecture": arch, "width": width, "layers": layers},
              "status": "running", "checks": {}}
    recorded = []  # execution_coverage reads draft counters from *.requests.json

    def request(kind, prompt, target_port=port, selections=SELECTIONS):
        body = json.dumps({"prompt": PROMPTS[prompt], "max_tokens": MAX_TOKENS,
                           "temperature": 0, "cache_prompt": False, "logprobs": 1,
                           "lora": selections[kind]})
        connection = http.client.HTTPConnection("127.0.0.1", target_port, timeout=600)
        start = time.monotonic()
        try:
            connection.request("POST", "/v1/completions", body,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            payload = json.loads(response.read())
        finally:
            connection.close()
        if response.status != 200:
            raise RuntimeError(f"{kind} p{prompt}: HTTP {response.status} {payload}")
        logprobs = payload["choices"][0]["logprobs"]
        timings = payload["timings"]
        usage = payload["usage"]
        recorded.append({"kind": kind, "prompt": prompt, "greedy": True, "metrics": {
            "completion_tokens": usage["completion_tokens"],
            "draft_tokens": usage.get("draft_tokens", 0),
            "draft_tokens_accepted": usage.get("draft_tokens_accepted", 0)}})
        return {"kind": kind, "prompt": prompt, "start": start, "end": time.monotonic(),
                "tokens": logprobs["tokens"], "logprobs": logprobs["token_logprobs"],
                "drafts": [timings.get("draft_n_accepted", 0), timings.get("draft_n", 0)]}

    try:
        with server(command, output / "server.log", 900):
            solo = {}
            for kind in SELECTIONS:
                for prompt in range(len(PROMPTS)):
                    r = request(kind, prompt)
                    solo[(kind, prompt)] = (r["tokens"], r["logprobs"])
                    report["checks"].setdefault("solo", []).append(
                        {"kind": kind, "prompt": prompt, "drafts": r["drafts"]})
            for kind in ("ablation", "addition"):
                # Logprob bits, not only tokens: a random direction can leave
                # a dense model's greedy tokens unchanged (Qwen3.8-27B).
                changed = [p for p in range(len(PROMPTS))
                           if solo[(kind, p)] != solo[("stock", p)]]
                report["checks"][f"{kind}_changes"] = changed
                if not changed:
                    raise AssertionError(f"{kind} never changed the stock output")
            toggled = []
            for prompt in range(len(PROMPTS)):
                for kind in TOGGLE:
                    r = request(kind, prompt)
                    toggled.append({**r, "tag": f"toggle.{kind}.p{prompt}.{len(toggled)}"})
            bad = mismatches(toggled, solo)
            report["checks"]["toggle"] = {"requests": len(toggled), "mismatches": bad}
            if bad:
                raise AssertionError(f"toggled requests left their solo bits: {bad}")
            concurrent = []
            with ThreadPoolExecutor(2) as pool:
                for prompt in range(len(PROMPTS)):
                    for first, second in PAIRS:
                        pair = [pool.submit(request, first, prompt),
                                pool.submit(request, second, (prompt + 1) % len(PROMPTS))]
                        a, b = (f.result() for f in pair)
                        overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
                        if overlap <= 0:
                            raise AssertionError(f"{first}/{second} p{prompt} did not overlap")
                        for r in (a, b):
                            concurrent.append({**r, "tag": f"pair.{first}+{second}.{r['kind']}.p{r['prompt']}"})
            bad = mismatches(concurrent, solo)
            report["checks"]["concurrent"] = {"requests": len(concurrent), "mismatches": bad}
            if bad:
                raise AssertionError(f"concurrent requests left their solo bits: {bad}")
            if mode != "off":
                steered = [r for r in toggled + concurrent if r["kind"] != "stock"]
                accepted = sum(r["drafts"][0] for r in steered)
                report["checks"]["steered_drafts"] = [accepted, sum(r["drafts"][1] for r in steered)]
                if accepted == 0:
                    raise AssertionError("steered requests accepted no drafts")
        # Single-registration mixed-batch check (#2458): stock and steered
        # requests (and distinct scales) share decode passes on qwen4exp while
        # remaining bit-identical to solo runs.
        if arch == "qwen4exp":
            for kind, flag, default_scale, alt_scale in (
                ("ablation", "--steering-ablation", 2, 1),
                ("addition", "--steering-addition", 4, 2),
            ):
                with socket.socket() as reserve:
                    reserve.bind(("127.0.0.1", 0))
                    mixed_port = reserve.getsockname()[1]
                mixed_sels = {
                    "stock": [{"id": 0, "scale": 0}],
                    kind: [{"id": 0, "scale": default_scale}],
                    f"{kind}_alt": [{"id": 0, "scale": alt_scale}],
                }
                mixed_cmd = base_command + [
                    "--host", "127.0.0.1", "--port", str(mixed_port),
                    "--sessions", "2", flag, f"{vector}:0",
                ]
                mixed_log = output / f"mixed-{kind}.log"
                mixed_pairs = (("stock", kind), (kind, "stock"), (kind, f"{kind}_alt"))
                mixed_results = []
                with server(mixed_cmd, mixed_log, 900):
                    alt_solo = dict(solo)
                    for prompt in range(len(PROMPTS)):
                        r = request(f"{kind}_alt", prompt, mixed_port, mixed_sels)
                        alt_solo[(f"{kind}_alt", prompt)] = (r["tokens"], r["logprobs"])
                    with ThreadPoolExecutor(2) as pool:
                        for prompt in range(len(PROMPTS)):
                            for first, second in mixed_pairs:
                                pair = [
                                    pool.submit(request, first, prompt, mixed_port, mixed_sels),
                                    pool.submit(request, second, (prompt + 1) % len(PROMPTS),
                                                mixed_port, mixed_sels),
                                ]
                                a, b = (f.result() for f in pair)
                                overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
                                if overlap <= 0:
                                    raise AssertionError(
                                        f"mixed {kind} {first}/{second} p{prompt} did not overlap"
                                    )
                                for r in (a, b):
                                    mixed_results.append({
                                        **r,
                                        "tag": f"mixed.{kind}.{first}+{second}.{r['kind']}.p{r['prompt']}",
                                    })
                bad = mismatches(mixed_results, alt_solo)
                log_text = mixed_log.read_text(errors="replace")
                batched = len(re.findall(r"\bbatch_width=[2-9]\d*\b", log_text))
                report["checks"][f"mixed_{kind}"] = {
                    "requests": len(mixed_results),
                    "mismatches": bad,
                    "batched_completions": batched,
                }
                if bad:
                    raise AssertionError(f"mixed {kind} requests left their solo bits: {bad}")
                if batched == 0:
                    raise AssertionError(f"mixed {kind} pairs never shared a decode batch on qwen4exp")
        write_json(output / "steering.requests.json", {"requests": recorded})
        report["execution"] = execution_coverage(output, mode)
        if mode != "off" and not report["execution"]["draft_execution_observed"]:
            raise AssertionError("no drafts ran")
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = "".join(traceback.format_exception(error))
        raise
    finally:
        write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
