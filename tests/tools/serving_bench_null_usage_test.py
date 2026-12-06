#!/usr/bin/env python3
"""GF0004 reproducer: present-null prompt_tokens_details in terminal usage.

Runs the production parser ``tools/gufo/serving_bench.run_request`` against a
mocked ``urlopen`` SSE stream (no network, no server) and compares each
present-null terminal-usage variant with the module's own pinned absent-details
accounting.

Contract (independent derivation, not the suspected branch):
  * ``run_request(endpoint_profile="openai")`` promises to "accept plain
    OpenAI usage" for third-party OpenAI-compatible endpoints.  Every other
    optional usage slot maps JSON null to absent ("usage": null chunks are
    skipped, a null "gufo" block is downgraded under the openai profile, null
    "timings"/"delta"/"finish_reason" are ignored, ``_optional_number`` maps
    null to missing).  A present-null optional sub-object must therefore be
    indistinguishable from an absent one.
  * The pinned absent-key accounting (plain usage 12/2/14, no details, no
    gufo block, no llama timings) is: no exception, cached_prompt_tokens 0,
    cache_hit False, prefill_tokens 12, metrics_source "none", every
    server-side field None, prefill/decode rates None, draft counts 0/0 with
    acceptance None ("no cache info" means all 12 prompt tokens were
    processed).  The same accounting must hold for the present-null variants.
  * Strictness on contradictory data is retained: non-null invalid details
    types, invalid cached counts, a null required count, and a missing gufo
    block under the strict gufo profile must still raise RuntimeError.

Exit code 0 when every executed case behaved as required, 1 otherwise.
Modes: no arguments -> full contract (acceptance + controls + strict
rejects); ``--control`` -> only the baseline-passing controls and strict
rejects (a passing control path for the check record).
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import serving_bench

OPENAI_USAGE = {"prompt_tokens": 12, "completion_tokens": 2,
                "total_tokens": 14}
CONTENT = ("one", " two")

# Independently derived accounting for a stream with plain usage counts, no
# cache information, no gufo block and no llama timings.  Derived from the
# RequestObservation field contract (server-side fields are None when the
# endpoint supplies no metrics) plus the module's own absent-details rule
# prefill_tokens = prompt_tokens - cached_prompt_tokens with cached 0.
NO_CACHE_ACCOUNTING = {
    "prompt_tokens": 12,
    "cached_prompt_tokens": 0,
    "completion_tokens": 2,
    "prefill_tokens": 12,
    "queue_ms": None,
    "prefill_ms": None,
    "decode_ms": None,
    "server_ttft_ms": None,
    "server_inter_token_ms": None,
    "server_max_inter_token_ms": None,
    "requested_logical_concurrency": None,
    "physical_execution_width": None,
    "execution_plan": None,
    "metrics_source": "none",
    "cache_hit": False,
    "draft_tokens": 0,
    "draft_accepted_tokens": 0,
    "draft_acceptance": None,
    "case_id": None,
    "category": None,
    "prefill_tokens_per_second": None,
    "decode_tokens_per_second": None,
    "finish_reason": None,
}
COMPLETION_SHA256 = hashlib.sha256(b"one two").hexdigest()
EXPECTED_ACCEPTANCE = {**NO_CACHE_ACCOUNTING,
                       "completion_sha256": COMPLETION_SHA256}

# Semantic fields compared between equivalent payloads.  The wall-clock
# fields (wall_ms, client TTFT/ITL, whole-request rate, started_at,
# finished_at) are timing-derived and excluded.
STABLE_FIELDS = (
    "prompt_tokens", "cached_prompt_tokens", "completion_tokens",
    "prefill_tokens", "queue_ms", "prefill_ms", "decode_ms",
    "server_ttft_ms", "server_inter_token_ms", "server_max_inter_token_ms",
    "requested_logical_concurrency", "physical_execution_width",
    "execution_plan", "metrics_source", "cache_hit", "draft_tokens",
    "draft_accepted_tokens", "draft_acceptance", "case_id", "category",
    "completion_sha256", "prefill_tokens_per_second",
    "decode_tokens_per_second", "finish_reason",
)

CONTRACT = {
    "candidate": "GF0004",
    "oracle": (
        "serving_bench.run_request against a mocked SSE terminal usage: a "
        "present-null prompt_tokens_details, a present-null cached_tokens "
        "inside an otherwise valid details dict, and the same present-null "
        "details on the raw gufo text-completions path must all be accepted "
        "and observed identically to the module's pinned absent-details "
        "accounting (prompt 12, cached 0, prefill 12, cache_hit false, "
        "metrics_source 'none', server-side fields and derived rates None, "
        "draft counts 0/0/None); the byte-identical payload without the key "
        "must observe the same values; contradictory data must still be "
        "rejected with RuntimeError (non-null invalid details type, string "
        "or negative cached_tokens, null required prompt_tokens, missing "
        "gufo block under the strict gufo profile)."
    ),
    "oracle_basis": (
        "module invariant: JSON null is indistinguishable from absent for "
        "every other optional usage slot (usage, gufo block, timings, delta, "
        "finish_reason, _optional_number/_optional_integer), pinned "
        "absent-key accounting in tests/tools/serving_bench_test.py:540-551, "
        "RequestObservation field docs, and the sibling interface_bench.py "
        "adoption guard `if isinstance(details, dict)`"
    ),
    "expected_acceptance": EXPECTED_ACCEPTANCE,
    "acceptance_cases": [
        {"id": "C1", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE, "prompt_tokens_details": None}},
        {"id": "C2", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE,
                   "prompt_tokens_details": {"cached_tokens": None}}},
        {"id": "C3", "endpoint_profile": "gufo", "raw": True,
         "usage": {**OPENAI_USAGE, "prompt_tokens_details": None}},
    ],
    "control_cases": [
        {"id": "P1", "endpoint_profile": "openai", "raw": False,
         "usage": dict(OPENAI_USAGE)},
        {"id": "P2", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE,
                   "prompt_tokens_details": {"cached_tokens": 2}},
         "expected_patch": {"cached_prompt_tokens": 2, "prefill_tokens": 10,
                            "cache_hit": True}},
    ],
    "reject_cases": [
        {"id": "N1", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE, "prompt_tokens_details": "all"},
         "message": "incompatible schema"},
        {"id": "N2", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE,
                   "prompt_tokens_details": {"cached_tokens": "2"}},
         "message": "invalid cached token count"},
        {"id": "N3", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE,
                   "prompt_tokens_details": {"cached_tokens": -1}},
         "message": "invalid cached token count"},
        {"id": "N4", "endpoint_profile": "openai", "raw": False,
         "usage": {**OPENAI_USAGE, "prompt_tokens": None},
         "message": "incompatible schema"},
        {"id": "N5", "endpoint_profile": "gufo", "raw": False,
         "usage": dict(OPENAI_USAGE),
         "message": "incompatible schema"},
    ],
}
CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(CONTRACT, sort_keys=True).encode("utf-8")
).hexdigest()


class FakeResponse:
    status = 200

    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


def sse_lines(usage, raw):
    if raw:
        chunks = [
            {"choices": [{"index": 0, "text": part, "finish_reason": None}]}
            for part in CONTENT
        ]
    else:
        chunks = [{"choices": [{"index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": None}]}]
        chunks += [
            {"choices": [{"index": 0,
                          "delta": {"content": part},
                          "finish_reason": None}]}
            for part in CONTENT
        ]
    chunks.append({"choices": [], "usage": usage})
    lines = []
    for chunk in chunks:
        lines.extend([f"data: {json.dumps(chunk)}\n".encode(), b"\n"])
    lines.extend([b"data: [DONE]\n", b"\n"])
    return lines


def invoke(usage, *, endpoint_profile, raw=False):
    """Execute the real production parser over a mocked stream."""
    lines = sse_lines(usage, raw)

    def fake_urlopen(request, timeout):
        del timeout
        body = json.loads(request.data)
        if raw:
            if body.get("prompt") != "p" or "messages" in body:
                raise AssertionError("raw requests send the bare prompt")
        else:
            if not body.get("stream"):
                raise AssertionError("benchmark requests must stream")
            if not body["stream_options"]["include_usage"]:
                raise AssertionError("usage must be requested")
        return FakeResponse(lines)

    original = serving_bench.urllib.request.urlopen
    serving_bench.urllib.request.urlopen = fake_urlopen
    try:
        return serving_bench.run_request(
            base_url="https://private.example",
            model="test-model",
            prompt="p",
            max_tokens=2,
            temperature=0.0,
            timeout_seconds=5.0,
            client_id="t",
            concurrency=1,
            repetition=0,
            request_index=0,
            endpoint_profile=endpoint_profile,
            raw=raw,
        )
    finally:
        serving_bench.urllib.request.urlopen = original


def stable_fields(observation):
    return {name: getattr(observation, name) for name in STABLE_FIELDS}


RESULTS = []


def record(case_id, description, run):
    try:
        ok, detail = run()
    except Exception as exception:  # noqa: BLE001 - report, never abort
        ok, detail = False, f"{type(exception).__name__}: {exception}"
    RESULTS.append(ok)
    print(("PASS " if ok else "FAIL ") + case_id + " " + description
          + ("" if ok else " :: " + detail), flush=True)
    return ok


def accepts(case, expected=None, dump=False):
    expected = EXPECTED_ACCEPTANCE if expected is None else expected

    def run():
        fields = stable_fields(invoke(
            case["usage"], endpoint_profile=case["endpoint_profile"],
            raw=case.get("raw", False)))
        if dump:
            print("FIELDS " + case["id"] + " "
                  + json.dumps(fields, sort_keys=True), flush=True)
        mismatches = [
            f"{name}={fields[name]!r} expected {value!r}"
            for name, value in expected.items()
            if fields[name] != value
        ]
        if mismatches:
            return False, "; ".join(mismatches)
        return True, ""

    return run


def rejects(case):
    def run():
        try:
            invoke(case["usage"],
                   endpoint_profile=case["endpoint_profile"],
                   raw=case.get("raw", False))
        except RuntimeError as exception:
            if case["message"] in str(exception):
                return True, ""
            return False, (f"RuntimeError {str(exception)!r} lacks "
                           f"{case['message']!r}")
        except Exception as exception:  # noqa: BLE001
            return False, (f"{type(exception).__name__} instead of "
                           f"RuntimeError: {exception}")
        return False, "accepted; expected RuntimeError"

    return run


def main():
    control_only = "--control" in sys.argv[1:]

    # Controls: behavior already pinned on the baseline.  P1 is the
    # byte-identical payload without the details key; C1/C2/C3 must match
    # exactly this observation once present-null is treated as absent.
    record("P1", "absent prompt_tokens_details is accepted as the pinned "
                 "no-cache accounting (control)", accepts(CONTRACT["control_cases"][0], dump=True))
    record("P2", "object-form details caches 2 tokens, prefill falls to 10 "
                 "(control)", accepts(CONTRACT["control_cases"][1],
                                      {**EXPECTED_ACCEPTANCE,
                                       "cached_prompt_tokens": 2,
                                       "prefill_tokens": 10,
                                       "cache_hit": True}))

    # Counterevidence guards: strictness that must survive any fix.
    for case in CONTRACT["reject_cases"]:
        record(case["id"], "contradictory usage stays a hard reject "
                           "(counterevidence guard)", rejects(case))

    if not control_only:
        # The claimed defect: each present-null variant must equal the P1
        # observation above (independently re-derived expected values).
        record("C1", "openai profile accepts present-null "
                     "prompt_tokens_details", accepts(CONTRACT["acceptance_cases"][0], dump=True))
        record("C2", "openai profile accepts {\"cached_tokens\": null} "
                     "inside details", accepts(CONTRACT["acceptance_cases"][1]))
        record("C3", "gufo profile raw text completions accept "
                     "present-null prompt_tokens_details",
               accepts(CONTRACT["acceptance_cases"][2]))

    status = "pass" if all(RESULTS) else "fail"
    print("GUFO_CHECK " + json.dumps(
        {"case_id": "GF0004",
         "status": status,
         "contract_sha256": CONTRACT_SHA256,
         "executed": True},
        sort_keys=True), flush=True)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
