#!/usr/bin/env python3

import json
from contextlib import redirect_stdout
import io
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import time
from pathlib import Path
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import serving_bench
from gufo.model_bench.charts import render_charts
from gufo.model_bench.config import BenchConfig, load_config
from gufo.model_bench.artifacts import public_command
from gufo.model_bench.llm import Pair, Session, _measure_depth, run_loading, run_multi, run_single, run_table
from gufo.model_bench.render import _serving_rate, layout_for, parse_table, render_table
from gufo.model_bench.servers import HipMemory, PairServer, Server
from gufo.model_bench import store


def check(condition, message):
    if not condition:
        raise AssertionError(message)

# A subprocess keeps the suite bounded if executor shutdown ever deadlocks.
subprocess.run(
    [sys.executable, "-c", """
import sys
import threading
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
from gufo import serving_bench

def check_partial_launch(run, **kwargs):
    original_start = threading.Thread.start
    started = False
    passed_gate = threading.Event()
    error = RuntimeError("worker creation failed")

    def wait_for_start(*, start_gate, **kwargs):
        start_gate.wait()
        passed_gate.set()

    def start(thread):
        nonlocal started
        if started:
            raise error
        original_start(thread)
        started = True

    with patch.object(threading.Thread, "start", start), \\
         patch.object(serving_bench, "run_request", wait_for_start):
        try:
            run(base_url="http://localhost", model="test", max_tokens=1,
                temperature=0, timeout_seconds=1, concurrency=2,
                repetition=0, **kwargs)
        except RuntimeError as caught:
            assert caught is error
        else:
            raise AssertionError("the original launch failure must propagate")
        assert not passed_gate.is_set()

check_partial_launch(serving_bench._run_round, prompt="test", run_nonce="test")
check_partial_launch(
    serving_bench._run_corpus_round, group_index=0,
    cases=[serving_bench.PromptCase("id", "test", "test")] * 2,
)
""", str(ROOT / "tools")],
    check=True,
    timeout=10,
)


with tempfile.TemporaryDirectory() as temporary:
    directory = Path(temporary)
    executable = directory / "gufo"
    native = directory / ".gufo-wrapped"
    link = directory / "result-gufo"
    library = directory / "libamdhip64.so"
    executable.write_bytes(b"#!/bin/sh\n")
    native.write_bytes(b"\x7fELF")
    library.touch()
    link.symlink_to(executable)
    output = MagicMock(stdout=f"libamdhip64.so => {library} (0x0)\n")
    with patch("gufo.model_bench.servers.subprocess.run", return_value=output) as ldd, \
            patch("gufo.model_bench.servers.ctypes.CDLL"):
        check(HipMemory.for_binary(link).library == library, "wrapped HIP library resolution")
        check(ldd.call_args.args[0] == ["ldd", str(native.resolve())], "inspect the wrapped ELF")
        executable.write_bytes(b"\x7fELF")
        check(HipMemory.for_binary(link).library == library, "direct HIP library resolution")
        check(ldd.call_args.args[0] == ["ldd", str(executable.resolve())], "prefer a direct ELF")
        executable.write_bytes(b"#!/bin/sh\n")
        native.unlink()
        ldd.reset_mock()
        check(HipMemory.for_binary(link) is None, "unsupported wrapper has no HIP library")
        check(not ldd.called, "do not inspect shell scripts with ldd")

with tempfile.TemporaryDirectory() as temporary:
    directory = Path(temporary)
    executable = directory / "gufo.exe"
    executable.touch()
    with patch("gufo.model_bench.servers.sys.platform", "win32"), \
            patch("gufo.model_bench.servers.ctypes.CDLL"), \
            patch("gufo.model_bench.servers.subprocess.run") as ldd:
        (directory / "amdhip64_7.dll").touch()
        check(HipMemory.for_binary(executable) is None, "no outside memory sampler under WDDM")
        check(not ldd.called, "Windows resolution does not run ldd")


GUFO_USAGE = {
    "prompt_tokens": 12,
    "completion_tokens": 2,
    "total_tokens": 14,
    "draft_tokens": 8,
    "draft_tokens_accepted": 4,
    "prompt_tokens_details": {"cached_tokens": 2},
    "gufo": {
        "cache_hit": True,
        "prefill_tokens": 10,
        "prefill_ms": 20.0,
        "decode_ms": 10.0,
        "queue_ms": 1.0,
        "ttft_ms": 21.0,
        "mean_inter_token_ms": 5.0,
        "max_inter_token_ms": 6.0,
        "requested_logical_concurrency": 4,
        "physical_execution_width": 1,
        "execution_plan": "serial-fallback",
    },
}
OPENAI_USAGE = {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}
LLAMA_TIMINGS = {
    "prompt_n": 10,
    "prompt_ms": 20.0,
    "cache_n": 2,
    "predicted_n": 2,
    "predicted_ms": 10.0,
    "draft_n": 8,
    "draft_n_accepted": 4,
}


class FakeResponse:
    status = 200

    def __init__(self, usage=None, timings=None, content=("one", " two"),
                 finish_reason=None):
        usage = GUFO_USAGE if usage is None else usage
        chunks = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }
                ]
            },
        ]
        for part in content:
            chunks.append(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": part},
                            "finish_reason": None,
                        }
                    ]
                }
            )
        if finish_reason is not None:
            chunks.append({"choices": [{"index": 0, "delta": {},
                                        "finish_reason": finish_reason}]})
        final = {"choices": [], "usage": usage}
        if timings is not None:
            final["timings"] = timings
        chunks.append(final)
        self.lines = []
        for chunk in chunks:
            self.lines.extend(
                [f"data: {json.dumps(chunk)}\n".encode(), b"\n"]
            )
        self.lines.extend([b"data: [DONE]\n", b"\n"])

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


def fake_urlopen(request, timeout):
    del timeout
    body = json.loads(request.data)
    check(body["stream"], "benchmark requests must stream")
    check(
        body["stream_options"]["include_usage"],
        "benchmark requests must request terminal usage",
    )
    return FakeResponse()


original_urlopen = serving_bench.urllib.request.urlopen
serving_bench.urllib.request.urlopen = fake_urlopen
try:
    fingerprint = {
        "schemaVersion": "1.0.0",
        "fingerprintId": "0" * 64,
        "canonical": {},
    }
    report = serving_bench.run_benchmark(
        base_url="https://private.example",
        model="test-model",
        prompt="public benchmark prompt",
        workload_id="test-v1",
        max_tokens=2,
        temperature=0.0,
        concurrency_levels=[1, 2, 4],
        warmup_rounds=0,
        repetitions=1,
        timeout_seconds=5.0,
        fingerprint=fingerprint,
        source_revision="a" * 40,
        source_dirty=False,
    )
finally:
    serving_bench.urllib.request.urlopen = original_urlopen

check(report["artifactType"] == "servingBenchmark", "artifact type")
check(report["benchmarkSchema"] == "gufo.serving-benchmark.v1", "schema")
check(
    sorted(report["results"]) == ["c1", "c2", "c4"],
    "C=1/C=2/C=4 summaries",
)

c4 = report["results"]["c4"]
check(
    c4["stage"]["prefill_tokens_per_second"]["median"] == 500.0,
    "prefill throughput is reported independently",
)
check(
    c4["stage"]["decode_tokens_per_second"]["median"] == 200.0,
    "decode tg is reported independently",
)
check(
    c4["latency"]["server_inter_token_ms"]["median"] == 5.0,
    "server token ITL is retained",
)
check(
    c4["aggregate"]["total_tokens_per_second"]["median"] > 0.0,
    "aggregate whole-request throughput is reported",
)
check(len(c4["samples"]) == 4, "raw per-request samples are retained")
sample = serving_bench.RequestObservation(
    **c4["samples"][0], started_at=0.0, finished_at=1.0
)
mixed_rounds = [
    serving_bench.RoundObservation(
        concurrency=1,
        repetition=0,
        span_ms=span_ms,
        prefill_tokens_per_second=sample.prefill_tokens * 1000.0 / span_ms,
        output_tokens_per_second=sample.completion_tokens * 1000.0 / span_ms,
        total_tokens_per_second=(
            sample.prefill_tokens + sample.completion_tokens
        ) * 1000.0 / span_ms,
        samples=(sample,),
    )
    for span_ms in (1000.0, 1000.0, 10000.0)
]
mixed = serving_bench._summarize_rounds(mixed_rounds)
check(mixed["measuredSpanMs"] == 12000.0, "all measured group spans count")
check(
    mixed["aggregate"]["output_tokens_per_second"]["overall"] == 0.5
    and mixed["aggregate"]["output_tokens_per_second"]["median"] == 2.0,
    "mixed-corpus throughput must account for slow groups",
)
check(
    mixed["aggregate"]["total_tokens_per_second"]["overall"] == 3.0,
    "overall throughput counts uncached prefill plus generated tokens",
)
check(c4["speculative"]["draftedTokens"] == 32, "draft tokens aggregate")
check(c4["speculative"]["acceptedTokens"] == 16, "accepted tokens aggregate")
check(c4["speculative"]["acceptance"] == 0.5, "aggregate acceptance")
check(
    c4["speculative"]["draftedPerOutputToken"] == 4.0,
    "drafted tokens per output token",
)
check(
    c4["speculative"]["acceptedPerOutputToken"] == 2.0,
    "accepted tokens per output token",
)
check(
    c4["samples"][0]["completion_sha256"]
    == serving_bench.hashlib.sha256(b"one two").hexdigest(),
    "completion text is retained only as a hash",
)

corpus_rounds = []
original_corpus_round = serving_bench._run_corpus_round


def record_corpus_round(**kwargs):
    corpus_rounds.append(
        (
            kwargs["concurrency"],
            kwargs["repetition"],
            [case.identifier for case in kwargs["cases"]],
        )
    )
    return original_corpus_round(**kwargs)


serving_bench._run_corpus_round = record_corpus_round
serving_bench.urllib.request.urlopen = fake_urlopen
try:
    corpus_report = serving_bench.run_corpus_benchmark(
        base_url="https://private.example",
        model="test-model",
        cases=[
            serving_bench.PromptCase("repeat", "repetitive", "red blue blue"),
            serving_bench.PromptCase("json", "structured", "return JSON"),
            serving_bench.PromptCase("code", "code", "write C++"),
        ],
        workload_id="test-corpus-v1",
        max_tokens=2,
        temperature=0.0,
        concurrency_levels=[1, 2],
        warmup_rounds=1,
        repetitions=1,
        timeout_seconds=5.0,
        fingerprint=fingerprint,
        source_revision="a" * 40,
        source_dirty=False,
        suite_bytes=b"test suite",
        corpus_layout="distinct",
    )
finally:
    serving_bench.urllib.request.urlopen = original_urlopen
    serving_bench._run_corpus_round = original_corpus_round
for concurrency, expected in [
    (1, ["repeat", "json", "code"]),
    (2, ["repeat", "json", "code", "repeat"]),
]:
    observed_rounds = [row for row in corpus_rounds if row[0] == concurrency]
    check(
        [
            case
            for _, repetition, cases in observed_rounds
            if repetition < 0
            for case in cases
        ]
        == expected[:concurrency],
        "warmup uses only the first cohort",
    )
    check(
        [case for _, repetition, cases in observed_rounds if repetition >= 0 for case in cases]
        == expected,
        "measurement still visits every scheduled prompt, including the padded tail",
    )
    phases = [repetition for _, repetition, _ in observed_rounds]
    check(phases == sorted(phases), "all warmups precede measurement")
c2_corpus = corpus_report["results"]["c2"]
check(c2_corpus["requestCount"] == 4, "corpus tail is cycle-padded")
check(
    sorted(c2_corpus["categories"]) == ["code", "repetitive", "structured"],
    "corpus categories are summarized independently",
)
check(
    c2_corpus["cases"]["repeat"]["draftedTokens"] == 16,
    "cycle-padded cases retain per-case draft totals",
)
check(
    corpus_report["workload"]["suiteSha256"]
    == serving_bench.hashlib.sha256(b"test suite").hexdigest(),
    "corpus identity is content-addressed",
)
check(
    c2_corpus["completionExactness"]["exactRate"] == 1.0,
    "concurrent completion hashes match the C1 references",
)
check(
    c2_corpus["cases"]["repeat"]["completionHashCounts"]
    == {
        serving_bench.hashlib.sha256(b"one two").hexdigest(): 2,
    },
    "case summaries retain completion-hash multiplicity",
)
check(
    corpus_report["workload"]["corpusLayout"] == "distinct",
    "corpus layout is recorded",
)

serialized = json.dumps(report)
check("public benchmark prompt" not in serialized, "prompt text is redacted")
check("private.example" not in serialized, "endpoint host is redacted")
check("/home/" not in serialized, "local paths are absent")
check("one two" not in serialized, "generated text is omitted")

check(serving_bench.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5, "p50")
check(
    serving_bench.parse_concurrency_levels("1,2,4") == [1, 2, 4],
    "concurrency parser",
)

# Endpoint profiles: plain OpenAI usage, llama-server timings, strict gufo.
def fake_urlopen_openai(request, timeout):
    del timeout
    body = json.loads(request.data)
    check(body.get("cache_prompt") is False, "cache_prompt=false is sent")
    return FakeResponse(usage=OPENAI_USAGE)


def fake_urlopen_llama(request, timeout):
    del timeout
    body = json.loads(request.data)
    check("cache_prompt" not in body, "cache_prompt is omitted by default")
    return FakeResponse(usage=OPENAI_USAGE, timings=LLAMA_TIMINGS)


def request_with(fake, **overrides):
    serving_bench.urllib.request.urlopen = fake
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
            **overrides,
        )
    finally:
        serving_bench.urllib.request.urlopen = original_urlopen


for reported, expected in ((None, True), (False, False), (True, True)):
    usage = {**GUFO_USAGE, "gufo": {**GUFO_USAGE["gufo"], "cache_hit": reported}}
    observation = request_with(lambda *_args, **_kwargs: FakeResponse(usage=usage))
    check(observation.cache_hit is expected, "cache_hit falls back to cached tokens only for null")


def neutral_benchmark(request, timeout):
    body = json.loads(request.data)
    check(body["temperature"] == 0 and body["top_p"] == 1
          and body["frequency_penalty"] == 0 and body["presence_penalty"] == 0
          and body["repeat_penalty"] == 1 and body["top_k"] == 0
          and body["min_p"] == 0,
          "greedy benchmarks do not inherit model or thinking sampling defaults")
    return fake_urlopen(request, timeout)


request_with(neutral_benchmark)

# The terminal choice precedes the usage-only chunk. Retain the actual
# reason rather than inferring EOS from [DONE] or a token count below the limit.
for profile, usage in (("gufo", GUFO_USAGE), ("openai", OPENAI_USAGE)):
    for reason in ("stop", "length", "tool_calls"):
        observed = request_with(
            lambda request, timeout: FakeResponse(
                usage=usage, finish_reason=reason),
            endpoint_profile=profile,
        )
        check(observed.finish_reason == reason,
              "terminal finish reason survives the empty-choices usage chunk")
        check(observed.public()["finish_reason"] == reason,
              "public per-request samples retain the finish reason")
check(request_with(fake_urlopen).finish_reason is None,
      "a stream without a finish reason remains unknown")


def overridden_benchmark(request, timeout):
    body = json.loads(request.data)
    check(body["temperature"] == .7 and body["presence_penalty"] == .5
          and body["top_k"] == 7 and body["repeat_penalty"] == 1,
          "explicit benchmark sampling overrides remain authoritative")
    return fake_urlopen(request, timeout)


request_with(overridden_benchmark,
             extra_body={"temperature": .7, "presence_penalty": .5, "top_k": 7})


# Raw text completions: /v1/completions with the prompt as is, streamed text
# chunks, and Gufo usage without the chat endpoint's `gufo` block.
class FakeTextResponse(FakeResponse):
    def __init__(self, usage, finish_reason=None):
        super().__init__(usage=usage, content=())
        chunks = [{"choices": [{"index": 0, "text": part, "finish_reason": None}]}
                  for part in ("one", " two")]
        if finish_reason is not None:
            chunks.append({"choices": [{"index": 0, "text": "",
                                        "finish_reason": finish_reason}]})
        chunks.append({"choices": [], "usage": usage})
        self.lines = []
        for chunk in chunks:
            self.lines.extend([f"data: {json.dumps(chunk)}\n".encode(), b"\n"])
        self.lines.extend([b"data: [DONE]\n", b"\n"])


def fake_urlopen_raw(request, timeout):
    del timeout
    body = json.loads(request.data)
    check(request.full_url.endswith("/v1/completions"),
          "raw requests use the text completion endpoint")
    check(body["prompt"] == "p" and "messages" not in body,
          "raw requests send the prompt without chat messages")
    return FakeTextResponse({**OPENAI_USAGE, "prompt_tokens_details": {"cached_tokens": 2}})


raw = request_with(fake_urlopen_raw, raw=True)
for reason in ("stop", "length"):
    observed = request_with(
        lambda request, timeout: FakeTextResponse(
            OPENAI_USAGE, finish_reason=reason),
        raw=True,
    )
    check(observed.finish_reason == reason,
          "raw text completions retain the terminal finish reason")
check(raw.completion_tokens == 2 and raw.cached_prompt_tokens == 2
      and raw.prefill_tokens == 10,
      "raw usage without a gufo block takes prefill from the token counts")
try:
    request_with(fake_urlopen, raw=True, messages=[{"role": "user", "content": "p"}])
except ValueError:
    pass
else:
    raise AssertionError("raw requests reject chat messages")



plain = request_with(
    fake_urlopen_openai, endpoint_profile="openai", cache_prompt=False
)
check(plain.metrics_source == "none", "plain OpenAI usage has no metrics")
check(
    plain.decode_ms is None
    and plain.server_ttft_ms is None
    and plain.execution_plan is None
    and plain.decode_tokens_per_second is None,
    "server-side fields are None without endpoint metrics",
)
check(plain.prefill_tokens == 12, "prefill tokens fall back to prompt tokens")
check(plain.completion_tokens == 2 and plain.wall_ms >= 0.0, "client fields")

llama = request_with(fake_urlopen_llama, endpoint_profile="openai")
check(llama.metrics_source == "llama_timings", "llama timings are detected")
check(llama.decode_tokens_per_second == 200.0, "llama decode tg from timings")
check(llama.prefill_tokens_per_second == 500.0, "llama prefill from timings")
check(
    llama.draft_tokens == 8 and llama.draft_acceptance == 0.5,
    "llama draft acceptance from timings",
)
check(
    llama.cached_prompt_tokens == 2 and llama.cache_hit,
    "llama cache_n marks a prompt-cache hit",
)
check(llama.server_inter_token_ms == 10.0, "llama ITL derived from timings")

partial = dict(LLAMA_TIMINGS)
del partial["prompt_n"]
cached = request_with(
    lambda request, timeout: FakeResponse(usage=OPENAI_USAGE, timings=partial),
    endpoint_profile="openai",
)
check(
    cached.cached_prompt_tokens == 2 and cached.prefill_tokens == 10,
    "partial timings account for the cache before filling in prefill tokens",
)

try:
    request_with(fake_urlopen_llama, endpoint_profile="gufo")
except RuntimeError as exception:
    check("incompatible schema" in str(exception), "gufo profile is strict")
else:
    raise AssertionError("gufo profile must reject a missing gufo block")

mismatch = request_with(
    lambda request, timeout: FakeResponse(
        usage=OPENAI_USAGE, timings={**LLAMA_TIMINGS, "predicted_n": 4}
    ),
    endpoint_profile="openai",
)
check(
    mismatch.server_inter_token_ms is None and mismatch.decode_ms == 10,
    "mismatched token counts leave the derived interval unavailable",
)

# Aggregate throughput: total completion tokens over the slowest request.
fast = serving_bench.RequestObservation(
    **{**plain.public(), "completion_tokens": 3}, started_at=0.0, finished_at=1.0
)
slow = serving_bench.RequestObservation(
    **{**plain.public(), "completion_tokens": 5}, started_at=0.0, finished_at=4.0
)
wave = serving_bench._round_from_samples(2, 0, (fast, slow))
check(wave.span_ms == 4000.0, "wave span is the slowest request")
check(wave.output_tokens_per_second == 2.0, "8 tokens over 4 s")
two_waves = serving_bench._summarize_rounds([wave, wave])
check(
    two_waves["aggregate"]["output_tokens_per_second"]["overall"] == 2.0,
    "aggregate output tok/s = total tokens / summed wave time",
)
check(
    two_waves["executionPlans"] == []
    and two_waves["logicalConcurrency"] == []
    and two_waves["metricsSources"] == ["none"],
    "summaries tolerate missing server metrics",
)
warnings = []
serving_bench._warn_capacity(warnings, 8, two_waves)
check(warnings == [], "no capacity warning without server metrics")

# Corpus run against a plain OpenAI endpoint works end to end.
serving_bench.urllib.request.urlopen = fake_urlopen_openai
try:
    openai_report = serving_bench.run_corpus_benchmark(
        base_url="https://private.example",
        model="test-model",
        cases=[
            serving_bench.PromptCase("json", "structured", "return JSON"),
            serving_bench.PromptCase("code", "code", "write C++"),
        ],
        workload_id="test-corpus-v1",
        max_tokens=2,
        temperature=0.0,
        concurrency_levels=[1, 2],
        warmup_rounds=0,
        repetitions=1,
        timeout_seconds=5.0,
        fingerprint=fingerprint,
        source_revision="a" * 40,
        source_dirty=False,
        suite_bytes=b"test suite",
        endpoint_profile="openai",
        cache_prompt=False,
        notes=["llama-server -np 8"],
    )
finally:
    serving_bench.urllib.request.urlopen = original_urlopen
check(
    openai_report["workload"]["endpointProfile"] == "openai"
    and openai_report["workload"]["cachePrompt"] is False
    and openai_report["notes"] == ["llama-server -np 8"]
    and openai_report["reference"] == {"source": "self-c1"},
    "openai profile, cache flag, notes, and reference are recorded",
)
check(openai_report["warnings"] == [], "no spurious warnings without metrics")


# The benchmark client keeps bearer support for authenticated endpoints even
# though the Gufo server no longer has one.
for api_key in ("", "benchmark-test-secret"):
    with patch.dict(os.environ, {"OPENAI_API_KEY": api_key}):
        expected = f"Bearer {api_key}" if api_key else None

        def authenticated_completion(request, timeout):
            check(request.get_header("Authorization") == expected,
                  "generation uses the configured bearer credential")
            return fake_urlopen(request, timeout)

        observation = request_with(authenticated_completion)
        if api_key:
            check(api_key not in json.dumps(observation.public()),
                  "credentials are not included in benchmark observations")

        def authenticated_discovery(request, timeout):
            check(request.get_header("Authorization") == expected,
                  "model discovery uses the configured bearer credential")
            return io.BytesIO(b'{"data":[{"id":"test-model"}]}')

        with patch.object(serving_bench.urllib.request, "urlopen",
                          authenticated_discovery):
            check(serving_bench.discover_model("https://private.example", 5)
                  == "test-model", "authenticated model discovery succeeds")

with patch.object(serving_bench.urllib.request, "urlopen", fake_urlopen):
    try:
        serving_bench.run_corpus_benchmark(
            base_url="https://private.example", model="test-model",
            cases=[serving_bench.PromptCase("code", "code", "write C++")],
            workload_id="no-cache-contract", max_tokens=2, temperature=0.0,
            concurrency_levels=[1], warmup_rounds=0, repetitions=1,
            timeout_seconds=5, fingerprint=fingerprint,
            source_revision="a" * 40, source_dirty=False,
            suite_bytes=b"test", cache_prompt=False,
        )
        raise AssertionError("cache hits must reject a no-cache benchmark")
    except RuntimeError as error:
        check("ignored cache_prompt=false" in str(error),
              "cache-policy violation is explicit")
check(
    openai_report["results"]["c2"]["completionExactness"]["matchedRounds"] == 1,
    "fully matching rounds are counted",
)

# Reference hashes from another report flag differing outputs.
reference_hashes = serving_bench.reference_hashes_from_report(corpus_report)
check(
    reference_hashes["code"] == serving_bench.hashlib.sha256(b"one two").hexdigest(),
    "reference hashes come from the report's C=1 cases",
)

# Prepared cohorts finish every prompt before the measured phase. Explicit
# reference slots prevent two quick preparation requests from warming one slot.
prepared_slots = set()
preparation_lock = threading.Lock()


def prepared_response(request, timeout):
    del timeout
    body = json.loads(request.data)
    slot = body["id_slot"]
    check(body["cache_prompt"] is True, "both phases allow exact prefix reuse")
    if body["max_tokens"] in (0, 1):
        generated = body["max_tokens"]
        with preparation_lock:
            prepared_slots.add(slot)
        return FakeResponse(
            usage={**OPENAI_USAGE, "completion_tokens": generated},
            timings={**LLAMA_TIMINGS, "prompt_n": 12, "cache_n": 0, "predicted_n": generated},
            content=("one",) if generated else (),
        )
    with preparation_lock:
        check(prepared_slots == {0, 1}, "all slots are prepared before any tg request")
    return FakeResponse(usage=OPENAI_USAGE,
                        timings={**LLAMA_TIMINGS, "prompt_n": 4, "cache_n": 8})


prepared_args = dict(
    base_url="http://unused", model="test-model",
    cases=[serving_bench.PromptCase("same", "prose", "matching pp2048 prompt")],
    workload_id="prepared-decode", max_tokens=2, temperature=0.0,
    concurrency_levels=[2], warmup_rounds=1, repetitions=1,
    timeout_seconds=5, fingerprint=fingerprint,
    source_revision="a" * 40, source_dirty=False, suite_bytes=b"test",
    corpus_layout="homogeneous", endpoint_profile="openai",
    cache_prompt=True, prefill_first=True, pin_slots=True,
)
with patch.object(serving_bench.urllib.request, "urlopen", prepared_response):
    try:
        serving_bench.run_corpus_benchmark(**{**prepared_args, "corpus_layout": "distinct"})
    except ValueError as exc:
        check("distinct" in str(exc), "explain why this selection cannot fill a distinct wave")
    else:
        raise AssertionError("one case cannot fill a two-request distinct wave")
    prepared_report = serving_bench.run_corpus_benchmark(**prepared_args)
check(len(prepared_report["results"]["c2"]["samples"]) == 2,
      "preparation is excluded from timed samples")
check(len(prepared_report["results"]["c2"]["preparations"][0]["samples"]) == 2,
      "preparation evidence is retained")
check(not prepared_report["warnings"], "intentional prepared cache hits are not warnings")
prepared_slots.clear()
with patch.object(serving_bench.urllib.request, "urlopen", prepared_response):
    zero_prepared = serving_bench.run_corpus_benchmark(**prepared_args, preparation_tokens=0)
check(all(s["completion_tokens"] == 0
          for s in zero_prepared["results"]["c2"]["preparations"][0]["samples"]),
      "zero-token preparation retains the prompt frontier without generating a token")
check(zero_prepared["workload"]["preparationMaxOutputTokens"] == 0,
      "the actual preparation policy is recorded")

# Prepared cohorts still get their warm-up rounds: each is prepared and decoded
# like the timed cohort, so the timed round is never the first decode after load.
for rounds in (1, 0):
    phases = []

    def recorded(request, timeout, phases=phases):
        with preparation_lock:
            phases.append("prepare" if json.loads(request.data)["max_tokens"] in (0, 1) else "decode")
        return prepared_response(request, timeout)

    prepared_slots.clear()
    with patch.object(serving_bench.urllib.request, "urlopen", recorded):
        warmed = serving_bench.run_corpus_benchmark(**{**prepared_args, "warmup_rounds": rounds})
    cohorts = [phase for index, phase in enumerate(phases) if index == 0 or phases[index - 1] != phase]
    check(cohorts == ["prepare", "decode"] * (rounds + 1) and len(phases) == 4 * (rounds + 1),
          f"{rounds} prepared warm-up round(s) run before the timed cohort")
    check(len(warmed["results"]["c2"]["samples"]) == 2 and warmed["workload"]["warmupRounds"] == rounds,
          "warm-up rounds stay out of the timed samples and are recorded")
with patch.object(serving_bench.urllib.request, "urlopen",
                  lambda request, timeout: FakeResponse(
                      usage={**OPENAI_USAGE,
                             "completion_tokens": json.loads(request.data)["max_tokens"]},
                      timings=LLAMA_TIMINGS)):
    try:
        serving_bench.run_corpus_benchmark(**prepared_args)
    except RuntimeError as error:
        check("prepared session was not reused" in str(error),
              "a cold replay cannot be labeled prepared decoding")
    else:
        raise AssertionError("prepared decoding must fail if the prefix is lost")

server = Server([], "/health", Path("/unused"))
server.process = MagicMock()
server.process.poll.return_value = None
server.stop = MagicMock()
server.__exit__(RuntimeError, RuntimeError("wrong cache frontier"), None)
check(server.failure_exit_code is None and server.stop.called,
      "benchmark failure must not become a server crash after intentional cleanup")
server.process.poll.return_value = -9
server.__exit__(RuntimeError, RuntimeError("connection closed"), None)
check(server.failure_exit_code == -9, "an actual process failure remains distinguishable")

# Ctrl-C while the server loads stops it: it runs in its own session, so the
# terminal's SIGINT never reaches it.
with tempfile.TemporaryDirectory() as interrupted_dir:
    interrupted = Server(["sleep", "60"], "/health",
                         Path(interrupted_dir, "server.log"))
    # The port probe comes first, and nothing listens there.
    with patch("gufo.model_bench.servers.socket.create_connection"), \
         patch("gufo.model_bench.servers.urllib.request.urlopen",
               side_effect=KeyboardInterrupt):
        try:
            interrupted.start()
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the interrupt must propagate")
    stopped = (interrupted.process is not None and
               interrupted.process.poll() is not None)
    interrupted.stop()
    check(stopped, "an interrupted start stops the server")


# A TP=2 pair: rank 1 exiting first fails readiness and stops rank 0; a rank 0
# killed without its goodbye leaves rank 1 to be stopped here.
class LocalPair(PairServer):
    def peer_argv(self):
        return self.peer_command


def unreachable(request, timeout):
    raise urllib.error.URLError("not ready")


def ready(request, timeout):
    return MagicMock(status=200, __enter__=lambda self: self, __exit__=lambda *exc: None)


with tempfile.TemporaryDirectory() as pair_dir:
    pair = LocalPair(["sleep", "60"], ["sh", "-c", "exit 3"], "peer", "/ready",
                     Path(pair_dir, "pair.log"))
    with patch("gufo.model_bench.servers.urllib.request.urlopen", side_effect=unreachable):
        try:
            pair.start(timeout=30)
        except RuntimeError as error:
            check("rank 1 exited with 3" in str(error), "rank 1's early exit fails readiness")
        else:
            raise AssertionError("rank 1's early exit must fail readiness")
    check(pair.failure_exit_code == 3 and pair.process.poll() is not None,
          "rank 1's early exit stops rank 0 and reports rank 1's code")
    check(pair.peer_log_path.name == "pair-rank1.log", "rank 1 logs beside rank 0")

    pair = LocalPair(["sleep", "60"], ["sleep", "60"], "peer", "/ready", Path(pair_dir, "kill.log"))
    with patch("gufo.model_bench.servers.socket.create_connection"), \
         patch("gufo.model_bench.servers.urllib.request.urlopen", side_effect=ready):
        pair.start(timeout=30)
    started = time.perf_counter()
    pair.stop()
    check(pair.peer.poll() is not None and time.perf_counter() - started < 30,
          "a rank 0 stopped without a clean exit has rank 1 stopped at once")

    armed = Path(pair_dir, "armed")
    clean_exit = ("import pathlib, signal, sys, time\n"
                  "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                  f"pathlib.Path({str(armed)!r}).touch()\n"
                  "time.sleep(60)\n")
    graceful = LocalPair([sys.executable, "-c", clean_exit], ["sleep", "1"], "peer",
                         "/ready", Path(pair_dir, "graceful.log"))
    with patch("gufo.model_bench.servers.socket.create_connection"), \
         patch("gufo.model_bench.servers.urllib.request.urlopen", side_effect=ready):
        graceful.start(timeout=30)
    while not armed.exists():
        time.sleep(0.01)
    graceful.stop()
    check(graceful.process.returncode == 0 and graceful.peer.returncode == 0,
          "after a clean rank 0 exit, rank 1 is left to finish by itself")

pair_args = Pair(peer_host="peer", bind="198.51.100.1:29600",
                 extra=("--tp-token-file", "/etc/gufo/tp.token", "--tp-rdma-device=rdma0"))
check(pair_args.args(0)[:6] == ["--tp-world-size", "2", "--tp-rank", "0", "--tp-bind", "198.51.100.1:29600"]
      and pair_args.args(1)[:6] == ["--tp-world-size", "2", "--tp-rank", "1", "--tp-peer", "198.51.100.1:29600"],
      "rank 0 binds where rank 1 connects")
check(public_command(["/opt/gufo", *pair_args.args(0), "--tp-bind=198.51.100.1:1"])
      == ["gufo", "--tp-world-size", "2", "--tp-rank", "0", "--tp-bind", "<private>",
          "--tp-token-file", "<private>", "--tp-rdma-device=rdma0", "--tp-bind=<private>"],
      "published commands hide the pair's address and token file")


def fake_urlopen_diverging(request, timeout):
    del timeout
    body = json.loads(request.data)
    content = ("one", " two")
    if body["messages"][0]["content"] == "write C++":
        content = ("three",)
    return FakeResponse(usage=OPENAI_USAGE, content=content)


serving_bench.urllib.request.urlopen = fake_urlopen_diverging
try:
    diverging_report = serving_bench.run_corpus_benchmark(
        base_url="https://private.example",
        model="test-model",
        cases=[
            serving_bench.PromptCase("json", "structured", "return JSON"),
            serving_bench.PromptCase("code", "code", "write C++"),
        ],
        workload_id="test-corpus-v1",
        max_tokens=2,
        temperature=0.0,
        concurrency_levels=[1, 2],
        warmup_rounds=0,
        repetitions=1,
        timeout_seconds=5.0,
        fingerprint=fingerprint,
        source_revision="a" * 40,
        source_dirty=False,
        suite_bytes=b"test suite",
        endpoint_profile="openai",
        reference={
            "source": "report",
            "workloadId": "test-corpus-v1",
            "suiteSha256": None,
            "modelId": "test-model",
            "hashes": reference_hashes,
        },
    )
finally:
    serving_bench.urllib.request.urlopen = original_urlopen
exactness = diverging_report["results"]["c2"]["completionExactness"]
check(
    exactness["exactRequests"] == 1
    and exactness["comparedRequests"] == 2
    and exactness["matchedCases"] == 1
    and exactness["comparedCases"] == 2,
    "differing outputs are flagged against the reference report",
)
check(
    exactness["matchedRounds"] == 0
    and exactness["matchedRoundOutputTokensPerSecond"] is None,
    "a round with any mismatch is excluded from the matched-subset rate",
)
check(
    diverging_report["results"]["c1"]["completionExactness"]["exactRequests"]
    == 1,
    "C=1 is compared against the external reference too",
)
check(
    diverging_report["results"]["c2"]["cases"]["code"]["matchesReference"]
    is False,
    "per-case reference flag",
)
check(
    diverging_report["reference"]["source"] == "report"
    and "hashes" not in diverging_report["reference"],
    "external reference identity is recorded without hashes",
)

# Empty completions have no draft-per-output rate, even within a report that
# also contains measured categories.
summary = diverging_report["results"]["c1"]["categories"]["code"]
with patch.dict(summary, {"draftedPerOutputToken": None}):
    printed = io.StringIO()
    with redirect_stdout(printed):
        serving_bench.print_human(diverging_report)
    check("draft/output=-" in printed.getvalue(), "missing category rate renders as '-'")

# Suite category filters.
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
    json.dump(
        {
            "prompts": [
                {"id": "a", "category": "code", "text": "x"},
                {"id": "b", "category": "repetitive", "text": "y"},
                {"id": "c", "category": "reasoning", "text": "z"},
            ]
        },
        handle,
    )
    suite_path = Path(handle.name)
try:
    only = serving_bench.load_prompt_suite(
        suite_path, categories={"repetitive"}
    )
    check([case.identifier for case in only] == ["b"], "--category filter")
    rest = serving_bench.load_prompt_suite(
        suite_path, excluded_categories={"repetitive"}
    )
    check(
        [case.identifier for case in rest] == ["a", "c"],
        "--exclude-category filter",
    )
    limited = serving_bench.load_prompt_suite(
        suite_path, limit=1, excluded_categories={"code"}
    )
    check([case.identifier for case in limited] == ["b"], "limit after selection")
    for limit in (0, -1):
        try:
            serving_bench.load_prompt_suite(suite_path, limit=limit)
        except ValueError as exception:
            check("limit must be positive" in str(exception), "invalid limit")
        else:
            raise AssertionError(f"suite accepted limit={limit}")
    try:
        serving_bench.load_prompt_suite(suite_path, categories={"missing"})
    except ValueError as exception:
        check("unknown suite category" in str(exception), "unknown category")
    else:
        raise AssertionError("unknown categories must be rejected")
finally:
    suite_path.unlink()

HOST = {"fingerprintId": "f" * 64, "canonical": {"cpuModel": "AMD Ryzen AI Max+ 395 w/ Radeon 8060S",
                                                "gpuArchitecture": "gfx1151", "schemaVersion": "1.0.0"},
        "schemaVersion": "1.0.0"}


def seed_report(config, table, target, mode, cohorts):
    """Store a serving report's levels in the config's benchmarks.json, as a run would."""
    document = store.document_for_write(config)
    slot = store.slot(config, table, target, mode)
    suite = store.suite_for_write(config, document, slot)
    report = {"artifactType": "servingBenchmark", "source": {"revision": "a" * 40, "dirty": False},
              "fingerprintId": HOST["fingerprintId"], "canonical": HOST["canonical"], "notes": [],
              "modelBench": {"measuredOn": "2026-01-01", "table": table.id, "target": target, "mode": mode},
              "workload": {}, "results": cohorts}
    for result in store.report_results(config, document, slot, report):
        store.upsert(document, suite, result)
    store.save(config, document)


def seed_rows(config, table, target, rows):
    """Store a per-table artifact's rows in the config's benchmarks.json."""
    store.save_table(config, table, target, {
        "measuredOn": "2026-01-01", "source": {"revision": "a" * 40, "dirty": False},
        "fingerprint": HOST, "server": {"command": ["gufo"]}, "notes": [], "rows": rows})


rate_report = {"results": {"c2": {
    "rounds": [{"sampleCount": 2}, {"sampleCount": 2}],
    "samples": [{"decode_tokens_per_second": value} for value in (10, 20, 30, 40)],
    "aggregate": {"output_tokens_per_second": {"overall": 1}},
}}}
check(_serving_rate(rate_report, 2) == 50,
      "model tables average the sum of individual decode rates per group")
rate_report["modelBench"] = {"rate": "wall"}
check(_serving_rate(rate_report, 2) == 1,
      "a pair's tables divide the cohorts' tokens by their wall time")
rate_report["results"]["c2"]["aggregate"]["output_tokens_per_second"]["overall"] = None
check(_serving_rate(rate_report, 2) is None,
      "a missing wall time must not fall back to summed decode rates")
del rate_report["modelBench"]
rate_report["results"]["c2"]["samples"][0]["decode_tokens_per_second"] = None
check(_serving_rate(rate_report, 2) is None,
      "missing decode timings must not fall back to whole-request throughput")
for invalid in (float("nan"), float("inf"), -1):
    rate_report["results"]["c2"]["samples"][0]["decode_tokens_per_second"] = invalid
    check(_serving_rate(rate_report, 2) is None,
          "invalid decode timings must not produce a table rate")
rate_report["results"]["c2"]["samples"][0]["decode_tokens_per_second"] = 10
rate_report["results"]["c2"]["rounds"].pop()
check(_serving_rate(rate_report, 2) is None,
      "missing round metadata must not inflate summed decode rates")

chart_config = BenchConfig("test", ROOT, {"tables": {
    "single-ar": {"title": "AR"}, "multi-mixed": {"title": "Mixed"},
}})
chart_document = """<!-- bench:single-ar -->
| Depth | Gufo tg |
| ---: | ---: |
| 0 | 12 |
<!-- /bench -->

![AR](artifacts/charts/single-ar.svg)

<!-- bench:multi-mixed -->
| Users | Gufo AR |
| ---: | ---: |
| 2 | 24 |
<!-- /bench -->

![Mixed](artifacts/charts/multi-mixed.svg)
"""
with patch("gufo.model_bench.charts.chart_for", return_value=True) as draw:
    updated, written = render_charts(chart_config, chart_document, {"multi-mixed"})
    check(updated == chart_document, "partial rendering preserves untouched chart links")
    check(written == ["multi-mixed"], "partial rendering updates only the selected chart")
    repeated, _ = render_charts(chart_config, updated, {"multi-mixed"})
    check(repeated == updated, "repeated chart rendering is idempotent")
    check(all(call.args[1].id == "multi-mixed" for call in draw.call_args_list),
          "partial rendering does not redraw unrelated charts")

# Grouped comparisons retain separate workloads and never rerun AR performance.
# Concurrency sends the single-user d0 prompt: its tokenizer probe is faked.
synthetic_tokenizer = patch("gufo.model_bench.llm.Tokenizer", return_value=MagicMock(overhead=12, ratio=1.3))
synthetic_tokenizer.start()
# A matched-prompt cohort result with no samples to validate.
MATCHED_RESULT = {"samples": [], "completionExactness": {"exactRate": 1.0}}
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-27b")
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {quant: Path(__file__) for quant in ("q4", "q8")}}
    for quant in ("q4", "q8"):
        ar = config.table(f"multi-ar-{quant}")
        check(ar.spec["modes"] == ["ar"], "one dedicated AR concurrency sweep")
        check([c.header for c in layout_for(config, ar).columns[1:]] ==
              ["Gufo AR", "llama.cpp AR", "Gain"], "AR table has only AR columns")
        table = config.table(f"multi-drafter-{quant}")
        workloads = table.workload_tables()
        check([w.id for w in workloads] == [f"multi-mixed-{quant}", f"multi-repetition-{quant}"],
              "merged presentation retains the existing artifact identities")
        layout = layout_for(config, table)
        check(f"Qwen27B {quant.upper()} DFlash2" in layout.columns[0].header,
              "first column identifies model, quantization and execution mode")
        check(all(c.unit == "tok/s" for c in layout.columns if c.owner in ("gufo", "reference")),
              "every throughput column states its unit")
        for workload in workloads:
            check(workload.spec["modes"] == ["dflash2"], "speculative tables never schedule AR")
            with redirect_stdout(io.StringIO()):
                case = f"synthetic_{workload.spec['workload']}_pp{workload.spec['prompt_tokens']}"
                seed_report(config, workload, "gufo", "ar", {"c1": {"cases": {
                    case: {"completionHashes": ["a" * 64]}
                }}})
        # Only Gufo repetitive C4 and reference mixed C6 need new measurements.
        body = "| " + " | ".join(c.label for c in layout.columns) + " |\n"
        body += "| " + " | ".join(c.align for c in layout.columns) + " |\n"
        for users in table.spec["concurrency"]:
            cells = [str(users), "20", "TODO" if users == 6 else "10", "100%",
                     "TODO" if users == 4 else "40", "30", "33%"]
            body += "| " + " | ".join(cells) + " |\n"
        document = f"<!-- bench:{table.id} -->\n{body}<!-- /bench -->"
        for target in ("gufo", "reference"):
            session = Session(
                config, target, gufo_binary=Path("gufo"), reference_binary="llama-server",
                source={"revision": "a" * 40, "dirty": False}, fingerprint={},
                log_dir=Path(directory), document=document, todo_only=False, fresh=True,
            )
            session.server = MagicMock(return_value=MagicMock())
            session.reference_version = lambda mode: None
            with patch("gufo.model_bench.llm.run_corpus_benchmark") as bench, \
                    patch("gufo.model_bench.llm.wait_process_exit"), \
                    patch("gufo.model_bench.llm.store.save_report"), \
                    patch("sys.stdout", new=io.StringIO()):
                bench.side_effect = lambda **kw: {
                    "artifactType": "servingBenchmark",
                    "workload": {},
                    "results": {f"c{kw['concurrency_levels'][0]}": MATCHED_RESULT},
                }
                run_multi(session, table)
                check(bench.call_count == 2 * len(table.spec["concurrency"]),
                      "each workload/concurrency runs once without an AR sweep")
                check(all(call.kwargs["mode"] == "dflash2" for call in session.server.call_args_list),
                      "both engines start only DFlash2 servers")
                check(all(set(call.kwargs["reference"]["hashes"]) ==
                          {case.identifier for case in call.kwargs["cases"]}
                          for call in bench.call_args_list), "each workload keeps its own AR reference")
                session.todo_only = True
                session.server.reset_mock()
                bench.reset_mock()
                run_multi(session, table)
                check(bench.call_count == 1, "TODO refresh measures only the missing workload cell")
                expected = (f"multi-repetition-{quant}", 4) if target == "gufo" else (f"multi-mixed-{quant}", 6)
                call = session.server.call_args
                check((call.args[0].id, call.kwargs["sessions"]) == expected,
                      "merged TODO columns select the correct workload and concurrency")
            session.todo_only = False
            session.server.reset_mock()
            with patch("gufo.model_bench.llm.reference_report", return_value={"hashes": {}}):
                try:
                    run_multi(session, table)
                except RuntimeError as exception:
                    check("missing isolated AR completion hashes" in str(exception),
                          "missing quality references fail explicitly")
                else:
                    raise AssertionError("speculative runs require AR quality references")
            # A fresh checkout: the AR results are in benchmarks.json, their
            # completions only in another machine's local evidence.
            no_evidence = ValueError("reference report has no C=1 corpus case summaries")
            with patch("gufo.model_bench.llm.reference_report", side_effect=no_evidence):
                try:
                    run_multi(session, table)
                except RuntimeError as exception:
                    check("qualify C1 AR once on this machine" in str(exception),
                          "AR references without local evidence fail explicitly")
                else:
                    raise AssertionError("speculative runs require local AR completion hashes")
                requalify = Session(
                    config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
                    source={"revision": "a" * 40, "dirty": False}, fingerprint={},
                    log_dir=Path(directory), document=document, todo_only=False, modes=["ar"],
                )
                requalify.server = MagicMock(return_value=MagicMock())
                with patch("gufo.model_bench.llm.run_corpus_benchmark") as bench, \
                        patch("gufo.model_bench.llm.wait_process_exit"), \
                        patch("gufo.model_bench.llm.store.save_report"), \
                        patch("sys.stdout", new=io.StringIO()):
                    bench.side_effect = lambda **kw: {"artifactType": "servingBenchmark", "workload": {},
                                                      "results": {"c1": MATCHED_RESULT}}
                    run_multi(requalify, table)
                check(bench.call_count == len(table.workload_tables())
                      and all(call.kwargs["reference"] is None for call in bench.call_args_list),
                      "the C1 AR control re-qualifies on a checkout without local evidence")
            control = Session(
                config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
                source={"revision": "a" * 40, "dirty": False}, fingerprint={},
                log_dir=Path(directory), document=document, todo_only=False, fresh=True,
                modes=["ar"], artifact_target="gufo-onehost",
            )
            control.server = MagicMock(return_value=MagicMock())
            with patch("gufo.model_bench.llm.run_corpus_benchmark") as bench, \
                    patch("gufo.model_bench.llm.wait_process_exit"), \
                    patch("gufo.model_bench.llm.store.save_report") as saved, \
                    patch("sys.stdout", new=io.StringIO()):
                bench.side_effect = lambda **kw: {"artifactType": "servingBenchmark", "workload": {},
                                                  "results": {"c1": MATCHED_RESULT}}
                run_multi(control, table)
            check(bench.call_count == len(table.workload_tables())
                  and all(call.kwargs["mode"] == "ar" and call.kwargs["sessions"] == 1
                          for call in control.server.call_args_list)
                  and all(call.args[2:4] == ("gufo-onehost", "ar") for call in saved.call_args_list),
                  "--mode ar measures each workload's C1 AR control under the target")
            session.server.assert_not_called()
            both = Session(
                config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
                source={"revision": "a" * 40, "dirty": False}, fingerprint={},
                log_dir=Path(directory), document=document, todo_only=False, fresh=True,
                modes=["ar", config.speculative["mode"]], artifact_target="gufo-tp2",
            )
            both.server = MagicMock(return_value=MagicMock())
            with patch("gufo.model_bench.llm.run_corpus_benchmark") as bench, \
                    patch("gufo.model_bench.llm.wait_process_exit"), \
                    patch("gufo.model_bench.llm.store.save_report"), \
                    patch("sys.stdout", new=io.StringIO()):
                bench.side_effect = lambda **kw: {"artifactType": "servingBenchmark", "workload": {},
                                                  "results": {"c1": MATCHED_RESULT}}
                try:
                    run_multi(both, table)
                except RuntimeError as exception:
                    # The control was not saved here, so the speculative run
                    # that follows it finds no hashes: it was not dropped.
                    check("missing isolated AR completion hashes" in str(exception)
                          and both.server.call_args_list[0].kwargs["mode"] == "ar",
                          "--mode ar with the speculative mode measures the control, then the speculative run")
                else:
                    raise AssertionError("the speculative run after the AR control was dropped")
        with patch("gufo.model_bench.render.store.legacy_artifact", return_value=None) as load:
            rendered = render_table(config, table, None)
            check("Gufo AR" not in rendered and "llama.cpp AR" not in rendered,
                  "merged rendering cannot reintroduce AR performance columns")
            check(all(call.args[3] == "dflash2" for call in load.call_args_list),
                  "performance rendering reads only the configured mode")
        single = render_table(config, config.table(f"single-drafter-{quant}"), None)
        check("accepted/step" not in single and "tok/s" in single,
              "single-user tables show throughput units without acceptance columns")
        single_table = config.table(f"single-drafter-{quant}")
        workloads = single_table.workload_tables()
        check([w.id for w in workloads] ==
              [f"single-drafter-{quant}", f"single-drafter-repetition-{quant}"],
              "single-user grouping preserves workload artifact identities")
        data = [
            {"pp": 100, "pp_sd": 2, "tg": 10},
            {"pp": 80, "pp_sd": 1, "tg": 8},
            {"pp": 90, "pp_sd": 7, "tg": 30},
            {"pp": 120, "pp_sd": 4, "tg": 20},
        ]
        for index, row in enumerate(data):
            target = ("gufo", "reference")[index % 2]
            with redirect_stdout(io.StringIO()):
                seed_rows(config, workloads[index // 2], target, {"0": row})
        rendered = render_table(config, single_table, None)
        row = parse_table(rendered)["0"]
        check((row["Gufo pp"], row["llama.cpp pp"], row["Gain pp"]) ==
              ("100.00 ± 2.00", "120.00 ± 4.00", "-16.7%"),
              "pp selects each engine's maximum and its own deviation before computing gain")
        check((row["Gufo tg mixed"], row["Gain mixed"], row["Gufo tg repetitive"],
               row["Gain repetitive"]) == ("10.00", "+25.0%", "30.00", "+50.0%"),
              "generation and gains stay independent by text type")
        reference_slot = store.slot(config, workloads[1], "reference")
        kept = store.slot_results(store.load(config), reference_slot)
        store.clear(config, workloads[1], "reference")
        store.declare_unavailable(config, store.load(config), workloads[1], {"0": "unqualified comparison"})
        excluded = parse_table(render_table(config, single_table, None))["0"]
        check(excluded["llama.cpp tg repetitive"] == excluded["Gain repetitive"] == "N/A"
              and excluded["llama.cpp pp"] == "80.00 ± 1.00",
              "explicit exclusions override retained rates and cannot supply the shared pp maximum")
        store.clear(config, workloads[1], "reference")
        store.find_suite(store.load(config), reference_slot.suite)["results"].extend(kept)
        for target, metric, expected in [
            ("gufo", "Gufo tg repetitive", workloads[1]),
            ("reference", "llama.cpp tg mixed", workloads[0]),
        ]:
            layout = layout_for(config, single_table)
            cells = [c.label for c in layout.columns]
            document = "| " + " | ".join(cells) + " |\n"
            document += "| " + " | ".join(c.align for c in layout.columns) + " |\n"
            document += "| 0 | " + " | ".join(
                "TODO" if c.header == metric else row[c.header] for c in layout.columns[1:]
            ) + " |\n"
            document = f"<!-- bench:{single_table.id} -->\n{document}<!-- /bench -->"
            session = Session(
                config, target, gufo_binary=Path("gufo"), reference_binary="llama-server",
                source={}, fingerprint={}, log_dir=Path(directory), document=document,
                todo_only=True, depths=[0],
            )
            session.server = MagicMock(return_value=MagicMock())
            session.request = MagicMock()
            session.artifact = MagicMock(return_value={})
            session.store = MagicMock()
            observation = MagicMock(
                prefill_tokens_per_second=100.0, decode_tokens_per_second=30.0,
                draft_acceptance=None, draft_tokens=0, draft_accepted_tokens=0,
                completion_tokens=128, cached_prompt_tokens=0, prefill_tokens=2048,
            )
            with patch("gufo.model_bench.llm.Tokenizer") as tokenizer, \
                    patch("gufo.model_bench.llm._measure_depth", return_value=observation) as measure, \
                    patch("gufo.model_bench.llm.wait_process_exit"), \
                    patch("sys.stdout", new=io.StringIO()):
                tokenizer.return_value.words_for.return_value = 64
                tokenizer.return_value.ratio = 1.0
                tokenizer.return_value.overhead = 0
                run_single(session, single_table)
            check(measure.call_count == 2 and measure.call_args.kwargs["task"] == expected.spec["workload"]
                  and [c.kwargs["repetition"] for c in measure.call_args_list] == [-1, 0],
                  "single-user TODO refresh warms up and measures only the missing workload")
            check(session.server.call_count == 1 and session.server.call_args.args[0].id == expected.id,
                  "single-user grouping starts no redundant server")
            check(session.store.call_args.args[0].id == expected.id,
                  "single-user refresh stores the measured workload's rows")

synthetic_tokenizer.stop()

# Every depth gets its discarded warm-up request(s) at that depth before its
# timed repetitions; the count is in the run notes, and 0 times cold.
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {"default": Path(__file__)}}
    for warmup, repetitions in ((None, 2), (2, 1), (0, 1)):
        session = Session(
            config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
            source={}, fingerprint={}, log_dir=Path(directory), document="", todo_only=False,
            depths=[0, 4096], repetitions=repetitions, warmup=warmup,
        )
        session.server = MagicMock(return_value=MagicMock())
        session.request = MagicMock()
        session.artifact = MagicMock(return_value={})
        session.store = MagicMock()
        observation = MagicMock(
            prefill_tokens_per_second=100.0, decode_tokens_per_second=30.0,
            draft_acceptance=None, draft_tokens=0, draft_accepted_tokens=0,
            completion_tokens=128, cached_prompt_tokens=0, prefill_tokens=2048,
        )
        with patch("gufo.model_bench.llm.Tokenizer") as tokenizer, \
                patch("gufo.model_bench.llm._measure_depth", return_value=observation) as measure, \
                patch("gufo.model_bench.llm.wait_process_exit"), \
                patch("sys.stdout", new=io.StringIO()):
            tokenizer.return_value.ratio = 1.0
            tokenizer.return_value.overhead = 0
            run_single(session, config.table("single-ar"))
        warmups = 1 if warmup is None else warmup
        calls = [(c.kwargs["depth"], c.kwargs["repetition"] < 0) for c in measure.call_args_list]
        check(calls == [(d, True) for d in (0,) for _ in range(warmups)] + [(0, False)] * repetitions
              + [(4096, True)] * warmups + [(4096, False)] * repetitions,
              f"warm-up {warmups}: discarded requests at each depth precede its timed repetitions")
        check(len({c.kwargs["repetition"] for c in measure.call_args_list if c.kwargs["repetition"] < 0})
              == warmups, "each warm-up request has its own turn text")
        row = session.store.call_args.args[1]["rows"]["4096"]
        check(row["samples"] == repetitions and len(row["counts"]) == repetitions,
              "warm-up requests are not samples")
        notes = session.artifact.call_args.kwargs["notes"]
        check(any(note.startswith(f"warm-up: {warmups} discarded") for note in notes),
              "the run notes record the warm-up count")
        check(not session.request.called, "no separate startup warm-up request")
try:
    Session(config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server", source={},
            fingerprint={}, log_dir=Path("/tmp"), document="", todo_only=False, warmup=-1)
except ValueError:
    pass
else:
    raise AssertionError("a negative warm-up count must be refused")

# Concurrency honours the table's warm-up (or --warmup) on every level,
# prepared cohorts included, and records it in the run notes. Gufo's AR levels
# share one server.
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {"default": Path(__file__)}}
    table = config.table("multi-ar")
    for warmup, expected in ((None, table.spec["warmup"]), (3, 3), (0, 0)):
        session = Session(
            config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
            source={"revision": "a" * 40, "dirty": False}, fingerprint={},
            log_dir=Path(directory), document="", todo_only=False, fresh=True, warmup=warmup,
        )
        session.server = MagicMock(return_value=MagicMock())
        session.reference_version = lambda mode: None
        with patch("gufo.model_bench.llm.Tokenizer", return_value=MagicMock(overhead=12, ratio=1.3)), \
                patch("gufo.model_bench.llm.run_corpus_benchmark") as bench, \
                patch("gufo.model_bench.llm.wait_process_exit"), \
                patch("gufo.model_bench.llm.store.save_report"), \
                patch("gufo.model_bench.llm.store.legacy_artifact", return_value=None), \
                patch("sys.stdout", new=io.StringIO()):
            bench.side_effect = lambda **kw: {
                "artifactType": "servingBenchmark", "workload": {},
                "results": {f"c{kw['concurrency_levels'][0]}": {"samples": [],
                                                                "completionExactness": {"exactRate": 1.0}}}}
            run_multi(session, table)
        check(session.server.call_count == 1
              and len(bench.call_args_list) == len(table.spec["concurrency"])
              and all(len(c.kwargs["concurrency_levels"]) == 1 and c.kwargs["warmup_rounds"] == expected
                      and c.kwargs["prefill_first"] for c in bench.call_args_list),
              f"every concurrency level warms up {expected} round(s) on the shared AR server")
        check(all(any(note.startswith(f"warm-up: {expected} discarded round") for note in c.kwargs["notes"])
                  for c in bench.call_args_list), "the run notes record the warm-up rounds")

# Loading provenance must identify the actual speculative reference binary
# (here MTP's own llama.cpp build, as a model serving MTP would load).
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    config.data["speculative"] = config.data["drafters"]["mtp"]
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {"default": Path(__file__)}}
    session = Session(
        config, "reference", gufo_binary=Path("gufo"), reference_binary="llama-server",
        source={"revision": "a" * 40, "dirty": False}, fingerprint={},
        log_dir=Path(directory), document="", todo_only=False,
    )
    server = MagicMock(ready_seconds=0.25)
    server.command = ["llama-server-mtp"]
    session.server = MagicMock(return_value=server)
    session.reference_version = MagicMock(return_value="reference MTP version")
    session.store = MagicMock()
    with patch("gufo.model_bench.llm.drop_file_cache"), \
            patch("gufo.model_bench.llm.wait_process_exit"), \
            patch("sys.stdout", new=io.StringIO()):
        run_loading(session, config.table("loading"))
    check(session.store.call_args.args[1]["mode"] == "mtp",
          "loading records its actual speculative execution mode")
    session.reference_version.assert_called_once_with("mtp")

# A model without a speculative mode omits the block: its loading table
# loads autoregressively and its cards still render.
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    del config.data["speculative"]
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {"default": Path(__file__)}}
    session = Session(
        config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
        source={"revision": "a" * 40, "dirty": False}, fingerprint={},
        log_dir=Path(directory), document="", todo_only=False,
    )
    server = MagicMock(ready_seconds=0.25)
    server.command = ["gufo"]
    session.server = MagicMock(return_value=server)
    session.reference_version = MagicMock(return_value=None)
    session.store = MagicMock()
    with patch("gufo.model_bench.llm.drop_file_cache"), \
            patch("gufo.model_bench.llm.wait_process_exit"), \
            patch("sys.stdout", new=io.StringIO()):
        run_loading(session, config.table("loading"))
    check(session.server.call_args.kwargs["mode"] == "ar"
          and session.store.call_args.args[1]["mode"] == "ar",
          "loading without a speculative block runs autoregressively")
    for table_id in ("single-ar", "multi-ar", "loading", "memory"):
        layout_for(config, config.table(table_id))

# raw-copy: the prefix is stored by a raw one-token completion, then the
# measured raw request continues it with the passage and the copy cue.
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    config.artifacts_override = Path(directory)
    session = Session(
        config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
        source={"revision": "a" * 40, "dirty": False}, fingerprint={},
        log_dir=Path(directory), document="", todo_only=False, fresh=True,
    )
    session.request = MagicMock(return_value=MagicMock(
        prefill_tokens=2048, cached_prompt_tokens=4096, completion_tokens=128))
    session.chat_text = MagicMock()
    _measure_depth(session, "http://unused", MagicMock(overhead=12, ratio=1.3), depth=4096,
                   prompt_tokens=2048, output_tokens=128, fraction=0.005,
                   seed=1, repetition=0, task="raw-copy")
    warm, measured = session.request.call_args_list
    check(warm.kwargs["raw"] and warm.args[2] == 1 and measured.kwargs["raw"]
          and measured.args[1].startswith(warm.args[1])
          and measured.args[1].endswith("repeated word for word:\n\n")
          and "messages" not in measured.kwargs and not session.chat_text.called,
          "raw-copy stores the prefix raw and continues it with the copy cue")

# Single-user d0 and concurrency C1 must send the same pp2048 prompt.
with tempfile.TemporaryDirectory() as directory:
    config = load_config(ROOT, "qwen3.8-flash-next")
    config.artifacts_override = Path(directory)
    config.files = {"gguf": {"default": Path(__file__)}}
    table = config.table("multi-ar")
    table.spec["concurrency"] = [1]
    for task in ("prose", "repetition"):
        table.spec["workload"] = task
        session = Session(
            config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
            source={"revision": "a" * 40, "dirty": False}, fingerprint={},
            log_dir=Path(directory), document="", todo_only=False, fresh=True,
        )
        session.server = MagicMock(return_value=MagicMock())
        session.reference_version = lambda mode: None
        session.request = MagicMock(return_value=MagicMock(
            prefill_tokens=2048, cached_prompt_tokens=0, completion_tokens=128))
        tokenizer = MagicMock(overhead=12, ratio=1.3)
        _measure_depth(session, "http://unused", tokenizer, depth=0,
                       prompt_tokens=2048, output_tokens=128, fraction=0.005,
                       seed=1, repetition=0, task=task)
        single_prompt = session.request.call_args.args[1]
        report = {"artifactType": "servingBenchmark", "workload": {},
                  "results": {"c1": {"samples": [{"prompt_tokens": 2048, "prefill_tokens": 0,
                                                 "completion_tokens": 128}]}}}
        with patch("gufo.model_bench.llm.Tokenizer", return_value=tokenizer), \
                patch("gufo.model_bench.llm.run_corpus_benchmark", return_value=report) as bench, \
                patch("gufo.model_bench.llm.wait_process_exit"), \
                patch("gufo.model_bench.llm.store.save_report") as save, \
                patch("sys.stdout", new=io.StringIO()):
            run_multi(session, table)
            check(bench.call_args.kwargs["cases"][0].text == single_prompt,
                  "both benchmark paths send byte-identical mixed/repetitive prompts")
            check(bench.call_args.kwargs["cache_prompt"] is True
                  and bench.call_args.kwargs["prefill_first"],
                  "matched concurrency prepares all sessions before timing decoding")
            report["results"]["c1"]["samples"][0]["completion_tokens"] = 127
            save.reset_mock()
            try:
                run_multi(session, table)
            except RuntimeError as failure:
                check("incomplete generated output" in str(failure),
                      "short generations cannot become throughput results")
            else:
                raise AssertionError("incomplete benchmark output must fail")
            check(not save.called, "invalid measurements are not published")
            table.spec["modes"] = ["mtp"]
            with redirect_stdout(io.StringIO()):
                seed_report(config, table, "gufo", "ar", {"c1": {"cases": {
                    f"synthetic_{task}_pp2048": {"completionHashes": ["a" * 64]}
                }}})
            report["results"]["c1"]["samples"][0]["completion_tokens"] = 128
            report["results"]["c1"]["completionExactness"] = {"exactRate": 0.0}
            try:
                run_multi(session, table)
            except RuntimeError as failure:
                check("differs from its isolated AR reference" in str(failure),
                      "a target-output mismatch is a failed benchmark")
            else:
                raise AssertionError("wrong speculative output must fail")
            check(not save.called, "quality failures cannot become speed results")
            store.clear(config, table, "gufo", "ar")
            table.spec["modes"] = ["ar"]

# A reference without qualified stage timings fails before loading the model.
config = load_config(ROOT, "qwen3.8-flash-next")
config.files = {"gguf": {"default": Path("target.gguf")}}
session = Session(
    config, "reference", gufo_binary=Path("gufo"), reference_binary="llama-server",
    source={"revision": "a" * 40, "dirty": False}, fingerprint={},
    log_dir=Path("/tmp"), document="", todo_only=False,
)
session.server = MagicMock()
config.data["reference"]["stage_timings"] = False
try:
    run_table(session, config.table("single-ar"))
except RuntimeError as failure:
    check("stage timings" in str(failure), "missing reference metrics fail explicitly")
else:
    raise AssertionError("missing reference stage timing must not become a benchmark")
check(not session.server.called, "unsupported timing fails before model loading")

# An AR-only benchmark must not require the optional MTP build on PATH.
config = load_config(ROOT, "qwen3.8-flash-next")
config.files = {"gguf": {"default": Path("target.gguf")}}
session = Session(
    config, "reference", gufo_binary=Path("gufo"), reference_binary="llama-server",
    source={"revision": "a" * 40, "dirty": False}, fingerprint={},
    log_dir=Path("/tmp"), document="", todo_only=False,
)
with patch("gufo.model_bench.llm.shutil.which", return_value="/bin/llama-server") as which, \
        patch.object(session, "reference_version"):
    session.server(config.table("single-ar"), mode="ar", context=4096, sessions=1, tag="test")
    which.assert_called_once_with("llama-server")

paired = Session(
    config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server",
    source={"revision": "a" * 40, "dirty": False}, fingerprint={},
    log_dir=Path("/tmp"), document="", todo_only=False, pair=pair_args,
)
pair_server = paired.server(config.table("single-ar"), mode="ar", context=4096, sessions=1, tag="test")
rank0, rank1 = pair_args.args(0), pair_args.args(1)
check(isinstance(pair_server, PairServer)
      and pair_server.command[-len(rank0):] == rank0 and pair_server.peer_command[-len(rank1):] == rank1
      and pair_server.command[:-len(rank0)] == pair_server.peer_command[:-len(rank1)],
      "both ranks run the same command with their rank's options")
check(f"--port {pair_server.port} " in " ".join(pair_server.command) + " "
      and pair_server.base_url.endswith(f":{pair_server.port}"),
      "a pair is polled on the port its rank 0 serves")
check(paired.artifact_target == "gufo-tp2" and paired.spec_value({"context": 1, "tp2_context": 2}, "context") == 2
      and paired.spec_value({"context": 1}, "context") == 1,
      "a pair stores its own artifacts and uses its own depths and context")
with patch.object(paired, "server") as pair_launch, patch("gufo.model_bench.llm.drop_file_cache"), \
        patch.object(config, "require_files"), patch("sys.stdout", new=io.StringIO()):
    for table_id in ("loading", "memory"):
        run_table(paired, config.table(table_id))
    pair_launch.assert_not_called()
try:
    Session(config, "reference", gufo_binary=Path("gufo"), reference_binary="llama-server",
            source={}, fingerprint={}, log_dir=Path("/tmp"), document="", todo_only=False, pair=pair_args)
except ValueError:
    pass
else:
    raise AssertionError("a pair runs Gufo only")

import hashlib
plain = serving_bench._completion_sha256([], ["Hel", "lo"])
check(plain == hashlib.sha256(b"Hello").hexdigest(),
      "a completion without reasoning keeps its plain content hash")
thought = serving_bench._completion_sha256(["think"], [])
check(thought != hashlib.sha256(b"").hexdigest()
      and thought != serving_bench._completion_sha256(["other"], []),
      "streamed reasoning is part of the hash, so thought-only completions differ")

print("Serving benchmark harness tests passed.")
