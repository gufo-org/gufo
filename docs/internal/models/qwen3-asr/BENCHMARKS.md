# Qwen3-ASR benchmarks

The single-request, concurrency, loading and memory tables are from
2026-12-19, Linux gfx1151 (Strix Halo), BF16, the Nix `release` build of main
`ad4b485e`, measured over HTTP with
`nix develop -c tools/bench/bench-model.py qwen3-asr`
(see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)).
The same run wrote the [live-caption sample](samples/samples.json). RTF =
request time / input duration, lower is better; real-time speed is its
inverse.

The decoder excludes the audio tower's weights, saving **606 MiB** of device
storage; the complete transcript still passes.

## Single request

The 10-second English recording `tests/functional/fixtures/audio/clear-english-voice.wav`,
language `en`, median of five warm requests after one warm-up. Median request
is the wall time of a JSON response; first text is a separate streamed request
(`stream=true`) to its first `transcript.text.delta`. Stage times come from the
response's `Server-Timing`; the encoder column is features plus audio encoder.
Model loading is excluded.

<!-- bench:single-request -->
| Audio length (s) | Median request (ms) | Real-time factor (x) | Real-time speed (x) | First text (ms) | Audio encoder (ms) | Text prefill and generation (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10.00 | 537.44 | 0.0537 | 18.6 | 103.91 | 28.11 | 507.36 |
<!-- /bench -->

Stage medians are measured separately; do not sum them into another headline.
Text generation dominates the request. Native convolutions remove MIOpen and
improved the encoder by 8.2% in the matched control of 2026-09-21; no
substantial whole-model gain is claimed.
See [quality](QUALITY.md) and the
[measurement record](artifacts/native-convolution.json).

## Concurrent HTTP and live transcription

`gufo serve asr` at its defaults (`--context 1024`, 256 tokens per piece) with
the same clip, C identical streamed requests per burst: one warm-up burst and
three timed bursts per C, medians over every request. First text is each
request's first `transcript.text.delta`; real-time speed per request is the
clip's length over the median request, and together it is C clips over the
burst's wall time. GTT is the device's `mem_info_gtt_used` over the warm
server.

<!-- bench:multi-request -->
| Concurrent requests | Median request (ms) | First text (ms) | Real-time speed per request (x) | Real-time speed (x) | Extra GTT peak (MiB) | Extra GTT idle (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 538.56 | 104.94 | 18.6 | 18.5 | 72 | 72 |
| 2 | 643.94 | 156.25 | 15.5 | 31.0 | 130 | 74 |
| 4 | 844.62 | 259.80 | 11.8 | 47.3 | 246 | 74 |
| 8 | 1,470.58 | 448.02 | 6.8 | 54.2 | 472 | 74 |
<!-- /bench -->

When batching landed (2026-12-08, PR #1812 against main `3f661654`, JSON
requests), main took 589, 1,172, 2,331 and 4,651 ms at C = 1, 2, 4 and 8, and
the PR was 1.00x, 1.68x, 2.60x and 2.98x as fast. Every transcript equals main's.
Up to eight pieces decode together in batched
GEMV steps; each admitted piece is prefilled alone, because a shared prefill
changes the GEMM shapes and with them the rounding (see
[experiments](EXPERIMENTS.md)). Extra slots grow their FP32 KV cache with the
piece, up to 224 MiB each at `--context 1024`, and free it when the worker is
idle: eight concurrent 200 s uploads peak at +1,574 MiB and return to +0 MiB,
107.9 s on main and 40.7 s on the PR (2.65x).

One long recording batches its own pieces (`gufo transcribe`, defaults, one
warmup and three runs, two legs): 100 s in 2 pieces takes 6.78-6.97 s on main
and 4.11-4.32 s on the PR; 200 s in 4 pieces takes 13.5-14.1 s and 5.47-5.54 s.
The text equals main's.

`gufo transcribe --live` on the 10 s clip in 100 ms pieces (three runs): the
slowest piece adds 235-237 ms, `Finish` takes 153-154 ms, and the text equals
the offline transcript. Pieces of a long stream end where `SplitAudio` cuts a
file. The final pass verifies the last hypothesis as drafts with a transformer prefill
GEMM (and batched decode GEMV for `lm_head`), so a near tie can still resolve
differently than offline decoding (seen with a forced German translation of the
English test clip). NPU execution remains serialized.

## Loading and memory

Loading is HTTP readiness of `gufo serve asr` with the model's files dropped
from the page cache. Memory is the peak device-global HIP memory in use
(`hipMemGetInfo` total minus free, every 100 ms) over three requests of the
clip, minus the use before the server started.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| 1.7B BF16 | 1.28 |
<!-- /bench -->

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 10 s clip | 5.12 |
<!-- /bench -->

## Profile and reproduction

The final warm request in the separate profile has 13,253 dispatches,
1,275.19 ms of GPU work and a 1,308.67 ms kernel span: **97.4% GPU-busy**.
It contains three native convolution launches; no im2col tensor or MIOpen
launch loop remains. Text and library projections dominate. Profiling overhead
is excluded from the timing table; the measured unprofiled request is 985.67 ms.

```sh
nix build
nix develop -c python3 src/models/qwen3_asr/tools/benchmark.py \
  --model "$MODEL" --audio speech.wav --warmup 1 --repeat 3
```

The benchmark uses the CLI's decoded sample count and supports float WAV.
Record fixture/model/binary identities. Profile separately with
`tools/prof/prof.py --stages qwen-asr`; raw traces stay outside Git.
Long-form corpus accuracy remains **TODO**.

## NPU

Measured on November 13, 2026 with `gufo transcribe --npu`
(`HIP_VISIBLE_DEVICES=-1`) against the GPU on the same build. The transcript
of `tests/functional/fixtures/audio/clear-english-voice.wav` (10 s) and of a
40 s clip made of four copies match the GPU exactly.

<!-- bench:devices -->
| Workload | GPU Total (ms) | NPU Total (ms) | NPU / GPU |
| --- | ---: | ---: | ---: |
| 10 s clip, total | 586 | 1,270 | 46% |
| 40 s clip, total | 2,447 | 4,748 | 52% |
<!-- /bench -->

On the 10 s clip the audio encoder takes 77 ms (matrix products on
`BfpGemm`), the 145-token prefill 165 ms and decoding 36.4 ms per token on the
fused one-dispatch Qwen3 decoder (`src/families/qwen/npu/kernels/qwen3dec`), near the
NPU's DRAM ceiling for 1.83 GB of Q8_0 weights per token. See
[the NPU notes](../../npu.md).
