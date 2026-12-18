# Qwen3-ASR benchmarks

2026-09-21, Linux gfx1151, BF16, Nix production binary `ce73ab914d06`
(SHA-256 prefix). Resident model; one warmup and three timed requests.
RTF = request time / input duration, lower is better.

Warm-file-cache CLI model setup: **0.37 s**. Cold HTTP readiness after dependency
removal: **TODO**. The decoder excludes the audio tower's weights, saving
**606 MiB** of device storage; the complete 49-token transcript still passes.

## Single request

15.05125-second English recording, 49 greedy output tokens matching the official
reference. Timings include audio decoding, features, encoder and text generation;
model loading is excluded.

<!-- bench:single-request -->
| Audio length (s) | Median request (ms) | Real-time factor (x) | Real-time speed (x) | Audio encoder (ms) | Text prefill and generation (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15.05 | 985.67 | 0.0655 | 15.27 | 33.25 | 944.25 |
<!-- /bench -->

Stage medians are measured separately; do not sum them into another headline.
Native convolutions remove MIOpen and improve the encoder by 8.2% in the matched
control. Complete-request latency remains about 0.99 s because text generation
dominates; no substantial whole-model gain is claimed.
See [quality](QUALITY.md) and the
[measurement record](artifacts/native-convolution.json).

## Concurrent HTTP and live transcription

2026-12-08, Linux gfx1151, ROCm 10.1, BF16 `release` builds of main `3f661654`
and PR #1812 after review, one toolchain. `gufo serve asr` at its defaults
(`--context 1024`, 256 tokens per piece) with the 10 s
`clear-english-voice.wav`, C identical requests per burst. One warmup, three
bursts per C, two alternating legs per binary; medians, both legs agreed within
1%. GTT is the device's `mem_info_gtt_used` over the warm server.

<!-- bench:multi-request -->
| Concurrent requests | Median request (ms) | Extra GTT peak (MiB) | Extra GTT idle (MiB) |
| ---: | ---: | ---: | ---: |
| 1 | 590 | 0 | 0 |
| 2 | 696 | 58 | 2 |
| 4 | 896 | 174 | 2 |
| 8 | 1,558 | 400 | 2 |
<!-- /bench -->

Main `3f661654` took 589, 1,172, 2,331 and 4,651 ms at C = 1, 2, 4 and 8: the
PR is 1.00x, 1.68x, 2.60x and 2.98x as fast. Every transcript equals main's.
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
