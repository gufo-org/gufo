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

| Metric | Result |
| --- | ---: |
| Median request | 985.67 ms |
| RTF | 0.0655 |
| Audio seconds per wall second | 15.27 |
| Audio encoder | 33.25 ms |
| Text prefill and generation | 944.25 ms |

Stage medians are measured separately; do not sum them into another headline.
Native convolutions remove MIOpen and improve the encoder by 8.2% in the matched
control. Complete-request latency remains about 0.99 s because text generation
dominates; no substantial whole-model gain is claimed.
See [quality](QUALITY.md) and the
[measurement record](artifacts/native-convolution.json).

## Concurrent HTTP and live transcription

Matched alternating `release` measurements on `gfx1151` (`Qwen3-ASR-1.7B`, BF16,
10 s `clear-english-voice.wav`, `--context 1024`, `max_tokens = 512`):

| C | Wall time | Aggregate speed | Speedup vs serialized | Extra GTT peak / idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 608.0 ms | 16.45x RT | 1.00x | +0 MiB / +0 MiB |
| 2 | 722.6 ms | 27.68x RT | 1.66x | +58 MiB / +2 MiB |
| 4 | 885.4 ms | 45.18x RT | 2.76x | +180 MiB / +8 MiB |
| 8 | 1,462.8 ms | 54.69x RT | 3.38x | +520 MiB / +14 MiB |

GPU execution uses continuous batching across up to 8 concurrent slots with
packed multi-slot WMMA prefill and zero-spill batched decode GEMV (`B = 1..8`,
bit-identical greedy tokens to `C = 1`). Extra slots start compact from prompt
length, copy-grow on demand during decode, and release their KV and staging
buffers when the worker returns to idle. Long single-user recordings self-batch
up to 8 chunks concurrently (`100 s`: `1,673.2 ms`, `59.8x RT`, `2.12x`;
`200 s`: `3,094.8 ms`, `64.6x RT`, `2.28x`).

Native `LiveTranscription` (`gufo transcribe --live` and `/v1/realtime`) uses
LocalAgreement-2 append-only deltas with single-pass prefix verification; on the
10 s clip fed in 100 ms pieces, `Finish()` completes in `157.5 ms` with exact
character-for-character parity to offline transcription. NPU execution remains
serialized.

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
Long-form corpus accuracy and current concurrent throughput remain **TODO**.

## NPU

Measured on November 13, 2026 with `gufo transcribe --npu`
(`HIP_VISIBLE_DEVICES=-1`) against the GPU on the same build. The transcript
of `tests/functional/fixtures/audio/clear-english-voice.wav` (10 s) and of a
40 s clip made of four copies match the GPU exactly.

| Case | GPU | NPU | NPU / GPU |
| --- | ---: | ---: | ---: |
| 10 s clip, total | 586 ms | 1,270 ms | 46% |
| 40 s clip, total | 2,447 ms | 4,748 ms | 52% |

On the 10 s clip the audio encoder takes 77 ms (matrix products on
`BfpGemm`), the 145-token prefill 165 ms and decoding 36.4 ms per token on the
fused one-dispatch Qwen3 decoder (`src/families/qwen/npu/kernels/qwen3dec`), near the
NPU's DRAM ceiling for 1.83 GB of Q8_0 weights per token. See
[the NPU notes](../../npu.md).
