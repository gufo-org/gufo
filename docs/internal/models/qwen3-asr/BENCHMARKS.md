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

2026-12-08, Linux gfx1151, ROCm 10.1, BF16 `release` builds of main `3f661654`
and PR #1812 after review, one toolchain. `gufo serve asr` at its defaults
(`--context 1024`, 256 tokens per piece) with the 10 s
`clear-english-voice.wav`, C identical requests per burst. One warmup, three
bursts per C, two alternating legs per binary; medians, both legs agreed within
1%. GTT is the device's `mem_info_gtt_used` over the warm server.

| C | main | PR | Speedup | Extra GTT peak / idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 589 ms | 590 ms | 1.00x | +0 / +0 MiB |
| 2 | 1,172 ms | 696 ms | 1.68x | +58 / +2 MiB |
| 4 | 2,331 ms | 896 ms | 2.60x | +174 / +2 MiB |
| 8 | 4,651 ms | 1,558 ms | 2.98x | +400 / +2 MiB |

Every transcript equals main's. Up to eight pieces decode together in batched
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

| Case | GPU | NPU | NPU / GPU |
| --- | ---: | ---: | ---: |
| 10 s clip, total | 586 ms | 1,270 ms | 46% |
| 40 s clip, total | 2,447 ms | 4,748 ms | 52% |

On the 10 s clip the audio encoder takes 77 ms (matrix products on
`BfpGemm`), the 145-token prefill 165 ms and decoding 36.4 ms per token on the
fused one-dispatch Qwen3 decoder (`src/families/qwen/npu/kernels/qwen3dec`), near the
NPU's DRAM ceiling for 1.83 GB of Q8_0 weights per token. See
[the NPU notes](../../npu.md).

## GPU text-decoder quantization

2026-12-10, Linux gfx1151, ROCm 10.1, `release` build (`cmake --preset release`).
All modes load the same BF16 safetensors checkpoint; quantized modes quantize
the 28 text-decoder layers and `lm_head` on-device into 16-byte-aligned
split-scale `Q8_0` or `Q4_1` (group size 32), copy `embed_tokens`, and free the
BF16 `weight_regions`. Prefill runs directly from quantized weights through a
fused RDNA 3.5 `v_wmma_f32_16x16x16_bf16` kernel (with paired `gate+up+SwiGLU`
for MLP), avoiding BF16 scratch dequantization and keeping prefill, `--live`
prefix verification, and decode on identical quantized weights.

### Single request and memory (`clear-english-voice.wav`, 10 s)

Warm `gufo serve asr` single-request medians (148 prompt tokens, 26–27
generated tokens) and warm idle `mem_info_gtt_used` delta.

| `--quant` | Median total | Speedup | `--live` slowest / finish | Resident GTT | GTT saved | Fixture text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16` (default) | 599.7 ms | 1.00x | 228.5 / 164.5 ms | +5,245 MiB | 0 MiB | exact (`Extract.`) |
| `q8_0` | 416.8 ms | 1.44x | 177.3 / 121.1 ms | +3,707 MiB | -1,538 MiB | exact (`Extract.`) |
| `q4_q8` | 293.6 ms | 2.04x | 216.8 / 106.0 ms | +3,119 MiB | -2,126 MiB | `Extracted.` |
| `q4_1` | 268.0 ms | 2.24x | 172.4 / 109.2 ms | +2,989 MiB | -2,256 MiB | `Extracted.` |

Fused WMMA prefill cuts `q4_1` text prefill matmul + SwiGLU GPU time on the
10 s clip from 74.5 ms (dequant + `hipBLASLt` + SwiGLU) down to 29.8 ms
(**2.50x** faster prefill, `rocprofv3`), drops `--live` `Finish` latency from
164.5 ms to **109.2 ms**, and removes the 25.1 MiB prefill scratch allocation.
On longer speech (18.8 s telephony clip, 262 prompt tokens, 86–87 generated
tokens), `q4_1` runs **2.34x** faster than `bf16` (1,804.6 ms -> 772.2 ms), and
a 3.5 s clip drops from 252.6 ms to **106.6 ms** (2.37x). Across the 8-clip
telephony set, `q8_0` matches `bf16` with 0 extra word errors and `q4_1` adds 2
word diffs across 274 reference words.

### Concurrent HTTP bursts (`clear-english-voice.wav`, 10 s)

`gufo serve asr` at defaults (`--context 1024`), one warmup and three timed
bursts per C (medians). Every concurrent slot `C=1..8` returned text identical
to `C=1` in all four modes, and extra KV GTT stayed identical (`+0 / +58 /
+174 / +400 MiB`). `gufo transcribe --live` matched offline text in all modes.

| C | `bf16` | `q8_0` | `q4_q8` | `q4_1` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 599.7 ms | 416.8 ms | 293.6 ms | 268.0 ms |
| 2 | 714.4 ms | 545.4 ms | 391.5 ms | 378.8 ms |
| 4 | 914.1 ms | 733.7 ms | 614.6 ms | 607.5 ms |
| 8 | 1,491.2 ms | 1,154.4 ms | 1,168.1 ms | 1,170.7 ms |

With fused WMMA prefill replacing per-layer scratch dequantization, quantized
modes now beat `bf16` across the entire `C=1..8` concurrency sweep (**1.27x–
1.29x** faster even at `C=8`) while retaining the 1.50–2.20 GiB resident GTT
savings.
