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
BF16 `weight_regions`. Prefill dequantizes one projection at a time into a
shared 25.1 MiB BF16 scratch buffer for `hipBLASLt` GEMM so prefill, `--live`
prefix verification, and decode read the same quantized weights.

### Single request and memory (`clear-english-voice.wav`, 10 s)

`gufo transcribe --warmup 1 --repeat 3 --format json` (148 prompt tokens, 26–27
generated tokens) and `gufo serve asr` warm idle `mem_info_gtt_used` delta.

| `--quant` | Median total | Text decoder | Speedup | Resident GTT | GTT saved | Fixture text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16` (default) | 599.8 ms | 567.7 ms | 1.00x | +5,245 MiB | 0 MiB | exact (`Extract.`) |
| `q8_0` | 444.3 ms | 412.9 ms | 1.35x | +3,731 MiB | -1,514 MiB | exact (`Extract.`) |
| `q4_q8` | 322.6 ms | 293.6 ms | 1.86x | +3,143 MiB | -2,102 MiB | `Extracted.` |
| `q4_1` | 314.5 ms | 283.3 ms | 1.91x | +3,013 MiB | -2,232 MiB | `Extracted.` |

On longer decode-dominated speech (18.8 s telephony clip, 262 prompt tokens,
86–87 generated tokens), `q4_1` runs **2.18x–2.23x** faster than `bf16` (e.g.
1,804.6 ms -> 821.0 ms; across an 8-clip real telephony set, total warm HTTP
time drops from 8,638.1 ms to 3,878.5 ms, with `q8_0` matching `bf16`
word-for-word at 0 extra word errors and `q4_1` adding 2 word diffs across 274
reference words). Warm-file-cache `load_ms` including on-device quantization is
0.47–0.52 s.

### Concurrent HTTP bursts and `--live` (`clear-english-voice.wav`, 10 s)

`gufo serve asr` at defaults (`--context 1024`), one warmup and three timed
bursts per C (medians). Every concurrent slot `C=1..8` returned text identical
to `C=1` in all four modes, and extra KV GTT stayed identical (`+0 / +58 /
+174 / +400 MiB`). `gufo transcribe --live` matched offline text in all modes
(`slowest_piece_ms`: 230.6 ms in `bf16`, 180.0 ms in `q8_0`, 193.1 ms in `q4_1`).

| C | `bf16` | `q8_0` | `q4_q8` | `q4_1` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 601.3 ms | 450.0 ms | 333.1 ms | 310.6 ms |
| 2 | 701.8 ms | 598.9 ms | 490.6 ms | 467.9 ms |
| 4 | 898.5 ms | 856.3 ms | 777.5 ms | 797.3 ms |
| 8 | 1,474.7 ms | 1,416.9 ms | 1,488.4 ms | 1,520.8 ms |

At `C=8` on a 27-token output, eight serial prefills (plus per-layer BF16
scratch dequantization for `hipBLASLt`) dominate over one 27-step batched decode,
so throughput converges near `bf16` while keeping the 1.48–2.18 GiB resident
GTT savings. For `C=1..4` and longer transcripts, quantized decode wins both
latency and memory.
