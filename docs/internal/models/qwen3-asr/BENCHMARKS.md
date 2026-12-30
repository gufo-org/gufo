# Qwen3-ASR benchmarks

**The GPU rows for Strix Halo are the Gorgon Halo values, copied.** They were
measured on Gorgon Halo only (Ryzen AI Max+ PRO 495, Radeon 8065S, about
187 GiB of unified memory, Linux 7.3.9, ROCm 10.1, `performance` power profile)
on December 30, 2026, with the Nix release build of main `a925c950`, BF16, over
HTTP with `tools/bench/bench-model.py qwen3-asr`
(see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)). The
next Strix Halo run replaces them. The [NPU](#npu) table is measured on Strix
Halo.

The last Strix Halo run (December 24, 2026, Windows 11, `70474eaf`) took 205 ms
instead of 193 ms for the 10 s clip and 795 instead of 779 ms for eight at once,
with the first text after 49 ms in both. It was ready after 2.2 s instead of
2.4 s and held 7.1 GiB instead of 7.0 GiB. The hosts, operating systems and
versions all differ, so this is no measurement of the platforms alone.

The same run wrote the [live-caption sample](samples/samples.json). RTF =
request time / input duration, lower is better; real-time speed is its
inverse.

The decoder excludes the audio tower's weights, saving **606 MiB** of device
storage; the complete transcript still passes.

On one Windows machine (Strix Halo, December 24, 2026), medians of repeated
requests before and after [drafting and the decode program](EXPERIMENTS.md). First text is that of a
streamed request; every transcript is the same as before:

| Request | First text before | First text after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: |
| 10 s clip | 154 ms | 50 ms | 585 ms | 203 ms |
| Short sentence | 135 ms | 30 ms | 294 ms | 84 ms |
| 40 s clip | 572 ms | 129 ms | 2.57 s | 0.72 s |
| 310 s recording | 5.05 s | 0.30 s | 9.78 s | 3.61 s |
| 4 different clips at once | 542 ms | 128 ms | 2.22 s | 0.58 s |
| 8 different clips at once | 1,176 ms | 242 ms | 3.46 s | 1.31 s |
| Speech in loud noise | | | 653 ms | 288 ms |
| Short sentence, 0.5 s after a 310 s recording | | | 4.76 s | 0.29 s |

The faster server holds more: 7.1 instead of 6.0 GiB at its peak, for the
decoder's lossless 12-bit copy and the 3-bit copy that drafts. With its files
out of the page cache it is ready after 2.3 instead of 1.7 s (three launches of
each build, alternated).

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
| 10.00 | 192.85 | 0.0193 | 51.9 | 49.20 | 13.35 | 178.43 |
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
burst's wall time. GTT is the GPU memory in use over that of the warm server, at
its peak and after the burst.

<!-- bench:multi-request -->
| Concurrent requests | Median request (ms) | First text (ms) | Real-time speed per request (x) | Real-time speed (x) | Extra GTT peak (MiB) | Extra GTT idle (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 193.04 | 49.03 | 51.8 | 51.6 | 66 | 60 |
| 2 | 282.11 | 90.09 | 35.4 | 66.9 | 122 | 60 |
| 4 | 469.06 | 169.26 | 21.3 | 80.0 | 234 | 60 |
| 8 | 779.44 | 300.72 | 12.8 | 95.6 | 458 | 60 |
<!-- /bench -->

Up to eight pieces decode together in batched steps, also those of one long
recording; each admitted piece is prefilled alone, because a shared prefill
changes the GEMM shapes and with them the rounding (see
[experiments](EXPERIMENTS.md)). Extra slots grow their FP32 KV cache with the
piece, up to 224 MiB each at `--context 1024`, and free it when the worker is
idle.

`gufo transcribe --live` on the 10 s clip in 100 ms pieces (three runs): the
slowest piece adds 92-95 ms (411-457 ms before), `Finish` takes 86 ms (164-167 ms
before), and the text equals the offline transcript. Pieces of a long stream end
where `SplitAudio` cuts a file. The final pass verifies the last hypothesis as
drafts with a transformer prefill GEMM (and batched decode GEMV for `lm_head`), so
a near tie can still resolve differently than offline decoding (seen with a forced
German translation of the English test clip). The NPU batches requests the same way.

## Loading and memory

Loading is HTTP readiness of `gufo serve asr` with the model's files dropped
from the page cache. Memory is the peak device memory in use, less that in use
before the server started, every 100 ms over three requests of the clip.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| 1.7B BF16 | 2.43 |
<!-- /bench -->

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 10 s clip | 7.03 |
<!-- /bench -->

## Gorgon Halo

The measured values that the tables above copy (Radeon 8065S).

### Single request

<!-- bench:single-request@gorgon-halo -->
| Audio length (s) | Median request (ms) | Real-time factor (x) | Real-time speed (x) | First text (ms) | Audio encoder (ms) | Text prefill and generation (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10.00 | 192.85 | 0.0193 | 51.9 | 49.20 | 13.35 | 178.43 |
<!-- /bench -->

### Concurrent requests

<!-- bench:multi-request@gorgon-halo -->
| Concurrent requests | Median request (ms) | First text (ms) | Real-time speed per request (x) | Real-time speed (x) | Extra GTT peak (MiB) | Extra GTT idle (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 193.04 | 49.03 | 51.8 | 51.6 | 66 | 60 |
| 2 | 282.11 | 90.09 | 35.4 | 66.9 | 122 | 60 |
| 4 | 469.06 | 169.26 | 21.3 | 80.0 | 234 | 60 |
| 8 | 779.44 | 300.72 | 12.8 | 95.6 | 458 | 60 |
<!-- /bench -->

### Loading and memory

<!-- bench:loading@gorgon-halo -->
| Variant | Ready (s) |
| --- | ---: |
| 1.7B BF16 | 2.43 |
<!-- /bench -->

<!-- bench:memory@gorgon-halo -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 10 s clip | 7.03 |
<!-- /bench -->

## Reproduction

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

Measured on December 25, 2026 with `gufo serve asr --npu`
(`HIP_VISIBLE_DEVICES=-1`) against the GPU on the same build, on Linux, with
`tests/functional/fixtures/audio/clear-english-voice.wav` (10 s) and four
copies of it. The transcripts are the same.

<!-- bench:devices -->
| Workload | GPU Total (ms) | NPU Total (ms) | NPU / GPU |
| --- | ---: | ---: | ---: |
| 10 s clip, first text | 58 | 83 | 70% |
| 10 s clip, total | 213 | 309 | 69% |
| 40 s clip, total | 751 | 1,214 | 62% |
| 8 clips of 10 s at once, total | 857 | 947 | 90% |
<!-- /bench -->

The version before, on the same day and machine, took 1,264 ms for the 10 s
clip (first text after 332 ms), 5,002 ms for 40 s and 10,111 ms for eight clips
at once. Its server held up to 12.7 GiB, this one 9.3 GiB. The CPU works more:
1.6 instead of 0.6 CPU seconds for the 10 s clip.

| 500 LibriSpeech test-clean utterances, 4 at once | Word errors of 9,485 | Same transcript as the GPU | Time |
| --- | ---: | ---: | ---: |
| GPU | 163 (1.72%) | - | 52 s |
| NPU | 164 (1.73%) | 459 | 77 s |
| NPU before | 164 (1.73%) | 464 | 599 s |

A request's convolutions run on the CPU (7 ms for 10 s of audio), the encoder's
layers and the prompt in one NPU dispatch each, and a decode pass takes 30 ms
for up to 8 tokens, which the CPU drafts beside it. See
[the NPU notes](../../npu.md). Without AVX-512 (Windows) the front end is
slower and drafts run on the NPU: with those paths off, the 10 s clip took
667 ms, its first text 186 ms.
