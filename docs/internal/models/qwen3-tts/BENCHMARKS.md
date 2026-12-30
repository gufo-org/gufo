# Qwen3-TTS benchmarks

**The GPU rows of CustomVoice and Base for Strix Halo are the Gorgon Halo values,
copied.** They were measured on Gorgon Halo only (Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory, Linux 7.3.9, ROCm 10.1, `performance`
power profile) on December 30, 2026, with the Nix release build of main
`a925c950`, BF16, over HTTP with `tools/bench/bench-model.py qwen3-tts`
(see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)), which
also wrote their [speech samples](samples/samples.json). The next Strix Halo run
replaces them.

Measured on Strix Halo are the [NPU](#npu) table and the VoiceDesign rows and
sample, which weren't measured again: they are from December 24, 2026
(`70474eaf`, Windows 11). In that run, CustomVoice and Base took 8 to 18% longer
per request than in the copied rows, and Base held 7.9 GiB instead of 7.7 GiB.
The hosts, operating systems and versions all differ, so this is no measurement
of the platforms alone.

The same [37-word paragraph](QUALITY.md) is used for all three variants:
seed 42, automatic language, talker T 0.7 / top-k 20 / top-p 0.85,
predictor T 0.8 / top-k 30 / top-p 0.9. Base clones the 10-second
`tests/functional/fixtures/audio/clear-english-voice.wav` with its transcript
(`--voice narrator=... --voice-text narrator=...`).

On one Windows machine (Strix Halo, December 24, 2026), CustomVoice unless noted, medians of repeated seeded
requests before and after the
[decode, predictor and prompt programs](EXPERIMENTS.md).
First audio is the first PCM bytes of a streamed request; every waveform is the
same as before:

| Request | First audio before | First audio after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: |
| 3.5 s of audio | 53 ms | 17 ms | 1.30 s | 0.91 s |
| 39.7 s of audio | 58 ms | 18 ms | 15.3 s | 10.3 s |
| New text of a sentence or two | 132 ms | 40 ms | 0.56 s | 0.36 s |
| 4 new texts at once | 416 ms | 160 ms | 1.05 s | 0.58 s |
| 8 new texts at once | 782 ms | 275 ms | 1.74 s | 0.87 s |
| 8 long texts at once, 102 s of audio | 490 ms | 110 ms | 20.2 s | 11.8 s |
| Short text while 3 others are spoken | 128 ms | 34 ms | 1.25 s | 0.75 s |
| Base, new text with a cloned voice | 195 ms | 44 ms | 0.63 s | 0.36 s |
| Base, first use of a 26 s reference | 1,715 ms | 337 ms | | |

A listener who plays from the first bytes on never waits for the next ones,
whatever else arrives. Longest wait of a stream before and after:

| Meanwhile | Before | After |
| --- | ---: | ---: |
| A request with a 2,300-token prompt | 2.43 s | 0 |
| 8 new texts at once | 0.14 s | 0 |
| 8 new texts, one every 120 ms | 0.60 s | 0 |

The lossless 12-bit copies of the talker and the predictor take memory that
smaller buffers give back in part: at its peak the server holds 7.1 instead of
7.7 GiB with CustomVoice and 7.9 instead of 7.4 GiB with Base. With its files out
of the page cache it is ready after 1.9 instead of 1.8 s, and 2.3 instead of 2.1 s
with Base (three launches of each build, alternated).

## Loading

HTTP readiness of `gufo serve tts` at its defaults (`--context 4096`) with the
model's files dropped from the page cache, median of three launches:

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| VoiceDesign | 1.79 |
| CustomVoice | 1.72 |
| Base ICL | 2.42 |
<!-- /bench -->

Component-only uploads exclude **215 MiB** of unused speech-encoder weights
from CustomVoice/VoiceDesign and **238 MiB** including Base's separately
loaded speaker encoder.

## Single request

64 codec frames = 5.12 seconds of audio. Buffered latency is the median of three
requests after one warmup.
RTF = request time / generated audio duration, lower is better.

<!-- bench:single-request -->
| Variant | Total (s) | Real-time factor (x) |
| --- | ---: | ---: |
| VoiceDesign | 1.303 | 0.254 |
| CustomVoice | 1.169 | 0.228 |
| Base ICL | 1.175 | 0.229 |
<!-- /bench -->

Streamed PCM, first audio and the complete request:

<!-- bench:streaming -->
| Variant | First audio (s) | Total (s) |
| --- | ---: | ---: |
| VoiceDesign | 0.016 | 1.313 |
| CustomVoice | 0.015 | 1.196 |
| Base ICL | 0.015 | 1.201 |
<!-- /bench -->

All three variants return identical buffered/streamed PCM and repeat their
seeded waveforms exactly. The repeated requests of these tables find their prompt
in the cache of the talker, and Base the features and the waveform state of its
reference; a new text starts after about 40 ms (first table).

Streamed chunks contain 1, 1, 2, 3, 4, 6, 9 and 14 codec frames of 80 ms, then
16. This changes delivery latency, not generated audio.
Natural-EOS duration and intelligibility are reported in
[quality](QUALITY.md), separately from fixed-work speed checks.

## Transports and concurrency

CustomVoice, 64 frames, medians of repeated loopback requests per transport after
a warmup; WebSocket uses TCP_NODELAY:

<!-- bench:transports -->
| Transport | First audio (s) | Total (s) |
| --- | ---: | ---: |
| PCM HTTP | 0.014 | 1.196 |
| SSE | 0.014 | 1.195 |
| WebSocket | 0.015 | 1.202 |
<!-- /bench -->

WAV, PCM and SSE return identical PCM bytes. Those of WebSocket differ at its
default `split_granularity`, `none`, where the talker gets the text as it arrives.

<!-- bench:multi-request -->
| Concurrent requests | CustomVoice Total (s) | CustomVoice Real-time speed (x) | Base ICL Total (s) | Base ICL Real-time speed (x) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.171 | 4.37 | 1.176 | 4.35 |
| 2 | 1.213 | 8.29 | 1.223 | 8.22 |
| 4 | 1.321 | 14.76 | 1.339 | 14.56 |
| 8 | 1.580 | 23.38 | 1.629 | 22.69 |
<!-- /bench -->

Buffered WAV, three timed bursts after one warm-up. Wall time is per 64-frame request; speed is the group's summed
real-time speed.

GPU execution uses frame-level continuous batching across up to 8 concurrent
slots (talker + code predictor share one BF16 weight pass per step while keeping
per-slot KV, sampling, RNG, and streaming decoder history strictly isolated and
byte-identical to `C = 1`). Extra slots (`1..7`) start compact from prompt
length, grow on demand via device-to-device copy during decode, and are freed
when the worker returns to idle. Queued requests beyond the 8 active slots remain
capped at 16 and cancellable immediately while queued. The NPU runs the same
batches.

Streamed concurrently over PCM HTTP, C identical 64-frame requests per burst
(one warm-up burst, three timed), medians over every request. First audio is
each request's first PCM bytes; real-time speed per request is the 5.12 s of
audio over the median request, together it is the burst's audio over its wall
time:

<!-- bench:concurrent-streaming -->
| Variant | Concurrent requests | First audio (s) | Total (s) | Real-time speed per request (x) | Real-time speed (x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CustomVoice | 1 | 0.014 | 1.195 | 4.28 | 4.28 |
| CustomVoice | 2 | 0.018 | 1.278 | 4.01 | 7.99 |
| CustomVoice | 4 | 0.023 | 1.450 | 3.53 | 13.85 |
| CustomVoice | 8 | 0.066 | 1.911 | 2.68 | 21.14 |
| Base ICL | 1 | 0.015 | 1.201 | 4.26 | 4.26 |
| Base ICL | 2 | 0.019 | 1.289 | 3.97 | 7.93 |
| Base ICL | 4 | 0.029 | 1.471 | 3.48 | 13.64 |
| Base ICL | 8 | 0.080 | 1.960 | 2.61 | 20.63 |
<!-- /bench -->

## Memory

Peak device memory in use, less that in use before the server started, every
100 ms over three 64-frame Base ICL requests. CustomVoice peaks at 7.0 GiB.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 64 frames | 7.71 |
<!-- /bench -->

## Gorgon Halo

The measured values that the tables above copy (Radeon 8065S).

### Loading

<!-- bench:loading@gorgon-halo -->
| Variant | Ready (s) |
| --- | ---: |
| CustomVoice | 1.72 |
| Base ICL | 2.42 |
<!-- /bench -->

### Single request, buffered WAV

<!-- bench:single-request@gorgon-halo -->
| Variant | Total (s) | Real-time factor (x) |
| --- | ---: | ---: |
| CustomVoice | 1.169 | 0.228 |
| Base ICL | 1.175 | 0.229 |
<!-- /bench -->

### Single request, streamed PCM

<!-- bench:streaming@gorgon-halo -->
| Variant | First audio (s) | Total (s) |
| --- | ---: | ---: |
| CustomVoice | 0.015 | 1.196 |
| Base ICL | 0.015 | 1.201 |
<!-- /bench -->

### Transports

<!-- bench:transports@gorgon-halo -->
| Transport | First audio (s) | Total (s) |
| --- | ---: | ---: |
| PCM HTTP | 0.014 | 1.196 |
| SSE | 0.014 | 1.195 |
| WebSocket | 0.015 | 1.202 |
<!-- /bench -->

### Concurrent requests, buffered WAV

<!-- bench:multi-request@gorgon-halo -->
| Concurrent requests | CustomVoice Total (s) | CustomVoice Real-time speed (x) | Base ICL Total (s) | Base ICL Real-time speed (x) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.171 | 4.37 | 1.176 | 4.35 |
| 2 | 1.213 | 8.29 | 1.223 | 8.22 |
| 4 | 1.321 | 14.76 | 1.339 | 14.56 |
| 8 | 1.580 | 23.38 | 1.629 | 22.69 |
<!-- /bench -->

### Concurrent requests, streamed PCM

<!-- bench:concurrent-streaming@gorgon-halo -->
| Variant | Concurrent requests | First audio (s) | Total (s) | Real-time speed per request (x) | Real-time speed (x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CustomVoice | 1 | 0.014 | 1.195 | 4.28 | 4.28 |
| CustomVoice | 2 | 0.018 | 1.278 | 4.01 | 7.99 |
| CustomVoice | 4 | 0.023 | 1.450 | 3.53 | 13.85 |
| CustomVoice | 8 | 0.066 | 1.911 | 2.68 | 21.14 |
| Base ICL | 1 | 0.015 | 1.201 | 4.26 | 4.26 |
| Base ICL | 2 | 0.019 | 1.289 | 3.97 | 7.93 |
| Base ICL | 4 | 0.029 | 1.471 | 3.48 | 13.64 |
| Base ICL | 8 | 0.080 | 1.960 | 2.61 | 20.63 |
<!-- /bench -->

### Memory

<!-- bench:memory@gorgon-halo -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 64 frames | 7.71 |
<!-- /bench -->

## Reproduction

Use the [server examples](../../../models/qwen3-tts.md) with the settings above. Record model and
binary identities, exact text/reference, output duration, wall time and RTF.
Warm the resident model once; run the profiler separately with
`tools/prof/prof.py` and `--stages qwen-tts`. Raw profiles and audio stay outside
Git. Retained and rejected optimizations are listed in
[experiments](EXPERIMENTS.md).

## NPU

Measured on December 25, 2026 with `gufo serve tts --npu`
(`HIP_VISIBLE_DEVICES=-1`), buffered WAV, against the GPU on the same build, on
Linux. `tests/functional/model_services.py tts --npu` passes for every variant,
and Qwen3-ASR hears 14 word errors in 886 words of four readings of 71 to 109 s,
as in those of the GPU, and 9 in 443 words of one of 186 s.

<!-- bench:devices -->
| Variant | GPU Real-time factor (x) | NPU Real-time factor (x) | NPU speed / GPU |
| --- | ---: | ---: | ---: |
| CustomVoice | 0.248 | 0.437 | 57% |
<!-- /bench -->

Streamed PCM, CustomVoice and voice cloning (Base), against the version before
on the same day and machine:

| `--npu` | Before | After |
| --- | ---: | ---: |
| Real-time speed, one request | 1.77x | 2.29x |
| Real-time speed, 4 different texts at once | 1.77x, one after the other | 3.50x |
| Real-time speed, 8 different texts at once | 1.77x, one after the other | 7.7x |
| First audio of a new text | 126 ms | 58 ms |
| First audio of a repeated text | 38 ms | 13 ms |
| First audio after a pause of 8 s | 249 ms | 43 ms |
| First audio of a new voice from a recording | 1,120 ms | 87 ms |
| CPU seconds per audio second, one request | 0.64 | 0.74 |
| Largest memory of the server | 11.4 GiB | 7.9 GiB |

A frame of 80 ms takes 28 ms in the talker, one NPU pass for up to 8 requests,
and 6 ms (one request) to 11 ms (eight) in the code predictor, on the CPU. The
CPU decodes the waveform beside the pass. Requests get the same samples alone
and together. With eight at once the last starts to sound after 0.3 s, and no
stream runs dry. See [the NPU notes](../../npu.md).

The encoders of a voice's recording moved to the CPU in the GPU's formats: their
codes now agree with the GPU's in 82% of the places (30 recordings) instead of
26% (304 recordings), and in the first codebook in 99.5% instead of 96.5%. Without AVX-512 (Windows) the predictor
uses AVX2 and the rest `BfpGemm`: with those paths off, speech was 1.6x real time.
