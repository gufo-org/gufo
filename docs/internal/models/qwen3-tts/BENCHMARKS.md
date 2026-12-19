# Qwen3-TTS benchmarks

CustomVoice and VoiceDesign rows: 2026-09-20, Linux gfx1151, BF16, Nix
production build `8e4ba46f9dd0` (binary SHA-256 prefix). Base ICL rows of the
loading, single-request, streaming, concurrent-streaming and memory tables:
2026-12-19, Linux gfx1151 (Strix Halo), the Nix `release` build of main
`ad4b485e`, over HTTP with
`nix develop -c tools/bench/bench-model.py qwen3-tts`
(see [benchmark methodology](../../benchmarks.md#model-benchmark-driver)),
which also wrote the [speech sample](samples/samples.json).
The same [37-word paragraph](QUALITY.md) is used for all three variants:
seed 42, automatic language, talker T 0.7 / top-k 20 / top-p 0.85,
predictor T 0.8 / top-k 30 / top-p 0.9. Base clones the 10-second
`tests/functional/fixtures/audio/clear-english-voice.wav` with its transcript
(`--voice narrator=... --voice-text narrator=...`).

## Loading

One cold-file-cache launch to HTTP readiness at context 4096 (CustomVoice and
VoiceDesign 2026-09-21):

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| CustomVoice | 1.59 |
| VoiceDesign | 1.48 |
| Base ICL | 2.03 |
<!-- /bench -->

Short seed-42 control, “Hello from Gufo.”: warm complete WAV latency is
**0.57 / 0.51 / 0.74 s** respectively. Base uses that same 1.36-second speech
as its reference; fresh-process and resident replay produce identical WAVs.
Base's first request takes **0.86 s** including lazy reference encoders,
versus **0.60 / 0.54 s** for CustomVoice/VoiceDesign.

Component-only uploads exclude **215 MiB** of unused speech-encoder weights
from CustomVoice/VoiceDesign and **238 MiB** including Base's separately
loaded speaker encoder.

## Single request

64 codec frames = 5.12 seconds of audio. Buffered latency is the median of three
requests after one warmup; PCM streaming is one separate check.
RTF = request time / generated audio duration, lower is better.

<!-- bench:single-request -->
| Variant | Total (s) | Real-time factor (x) |
| --- | ---: | ---: |
| CustomVoice | 2.018 | 0.394 |
| VoiceDesign | 2.024 | 0.395 |
| Base ICL | 1.974 | 0.386 |
<!-- /bench -->

Streamed PCM, first audio and the complete request:

<!-- bench:streaming -->
| Variant | First audio (s) | Total (s) |
| --- | ---: | ---: |
| CustomVoice | 0.201 | 2.059 |
| VoiceDesign | 0.201 | 2.065 |
| Base ICL | 0.088 | 1.991 |
<!-- /bench -->

All three variants return identical buffered/streamed PCM and repeat their
seeded waveforms exactly. Base's reference clip and transcript are cached. Encoder features and waveform-reference state are
cached; reference-code talker prefill remains part of each request.
Its latency is not directly comparable to text-only CustomVoice/VoiceDesign.

The first streamed chunk contains four codec frames (320 ms of audio);
subsequent chunks contain 16. This changes delivery latency, not generated audio.
Natural-EOS duration and intelligibility are reported in
[quality](QUALITY.md), separately from fixed-work speed checks.

## Transports and concurrency

One warmed loopback check per transport; WebSocket uses TCP_NODELAY:

<!-- bench:transports -->
| Transport | First audio (s) | Total (s) |
| --- | ---: | ---: |
| PCM HTTP | 0.199 | 2.053 |
| SSE | 0.201 | 2.051 |
| WebSocket | 0.199 | 2.048 |
<!-- /bench -->

WAV, PCM, SSE and WebSocket return identical PCM bytes.

<!-- bench:multi-request -->
| Concurrent requests | CustomVoice Total (s) | CustomVoice Real-time speed (x) | Base ICL Total (s) | Base ICL Real-time speed (x) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.968 | 2.60 | 2.069 | 2.48 |
| 2 | 2.337 | 4.38 | 2.570 | 3.99 |
| 4 | 2.978 | 6.88 | 3.372 | 6.07 |
| 8 | 4.553 | 9.00 | 5.274 | 7.77 |
<!-- /bench -->

Wall time is per 64-frame request; speed is the group's summed real-time speed.
With `--context 4096`, Base ICL takes 2.138 s at C = 1, 3.467 s at C = 4 and
5.379 s at C = 8. Extra GTT at `--context 4096`:

<!-- bench:gtt -->
| Concurrent requests | Extra GTT peak (MiB) | Extra GTT idle (MiB) |
| ---: | ---: | ---: |
| 1 | 0 | 0 |
| 2 | 56 | 0 |
| 4 | 168 | 0 |
| 8 | 392 | 0 |
<!-- /bench -->

GPU execution uses frame-level continuous batching across up to 8 concurrent
slots (talker + code predictor share one BF16 weight pass per step while keeping
per-slot KV, sampling, RNG, and streaming decoder history strictly isolated and
byte-identical to `C = 1`). Extra slots (`1..7`) start compact from prompt
length, grow on demand via device-to-device copy during decode, and are freed
when the worker returns to idle. At the HTTP default `max_new_tokens = 3000`
(`--context 4096`, Base ICL natural EOS ~19.7 s / 246 frames per request), a
`C = 8` burst peaks at **+840 MiB** GTT above `C = 1` idle and returns to
**+0 MiB** once idle. Queued requests beyond the 8 active slots remain capped
at 16 and cancellable immediately while queued. NPU execution remains
serialized.

Streamed concurrently over PCM HTTP, C identical 64-frame requests per burst
(one warm-up burst, three timed), medians over every request. First audio is
each request's first PCM bytes; real-time speed per request is the 5.12 s of
audio over the median request, together it is the burst's audio over its wall
time:

<!-- bench:concurrent-streaming -->
| Variant | Concurrent requests | First audio (s) | Total (s) | Real-time speed per request (x) | Real-time speed (x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base ICL | 1 | 0.088 | 1.994 | 2.57 | 2.57 |
| Base ICL | 2 | 0.114 | 2.307 | 2.22 | 4.41 |
| Base ICL | 4 | 0.180 | 2.885 | 1.77 | 6.96 |
| Base ICL | 8 | 0.306 | 4.293 | 1.19 | 9.34 |
<!-- /bench -->

## Memory

Peak device-global HIP memory in use (`hipMemGetInfo` total minus free, every
100 ms) over three 64-frame requests, minus the use before the server started:

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 64 frames | 6.52 |
<!-- /bench -->

## Profile and reproduction

Isolated warm 64-frame profiles exclude loading, warmup and idle server time:

| Variant | Dispatches | GPU work | GPU busy / kernel span | Projection share |
| --- | ---: | ---: | ---: | ---: |
| CustomVoice | 68,241 | 1.899 s | 90.5% | 76.6% |
| VoiceDesign | 68,054 | 1.915 s | 90.5% | 76.1% |
| Base ICL | 69,737 | 2.107 s | 90.9% | 69.3% |

Projection traffic remains the main bottleneck. Base additionally spends 16.7%
in library prefill/waveform operations and 5.7% in talker/predictor attention.
Profile overhead is excluded from the timing tables.

Use the [server examples](../../../models/qwen3-tts.md) with the settings above. Record model and
binary identities, exact text/reference, output duration, wall time and RTF.
Warm the resident model once; run the profiler separately with
`tools/prof/prof.py` and `--stages qwen-tts`. Raw profiles and audio stay outside
Git. Retained and rejected optimizations are listed in
[experiments](EXPERIMENTS.md).

## NPU

Measured on November 13, 2026 with `gufo serve tts --npu`
(`HIP_VISIBLE_DEVICES=-1`), buffered WAV, against the GPU on the same build.
Qwen3-ASR transcribes the NPU audio for CustomVoice and VoiceDesign word for
word as it does the GPU audio; `tests/functional/model_services.py tts --npu`
passes for every variant.

<!-- bench:devices -->
| Variant | GPU Real-time factor (x) | NPU Real-time factor (x) | NPU speed / GPU |
| --- | ---: | ---: | ---: |
| CustomVoice | 0.396 | 0.72 | 55% |
<!-- /bench -->

The talker decodes on the fused Qwen3 decoder (about 31 ms per 80 ms frame),
the code predictor on four CPU threads (`CpuPredictor`, about 10 ms), and the
prompt and the speech decoder's matrix products on `BfpGemm`. The predictor
moved there from the NPU (38 ms per frame) on December 8, 2026, measured with
the 1.7B Base model and a cloned voice, streamed PCM, six requests (two
English texts and one Korean, two seeds each) over three alternating rounds:

| `--npu` | Real time | First audio | CPU seconds per audio second |
| --- | ---: | ---: | ---: |
| Predictor on the NPU | 1.02x | 511 ms | 0.56 |
| Predictor on four CPU threads | 1.53x | 459 ms | 1.01 |

The four predictor threads spin while a frame's predictor runs (about 9 ms of
each 80 ms frame) and sleep between frames; that is the added CPU time. With
32 busy processes beside the server, the NPU predictor ran at 0.47x real time
and the CPU predictor at 0.58x, using 1.65 CPU seconds per audio second.
When the CPU predictor cannot start its threads, the talker logs why and
decodes the predictor on the NPU instead.
See [the NPU notes](../../npu.md).
