# Qwen3-TTS benchmarks

2026-09-20, Linux gfx1151, BF16, Nix production build
`8e4ba46f9dd0` (binary SHA-256 prefix). Resident models; ASR 1.7B loaded but idle.
The same [37-word paragraph](QUALITY.md) is used for all three variants:
seed 42, automatic language, talker T 0.7 / top-k 20 / top-p 0.85,
predictor T 0.8 / top-k 30 / top-p 0.9.

## Loading

2026-09-21, one cold-file-cache launch to HTTP readiness at context 4096:

| Variant | Ready |
| --- | ---: |
| CustomVoice | 1.59 s |
| VoiceDesign | 1.48 s |
| Base ICL | 1.84 s |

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

| Variant | Buffered WAV | RTF | First PCM audio | Complete PCM |
| --- | ---: | ---: | ---: | ---: |
| CustomVoice | 2.018 s | 0.394 | 0.201 s | 2.059 s |
| VoiceDesign | 2.024 s | 0.395 | 0.201 s | 2.065 s |
| Base ICL | 2.234 s | 0.436 | 0.345 s | 2.247 s |

All three variants return identical buffered/streamed PCM and repeat their
seeded waveforms exactly. Base uses a cached 15.05-second reference clip with
its complete transcript. Encoder features and waveform-reference state are
cached; reference-code talker prefill remains part of each request.
Its latency is not directly comparable to text-only CustomVoice/VoiceDesign.

The first streamed chunk contains four codec frames (320 ms of audio);
subsequent chunks contain 16. This changes delivery latency, not generated audio.
Natural-EOS duration and intelligibility are reported in
[quality](QUALITY.md), separately from fixed-work speed checks.

## Transports and concurrency

One warmed loopback check per transport; WebSocket uses TCP_NODELAY:

| Transport | First audio | Complete request |
| --- | ---: | ---: |
| PCM HTTP | 0.199 s | 2.053 s |
| SSE | 0.201 s | 2.051 s |
| WebSocket | 0.199 s | 2.048 s |

WAV, PCM, SSE and WebSocket return identical PCM bytes.

| C | CustomVoice wall (64 frames) | CustomVoice aggregate speed | Base ICL wall (64 frames) | Base ICL aggregate speed | Extra GTT peak / idle (`--context 4096`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.968 s | 2.60x RT | 2.069 s (2.138 s at ctx 4096) | 2.48x RT | +0 MiB / +0 MiB |
| 2 | 2.337 s | 4.38x RT | 2.570 s | 3.99x RT | +56 MiB / +0 MiB |
| 4 | 2.978 s | 6.88x RT | 3.372 s (3.467 s at ctx 4096) | 6.07x RT | +168 MiB / +0 MiB |
| 8 | 4.553 s | 9.00x RT | 5.274 s (5.379 s at ctx 4096) | 7.77x RT | +392 MiB / +0 MiB |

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

| Variant | GPU RTF | NPU RTF | NPU speed / GPU |
| --- | ---: | ---: | ---: |
| CustomVoice | 0.396 | 0.72 | 55% |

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
