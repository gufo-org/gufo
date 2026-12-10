# Qwen3-ASR 1.7B

Qwen3-ASR turns speech into text. Gufo runs the 1.7B BF16 checkpoint, for
recorded files and for live audio over a WebSocket.

## Files

```sh
gufo model install qwen3-asr
```

The 0.6B checkpoint, forced alignment and audio GGUF files aren't supported.

## Run

```sh
gufo transcribe --model qwen3-asr --audio speech.wav
gufo serve asr --model qwen3-asr
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F model=qwen3-asr-1.7b -F response_format=json
```

The endpoint accepts `response_format` set to `json`, `text` or
`verbose_json`, plus optional `language` and `prompt`. Decoding is always
greedy, so `temperature` must be 0.

## Audio input

Gufo reads WAV, FLAC, MP3, Ogg (Vorbis or Opus) and WebM (Vorbis or Opus,
as browsers record) files, up to eight channels and 192 kHz, and converts them to 16 kHz mono. M4A/AAC isn't
supported. A recording can be up to 30 minutes long; the CLI also caps input
at 256 MiB, and the server applies its request size limit.

Gufo splits long recordings at quiet points, transcribes each piece and joins
the results. `--context` sets the capacity for one piece, and `--max-tokens`
(CLI) or `max_tokens` (HTTP) limits the output **per piece**, so longer
recordings need no extra capacity.

## Streaming a file

Add `-F stream=true -F response_format=json` to receive the transcript while
it is decoded, as OpenAI `transcript.text.delta` events followed by
`transcript.text.done`. The final text is the same as without streaming.

## Live audio

For microphone input, open a WebSocket to
`/v1/realtime?intent=transcription` and use OpenAI's manual-turn messages:

```jsonl
{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"qwen3-asr-1.7b","language":"en"},"turn_detection":null}}}}
{"type":"input_audio_buffer.append","audio":"<base64 PCM16 audio>"}
{"type":"input_audio_buffer.commit"}
```

Send 16-bit mono PCM at 24 kHz, appending as audio arrives. Commit each
utterance when it is complete. `input_audio_buffer.clear` drops audio not yet
committed. An utterance must be between 100 ms and 120 seconds long, and one
connection can carry many.

Text arrives while you speak: `conversation.item.input_audio_transcription.delta`
events carry each word once two decodes of the growing utterance agree on it,
so they can come before `input_audio_buffer.committed` and the conversation
item. The rest follows the commit, then `.completed` with the whole
transcript. Gufo splits an utterance longer than one piece where it would
split a file, and sends the text near a split once the split is made. A word
already sent isn't revised, so the transcript can differ slightly from
transcribing the same audio as a file. With a `prompt`, or a `language` other
than English, Gufo transcribes each utterance after its commit instead.
`gufo transcribe --live` streams a file the same way. Gufo doesn't return
timestamps.

## Serving

Up to four requests prepare audio at the same time. The GPU decodes up to eight
pieces together, from different requests or from one long recording, and each
piece's text is the same as when it runs alone. Each extra piece decoded at
once holds up to 224 MiB of GPU memory at the default `--context` (1024), freed
when the server goes idle. Cancelling a request removes its queued pieces.
`--served-model-name` sets the model ID clients send; repeat it to accept
aliases. Speech synthesis runs as a separate server, `gufo serve tts`.

`GET /metrics` returns Prometheus `gufo_asr_*` metrics: requests by outcome,
audio seconds transcribed, request latency, real-time factor, requests in
flight and open live sessions. See [Metrics](../server.md#metrics).

## GPU quantization

On the GPU backend, `--quant` (`gufo serve asr` and `gufo transcribe`) quantizes
the text decoder on load from the BF16 checkpoint, frees the resident BF16
weight regions, and runs split-scale quantized decode GEMV and fused SwiGLU:

- `bf16` (default): exact BF16 weights.
- `q8_0`: 8-bit decoder layers and `lm_head`; saves ~1.5 GiB GTT, matches BF16 closely.
- `q4_q8`: 4-bit (`Q4_1`) decoder layers with a `Q8_0` `lm_head`; saves ~2.1 GiB GTT.
- `q4_1`: 4-bit (`Q4_1`) layers and `lm_head`; ~1.9×–2.2× faster decode, saves ~2.2 GiB GTT.

GPU-only (rejected with `--npu`); preserves `B=1..8` parity and `--live`. See
[quantization benchmarks](../internal/models/qwen3-asr/BENCHMARKS.md#gpu-text-decoder-quantization).

## Performance

As of September 21, 2026, on Strix Halo, transcription runs at **15.27×
real time** once the model is loaded. As of December 2026, eight 10-second
requests at once finish in 1.56 s, 3.0× faster than one after another. See the
[full benchmarks](../internal/models/qwen3-asr/BENCHMARKS.md) and the
[quality report](../internal/models/qwen3-asr/QUALITY.md).

## On the NPU

`--npu` (on `gufo serve asr` and `gufo transcribe`) runs the model on the
XDNA NPU with the GPU off, at about half the GPU's speed: a 10-second
recording takes about 1.3 s. See the
[NPU benchmarks](../internal/models/qwen3-asr/BENCHMARKS.md#npu).
