# Qwen3-ASR 1.7B

Qwen3-ASR turns speech into text. Gufo runs the 1.7B BF16 checkpoint, for
recorded files and for live audio over a WebSocket.

## Files

```sh
gufo model install qwen3-asr
```

`gufo serve asr` also [downloads](README.md#model-files) the model when it isn't
installed; `gufo transcribe` doesn't. The 0.6B checkpoint, forced alignment and audio GGUF files aren't supported.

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

Gufo reads WAV, FLAC, MP3, Ogg (Vorbis or Opus), WebM (Vorbis or Opus, as
browsers record), M4A/MP4 (AAC, ALAC or Opus; Signal and iPhone voice
notes are M4A) and raw AAC (ADTS) files, up to eight channels and 192 kHz, and
converts them to 16 kHz mono. M4A plays its edit list, so the encoder's
priming and padding are dropped as FFmpeg drops them; where the edit list is
longer than the audio, as in a clip cut with `ffmpeg -c copy`, the audio that
is there is transcribed. HE-AAC files decode their AAC-LC core only, and AAC
with more than two channels isn't supported.
A recording can be up to 30 minutes long; the CLI also caps input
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
flight and open live sessions. See [Metrics](../server/operations.md#prometheus-metrics).

## Performance

As of December 30, 2026, measured on Gorgon Halo with Linux, a 10-second recording
takes **0.2 s** once the model is loaded, about **52× real time**, and its first
words arrive after **49 ms**. Eight such requests at once finish in 0.8 s, 1.9×
faster than one after another. See the
[full benchmarks](https://gufo.blog/benchmarks/qwen3-asr).

As of September 21, 2026, on a 15-second English recording, Gufo produces the
same 49 tokens and transcript as the official implementation. Word-error rates
on other languages and on long recordings haven't been measured
([quality report](../internal/models/qwen3-asr/QUALITY.md)).

## On the NPU

`--npu` (on `gufo serve asr` and `gufo transcribe`) runs the model on the
XDNA NPU and the CPU, with the GPU off. As of December 25, 2026, on Linux, a
10-second recording takes about 0.31 s, instead of 0.21 s on the GPU, and its
first text comes after 0.08 s. See the
[NPU benchmarks](https://gufo.blog/benchmarks/qwen3-asr).
