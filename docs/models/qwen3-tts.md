# Qwen3-TTS 12Hz 1.7B

Qwen3-TTS turns text into speech. Gufo runs the three 1.7B BF16 variants: fixed
voices, voices described in words, and voices cloned from a recording.

## Variants

Download the variant you need; Gufo detects which one it is.

| Variant | HTTP model ID | How you choose the voice |
| --- | --- | --- |
| `CustomVoice` | `qwen3-tts-12hz-1.7b-customvoice` | `voice`: one of the checkpoint's speakers |
| `VoiceDesign` | `qwen3-tts-12hz-1.7b-voice-design` | `instructions`: a description of the voice |
| `Base` | `qwen3-tts-12hz-1.7b-base` | A reference recording, with or without its transcript |

The 0.6B, 25Hz and GGUF checkpoints aren't supported.

```sh
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
```

## Run

```sh
gufo serve tts --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator=reference.wav --voice-text narrator=reference.txt
curl -sS http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-12hz-1.7b-base","voice":"narrator","input":"Hello from Gufo."}' \
  --output speech.wav
```

`GET /v1/audio/voices` lists the voices you can use.

## Cloning a voice

With the Base variant, `--voice NAME=WAV` registers a voice from a recording.
`--voice-text NAME=TEXT` gives its transcript, as text or a file; without it,
Gufo reads a `.txt` file next to the recording. A transcript gives the closest
match; without one, the clone copies only the speaker's voice.
`--voice-lang NAME=LANGUAGE` sets the voice's default language.

A request can also bring its own `reference_audio` and `reference_text`. Gufo
keeps the last reference ready, so repeated requests with the same voice start
faster; switching voices replaces it. The [audio API](../server/README.md#endpoints)
lists accepted formats and limits.

## Sampling

Defaults follow the checkpoint: temperature 0.9, top-k 50, top-p 1 and a
repetition penalty of 1.05. The model has two parts, a **talker** that plans
the speech and a **predictor** that fills in detail, each with its own
controls:

| Talker | Predictor |
| --- | --- |
| `temperature`, `top_k`, `top_p` | `subtalker_temperature`, `subtalker_top_k`, `subtalker_top_p` |
| `greedy: true` turns sampling off for both | `subtalker_dosample` overrides the predictor alone |

`top_k: 0` turns that filter off, and `seed` makes a request repeatable. Greedy
generation can fail to stop, so cap it with `max_new_tokens`. The same seed
gives different speech in Gufo and in the official PyTorch code, which use
different random generators. Multilingual quality, voice similarity and long
speech, including Base references longer than the encoder's 250-frame window,
are unqualified ([known limitations](../internal/models/qwen3-tts/QUALITY.md#known-limitations)).

## Streaming

WAV responses arrive complete, because the file header holds the length. To
play audio while it is generated, ask for `"response_format": "pcm"`: 16-bit
little-endian mono at 24 kHz.

```sh
curl -N http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","voice":"narrator","input":"Hello from Gufo.","response_format":"pcm"}' \
  --output speech.pcm
```

Add `"stream_format": "sse"` to receive the PCM as OpenAI `speech.audio.delta`
events, ending with `speech.audio.done`.

## Text that arrives in pieces

When the text comes from an LLM as it is written, open a WebSocket to
`/v1/audio/speech/stream`, which speaks the vLLM-Omni protocol:

```jsonl
{"type":"session.config","model":"qwen3-tts","voice":"narrator","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"}
{"type":"input.text","text":"Hello from Gufo. "}
{"type":"input.text","text":"This text arrived later."}
{"type":"input.done"}
```

Each segment returns `audio.start`, binary PCM frames and `audio.done`; `session.done` ends the utterance and
`session.close` the connection. `ref_audio`, `ref_text` and `x_vector_only_mode` pick a Base voice. With `stream_audio`,
the default `split_granularity`, `none`, speaks from the first word (`audio.start` has an empty `sentence_text`). A Base
clone with a transcript first needs about ten text tokens per second of recording or `input.done`. Each second of speech
then uses about 12.5 tokens: if text comes slower, speech pauses until the text is complete. `sentence` and `clause`
speak each complete piece without such pauses, with its own intonation. The first audio waits for the first piece to
end, so `clause` starts sooner than `sentence` when sentences are long. Not reading cancels speech; 1011 ends it after
10 s (10 min in total) without text or if text is unspoken.

## Serving

`--context` sets token capacity and `--served-model-name` the model ID; repeat
it to accept aliases. Speech recognition runs as a separate server, `gufo serve
asr`; [llama-swap](../server/README.md#llama-swap) can put both behind one URL.

## Performance

As of December 30, 2026, measured on Gorgon Halo with Linux, CustomVoice and Base
speak at about **4.4× real time**, and a repeated text starts playing after **15 ms**.
A new one started after about **40 ms** on Strix Halo with Windows (December 24). `gufo serve tts --npu` uses the XDNA NPU and the CPU: 2.3× real
time, a new text after 60 ms (Linux, December 25; [benchmarks](https://gufo.blog/benchmarks/qwen3-tts)).

As of September 21, 2026, the decoder matches the official one within its
limits, and Qwen3-ASR heard 0 to 2.70% word errors in one seeded English
paragraph from each variant ([quality report](../internal/models/qwen3-tts/QUALITY.md)).
