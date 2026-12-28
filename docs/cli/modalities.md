# Other modalities

The commands and options for models that aren't text models: embeddings,
speech, images, video, reranking and decisions.

- **Embeddings:** `gufo serve embedding --model DIR`; see
  [EmbeddingGemma 2](../models/embeddinggemma-2.md).
- **Speech:** `gufo serve asr` and `gufo serve tts` load one checkpoint
  each; see [Qwen3-ASR](../models/qwen3-asr.md) and
  [Qwen3-TTS](../models/qwen3-tts.md). `gufo transcribe` runs a recognition
  model without a server, and `gufo speak` runs speech models whose extension
  supports it; see [Speech in the terminal](#speech-in-the-terminal). Models
  with an audio projector accept `--mmproj`.
- **Images:** `gufo serve image --model DIR`; see
  [Qwen-Image-2.1](../models/qwen-image-2.1.md). Register LoRA adapters with
  `--lora NAME=PATH`; requests select them by name
  ([LoRA and steering](../lora.md#image-adapters)).
- **Video:** `gufo serve video` and `gufo video`; see
  [MiniMax H3](../models/minimax-h3.md) and
  [Video in the terminal](#video-in-the-terminal). Both apply LoRAs with `--lora`
  ([LoRA and steering](../lora.md#video-adapters)).
- **Reranking:** `gufo serve rerank --model DIR` scores documents against a
  query; see [Qwen3-Reranker 0.6B](../models/qwen3-reranker-0.6b.md). Models from
  extensions may add their own options.
- **Decisions:** `gufo serve decision --model PATH` answers at
  `POST /v1/systemone`, and `gufo decide --model PATH --request request.json`
  (or `--jsonl` on standard input) answers without HTTP. `--context` limits
  the whole prompt; the default comes from the model and is 8192 tokens unless
  its page says otherwise. The model defines the request and response shapes.

## Speech in the terminal

`gufo transcribe --audio FILE` prints the transcript. To time it, add
`--format json`, which reports the timings of each run:

- `--warmup N`: transcribe N times first and discard those runs, 0 by
  default.
- `--repeat N`: measured transcriptions with the model loaded once, 1 by
  default, at most 100. Every run must give the same transcript, or the
  command fails.

`gufo speak` writes speech to `--output FILE.wav`. Qwen3-TTS doesn't support
it; serve it with `gufo serve tts`.

- `--text TEXT`: what to say, or the chat message; you can also give it
  without an option. In `chat` and `text` modes, `--audio FILE.wav` sends a
  spoken message instead.
- `--mode`: `tts` speaks the text (the default), `chat` answers in text and
  speech, `text` answers in text only and needs no `--output`.
- `--language`: the speech language, as a code or a name, `en` by default
  (`tts` mode).
- `--max-frames N`: the most generation steps, which bounds the length of
  the answer, 3000 by default. It must stay below `--context`, 4096 by
  default.
- `--system TEXT`: instructions for `chat` and `text` modes. The default is
  the model's own prompt for the mode.
- `--tools FILE`: a JSON array of OpenAI function tools the model may call
  (`chat` and `text` modes).
- `--reasoning`: think before answering (`text` mode).

## Video in the terminal

`gufo video` starts from a `--preset` and lets you override its values:

| Option | Overrides | Limits |
| --- | --- | --- |
| `--width`, `--height` | The canvas the model generates on. | Multiples of 32, at most 1856 × 576 pixels in area. |
| `--output-width`, `--output-height` | The size of the encoded video. | Even numbers. |
| `--frames` | The frame count. | 22 + 17n, at most 345. |
| `--steps` | Denoising evaluations. | 2 to 1000. |
| `--blocks` | How many of the transformer's blocks run, from the first. Fewer is faster and approximate. | 3 to 50. |
| `--reuse` | Reuse the denoiser's output for this many steps; 1 is off. | 1 to 32. |

To get frames instead of an MP4, pass `--frames-dir DIR --no-mux`; add
`--no-audio` to skip the audio as well, and `--selected-frames` with a list
such as `first,middle,last` or `0,11,21` to write only those frames.

Each run also writes two JSON reports beside the MP4, or beside the frames
directory with `--no-mux`: the parameters it used (`.parameters.json`) and
its timings and memory (`.telemetry.json`). `--parameters PATH` and
`--report PATH` choose other paths.
