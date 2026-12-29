# MiniMax H3 implementation notes

Developer detail behind the [public model page](../../../models/minimax-h3.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md) · [ROCm](ROCM.md)

Gufo runs text-to-video and keyframe-conditioned generation with the FL2VA
transformer and reference-conditioned generation with the Ref2VA one: prompt
encoding with a native Qwen3-VL vision tower, the 50-block BF16 transformer, F32
Euler integration, VisualVAE and AudioVAE encode/decode, and MP4 composition.
Model code lives in
[`src/models/minimax_h3`](../../../../src/models/minimax_h3).
MiniMax has not released its prompt rewriter (H3-Context-IR), its 2K
regeneration (H3-Regenerate-2K) or its sparse attention. Model tensor
computation runs on HIP; host work handles loading, planning, progress, and
media composition.

Gufo distributes engine code and binaries, without H3 weights, tokenizer
payloads, converted weights, or private authorization documents. Build,
installation, and server startup do not download this model.
See [third-party notices](../../../../THIRD_PARTY_NOTICES.md) for the model and
implementation licensing records.

## Checkpoint

| Item | Pinned identity |
| --- | --- |
| MiniMaxAI/MiniMax-H3 | `42ed227ee7df40d41602854ae760620d6eb651fe` |
| FL2VA source manifest SHA-256 | `00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89` |
| License, August 2, 2026, SHA-256 | `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44` |

`gufo model install` downloads the pinned files. To do it by hand, and add
`--include "Ref2VA/**"` for references:

```sh
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include LICENSE --include README.md --include model_index.json \
  --include "FL2VA/**" --local-dir /var/llms/huggingface/MiniMax-H3
python3 tools/h3/gufo-h3-manifest.py \
  --model-root /var/llms/huggingface/MiniMax-H3 \
  --verify src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
```

The Ref2VA download holds only the transformer that differs: its text encoder,
tokenizer, processor and VAEs are byte for byte those of FL2VA, so Gufo reads
them from `FL2VA/`. It needs no conversion.

The inventory tool checks revision metadata, payload hashes, safetensors
headers, tensor shapes/dtypes, and shard coverage without executing
model-provided Python. Runtime inspection validates the pinned inventory
before device allocation or job admission. Missing, partial, mismatched,
unsupported, or unsafe shard paths fail loading.

## CLI and server

Build with `nix build` and use `result/bin/gufo`. The presets are frozen in
[`generation.cpp`](../../../../src/models/minimax_h3/generation.cpp):

| Preset | Internal canvas | Output canvas | Sigma points / transitions | Active blocks | Velocity reuse interval |
| --- | --- | --- | ---: | ---: | ---: |
| `exact` | 512x512 | 512x512 | 50 / 49 | 50 | 1 |
| `exact-1344x768` | 1344x768 | 1344x768 | 50 / 49 | 50 | 1 |
| `fast` | 384x384 | 512x512 | 20 / 19 | 45 | 2 |
| `aggressive` | 320x320 | 512x512 | 20 / 19 | 40 | 3 |
| `turbo` | 512x512 | 512x512 | 7 / 6 | 50 | 1 |
| `turbo-960x544` | 960x544 | 960x544 | 7 / 6 | 50 | 1 |
| `turbo-1344x768` | 1344x768 | 1344x768 | 7 / 6 | 50 | 1 |
| `dev` | 256x256 | selected 256x256 frames | 5 / 4 | 50 | 1 |

`exact` follows the released Diffusers schedule. Fast and aggressive are
approximate native presets with gate-ranked block thinning and extrapolated
velocity reuse; their schedule transitions do not all execute the transformer.
They protect blocks 0, 1, and 49 and execute retained blocks in model order.
Token reduction is disabled in every preset.

The `turbo` presets use the released sigma shifts and refuse to run without a
LoRA. `GET /v1/models` lists them only when the server has one; their names are
always known, so a restarted server can still read finished jobs.

### LoRAs

`LoraSet` ([`h3_lora.cpp`](../../../../src/models/minimax_h3/h3_lora.cpp)) opens
the files of `--lora` and `--lora-scaled` and checks every name, shape and value
before a server starts. `LoraFold` adds the updates to each BF16 tensor on the
GPU right after it is loaded and before it is packed: it sums them in F32 in file
order and rounds once. Without a LoRA none of this code runs.

The checkpoint stores the rows of `attn.qkv_proj` head by head: query, key and
value of head 0, then of head 1. ComfyUI, and every LoRA with these module names,
stores all query rows, then all key rows, then all value rows. `QkvCheckpointRow`
maps one order to the other; the other tensors have the same rows in both.

The server keeps the adapted weights between jobs, like the plain ones. The LoRA
files stay mapped, because a new prompt or step count loads some tensors again.

The CLI's `dev` preset uses the real 22-frame latent window, decodes frames
0, 11, and 21, and skips audio/muxing:

For a complete user-requested MP4, select `exact` with
`--output /tmp/h3.mp4`, or `exact-1344x768` for the full-resolution preset.
`--latents-dir` optionally retains final F32 latents and provenance for an
offline comparison. `--attention-kernel scalar` is an explicit diagnostic;
the default is `row-parallel`.

Keyframe conditioning (issue #177) anchors the first frame, the last frame,
or both. `first_frame` and `last_frame` carry a base64 image data URL
(JSON) or a file part (multipart); remote URLs are rejected rather than
fetched. PNG, JPEG, and WebP decode through the
shared image reader in display orientation. The CLI mirrors this with
`--first-frame FILE` and `--last-frame FILE`.

As in the released pipeline, the geometry anchor (the first keyframe, or a
lone last one) sets the canvas aspect ratio. The preset's internal canvas
sets the size budget: its short edge and pixel count, so an anchored request
costs about the same as the preset. Upstream's rule then rounds both axes to
multiples of 32, which can exceed the budget by up to 3.6%, and keyframes
must lie between 1:4 and 4:1. The resolved canvas must also hold the vision
processor's 65,536-pixel minimum, below which the released processor would
upscale the keyframe; only `dev` at extreme ratios falls short and is
rejected. A 1664x928 keyframe generates at 1376x768 with
`exact-1344x768` (exactly as upstream) and at 672x384 with `exact`; presets
that upscale their output keep that scale. The geometry anchor is then
stretched onto the canvas, which only absorbs the rounding, and a last frame
beside a first is cover-cropped. The generation telemetry reports the canvas
actually used (`internal_width`/`internal_height`,
`output_width`/`output_height`); `parameters.json` keeps the requested preset.

Each keyframe enters the transformer as a clean VisualVAE latent at fixed
temporal slots with per-step condition timesteps of 0.999/0.001 against the
diffusing window, and its Qwen3-VL embeddings and deepstack taps replace the
corresponding prompt tokens. Anchored requests otherwise follow the selected
preset unchanged; presets that cannot condition report an error instead of
silently ignoring the anchor.

Requests use 24 frames per second and the released `17n + 5` alignment. Durations
of 4 to 15 seconds round up to it, so four seconds give 107 frames, five 124 and
fifteen 362; one second (22 frames) is a diagnostic extension. A request that
names no length takes that of the one reference with sound, by the same rule;
`gufo video` does so for every preset that writes an MP4. The prompt encoder
takes up to 262,144 tokens, the published maximum of its text model, references
included. The HTTP byte budget is a separate request-resource limit.

The API's `dev` preset requires `size: "256x256"` and
`gufo.output_format: "ppm"` and returns one selected frame. An explicit
`gufo.frames` must match the aligned duration. Unsupported conditioning and
conflicting preset/model selections are rejected.

## Reference conditioning

`references` over HTTP and `--reference` on the CLI select the Ref2VA transformer.
[`h3_references`](../../../../src/models/minimax_h3/h3_references.cpp) tells images,
videos and sounds apart by content and applies MiniMax's limits when a job is
admitted, and again before it runs. Then each file is prepared as in the released
pipeline:

| Reference | Prompt encoder | Transformer |
| --- | --- | --- |
| Image | Short edge 2048, through the vision tower | The same picture through the VisualVAE |
| Video | Two frames a second with their times, as frame pairs | 24 frames per second on a 768p canvas of its own shape, through the VisualVAE |
| Its sound, or a sound file | Only its place in the text | 32 kHz stereo through the AudioVAE |

- **Sequence:** the text, the references in request order, the target's sound, the
  target's video. References keep their size whatever the preset, so they add the
  same number of rows to each: 7,168 for a 3584×2048 image, and as many again in
  the prompt. All of it may take 262,144 rows. A request over that is refused when
  it is admitted, and once more when its prompt is tokenized.
- **Noise:** images and videos stay at timestep 0.999 with that little noise, drawn
  before the target's; sounds stay clean at 1. The velocities of all of them are
  discarded.
- **Clips:** the VisualVAE encodes 17 frames at a time on their own, repeats the
  last frame to fill the last group, and drops the latents that only cover the
  filling. A file that decodes to fewer than 22 frames is refused, whatever length
  it declares. A soundtrack with nothing in the part used counts as none.
- **Reuse:** a server keeps the latents and conditioning of the last job's
  references, compared by content. A change between FL2VA and Ref2VA jobs loads
  the other transformer.

Aspect ratios come from `gufo.aspect_ratio` or `--aspect-ratio`, not from the
references. MiniMax's `auto` means 16:9 there; Gufo keeps the preset's canvas.
Keyframes and references exclude each other, because each transformer was trained
for one of them.

One worker executes H3 jobs, with one additional queued job; excess admissions
receive HTTP 429. Status, progress, cancellation, content ranges, expiry, and
restart recovery are described in [the server guide](../../../server/README.md).
`DELETE /v1/videos/{id}` cancels work through every phase and reclaims its
artifacts. Parameter reports retain prompt hashes and generation controls;
persisted status omits prompt text and private paths.
