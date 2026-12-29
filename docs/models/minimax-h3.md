# MiniMax H3

MiniMax H3 generates short videos with sound from a text prompt, from first and
last frames, or from [reference](#references) images, videos and sounds. Gufo runs its
BF16 weights and writes an MP4. 2K regeneration isn't supported.

## Files

> **Warning:** You obtain the checkpoint and accept the MiniMax H3 Community
> License Agreement yourself. Gufo ships no H3 weights or tokenizer, and
> `gufo serve` never downloads them; `gufo model install minimax-h3` does. See the
> [third-party notices](../../THIRD_PARTY_NOTICES.md).

`gufo model install minimax-h3` downloads the files for text and keyframes (FL2VA).
References need another 66 GB (Ref2VA): add `--component references`. You can also
[download them yourself](../internal/models/minimax-h3/README.md#checkpoint).

## Presets

| Preset | Output | Speed and quality |
| --- | --- | --- |
| `exact` | 512 × 512 | The released schedule, 50 steps. |
| `exact-1344x768` | 1344 × 768 | The released schedule at full resolution. |
| `fast`, `aggressive` | 512 × 512 | 20 steps at a smaller internal size, skipping some work, `aggressive` more; approximate. |
| `turbo`, `turbo-960x544`, `turbo-1344x768` | 512 × 512, 960 × 544 or 1344 × 768 | Six steps; needs a [Turbo LoRA](../lora.md#video-adapters). |
| `dev` | 256 × 256 frames | Five steps and three frames, no audio, for checking a setup. |

## Run

Check a setup with `--preset dev --frames-dir /tmp/h3-preview`. For a full video:

```sh
gufo video --model /var/llms/huggingface/MiniMax-H3 \
  --preset exact --output /tmp/h3.mp4 "$(cat prompt.txt)"
```

Or start a server and send `POST /v1/videos` JSON or multipart form data:

```sh
gufo serve --host 127.0.0.1 --port 8080 video --model /var/llms/huggingface/MiniMax-H3 \
  --root /var/llms/huggingface/gufo-h3-jobs --ttl 3600
```

```json
{"model": "minimax-h3", "prompt": "...", "size": "1344x768", "seconds": 5,
 "gufo": {"seed": 42, "aspect_ratio": "9:16"}}
```

`aspect_ratio`, or `--aspect-ratio`, sets the shape, from 1:4 to 4:1, within the pixels
of the size: 9:16 turns 1344 × 768 into 768 × 1344, and 1:1 into 768 × 768.

## Prompts

The model is trained on structured prompts. Without references, three fields describe
what is seen and heard shot by shot, the ambient sound, and the music:

```text
integrated_multimodal_description: [Shot 1] Cinematic wide shot. A red fox trots ...

overall_soundscape: Soft wind and the crunch of snow under light paws.

non_diegetic_music: A slow, warm cello melody.
```

MiniMax's guides for [text and keyframes](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
and for [references](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
give the full format. A chat model can follow them to turn an idea into a prompt.

## First and last frames

Pass `--first-frame FILE`, `--last-frame FILE` or both, or `first_frame` and
`last_frame` to `POST /v1/videos`, as PNG, JPEG or WebP. The first frame (or a lone
last frame) sets the aspect ratio: a 1664 × 928 frame gives a 1376 × 768 video with
`exact-1344x768`. A last frame next to a first one is cropped to fit. `fast` and
`aggressive` follow the frames less closely than `exact`.

## References

References show a person, a place, a movement or a voice to use. Repeat `--reference`,
or the `references` part of a form; in JSON, `references` is an array:

```sh
gufo video --model /var/llms/huggingface/MiniMax-H3 --output /tmp/h3.mp4 \
  --reference woman.png --reference voice.wav "$(cat prompt.txt)"
# or, on a server
curl http://127.0.0.1:8080/v1/videos -F model=minimax-h3 -F seconds=5 \
  -F references=@woman.png -F references=@voice.wav -F "prompt=<prompt.txt"
```

Say in the prompt what each is for, numbered per kind in the order you pass them:

```text
subject_definitions:
<Subject 1> is the woman in <Picture 1>, with long dark hair and a blue cardigan.
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).
```

- A video's soundtrack counts as a sound: after such a video, `voice.wav` is `<Audio 2>`.
- Up to 9 images, 3 videos and 3 sound files, 12 in all, without a first or last frame.
  A sound file needs an image or a video beside it.
- A video or sound lasts 2 to 15 seconds, and all of a kind at most 15 together.
- With one sound of 4 to 15 seconds, leave `seconds` or `--frames` out to match its length.
- Each file makes the video slower to generate, and none changes its shape.

## Limits

- `size` is `512x512`, `1344x768` or, with a Turbo LoRA, `960x544`. `seconds` is 1,
  or 4 to 15, rounded up to a length the model supports (5 gives 124 frames).
- Files sent over HTTP are multipart parts or, in JSON, base64 `data:` URLs, up to 20
  MiB each. The server never fetches remote URLs.
- One video runs and one waits; others get HTTP 429. The server keeps up to about 48 GiB
  of weights between videos. The [server guide](../server/media.md#video-jobs) explains
  progress, downloads, cancellation and expiry.

## Performance and quality

As of December 2026, a five-second video on a warm server takes 93 seconds with `fast`,
11 minutes with `exact` and 72 with `exact-1344x768` ([benchmarks](https://gufo.blog/benchmarks/minimax-h3)).
Each stage matches the reference Diffusers implementation within its limits; the
quality of complete videos hasn't been measured ([quality report](../internal/models/minimax-h3/QUALITY.md)).
