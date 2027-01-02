# Qwen-Image-2.1

Qwen-Image-2.1 generates images from text and edits images you upload. Gufo runs
the BF16 checkpoint and its eight-step Turbo variant behind the OpenAI Images API.

> **Warning:** The weights use the non-commercial Qwen Research License, not
> Gufo's MIT license. See the
> [pinned sources and model contract](../../src/models/qwen_image_21/UPSTREAM.md).

## Files

The checkpoint is about 33.1 GB; the first `gufo serve`
[downloads](README.md#model-files) it.

## Run

```sh
MODEL=qwen-image-2.1
gufo serve image --model "$MODEL" \
  --served-model-name Qwen-Image-2.1 --port 8080
curl --fail-with-body http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-Image-2.1","prompt":"A red ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42}' > response.json
jq -r '.data[0].b64_json' response.json | base64 --decode > output.png
```

To edit, upload one or more references; the prompt refers to them in order:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F model=Qwen-Image-2.1 \
  -F 'image[]=@object.png' -F 'image[]=@room.png' \
  -F 'prompt=Place the object from the first image in the room from the second image' \
  -F size=1024x1024 -F seed=42 > response.json
```

## Settings

| Setting | Behavior |
| --- | --- |
| `size` | `auto` (the default) gives 1024 × 1024, or the reference's aspect ratio when editing. Sides must be multiples of 32, at most 4096, and 4.5 megapixels in total, which covers every [recommended aspect ratio](https://huggingface.co/Qwen/Qwen-Image-2.1#supported-aspect-ratios). |
| `steps` | 40 by default, from 2 to 100; `gufo serve image --steps-default N` changes the default. Fewer steps are faster and lower quality. |
| `seed` | The same seed, settings and build give the same image, also after a restart. |
| `n` | 1 to 10 images, each with its own seed, made one after another. |
| `background` | `auto`, `transparent`, or `opaque` (over white). |
| References | Up to 10 PNG or JPEG files, 20 MiB and 32 megapixels in total. |
| `negative_prompt` | Text the image should move away from, used when `guidance_scale` is above 1. |
| `guidance_scale` | 0 to 100, default 1 (off). Above 1 turns on true classifier-free guidance; each step runs twice, so it takes about twice as long. Without `negative_prompt`, the negative side is an empty prompt. |
| `strength` | 0.01 to 1 (the default). Below 1, as Diffusers' image to image, only the last `steps` × `strength` steps run, from the noised start image. With `size` `auto`, the output keeps the start image's size, rounded to multiples of 32. |
| `image` | Start image of a JSON generation: base64 PNG or JPEG, or a `data:` URL. URLs are not fetched. |
| `mask` | Edits only: a PNG the size of the first image. Gufo resizes it to the output size and repaints every 16 × 16 block holding a pixel with alpha below 128; the rest is kept, at any `strength` (at 1 from pure noise). A mask that repaints no block is refused. Describe the whole new image; upload the image twice to also keep it as a reference. |
| `--cache-threshold` | Server flag (0 to 1, default 0 off) enabling opt-in First-Block Cache on multi-step base runs (`--cache-max-skips` 0–100 caps consecutive skips); try `0.05` (~1.4×), `0.08` (~2.1×), or `0.12`–`0.16` (~2.8–3.5×). See [benchmarks](../internal/models/qwen-image-2.1/BENCHMARKS.md#first-block-cache) and [quality](../internal/models/qwen-image-2.1/QUALITY.md#first-block-cache). |

Output is base64 PNG; URL output, streaming and `input_fidelity` aren't
supported and unknown fields are ignored. Pass `seed`, `steps`, `negative_prompt`,
`guidance_scale` and `strength` through the OpenAI SDK's `extra_body`. Below full
`strength` or with a `mask`, an edit's first image is the start image, not a reference.

The upstream project recommends 2048 × 2048; Gufo defaults to 1024 × 1024,
like the pinned Diffusers version. Set `size` for larger images.

## Qwen-Image-2.1-Turbo

Turbo is a separately trained checkpoint (about 32.5 GB, same license) that
always uses eight steps. It runs on the same server, API and editing paths:

```sh
MODEL=qwen-image-2.1-turbo
gufo serve image --model "$MODEL" \
  --served-model-name Qwen-Image-2.1-Turbo --port 8080
```

Omit `steps` or pass `8`; any other value, also from `--steps-default`, returns HTTP 400.

## Serving behind llama-swap

```yaml
models:
  Qwen-Image-2.1:
    cmd: >
      /path/to/gufo serve image --model /path/to/snapshot
      --served-model-name Qwen-Image-2.1 --port ${PORT}
```

For large uploads, raise `--max-request-bytes` and the proxy's body limit. See
[llama-swap](../server/README.md#llama-swap) for the general setup.

## LoRA adapters

Register LoRA safetensors published for `Qwen/Qwen-Image-2.1` at startup and
select them per request by name:

```sh
gufo serve image --model "$MODEL" \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora-default voxel:0.8
```

[LoRA and steering](../lora.md#image-adapters) explains the request field,
the limits and the file layouts Gufo reads.

## Performance

As of December 30, 2026, one 1024 × 1024 image takes the following on Strix
Halo:

| Checkpoint | Steps | Time |
| --- | --- | --- |
| Qwen-Image-2.1 | 40 | 64.1 s |
| Qwen-Image-2.1, editing one reference | 40 | 75.2 s |
| Qwen-Image-2.1-Turbo | 8 | 13.1 s |

See the [full benchmarks](https://gufo.blog/benchmarks/qwen-image-2-1). From
the same prompt and starting noise, both checkpoints match the official
Diffusers pipeline at 40.6 to 58.0 dB PSNR for generation, editing and
inpainting. Typography, composition and aesthetics haven't been measured
broadly ([quality report](../internal/models/qwen-image-2.1/QUALITY.md)).
