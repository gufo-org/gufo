# Images, video and media jobs

The routes of `gufo serve image`, `video` and the experimental media servers:
image generation, the Automatic1111 API, video jobs and the job API that
extension models share.

## Images

`gufo serve image` answers OpenAI's `POST /v1/images/generations` (JSON) and
`POST /v1/images/edits` (multipart with PNG or JPEG references), and returns
base64 PNG. Sizes, steps, guidance, masks and the other fields are on the
[Qwen-Image-2.1](../models/qwen-image-2.1.md#settings) page; adapters are in
[LoRA and steering](../lora.md#image-adapters). A request that doesn't fit in
free GPU memory returns 503.

## Automatic1111 API

The same server speaks the Automatic1111 WebUI API (`/sdapi/v1/*`) as
stable-diffusion.cpp's server does, so Open WebUI (image engine
"Automatic1111"), SillyTavern ("Stable Diffusion WebUI") and llama-swap setups
written for stable-diffusion.cpp work unchanged.

`POST /sdapi/v1/txt2img` and `POST /sdapi/v1/img2img` take JSON. Omitted or
null fields use the model's defaults, not Automatic1111's.

| Field | Behavior |
| --- | --- |
| `prompt` | Required. `<lora:...>` tags stay literal text. |
| `negative_prompt` | Used when `cfg_scale` is above 1. |
| `cfg_scale` | 0 to 100. Omitted uses the model default, 1 (no guidance) for Qwen-Image. |
| `steps` | 2 to 100; omitted uses `--steps-default`, else the model's (40; Turbo only 8). |
| `seed` | Negative or omitted is random; a batch uses consecutive seeds. |
| `width`, `height` | Multiples of 32, at most 4096 per side and 4.5 megapixels; 1024 × 1024 by default. |
| `batch_size` | 1 to 10 images. |
| `lora` | `[{"path": ..., "multiplier": 1}]`, with a `path` from `GET /sdapi/v1/loras`; an array replaces the `--lora-default` set. |
| `init_images` | `img2img` only, required: the first entry, base64 or a data URL. URLs aren't fetched. |
| `denoising_strength` | `img2img` only: 0.01 to 1, 0.75 by default; the last `steps` × strength steps run. |
| `mask`, `inpainting_mask_invert` | `img2img` only: white repaints, or black with `inpainting_mask_invert: 1`. |

Samplers, schedulers, `clip_skip`, highres fix, ADetailer and other scripts
are ignored. Without `width` and `height`, `img2img` keeps the init image's
size on the 32-pixel grid.

The response is `{"images": [base64 PNG, ...], "parameters": ..., "info":
"<JSON string>"}`, with the seeds, steps and adapters used in `info`. Errors
are `{"error": message}`: 400 for invalid requests and 503 when the image
doesn't fit in GPU memory. A 503 with `"status": "device_lost"` means the GPU
was lost and the [server has to restart](operations.md#gpu-failures).

`GET /sdapi/v1/options`, `sd-models`, `samplers`, `schedulers`, `upscalers`,
`latent-upscale-modes` and `progress` answer what clients read before they
generate; `POST /sdapi/v1/options` accepts only the served model as
`sd_model_checkpoint`.

## Video jobs

Video generation is asynchronous, as in the OpenAI video API:

1. `POST /v1/videos` creates a job and returns its `id`.
2. `GET /v1/videos/{id}` reports its status and progress.
3. `GET /v1/videos/{id}/content` downloads the finished MP4, with range
   requests.
4. `DELETE /v1/videos/{id}` cancels the job and deletes its files.

Finished videos survive a restart until `--ttl` expires them; queued and
running jobs are lost. The
fields, presets, keyframes and references are on the
[MiniMax H3](../models/minimax-h3.md) page.

## Media jobs

**Experimental:** these routes serve extension models, and their fields and
job objects may change in any release.

| Command | Route | Result |
| --- | --- | --- |
| `gufo serve audio-generation` | `POST /v1/audio/music`, `POST /v1/audio/sound-effects` | WAV, or MP4 with the input video |
| `gufo serve frame-postprocess` | `POST /v1/images/upscale` | PNG, at once |
| `gufo serve frame-postprocess` | `POST /v1/videos/upscale`, `POST /v1/videos/interpolate` | MP4 |
| `gufo serve object-generation` | `POST /v1/3d/generations` | GLB or another format the model declares |

Requests are JSON or multipart. Media inputs (`image`, `video`,
`reference_audio`) are a `data:` URL in JSON or a file part in multipart;
remote URLs aren't fetched. `video_id` reuses a finished video job of the same
server. A `gufo` object carries the model's own options.

| Route | Fields |
| --- | --- |
| Music | `prompt`, `negative_prompt`, `lyrics`, `language`, `bpm`, `key`, `beats_per_bar`, `duration`, `reference_audio`, `video` or `video_id`, `image`, `score`, `score_format`, `guidance`, `steps`, `seed`, `response_format` (`wav`, `wav_float` or `mp4`) |
| Sound effects | The music fields without lyrics, language, tempo, key and score |
| Upscaling | `image` or `video`, `scale` |
| Interpolation | `video` and one of `fps` (at most 240) or `multiplier` (at most 16) |
| 3D | `prompt`, `image`, `seed`, `steps`, `guidance`, `response_format` |

`GET /v1/models` lists the fields each model accepts under `gufo.fields`. A
field the route doesn't know returns 400 `unknown_parameter`, and a known field
the model doesn't take 400 `unsupported_parameter`.

Every route but image upscaling creates a job:

- `POST` answers 202 with the job and a `Location` header. Jobs run one at a
  time behind a queue of 4; a full queue returns 429 `queue_full`.
- `GET {route}/{id}` reports `status` (`queued`, `in_progress`, `completed`,
  `failed`, `cancelled`) and `progress` from 0 to 100.
- `GET {route}/{id}/content` downloads the result, and `/score` a music
  job's score; both return 409 `job_not_ready` until it completes.
- `DELETE {route}/{id}` cancels the job and deletes its files.
- `Prefer: wait` holds the `POST` until the job ends and returns the content.

Job files live under `--root` (`media-jobs` in the working directory by
default) and expire `--ttl` seconds after the job ends (3600 by default). A
restart drops them; give each server its own `--root`. Video inputs need
`ffmpeg` and `ffprobe` on `PATH` and may have up to 3,600 frames of at most
3840 × 2160.
