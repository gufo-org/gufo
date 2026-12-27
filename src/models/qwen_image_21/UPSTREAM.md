# Qwen-Image-2.1 reference contract

Native implementation of the BF16 inference graph. Python is used only for
offline evaluation; production loads safetensors directly.

Qwen-Image-2.1-Turbo additionally pins
[`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b)
at `fc13ba1986fcb905854dc8de2f52eee395f49b5b` and Diffusers at
`aaf57d03a3edfbd9de457d2872417a92f149a91d` for its reference. Its eight
checkpoint `sample_sigmas` replace base dynamic shifting; the base pins and
numerical contracts below are unchanged. See the
[Turbo quality checks](../../../docs/internal/models/qwen-image-2.1/QUALITY.md#qwen-image-21-turbo).

| Source | Pinned revision |
| --- | --- |
| [Qwen checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/b3179ad355be050328e483a9dfdd9e60cd62adfa) | `b3179ad355be050328e483a9dfdd9e60cd62adfa` |
| [Official model repository](https://github.com/QwenLM/Qwen-Image-2.1/tree/fb7ae1d1f9611cd91524d03c53c5246b36ac8577) | `fb7ae1d1f9611cd91524d03c53c5246b36ac8577` |
| [Diffusers](https://github.com/huggingface/diffusers/tree/80c7ed262aeffbeb43ef13ae04baeb9b84515a69) | `80c7ed262aeffbeb43ef13ae04baeb9b84515a69` |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI/tree/54a4e56ad1cabd17871068f160d0e75a1557db34) | `54a4e56ad1cabd17871068f160d0e75a1557db34`; [LoRA adapter semantics](#lora-adapters) only |
| [Qwen3-VL implementation](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) | Transformers `v5.17.0`; FP32 vision-position interpolation and the pipeline's pre-final-norm hook |
| [llama-swap routes](https://github.com/mostlygeek/llama-swap/blob/96e6f94c018b51ae9cfc420b3166cfcace5bf97a/internal/server/server.go) | `96e6f94c018b51ae9cfc420b3166cfcace5bf97a` |
| [OpenAI image generation](https://github.com/openai/openai-python/blob/main/src/openai/types/image_generate_params.py) / [editing schema](https://github.com/openai/openai-python/blob/main/src/openai/types/image_edit_params.py) | Reviewed 2026-09-20; inference tests use local servers only |

Relevant files under the pinned Diffusers `src/diffusers/`:

- `pipelines/qwenimage21/pipeline_qwenimage21.py`: raw prompt templates,
  system-token trimming, reference resizing, alpha compositing, latent packing,
  default 40 steps and guidance scale 1.
- `models/transformers/transformer_qwenimage21.py`: single-stream DiT,
  block-causal masking, adjacent complex RoPE pairs, shared modulation,
  zero-centered text RMSNorm and per-layer condition K/V caches.
- `models/autoencoders/autoencoder_kl_qwenimage21.py`: spatial image VAE,
  channel RMSNorm, residual down/up shuffles, deterministic posterior mean.
- `schedulers/scheduling_flow_match_euler_discrete.py`: dynamic exponential
  shift, terminal sigma 0.02, terminal zero, BF16 velocity-product rounding.
  Few-step LoRA schedules use its caller `sigmas`, shifted or as given, with a
  null `shift_terminal`.

The text encoder output is **before final RMSNorm**. Images use the trained
Qwen3-VL spatial order, interleaved mRoPE and all three DeepStack taps. Condition
images retain RGBA for the VAE and are composited over white for Qwen3-VL.
Condition tokens use timestep zero, so that their K/V is computed once per
request, or taken from the previous request where the encoder tokens and
reference images start the same. Every request has its own RNG.
The raw system prompt is `Comprehend and analyze the provided prompt.`; its
14-token prefix is removed from the encoder output, as in the pinned pipeline.
The repository README recommends 2048² output, while this Diffusers revision
defaults `output_resolution` to 1024. Gufo follows the pipeline default;
explicit `size` selects larger outputs without changing reference-image resizing.
Convolution bias follows the pinned PyTorch/MIOpen BF16 path: round the product
before adding bias. Linear projections retain their single final rounding.

The reference runtime must record its actual Torch/Transformers versions.
Different BF16 GEMM/attention reductions need not yield identical full images;
compare matched block inputs as well as the complete trajectory. Do not change
weights, remove reference images, reduce precision or skip diffusion steps to
pass a speed gate.

Guidance and image to image (flat request fields `negative_prompt`,
`guidance_scale`, `strength` and, for JSON generations, `image`):
`guidance_scale` above 1 is the pipeline's `true_cfg_scale`: each step also
runs the negative prompt (same reference images) and combines
`negative + guidance_scale * (positive - negative)` with BF16 rounding after
every tensor operation. As in the pipeline (`true_cfg_scale` default 1), a
negative prompt without a scale is unguided. Unlike the pipeline, which ignores the scale without a negative
prompt, an absent negative prompt encodes like an empty prompt, as a ComfyUI
KSampler with an empty negative conditioning would. `strength` below 1
follows Diffusers' Qwen-Image `img2img` `get_timesteps` (the pinned revision
has no Qwen-Image-2.1 image-to-image pipeline): of the `steps` schedule it
skips `int(steps - steps * strength)` steps and runs the rest, starting from
`sigma * noise + (1 - sigma) * latent` with the posterior-mean VAE latent of the
start image resized to the output size (Diffusers samples the posterior). The
fixed Turbo schedule is truncated the same way. Reference images keep conditioning the run next to a start
image (on `/v1/images/edits` the first image below full strength). Without a negative prompt or scale and at strength 1 the
unguided full-schedule path is unchanged. Inpainting (`mask`) follows the
`mask_latents` blend of Diffusers' Qwen-Image `inpaint` pipeline (the pinned
revision has no Qwen-Image-2.1 inpaint pipeline): after every step, latent
tokens outside the mask take `sigma * noise + (1 - sigma) * latent` of the
start image at the next sigma, and the clean start latent after the last step.
The start image is encoded at any strength; at strength 1 denoising starts from
pure noise, as Diffusers' `is_strength_max`. One 2.1 latent token covers 16 × 16
pixels. Gufo resizes the mask (0 keep, 255 repaint) to the output size with
the start image's Lanczos filter and repaints every token holding a pixel of
at least 128 (Diffusers binarizes at 0.5 and samples the nearest pixel); both
agree on block-aligned masks. A mask that repaints no token is refused. The
Lanczos resize and the undilated mask follow Diffusers; stable-diffusion.cpp
resizes with nearest and grows the latent mask by one block. This blend is a
sampler constraint, separate from the model's own "separate masks" editing
(official README), where the mask is a reference image the prompt describes;
the two combine. The negative prompt reuses the positive prompt's
condition K/V for its leading reference images: block-causal rows never see
later tokens, so rows before the first differing prompt token are identical;
only its own text rows get a cache. Requests above 6144 condition rows (more
than one 1 MP reference) fill the condition caches before the first step in
4096-row chunks; condition rows never attend to target rows and use the
timestep-zero modulation, so this is the joint first step split by rows (not
checked for bit identity with the joint step).

Gufo's RNG differs from PyTorch's. Compare shared initial noise, not numeric
seeds alone. Edit RNG seeds also bind the ordered, resized RGBA references:
reusing a generation seed must not replay the noise that generated the source.
This preserves repeatability for identical requests, including successive edits,
without changing the denoising formulas.

Diffusers and Transformers source is Apache-2.0 licensed. The separately
downloaded weights use the
[Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/b3179ad355be050328e483a9dfdd9e60cd62adfa/LICENSE),
which limits the granted use to non-commercial purposes; commercial use requires
a separate license. Gufo's MIT license does not relicense those weights.

## LoRA adapters

Adapter semantics follow
[ComfyUI](https://github.com/comfyanonymous/ComfyUI/tree/54a4e56ad1cabd17871068f160d0e75a1557db34)
`54a4e56ad1cabd17871068f160d0e75a1557db34`, the runtime most published
Qwen-Image-2.1 adapters target. Relevant files under `comfy/`:

- `lora.py` `load_lora` and `model_lora_keys_unet`: per-module `.alpha`,
  `.dora_scale` and `.diff` tensors; bare, `transformer.`, `diffusion_model.`
  and kohya `lora_unet_` module names. A fused `img_mlp.gate_up` weight is
  `[gate_layer; proj]` (`ldm/qwen_image21/model.py` `SwiGLUFeedForward`,
  `ops.py` `_swiglu_eager`), so a `gate_up` pair's up rows split in that order.
- `weight_adapter/lora.py` `LoRAAdapter`: accepted pair layouts and
  `alpha / rank` per pair (rank = rows of the down matrix), 1 without alpha.
- `weight_adapter/base.py` `weight_decompose`: DoRA on the output axis
  normalises each row by the norm of the weight **before** the update, plus
  the FP32 epsilon, then blends with the strength.
- `model_patcher.py` `patch_weight_to_device`: patches apply in list order to a
  copy in `lora_compute_dtype` (FP32 on CPU, FP16 on some GPUs) that rounds to
  BF16 once. Gufo always merges in FP32 from the uploaded BF16 weight.

Gufo additionally reads `lora_alpha`/`use_rslora` from the Diffusers
`lora_adapter_metadata` JSON when no `.alpha` tensor exists (Diffusers
`loaders/lora_base.py`), and rejects whatever ComfyUI would skip or apply
partially. `tools/models/qwen_image_21/lora_reference.py` reimplements these
rules in FP64 with numpy for qualification; ComfyUI source is GPL-3.0 and is
not copied.
