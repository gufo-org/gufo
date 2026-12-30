# Qwen-Image-2.1 LoRA adapters

User guide: [Qwen-Image-2.1](../../../models/qwen-image-2.1.md#lora-adapters).

Register adapters for the base Qwen-Image-2.1 transformer at startup; requests
select them by name. Files are LoRA safetensors as published on Hugging Face
for `Qwen/Qwen-Image-2.1`, used as is:

```sh
./result/bin/gufo serve image --model "$MODEL_DIR" \
  --served-model-name Qwen-Image-2.1 --port 8080 \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora fix=/models/loras/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --lora-default fix:0.8
```

| Option | Behavior |
| --- | --- |
| `--lora NAME=PATH` | Repeatable. Names are 1–64 characters of `A-Z a-z 0-9 . _ -`. Every file is parsed and checked against the transformer at startup; an unsupported file stops the server with `<file>: <tensor>: <reason>`. |
| `--lora-default NAME:SCALE` | Repeatable. Adapters applied, in this order, to requests that omit `loras`. |
| `--lora-sigmas NAME:[shift:]S,S,...` | Repeatable, once per adapter. The noise schedule a few-step adapter was distilled for: 2 to 100 values that decrease from 1 and stay above 0. |

Requests that apply an adapter with a schedule (at a nonzero scale) run it
instead of the checkpoint's: the values as given, or with `shift:` after the
base model's resolution-dependent exponential shift. Neither is stretched to the
base schedule's terminal 0.02, which few-step adapters are not trained for
(Diffusers `shift_terminal` null). `steps` must be omitted or equal the number
of values, `strength` runs the tail of the schedule, and adapters with different
schedules cannot be combined. Turbo keeps its own schedule, so the server
refuses to start. Values per published adapter: [LoRA](../../../lora.md#image-adapters).

Generation JSON and edit multipart forms accept `loras`, a list applied in
order (in multipart forms, the field value is this JSON text):

```json
{"model": "Qwen-Image-2.1", "prompt": "A small cottage beside a lake at sunset",
 "size": "1024x1024", "seed": 7,
 "loras": [{"name": "voxel", "scale": 0.8}, {"name": "fix"}]}
```

Omitting `loras` applies the `--lora-default` set; `[]` disables adapters.
Each entry has a registered `name` and an optional `scale` (default 1, at most
10 in magnitude; 0 skips the entry). Up to 16 entries, each name once. Only
registered names are accepted, never paths. Seeded replay requires the same
seed and the same `loras` list, in the same order.

`GET /sdapi/v1/loras` lists the registered adapters in registration order, in
the Automatic1111 and stable-diffusion.cpp shape plus the scales in use:

```json
[{"name": "style", "alias": "style", "path": "style.safetensors",
  "display_path": "style.safetensors",
  "metadata": {"format": "peft+alpha", "targets": 224, "rank": "16-16"},
  "default_scale": 0.5, "active_scale": 0.8}]
```

`path` is unique: the file name, or `NAME/<file name>` when several
registered adapters share a file name. `display_path` is the file name, or
the path given to `--lora` when shared, as stable-diffusion.cpp shows
ambiguous files. `targets` counts the base weights the adapter
patches, not the tensors in its file. `active_scale` reflects the adapters
currently merged into the weights (none while a switch is running or after a
failed one), `default_scale` the `--lora-default` set.

| Layout (tensor names; any of the prefixes `diffusion_model.`, `transformer.`, `base_model.model.`, `diffusion_model.transformer.` or none) | Example |
| --- | --- |
| PEFT `X.lora_A.weight` / `X.lora_B.weight`, optional `X.alpha` | Most adapters |
| DiffSynth `X.lora_A.default.weight` / `X.lora_B.default.weight` | `prithivMLmods/Qwen-Image-2.1-*` |
| Bare `X.lora_A` / `X.lora_B` and `X.lora_down` / `X.lora_up` | `Haverbex/Qwen-Image-2.1-UltraFast` |
| `X.lora_down.weight` / `X.lora_up.weight` + `X.alpha` (ComfyUI) | `t8star/*-comfy` |
| Diffusers `X.lora.down.weight` / `X.lora.up.weight` | `lightx2v/Qwen-Image-2.1-Lightning` |
| Kohya `lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight` + `.alpha` | ComfyUI-fused exports |
| Fused `img_mlp.gate_up` pairs (rows: `gate_layer`, then `proj`) | `Danrisi/samsung_qwen2.1` |
| Full deltas `X.diff`, including 1-D norm weights, mixed with pairs of any rank | `nynxz/Qwen-Image-2.1` |
| DoRA `X.dora_scale` on the output axis | `e-n-v-y/Qwen-Image-2.1-Fix` |

Scale per pair is `alpha / rank` with `alpha` from `X.alpha`, else from the
Diffusers `lora_adapter_metadata` (`lora_alpha`, rsLoRA `alpha / sqrt(rank)`),
else `alpha = rank`. A one-element `X.scale` tensor, as stable-diffusion.cpp
reads it, is the scale itself and takes precedence over `X.alpha`. Other
metadata such as `ss_network_alpha` is ignored, as in ComfyUI. Targets are
every transformer projection and norm weight, including
`img_in`, `txt_in`, the timestep embedder, `modulation.1`, `norm_out.linear`
and `proj_out`. Semantics follow [ComfyUI](../../../../src/models/qwen_image_21/UPSTREAM.md#lora-adapters).

Rejected with an error naming the first offending tensor: adapters for other
architectures (Qwen-Image 1.x/Edit with 60 blocks, Flux, SD/SDXL), text-encoder
adapters, LyCORIS LoHa/LoKr/OFT/LoCon, bias deltas, full replacement weights
(including Fun-Acc step-dependent `proj_out` adapters and training auxiliaries),
input-axis DoRA and dtypes other than BF16/F16/F32.

Adapters are merged into the BF16 transformer weights: each patched weight is
uploaded as BF16 (as every weight is), converted to FP32, the selected adapters
are applied in request order, and the result is rounded to BF16. The published
Qwen-Image-2.1 checkpoint is all BF16, so a merged weight is rounded once; an
FP32 checkpoint tensor is rounded once at upload and once more after merging.
Kernels, step time and resident weight memory are those of the base model;
merge scratch comes from the runtime's bounded buffer pool and is reused.
When the selected set changes, the weights whose adapter terms change are
rebuilt from the checkpoint, never by subtracting, so returning to a previous
set or to none is bit-identical. They stream from the safetensors files through
the same bounded upload as the first load, not through the file mapping, so a
switch does not grow the host working set on Windows. The request does not wait
for all of them: it encodes the prompt while the first ones arrive, and each
transformer block of the first step waits only for its own weights. Its
denoising time therefore includes the switch, and `lora_ms` in the request log
is only the time to drop the old weights. The text encoder does not depend on
adapters, so what it computed for the last prompt and its references stays
usable after a switch. If a switch fails or is cancelled, the remaining weights
rebuild with the new set in the next request that selects it.
Without `--lora`, generation is unchanged and pixel-identical to a server
without adapter support. With adapters, the merged weights are qualified
against an FP64 reference separately from the base model; see
[Quality](QUALITY.md#lora-adapters) and [Benchmarks](BENCHMARKS.md#lora-adapters).
