# LoRA and steering

Change a model's style or behavior at run time without new weights: register
LoRA adapters or steering vectors when the server starts, then pick them per
request. A video server applies its LoRAs to every request.

## Text adapters

A **LoRA adapter** is a small file of low-rank weight updates trained for one
base model. Gufo reads text adapters as GGUF files, the format llama.cpp's
`convert_lora_to_gguf.py` writes, made for the same base GGUF.

```sh
gufo serve llm --model "$MODEL" --lora style.gguf --lora-scaled tone.gguf:0.5
```

- `--lora PATH` registers a file at scale 1; `--lora-scaled PATH:SCALE` sets
  its default scale. Repeat either flag. IDs start at 0 in argument order.
- `--lora-init-without-apply` registers every file at scale 0, so requests get
  the stock model unless they ask for an adapter.
- The same flags work with `chat`, `prompt` and `bench`. With an adapter
  registered, `prompt` takes no image attachments and `bench` measures one
  axis at a time: prefill with `-p` or decode with `-n`.
- Several flags can be passed as one CSV row; quote fields that contain
  commas: `--lora-scaled '"a,b.gguf:0.5",c.gguf:1'`.

Each registered file stays in device memory, even at scale 0. Factors may have
rank 1 to 512. Gufo stores them as F16 when they fit and keeps FP32 otherwise,
so adapted output can differ slightly from FP32 arithmetic.

### Install an adapter from Hugging Face

`gufo model install` takes the link of an adapter's file, or of the folder
that holds it, and gives it an ID made from the file name:

```sh
gufo model install https://huggingface.co/OWNER/NAME/blob/main/lora/style.gguf
gufo serve llm --model "$MODEL" --lora style
```

The ID works in `--lora` and `--lora-scaled` and with every `gufo model` command.
`.safetensors` LoRAs of [image](#image-adapters) and [video](#video-adapters)
models install the same way; an image server takes `--lora NAME=style`.
`gufo model update` moves the adapter to the file its link names by then; a
link to a commit instead of `main` never changes. Gufo checks the download's
SHA-256, but no extension reviewed the file: use adapters from people you trust.

### Select adapters per request

Chat Completions, Responses and completions accept a `lora` list of IDs and
scales:

```json
{"model": "qwen", "messages": [{"role": "user", "content": "Hello"}],
 "lora": [{"id": 0, "scale": 1}, {"id": 1, "scale": 0.3}]}
```

- An omitted or empty `lora` uses the server's defaults.
- A non-empty list replaces the defaults for that request; IDs it leaves out
  run at scale 0. `[{"id": 0, "scale": 0}]` selects the stock model.
- An unknown ID, an ID listed twice or an entry without `scale` returns 400.
- Anthropic Messages ignores `lora` and uses the defaults.

`GET /lora-adapters` lists the registered files with their `id`, `path` and
current `scale`. POST a list in the same shape to replace the defaults for
every later request:

```sh
curl -s http://127.0.0.1:8080/lora-adapters \
  -H 'Content-Type: application/json' -d '[{"id":0,"scale":0.5}]'
```

### Speed and cache

- With one eligible adapter, text-only requests at different scales, including
  stock, decode together. This needs Strix Halo, Qwen4-35B-A3B UD-Q4_K_XL with
  the Q8_0 MTP head and native context, and a rank-2 adapter with half-precision
  factors that changes only `attn_output`, `ssm_out`, `ffn_down_shexp` and
  `ffn_down_exps`.
- You can leave the `mmproj` vision sidecar beside the model; Gufo loads it
  automatically. A request with images, including images in cached conversation
  history, never shares a pass with a different scale.
- With one registered [steering vector](#steering-vectors) on Qwen3.8 Flash-Next
  or Qwen4 35B-A3B, on one machine, text-only requests at different scales,
  including stock, also decode together.
- In every other configuration, including several registered files, different
  selections decode in separate passes. While an adapted request decodes, a
  stock request on the same server waits for its pass, so its decode rate
  roughly halves.
- Each selection has its own [cache](cache.md): a prompt cached with one
  selection is never reused by another. Keep a conversation on one selection.
- Draft models (DFlash2, MTP, DSpark) keep their original weights; the adapted
  model verifies their proposals, so greedy output matches running without a
  draft model.

### Supported models

Gufo refuses an adapter that touches any tensor not listed for its model.

| Model | Tensors an adapter may change |
| --- | --- |
| [Qwen3.8 27B](models/qwen3.8-27b.md) | Attention `attn_q`, `attn_k`, `attn_v`, `attn_output`; recurrent `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`; FFN `ffn_gate`, `ffn_up`, `ffn_down` |
| [Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md) | Attention `attn_q`, `attn_k`, `attn_v`, `attn_output`; GDN `attn_qkv`, `attn_gate`, `ssm_out`; shared expert `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`; routed `ffn_down_exps`; untied head `output.weight` |
| [Qwen4 35B-A3B](models/qwen4-35b-a3b.md) | Attention `attn_q`, `attn_k`, `attn_v`, `attn_output`; GDN `attn_qkv_gate`, `ssm_out`; shared expert `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`; routed `ffn_down_exps`; untied head `output.weight` |
| [Inkling 2 Mini](models/inkling-2-mini.md) | `token_embd`, `attn_output`, routed `ffn_down_exps` |
| [NemoChonk Nano](models/nemochonk-nano.md) | `token_embd`, `output.weight`; attention `attn_q`, `attn_k`, `attn_v`, `attn_output`; GDP `attn_gate`, `ssm_alpha`, `ssm_beta`; dense `ffn_up`, `ffn_down`; shared `ffn_up_shexp`, `ffn_down_shexp`; routed `ffn_latent_down`, `ffn_up_exps`, `ffn_down_exps`, `ffn_latent_up` |
| [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md) | `attn_output_b`, `ffn_down_shexp`, routed `ffn_down_exps`, `engram_kv` |

Use the base GGUF's tensor names and layout, as llama.cpp does: in `attn_q`,
each head's query and output gate are interleaved. Several files may change the
same projection; Gufo applies them in registration order. A routed-expert
adapter must have as many experts as the loaded model. Adapters
for Hadamard-folded (Prism) files and for draft layers are refused. Updates to gate and
up projections cost extra time on each layer they touch.

## Steering vectors

A **steering vector** shifts a text model's hidden state at every layer. Gufo
reads llama.cpp control-vector GGUF files: one F32 `direction.N` tensor of the
model's hidden width per steered layer.

```sh
gufo serve llm --model "$MODEL" --steering-ablation refusal.gguf:1
```

- `--steering-ablation PATH:SCALE` removes each layer's direction from what
  that layer writes. An abliteration (refusal) direction at scale 1 gives the
  abliterated model.
- `--steering-addition PATH:SCALE` adds the scaled vector to each layer's
  output. On Qwen3.8 27B this matches llama.cpp `--control-vector`.

Steering vectors share the ID sequence of the LoRA flags, appear in
`GET /lora-adapters` with `"steering": "ablation"` or `"addition"`, and are
selected by ID in the same `lora` request list. Qwen3.8 Flash-Next, Qwen3.8
27B, Qwen4 35B-A3B, Inkling 2 Mini and NemoChonk Nano support them.

## Image adapters

[Qwen-Image-2.1](models/qwen-image-2.1.md) reads LoRA safetensors published
for `Qwen/Qwen-Image-2.1` on Hugging Face, as they are. Register them by name:

```sh
gufo serve image --model "$MODEL" \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora fix=/models/loras/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --lora-default fix:0.8
```

- `--lora NAME=PATH` registers a file; names use `A-Z a-z 0-9 . _ -`, up to
  64 characters. An unsupported file stops the server and names the tensor.
- `--lora-default NAME:SCALE` adds an adapter to requests that don't choose.

Few-step LoRAs are trained for a specific **noise schedule**: one noise level
per step. On the default schedule they can lose detail, so register the schedule
their publisher gives, then send requests with that LoRA and no `steps`:

```sh
gufo serve image --model "$MODEL" \
  --lora lightning=/models/loras/Qwen-Image-2.1-Lightning.safetensors \
  --lora-sigmas lightning:shift:1,0.75,0.5,0.25
```

| LoRA | Steps | `--lora-sigmas` value after `NAME:` |
| --- | --- | --- |
| `lightx2v/Qwen-Image-2.1-Lightning` | 4 | `shift:1,0.75,0.5,0.25` |
| `Viggle/Qwen-Image-2.1-viggle-turbo`, v0.3 6-step | 6 | `shift:1,0.9375,0.875,0.75,0.5,0.25` |
| `linoyts/Qwen-Image-2.1-DMD2-2steps` | 2 | `1,0.5` |

`shift:` adapts the values to the image size, as Diffusers does with
`use_dynamic_shifting`; leave it out when the publisher turns that off. The
values start at 1 and decrease. Other values of `steps` return HTTP 400, also
from `--steps-default`, and so do two LoRAs with different schedules.

Generation and edit requests accept `loras`, applied in order:

```json
{"model": "Qwen-Image-2.1", "prompt": "A small cottage beside a lake at sunset",
 "size": "1024x1024", "loras": [{"name": "voxel", "scale": 0.8}, {"name": "fix"}]}
```

- An omitted `loras` applies the `--lora-default` set; `[]` applies none.
- `scale` defaults to 1 and is at most 10 in magnitude. Up to 16 entries,
  each name once. Requests name registered adapters, never paths.
- The same seed and the same `loras` list reproduce an image.

`GET /sdapi/v1/loras` lists them in the Automatic1111 shape that Open WebUI
and SillyTavern read. Gufo accepts the PEFT, DiffSynth, ComfyUI and bare
`lora_A`/`lora_B` or `lora_down`/`lora_up` layouts.

## Video adapters

[MiniMax H3](models/minimax-h3.md) reads LoRA safetensors made for the FL2VA
model. Pass them to `gufo serve video` or `gufo video`:

```sh
gufo serve video --model "$MODEL" \
  --lora /models/loras/h3-turbo.safetensors \
  --lora-scaled /models/loras/h3-style.safetensors:0.6
```

- `--lora PATH` applies a file at scale 1, `--lora-scaled PATH:SCALE` at another
  scale. Repeat either option; Gufo applies the files in order.
- Every video of the server uses them. To change them, restart the server.
- Gufo adds them to the weights while it loads the model, so a LoRA doesn't slow
  down the denoising steps.
- The `turbo` presets run six steps and need a LoRA trained for few steps. Set
  another number with `gufo.steps` in a request or `--steps` on the command
  line. Without a LoRA, Gufo refuses these presets.

Gufo reads files with the module names of the original checkpoint or of ComfyUI,
such as `blocks.0.attn.qkv_proj`. If a publisher offers several versions, take
the ComfyUI one: Gufo refuses files with Diffusers names, DoRA updates, or
changes outside the transformer blocks, token refiner and AdaLN layers.
