# Qwen3.8 27B

Qwen3.8 27B is a dense model that reads text and images and writes text. Gufo
runs its Q4 and Q8 GGUF files, optionally sped up with the DFlash2 draft model.

## Files

| File | Size | Needed for |
| --- | --- | --- |
| `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 16.45 GiB | Text, Q4 target |
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 29.30 GiB | Text, Q8 target |
| `mmproj-BF16.gguf` | | Images |
| `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` | | DFlash2, with either target |

Pick one target. Each request also needs memory for its context, and the draft
and image projector add their own weights.

```sh
gufo model install qwen27-q4    # or qwen27-q8
```

It installs the target, the image projector and the DFlash2 draft, and prints
the draft's path.

## Run

```sh
MODEL=qwen27-q4
DRAFT=~/.local/share/gufo/models/qwen27-q4/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
gufo chat --model "$MODEL"
gufo serve llm --model "$MODEL" --speculative dflash2 \
  --dflash-model "$DRAFT" --sessions 2 --context 32768
```

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The target produces one token per step. |
| DFlash2 | `--speculative dflash2 --dflash-model PATH` | The draft proposes several tokens; the target checks them in one pass and keeps the ones it agrees with. |

DFlash2 adapts how many tokens it proposes, up to seven.

When a request decodes alone, Gufo also proposes copies of earlier text from
the same conversation and checks up to 64 of them in one pass. Copies help
most when the answer repeats code or text the model has already seen.

With greedy decoding, DFlash2 produces exactly the AR output. With sampling,
both modes follow the same distribution, but the same seed gives different
text. Thinking and sampling defaults are set per request; see
[reasoning controls](../server.md#reasoning-controls).

## Text adapters

Load a GGUF LoRA with `gufo serve llm --model "$MODEL" --lora adapter.gguf`. Add `--lora-init-without-apply` to start with stock defaults. A request can then select the first file with `"lora":[{"id":0,"scale":1}]`. Multiple files may contribute to the same projection. The server applies them in registration order. [Request and default scales](../internal/server.md#text-adapters)

Both Q4 and Q8 accept dense factors for attention (`attn_q`, `attn_k`, `attn_v`, `attn_output`), recurrent layers (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`) and the FFN (`ffn_gate`, `ffn_up`, `ffn_down`). Gufo applies gate and up updates before SwiGLU. Layers with either update run those projections separately from the activation, which [costs extra time](../internal/models/qwen3.8-27b/BENCHMARKS.md#text-lora-at-ffn-gate-and-up-december-12-2026).

Use the base GGUF's tensor layout, as in llama.cpp. In `attn_q`, each head's query and output gate are interleaved. The recurrent value heads use the ordinary converter's tiled order. Gufo rejects files that target other tensors, including draft layers. It also rejects Hadamard-folded checkpoints because they require a different basis.

Each registered file occupies device memory for its factors, even at scale zero. When a [tensor fits](../cli.md#text-models), Gufo rounds every F32 value to the nearest F16 value (ties to even). Adapted output can differ slightly from using FP32 factors. F16 files are stored exactly. Active requests use eager execution with immutable target and draft weights.

## Images

Gufo finds `mmproj-BF16.gguf` next to the target; pass `--mmproj PATH` to use
another location. Repeat `--image` to attach several images:

```sh
gufo prompt --model "$MODEL" --image photo.jpg \
  --prompt "Describe this image." --temperature 0
```

Over HTTP, send images as `image_url` parts of a chat message; the
[server guide](../server.md#images) lists the accepted formats and limits.
Images count toward the context. `detail: low` scales an image to fit 512 × 512
pixels and uses at most 256 image tokens; `auto` (the default), `high` and
`original` allow 64 to 16,384.

To number images as `Picture 1:`, `Picture 2:` and so on, start the server with
`--add-vision-id` or send `chat_template_kwargs: {"add_vision_id": true}`.

## Performance

As of October 19, 2026, on Strix Halo with the Q4 target:

| Workload | Speed |
| --- | --- |
| Prefill, AR | 648.89 tokens/s |
| Decode, one user, DFlash2 | up to 71.55 tokens/s |
| Decode, 8 concurrent users, DFlash2 | 128.42 tokens/s in total |

The [full benchmarks](../internal/models/qwen3.8-27b/BENCHMARKS.md) compare
with llama.cpp at every depth and include Q8. The
[quality report](../internal/models/qwen3.8-27b/QUALITY.md) covers text and
vision accuracy.
