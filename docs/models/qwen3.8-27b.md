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

## 8-bit KV cache

`gufo serve llm --kv-cache q8_0` stores the attention cache with 8 bits per
value instead of 16: for each position and KV head, 256 int8 values and 8 FP16
scales, one per block of 32 (the ggml Q8_0 rule). The cache then takes 272
bytes per head and position instead of 512, so a session needs about half the
KV memory: 34 KiB per token instead of 64 KiB, which saves 1.9 GiB at context
65536 and 7.5 GiB at 262144. `f16` is the default.

Decoding and verification read the 8-bit rows with the same matrix-core kernel
as the FP16 cache, so DFlash2 output is still exactly AR output with greedy
decoding. FP16 and 8-bit cache entries are kept apart in the prompt cache.

Against the BF16 model, the 8-bit cache changes the Q4 target's error very
little. Mean KL divergence over 27 teacher-forced rows, f16 → q8_0:
0.00165 → 0.00170 below 128 positions, 0.00688 → 0.00708 at 4K and
0.00511 → 0.00464 at 32K, with the same top-1 agreement. Decoding reads half
the KV bytes, so it is faster at depth: at 100K tokens, 9.1 → 10.3 tokens/s
AR and 23.5 → 26.1 tokens/s with DFlash2 on Strix Halo. Prefill is unchanged.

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
