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

## Run

```sh
MODEL=qwen27-q4    # or qwen27-q8
gufo serve llm --model "$MODEL" --sessions 2 --context 32768
gufo chat --model "$MODEL"
```

The first `gufo serve` [downloads](README.md#model-files) the target, the image
projector and the DFlash2 draft. Commands given the model's ID load all three.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | `--speculative off` | The target produces one token per step. |
| DFlash2 | none with the model ID, else `--dflash-model PATH` | The draft proposes several tokens; the target checks them in one pass and keeps the ones it agrees with. |

DFlash2 adapts how many tokens it proposes, up to seven.

When a request decodes alone, Gufo also proposes copies of earlier text from
the same conversation and checks up to 64 of them in one pass. Copies help
most when the answer repeats code or text the model has already seen.

With greedy decoding, DFlash2 produces exactly the AR output. With sampling,
both modes follow the same distribution, but the same seed gives different
text. Neither holds exactly with [`--moq`](#mixture-of-quants). Thinking and
sampling defaults are set per request; see
[reasoning controls](../server/text.md#reasoning).

## Mixture of Quants

[Mixture of Quants](https://doi.org/10.20944/preprints202610.2435.v1) serves
the Q4 model and falls back to Q8 accuracy where Q4 is unsure. It builds a
4-bit residual of what Q4 misses at load, so install `qwen27-q8` too:

```sh
gufo serve llm --model qwen27-q4 --moq
```

A request decoding alone recomputes a token on Q4 + residual when its top
choice leads the runner-up by less than `--moq-threshold` in probability
(default 0.5; 0.1 for the tokens of a DFlash2 draft, where the next
verification starts at the uncertain token). Prefill, requests decoded
together, LoRA adapters and steering always read Q4 + residual. Requests
decoded together are slower than on Q8, so use `qwen27-q8` to serve several
at once.

Which tokens read the residual depends on how a request is decoded. Under
`--moq`, the same greedy request can give different text with and without
DFlash2, or alone and beside other requests, and sampled output does not follow
exactly the same distribution in each case. The weights take about 31 GiB.

## Text adapters

Both Q4 and Q8 take GGUF LoRA adapters and steering vectors:
[LoRA and steering](../lora.md).

## Images

Gufo finds `mmproj-BF16.gguf` next to the target; pass `--mmproj PATH` to use
another location. Repeat `--image` to attach several images:

```sh
gufo prompt --model "$MODEL" --image photo.jpg \
  --prompt "Describe this image." --temperature 0
```

Over HTTP, send images as `image_url` parts of a chat message; the
[server guide](../server/text.md#images-in-requests) lists the accepted formats and limits.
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

The [full benchmarks](https://gufo.blog/benchmarks/qwen3-8-27b) compare
with llama.cpp at every depth and include Q8.

## Quality

As of October 2026, Q4 and Q8 pick the same top token as Gufo's BF16 build on
all 27 positions checked (mean KL 0.001650 and 0.00006537 nats), and DFlash2 matches
AR on all 160 greedy requests measured. Agreement with the original checkpoint
and the GGUF conversion is unqualified, and on Q4 a conversation with images
prefilled from scratch doesn't match the same conversation continued from
its decoded history. The [quality report](../internal/models/qwen3.8-27b/QUALITY.md)
has the evidence.
