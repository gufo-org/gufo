# NemoChonk Nano 95B-A7B

NemoChonk Nano 95B-A7B Preview is a mixture-of-experts model that reads text
and images and writes text. Gufo runs Unsloth's Q4 GGUF and speeds up
generation with the model's own multi-token prediction (MTP) layer.

## Install

```sh
gufo model install nemochonk-nano-95b-a7b-q4
```

This downloads the model (about 54 GB), its MTP layer and its vision
projector (3.4 GB), and prints their paths.

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/main/UD-Q4_K_XL) | The model |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | MTP |
| `mmproj-BF16.gguf` | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | Images |

Pass the first of the two model files to `--model`; Gufo finds the other.

## Run

```sh
gufo serve llm --model nemochonk-nano-95b-a7b-q4 \
  --speculative mtp --mtp-model <MTP path printed by install> \
  --mmproj <mmproj path printed by install>
```

With **MTP**, the model's extra layer guesses the next tokens and the model
checks every guess. Answers are exactly the ones it gives without MTP, only
faster: at temperature 0, and with the default sampling (temperature with or
without min-p) for the same seed, tool calls and JSON output included. With
top-k, top-p, penalties or logprobs (or tool calls and JSON output with min-p
set to 0), sampled answers follow the same distribution, but the same seed
gives different text with and without MTP. When more than two
requests decode at once, Gufo checks no guesses and runs their tokens
together, which is faster for that many users. Leave out `--speculative mtp`
to generate one token at a time.

## Systems with 64 GB of memory

The 28 MoE layers' routed experts are 48 GB of the model. When the whole
model does not fit the free memory, Gufo keeps the other weights resident
(about 6 GB) and reads routed experts from the SSD into a cache that fills
the free memory. Put the files on a fast NVMe drive. `--stream-experts`
streams them on any system, and `--expert-cache-bytes N` caps the cache to
leave memory for other work.

While experts stream, prompts are processed at most 4,096 tokens at a time, and the
first requests run slower until the cache holds the experts they use.

Measured speeds and the design are in
[the internal notes](../internal/models/nemochonk-nano/README.md#streamed-experts).

## Images

With `--mmproj`, user messages and tool results can hold PNG, JPEG or WebP
images (`image_url` parts). Each image is read at its own size, scaled down
to fit 1,540 × 1,540 pixels, and costs one token per 28 × 28 pixels plus one
per row: a 1,540 × 1,000 image takes 2,016 tokens. `detail` is ignored.
Transparent PNG pixels are read over white. Images in system or assistant
messages are refused.

Encoding an image takes about 0.3 s for 540 tokens and 1.4 s for the largest
size, once per image: a conversation that repeats an image reuses its cached
prompt.

## Thinking

The model decides on its own whether to think before it answers. Requests
choose how much with `reasoning_effort`: `low`, `high` (the default) or `max`.
Gufo maps `minimal` to `low`, `medium` to `high` and `xhigh` to `max`;
turning thinking off asks for `low`.

## Speed

As of December 19, 2026, on Strix Halo, one user:

| Work | Tokens per second |
| --- | ---: |
| Reading a 9,000-token prompt | 2,260 |
| Reading a 28,000-token prompt | 2,270 |
| Writing code, with MTP | 62 |
| Writing code, without MTP | 36 |

For how these numbers were measured, and comparisons with llama.cpp, see the
[benchmarks](../internal/models/nemochonk-nano/BENCHMARKS.md).
