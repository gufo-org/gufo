# NemoChonk Nano 95B-A7B

NemoChonk Nano 95B-A7B Preview is a mixture-of-experts model that reads and
writes text. Gufo runs Unsloth's Q4 GGUF and speeds up generation with the
model's own multi-token prediction (MTP) layer.

## Install

```sh
gufo model install nemochonk-nano-95b-a7b-q4
```

This downloads the model (about 54 GB) and its MTP layer, and prints their
paths.

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/main/UD-Q4_K_XL) | The model |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | MTP |

Pass the first of the two model files to `--model`; Gufo finds the other.

## Run

```sh
gufo serve llm --model nemochonk-nano-95b-a7b-q4 \
  --speculative mtp --mtp-model <MTP path printed by install>
```

With **MTP**, the model's extra layer guesses the next tokens and the model
checks every guess. At temperature 0, answers are exactly the ones it gives
without MTP, only faster; sampled answers follow the same distribution, but
the same seed gives different text with and without MTP. When more than two
requests decode at once, Gufo checks no guesses and runs their tokens
together, which is faster for that many users. Leave out `--speculative mtp`
to generate one token at a time.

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
