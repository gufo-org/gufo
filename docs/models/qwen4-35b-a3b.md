# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text. Gufo installs it in two sizes, Q4 and Q8, also runs a smaller
2-bit file, and speeds up generation with a small helper model called a
drafter.

## Run

```sh
gufo serve llm --model qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

The first start [downloads](README.md#model-files) the model, its image
projector and the DFlash2 drafter, and every start loads all three. Q4 needs
about 37 GB of disk; Q8 needs about 63 GB and generates text at about half
Q4's speed.

**DFlash2** is the default and the fastest way to serve several users. The
drafter guesses several tokens ahead and the model checks every guess, so the
answers are exactly the ones the model would give on its own, only faster.

`--speculative mtp` uses the model's own multi-token prediction head instead,
also faster than plain generation and about level with DFlash2 for one user. It
is an optional file: a first start with that option downloads it, and
`gufo model install qwen4-35b-a3b-q4 --component mtp` adds it later. `--speculative off` generates one token per step. See
[speculative decoding](../speculative.md).

## Files

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | The Q4 model |
| `UD-Q8_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q8_K_XL) | The Q8 model |
| `mmproj-BF16.gguf` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) | Images |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) | DFlash2 |

Pass the first of the two model files to `--model`; Gufo finds the other. Give
the drafter with `--dflash-model` and the projector with `--mmproj`.

## Text adapters

Use [`--lora`](../lora.md#text-adapters) to register a GGUF adapter. You can target the [trunk projections](../internal/models/qwen4-35b-a3b/README.md#text-adapters) and the language model head (`output.weight`) when it is separate from `token_embd.weight`. MTP and DFlash2 keep their original weights. The adapted model verifies their proposals.

## Smaller 2-bit file

Gufo also runs Unsloth's 2-bit `UD-IQ2_XXS` files from the same repository,
which `gufo model install` does not download. As of December 2026 the first
file is 12 GB and Gufo holds the model in about 15.5 GB of memory, so it runs
on 32 GB machines where Q4 does not fit. It is less accurate than Q4; use it
when Q4 does not fit.

MTP works with the 2-bit file and takes the same head file,
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in the same repository:

```sh
gufo serve llm --model <UD-IQ2_XXS first file> \
  --speculative mtp --mtp-model <path to mtp-Qwen4-35B-A3B-Q8_0.gguf>
```

As of December 18, 2026, on a Radeon 890M laptop with 32 GB, it generates 47
to 50 tokens per second and reads prompts at 1,030 to 1,170 tokens per second.

## Thinking

Thinking is on by default. Requests choose how much the model thinks with
`reasoning_effort`: `low`, `high` (the default) or `xhigh`; `off` turns
thinking off. Gufo maps `minimal` to `low`, `medium` to `high` and higher
efforts to `xhigh`.

## Speed

As of December 7, 2026, Q4 on Strix Halo, short chat answers (code, JSON,
math, SQL and prose), tokens per second for all users together:

| Users | MTP | DFlash2 |
| ---: | ---: | ---: |
| 1 | 125 | 135 |
| 2 | 157 | 171 |
| 4 | 189 | 207 |
| 8 | 220 | 242 |

In those runs DFlash2 was fastest for short and code-heavy answers. As of
December 22, 2026, MTP is 3% faster for one greedy user. When you paste a long
document (30,000 tokens or more) and ask for a summary, MTP is about 15%
faster. Gufo reads prompts at about 3,300 tokens per second (Q4).

For how these numbers were measured, and comparisons with llama.cpp, see the
[benchmarks](https://gufo.blog/benchmarks/qwen4-35b-a3b).

## Quality

As of December 6, 2026, Gufo's next-token predictions are closer to an F32 CPU
reference than llama.cpp's (mean KL 0.0251 against 0.0410, same top token 94.9%
of the time against 93.8%), and MTP's greedy output is byte-identical to AR.
On a short tool prompt with thinking off, Gufo can start with prose where the
reference starts a tool call. The [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md)
have the evidence.
