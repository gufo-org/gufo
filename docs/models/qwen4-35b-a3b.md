# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text. Gufo runs it in two sizes, Q4 and Q8, and speeds up generation
with a small helper model called a drafter.

## Run

```sh
gufo serve llm --model qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

The first start [downloads](README.md#model-files) the model, its image
projector and the DFlash2 drafter, and every start loads all three. Q4 needs
about 38 GB of disk; Q8 needs about 65 GB and generates text at about half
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

## Engram table

The second model file holds only the **engram** (also called PLE), a table the
model looks up for every token. Q4 comes with `IQ4_NL` (11.5 GB), Q8 with
`Q8_0` (21.8 GB). [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram)
also has `BF16` (41.0 GB, lossless). Gufo doesn't load its `Q5_1` table.

With Q4, use `Q8_0`, or `BF16` if you have the disk space. In two users' tests
on Strix Halo in December 2026, Q4's mean KL against a Q8 model (lower is
closer) fell from 0.148 to 0.091 with `Q8_0`, and from 0.084 to 0.066 with
`Q8_0` and 0.047 with `BF16`. The tests don't separate `BF16` from `Q8_0` on
average, and show no difference in decode speed. Against the second test's two
references, KL passed 0.5 at none of 96 positions (a small sample) with `BF16`,
2 and 0 with `Q8_0`, and 2 and 3 with `IQ4_NL`.

On an SSD, Gufo reads only the rows it needs: a larger table takes no GPU memory,
and RAM only as reclaimable page cache. On a hard disk, it goes into RAM if it fits.

To use Q8's table with Q4, link it beside Q4's first file in a new directory:

```sh
models=${GUFO_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/gufo/models}
table=$models/qwen4-35b-a3b-q8/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf
mkdir q4-engram
ln -s "$models"/qwen4-35b-a3b-q4/UD-Q4_K_XL/*-00001-of-00002.gguf q4-engram/
ln -s "$table" q4-engram/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
gufo serve llm --model q4-engram/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Add the drafter and projector [options](#files). Several quants can link to one
table, each under its own file name. First mark a downloaded table as file 2 of 2
with Unsloth's script, which edits it in place; then set `table` to its full path:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "engram/*BF16*" "engram/set_split.py" --local-dir .
python3 engram/set_split.py engram/Qwen4-35B-A3B-engram-BF16.gguf_file 2 2
```

`gufo model install` downloads only a model's own table, and restores it if you swap files inside Gufo's model directory.

## Text adapters

Use [`--lora`](../lora.md#text-adapters) to register a GGUF adapter. You can target the [trunk projections](../internal/models/qwen4-35b-a3b/README.md#text-adapters) and the language model head (`output.weight`) when it is separate from `token_embd.weight`. MTP and DFlash2 keep their original weights. The adapted model verifies their proposals.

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
