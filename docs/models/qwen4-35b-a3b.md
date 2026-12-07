# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. Gufo runs its Q4 and Q8 GGUFs, optionally with the model's own
multi-token prediction (MTP) head or with RadixArk's DFlash2 drafter.

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (two shards) | Text, and the model's MTP head (Q4) |
| `UD-Q8_K_XL/*` (two shards) | Text, and the model's MTP head (Q8) |
| `mmproj-BF16.gguf` | Images |
| RadixArk's DFlash2 checkpoint (`config.json`, `model.safetensors`) | DFlash2, the recommended drafter (see [DFlash2](#dflash2)) |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | A separate MTP head (optional; see [Two MTP heads](#two-mtp-heads)) |

```sh
gufo model install qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

It installs the weights, the image projector and the DFlash2 drafter, and
prints the drafter's path for `--dflash-model`. Q8 needs about 62 GB for the
weights and runs at about half Q4's generation speed; see
[Performance](#performance).

## Run

Pass the model ID, or the path of the first shard; Gufo finds the other.
DFlash2 decodes fastest; pass the drafter path that `gufo model install`
printed:

```sh
gufo serve llm --model qwen4-35b-a3b-q4 --speculative dflash2 \
  --dflash-model <path>/model.safetensors --sessions 2 --context 32768
```

Without the drafter, the weights' own multi-token prediction (MTP) head
needs no other file: `--speculative mtp`. `gufo bench` and `gufo prompt`
take that head from `--mtp-model`: pass the model's first shard.

## Two MTP heads

Qwen4 35B-A3B can draft with either of two MTP heads, with the same results:
the model checks every drafted token, so greedy output matches AR with both.

| Head | Where | Option | Generation (tok/s) | Drafts kept |
| --- | --- | --- | ---: | ---: |
| Built in (recommended) | `blk.40` of the weights | none, or `--mtp-model` set to the first shard | 82.1 | 56% |
| Separate | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | `--mtp-model PATH` | 75.9 | 51% |

As of December 4, 2026, Q4, `gufo bench -p 2048 -n 128` ([benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md)).
Both heads cost the same per draft, and the model keeps more built-in drafts.
Gufo converts Q4's Q5_K head and Q8's BF16 experts and HC mixers to Q8_0 at load.
Gufo also reads Bartowski's Q6_K GGUF with Q4_0 MTP weights. The separate file
serves tools that cannot read the built-in head.

## DFlash2

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
proposes seven tokens in one pass, choosing a path through its 16 best
candidates per position; one step checks them and keeps those the model
agrees with, so greedy output matches AR's. Its model card states no license;
`gufo model install` fetches it from RadixArk's repository, and Gufo
publishes no copy. Gufo quantizes the BF16 checkpoint (790 MB) to Q4_K_M when
it loads; `--dflash-model` takes its `model.safetensors` or the directory
holding it. The quantized matrices are byte for byte the ones llama.cpp's
`llama-quantize ... Q4_K_M` writes. To make a GGUF instead, for example for
llama.cpp, use `tools/models/qwen4_35b_a3b/convert_dflash2.py`.

The drafter reads the hyper-connection mix that the attention of layers 20,
24, 28, 32 and 36 consumes and attends causally within a block; so it reaches
its card's acceptance (GSM8K, thinking on, greedy: 5.8 tokens per step). A
converted GGUF records both (`dflash.target_feature`,
`dflash.attention.causal`); convert again a file made without them.

As of December 7, 2026, on Strix Halo: thinking off, greedy, 21 prompts of
384 tokens (code, JSON, repetitive output, math, SQL and mixed prose),
aggregate decode in tok/s, MTP from the built-in head:

| Users | Q4 MTP | Q4 DFlash2 | Q8 MTP | Q8 DFlash2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 98.7 | 129.1 | 59.0 | 77.0 |
| 2 | 130.7 | 163.3 | 79.7 | 91.8 |
| 4 | 158.5 | 191.9 | 89.5 | 101.8 |
| 8 | 184.9 | 219.9 | 99.4 | 114.1 |

DFlash2 gains most on code, JSON and math and least on open-ended prose; at
56K tokens of context, Q4 code answers decode 42 % faster and summaries 10 %
([benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md#dflash2-against-mtp-users-and-depth)).

## Decoding and thinking

Qwen4 decodes with AR, MTP or DFlash2. Its chat format differs from
Qwen3.8's: the reasoning effort is `low`, `high` (the default) or `xhigh`,
and turning thinking off sets it to `off`. Gufo maps `--reasoning-effort
minimal` and `low` to `low`, `medium` and `high` to `high`, and higher
efforts to `xhigh`.

## Performance

As of December 4, 2026, on Strix Halo, one user, 2,048-token prompts (Q4):

| Cached prefix (tokens) | Prompt (tok/s) | Generation, AR (tok/s) |
| ---: | ---: | ---: |
| 0 | 3,336 | 58.2 |
| 8,192 | 3,280 | 56.3 |
| 32,768 | 3,123 | 56.2 |

As of December 6, 2026, Q8 (`gufo bench -p 2048 -n 128`):

| Cached prefix (tokens) | Prompt (tok/s) | Generation, AR (tok/s) |
| ---: | ---: | ---: |
| 0 | 2,806 | 34.7 |
| 8,192 | 2,816 | 34.0 |
| 32,768 | 2,689 | 33.9 |

For speculative decoding see [DFlash2](#dflash2); for llama.cpp comparisons
and quality, the [benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md)
and [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).
