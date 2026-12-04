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
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | A separate MTP head (optional; see [Two MTP heads](#two-mtp-heads)) |
| A DFlash2 GGUF you convert (see [DFlash2](#dflash2)) | DFlash2 (optional) |

```sh
gufo model install qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

It installs the weights and the image projector. Q8 needs about 62 GB for
the weights and runs at about half Q4's generation speed; see
[Performance](#performance).

## Run

Pass the model ID, or the path of the first shard; Gufo finds the other.
The weights carry the model's multi-token prediction (MTP) head, so
`--speculative mtp` needs no other file:

```sh
gufo chat --model qwen4-35b-a3b-q4
gufo serve llm --model qwen4-35b-a3b-q4 --speculative mtp \
  --sessions 2 --context 32768
```

`gufo bench` and `gufo prompt` take the head from `--mtp-model`: pass the
model's first shard to use its own.

## Two MTP heads

Qwen4 35B-A3B can draft with either of two MTP heads, with the same results:
the model checks every drafted token, so greedy output matches AR with both.

| Head | Where | Option | Generation (tok/s) | Drafts kept |
| --- | --- | --- | ---: | ---: |
| Built in (recommended) | `blk.40` of the weights | none, or `--mtp-model` set to the first shard | 82.1 | 56% |
| Separate | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | `--mtp-model PATH` | 75.9 | 51% |

As of December 4, 2026, Q4, `gufo bench -p 2048 -n 128` on Strix Halo. Q4's
built-in head is Q5_K in the GGUF; Gufo converts it to Q8_0 at load, so both
heads cost the same per draft, and the built-in one proposes tokens the model
keeps more often. The separate file is only needed by tools that cannot read
the head from the weights. Q8's built-in head is BF16; Gufo converts its
experts and HC mixers to Q8_0 at load.

## DFlash2

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
proposes seven tokens in one pass, choosing a path through its 16 best
candidates per position; one step checks them and keeps those the model
agrees with, so greedy output matches AR's. Its model card states no license,
so Gufo publishes no converted file and `gufo model install` does not fetch
it. Convert the checkpoint yourself (BF16 safetensors, 790 MB) with
llama.cpp's `gguf-py`, then quantize it with llama.cpp:

```sh
PYTHONPATH=<llama.cpp>/gguf-py python3 tools/models/qwen4_35b_a3b/convert_dflash2.py \
  <RadixArk/Qwen4-35B-A3B-Dflash2 snapshot> \
  <UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf> \
  Qwen4-35B-A3B-DFlash2-BF16.gguf
llama-quantize Qwen4-35B-A3B-DFlash2-BF16.gguf \
  Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf Q4_K_M
gufo serve llm --model qwen4-35b-a3b-q4 --speculative dflash2 \
  --dflash-model Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
```

The drafter reads five of the model's layers: the hyper-connection mix that
the attention of layers 20, 24, 28, 32 and 36 consumes. With these features
it reaches the acceptance its card reports (GSM8K with thinking on, greedy:
5.8 tokens per step); the mean of the four residual streams, which the
Flash-Next drafter reads, reaches 3.7. Its attention within a block is
causal. The converter records both in the GGUF (`dflash.target_feature`,
`dflash.attention.causal`), so convert again a file made without them.

As of December 5, 2026, on Strix Halo, one user, 256 generated tokens with
thinking off (HTTP decode):

| Prompt | AR (tok/s) | MTP (tok/s) | DFlash2 (tok/s) |
| --- | ---: | ---: | ---: |
| English chat | 57.0 | 86.3 | 90.4 |
| Korean chat | 57.0 | 65.0 | 72.0 |
| Summary | 56.3 | 91.1 | 95.0 |
| JSON | 57.1 | 99.9 | 133.5 |
| Code | 57.1 | 102.4 | 138.2 |
| Math | 57.1 | 101.1 | 160.5 |
| All six | 56.9 | 88.5 | 105.6 |

MTP uses the model's built-in head.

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

With the built-in MTP head, Q8 generates 42.7 tok/s with no cached prefix.

With MTP see [Two MTP heads](#two-mtp-heads). For llama.cpp comparisons and
quality measurements see the [benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md)
and [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).
