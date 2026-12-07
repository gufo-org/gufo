# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. Gufo runs its Q4 and Q8 GGUFs, optionally with the model's own
multi-token prediction (MTP) head.

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (two shards) | Text, and the model's MTP head (Q4) |
| `UD-Q8_K_XL/*` (two shards) | Text, and the model's MTP head (Q8) |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | A separate MTP head (optional; see [Two MTP heads](#two-mtp-heads)) |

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

As of December 4, 2026, Q4, `gufo bench -p 2048 -n 128` on Strix Halo (see
[benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md)). Q4's built-in
head is Q5_K in the GGUF; Gufo converts it to Q8_0 at load, so both heads cost
the same per draft, and the built-in one proposes tokens the model keeps more
often. The separate file is only needed by tools that cannot read the head from
the weights. Q8's built-in head is BF16; Gufo converts its experts and HC
mixers to Q8_0 at load.

Gufo also reads the built-in MTP head in Bartowski's Q6_K GGUF, which uses
Q4_0 for some MTP weights.

## Decoding and thinking

Qwen4 has no DFlash2 drafter yet; use AR or MTP. Its chat format differs from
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
