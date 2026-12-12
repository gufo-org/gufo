# Qwen3-Reranker-0.6B quality

**Gufo's margins stay within 0.10 of an FP32 transformers reference on every
golden pair (mean 0.015 to 0.018), with the reference's top-1 on every query,
and every score is the same bits however the documents are packed, ordered or
split.** [Implementation notes](README.md) · [Forward pass](FORWARD.md) ·
[Benchmarks](BENCHMARKS.md)

The numbers below were measured on the extension build this port comes from
(`c9fe5fd`'s code, extension commit `f79ca8d`, on Gufo `f79f98a0`, gfx1151),
and reproduced on December 1, 2026 by the core build on Gufo `9ed257a7`:
`qwen3_reranker_engine_test --model DIR --full` printed the same values and
passed every check, and the byte gate found all 447 margins bit-identical to
the extension built on the same revision and toolchain (README, "Numerical
contract"). Re-run both before quoting them for a new revision.

Since then the query, instruction and document are tokenized as text
(FORWARD.md, "Prompt"). That changed the IDs of the ten golden pairs whose
documents quote Qwen control tokens; `run_official.py refresh` reran their
fp32 references (torch 2.14.1, transformers 5.17.0, recorded in
`PROVENANCE.json`), and the results below are from the core build after that
change.

## Reference

Transformers in fp32 (`Qwen3ForCausalLM`, `dtype=float32`, sdpa attention, on
CPU), one pair per forward, no padding, on the official BF16 weights at
`e61197ed`; torch 2.15.0, transformers 5.24.1 (the ten pairs rerun for text
tokenization: torch 2.14.1, transformers 5.17.0, listed in each set's
`PROVENANCE.json`). Compared on the margin
`l_yes - l_no`, not on the saturating probability.

Three golden sets in `src/models/qwen3_reranker/tests/goldens/`, all built
from sections of Gufo's own documentation at `c14cef2d` with original queries
(`PROVENANCE.json` records each passage's file and section):

| Set | Pairs | Content |
| --- | ---: | --- |
| `g120` | 120 | 12 queries × 10 documents; 3 pairs cut at the 8,192-token cap |
| `g40` | 320 | 8 queries × 40 documents, 200 to 900 tokens each |
| `long` | 7 | One query; ladder prefixes of 1,072 to 6,198 tokens, and one long document under three ids, each cut to the same 8,192 tokens |

`hf_ids.json` holds the reference IDs of every pair (the HF tokenizer for the
template, and the same tokenizer without its added tokens for the body) and
`ref_fp32.json` the reference margins (`reference/run_official.py goldens`,
then `refresh`).

## Tolerances

Derived as about twice the worst value of a CPU emulation of this engine's
precision (bf16 GEMM inputs, exact BF16 weights, f16 Q/K/V/P, fp32 elsewhere),
so a correct engine passes with room for accumulation-order differences while
a real defect (template, token, truncation, scale or mask) lands far outside.
The emulation measured mean 0.0153 / p99 0.045 / max 0.047 on `g120` and
0.0195 / 0.061 / 0.075 on `g40`.

| Rule | Limit |
| --- | --- |
| Every pair, `abs(margin - fp32 margin)` | ≤ 0.15 |
| Mean over a set | ≤ 0.030 |
| p99 over a set | ≤ 0.10 |
| Pairs of 1,000 tokens or more | ≤ 0.10 |
| Documents whose fp32 margins differ by more than 0.15 keep the fp32 order | No violation |
| Top-1 equals the fp32 top-1, unless the fp32 top-2 gap is below 0.15 | Every query |
| Top-5 and top-10 sets, outside 0.15 of the cutoff | Equal |
| Kendall tau on 40-document queries | ≥ 0.98 |
| Token counts equal the HF reference | Every pair (the NFD pair is 705 tokens) |

## Results

`qwen3_reranker_engine_test --full`:

| Set | Pairs | Mean | p99 | Max | Rank rules |
| --- | ---: | ---: | ---: | ---: | --- |
| `g120` | 120 | 0.0174 | 0.0638 | 0.0675 | 0 gap violations, top-1 12/12, top-5/10 equal |
| `g40` | 320 | 0.0184 | 0.0603 | 0.0999 | 0 gap violations, top-1 8/8, top-5/10 equal, tau mean 0.9946, min 0.9897 |
| `long` | 7 | 0.0153 | 0.0261 | 0.0261 | 0 gap violations, top-1 equal; no growth with length |

Every row passes every tolerance. For scale, llama.cpp with Q8_0 weights
(Vulkan build) against the same reference on `g40`: mean 0.129, p99 0.59, max
0.74, tau mean 0.968 (min 0.928), and 100 of 6,240 document pairs in a query
reorder, up to 0.49 apart in fp32. Its NFD document has 717 tokens against the
reference's 705.

## Q8-quantized weights

The served Q8_0 GGUF, published by ggml-org and not by Qwen
(`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` revision
`a02f48bb`, `qwen3-reranker-0.6b-q8_0.gguf`, 639,153,184 bytes, sha256
`22c9979c...a48` in `models.lock.json`) does not claim BF16 parity and is
not held to the tolerances above. Measured on CPU with torch `2.15.0+cpu`
and transformers `5.27.1`: the Q8 run dequantizes the GGUF file bytes
(block_q8_0: fp32(d) * qs, the same formula the device GEMM implements) and
the BF16 run casts the official checkpoint, both in fp32, over the same 330
golden token-id inputs (every `g40` pair plus the ten `g120` `q00` pairs).
The harness reproduces the committed fp32 margins to 1e-5, so the deltas
below are the quantization effect alone. Compared on the margin
`l_yes - l_no`, Q8 against the BF16 run of the same inputs:

| Set | Pairs | Mean | p99 | Max | Top-1 | Top-5 | Order flips (> 0.15) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `g40` `t00` | 40 | 0.152 | 0.457 | 0.548 | agrees | 4/5 \* | 0/759 |
| `g40` `t01` | 40 | 0.123 | 0.361 | 0.398 | agrees | 5/5 | 0/756 |
| `g40` `t02` | 40 | 0.084 | 0.270 | 0.299 | agrees | 5/5 | 2/747 |
| `g40` `t03` | 40 | 0.084 | 0.329 | 0.394 | agrees | 5/5 | 0/765 |
| `g40` `t04` | 40 | 0.086 | 0.301 | 0.365 | agrees | 5/5 | 1/754 |
| `g40` `t05` | 40 | 0.114 | 0.305 | 0.309 | agrees | 5/5 | 2/761 |
| `g40` `t06` | 40 | 0.076 | 0.187 | 0.194 | agrees | 5/5 | 0/747 |
| `g40` `t07` | 40 | 0.083 | 0.194 | 0.203 | agrees | 5/5 | 0/761 |
| `g120` `q00` | 10 | 0.210 | 0.376 | 0.377 | agrees | 5/5 | 0/42 |
| all | 330 | 0.104 | 0.373 | 0.548 | 9/9 | 8/9 exact | 5/6,092 |

\* `t00` rank 5 is a three-way near-tie in the BF16 run (`d26` 1.703,
`d31` 1.742, `d02` 1.739, within 0.04); Q8 keeps the three in the same band
and permutes them, which the 0.15 cutoff rule below excuses, like the BF16
gate does. No margin changes sign (0/330 flips); the served
`relevance_score` (sigmoid) moves by 0.003 on average and 0.092 at most. The
5 order flips are all deep in the irrelevant tail (both documents sigmoid at
or below 0.008, BF16 gaps 0.17 to 0.23); no top-5 set changes because of
them.

The derived gate for the quantized path, Q8 against BF16 on the same
inputs, with about twice the worst value observed above as headroom:
every pair within 1.0 of margin, the same top-1 on every query (unless the
BF16 top-2 gap is below 0.15), and the same top-5 sets except documents
within 0.15 of the cutoff. Pairwise order in the far tail is not gated: the
5 flips above are the measured behavior, not parity. The BF16 gate stays
exactly as above; a Q8 run must never be reported against it.

Weight residency (loader-accounted device bytes, no pitch padding on the Q8
side): BF16 1,235,593,216 bytes (1.1507 GiB) against Q8 633,073,984 bytes
(0.5896 GiB), saving 602,519,232 bytes (48.8%). The Q8 device bytes are the
GGUF tensor bytes plus the F32-to-BF16 norms; nothing is expanded to BF16.
The numbers above are CPU measurements of the quantization effect; on-device
Q8 serving and the byte counts on a device were not measured here (no
`gfx1151` device on the measuring host).

There is no converter and no alternate packed container: the engine consumes
the pinned GGUF's tensor bytes as published. A self-made packing would be a
second mechanism for the same job and a second place to get the fp16 scale
decode wrong.

## Tokenizer

`qwen3_reranker_prompt_test --model DIR` checks the IDs of all 447 golden
pairs against `hf_ids.json`, including the six truncated pairs and the NFD
pair (705 tokens), each pair's truncation against the reference, a body of
exactly 8,144 tokens uncut and one token more cut, that control-token strings
in the query, instruction and document are text, that the separately
tokenized head
through `<Document>:` equals the in-pair tokens (the shared-prefix condition),
and that truncation keeps the suffix and caps the pair at 8,192 tokens.
Without a model it checks the rendered prefix, suffix and body against
`render.json`.

## Exactness guarantees

Bit for bit, in the default configuration, by `qwen3_reranker_engine_test`:

| Guarantee | Check |
| --- | --- |
| A pair packed with others equals the pair alone | `packed == alone (16 pairs)` |
| Document order does not matter | `reversed document order`, `shuffled document order, seed 1`, `seed 2` |
| Any split of a request into calls gives the same scores | `request split in two at 1, 5, 8, 15` |
| Any micro-batch budget gives the same scores | `microbatch budget 1300 tokens`, `4000 tokens`, `key-slot budget 2048 (full prefill and shared prefix)` |
| The trimmed last layer equals the untrimmed one | `last-layer trim == untrimmed` |
| The shared prefix equals each pair's own prefill | `<set>: prefix reuse == full prefill` (all 21 query sets) |
| Cancellation reports cancelled and leaves the next request unchanged | `cancelled request reports kCancelled`, `request after a cancelled one is unchanged` |
| The same 8,192 tokens score identically wherever they sit in the pack | `packing/determinism ...` (`--full` only) |

## Against other rerankers

Reference implementations in fp32 on CPU, each input capped at 1,024 tokens,
one instruction (the card's default), nDCG@10 with 95% bootstrap intervals
over queries (10,000 resamples). SciFact: 100 of the 300 BEIR test queries,
BM25 top 20 reranked. These are the models' own scores, not Gufo's.

| Model | `g40` (8 queries) | `g120` (12 queries) | SciFact (100 queries) | TFLOP per 40 × 1,070 request |
| --- | --- | --- | --- | ---: |
| Qwen3-Reranker-0.6B | 0.852 [0.816, 0.887] | 0.957 [0.932, 0.978] | 0.739 [0.666, 0.808] | 43.0 |
| Qwen3-Reranker-4B | 0.888 [0.843, 0.933] | 0.956 [0.924, 0.982] | 0.759 [0.685, 0.828] | 324.5 |
| bge-reranker-v2-m3 | 0.819 [0.779, 0.864] | 0.943 [0.909, 0.974] | 0.738 [0.663, 0.809] | 31.2 |
| gte-reranker-modernbert-base | 0.864 [0.825, 0.900] | 0.943 [0.908, 0.974] | 0.753 [0.681, 0.822] | 12.6 |
| mxbai-rerank-base-v2 | 0.858 [0.823, 0.894] | 0.952 [0.924, 0.978] | 0.746 [0.676, 0.816] | 32.6 |
| BM25 alone | n/a | n/a | 0.633 [0.557, 0.706] | n/a |

No smaller model is significantly ahead of the 0.6B on any set. The only
significant gain is the 4B on `g40` (+0.036, paired interval +0.012 to
+0.076) at 7.5 times the compute. All five improve on BM25 by 0.105 to 0.126.
The samples are small and the golden labels are one author's judgement, so
"not significant" means "cannot tell".

## Not covered

Intra-pair chunking (a pair always runs in one forward), a custom instruction
against HF token goldens, the 4B and 8B models, other GPUs.
