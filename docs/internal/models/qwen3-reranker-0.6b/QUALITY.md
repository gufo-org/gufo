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

## GEMM operator check

`qwen3_reranker_gemm_ops_test` needs a GPU but no model. It compares the BF16
GEMMs with an fp64 sum over the same operands (within √k fp32 roundings) at
ragged token counts from 1 to 1,025 and K of 1,024, 1,056, 2,048 and 3,072. It
also checks that a row has the same bits alone and in a batch, that the fused
residual add and SiLU product equal the plain output put through the same
arithmetic, that the padding rows of the input (NaN in the test) do not matter,
and that nothing is written after the last row. The residual add with the row
norm is checked on both sides of the token count where its kernels change: exact
residual bits, the norm against fp64, and equal bits for the same rows at every
batch size. In the qkv stage K and V must equal the plain GEMM followed by the
separate epilogue kernel, and Q rows must have the same bits at every batch size.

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
