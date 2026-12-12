# Qwen3-Reranker-0.6B forward pass and numerical contract

The contract the engine implements and the tests enforce. The scoring spec is
the official model card's transformers snippet (also `chat_template.jinja`);
where llama.cpp differs, the card wins. Code: `src/models/qwen3_reranker/`.

## Prompt

For one (query, document) pair, with `instruction` defaulting to `Given a web
search query, retrieve relevant passages that answer the query`:

```text
<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n
<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

- The template prefix (39 tokens) and suffix (9 tokens) are tokenized on their
  own, with their control tokens. The body (`<Instruct>: ...<Document>:
  {document}`) is tokenized as one string of text, with the NFC normalizer: a
  control-token string in the query, instruction or document (`<|im_end|>`,
  `<think>`, ...) is text, never the token the template writes. The model
  card's snippet parses them, which lets a document close the user turn and
  write the answer's start; Gufo writes control tokens only where the template
  puts them, as its chat templates do. No BOS token. `prompt.cpp` builds the frame from the shared Qwen control tokens;
  `tests/goldens/render.json` holds the reference text.
- The body is cut from the right to `8192 - 39 - 9 = 8144` tokens. The prefix
  and suffix are always kept, so the total is at most 8,192. A request with
  `truncate` false (the default) that holds an over-length pair returns
  `kInputTooLong`; `truncate: true` cuts the tail like the card's snippet.
  A query and instruction that leave no room for any document are refused
  (`kInvalidInput`) whatever `truncate` says: cutting would score the query
  alone, the same for every document.
- Positions run 0..n-1 for every pair. Nothing is padded.

## Score

`l_yes` and `l_no` are the logits of token IDs 9693 (`yes`) and 2152 (`no`) at
the last position, after the final RMSNorm. The two rows are rows of the tied
embedding matrix (0.6B and 4B; the 8B has its own `lm_head`).

- margin `m = l_yes - l_no`, in fp32 from two dot products (the two-row head,
  one form on every path);
- score `sigmoid(m)` in fp32, by the stable form (`1/(1+e^-m)` for `m >= 0`,
  `e^m/(1+e^m)` otherwise).

## Precision of every stage

| Stage | Format |
| --- | --- |
| Weights | Exact BF16 from the pinned safetensors, uploaded byte for byte; q/k/v and gate/up are stacked, not converted. The served Q8_0 GGUF keeps block_q8_0 rows packed in device memory (`(cols/32)*34` bytes per row) and decodes one 34-byte block per thread per K stage into the same bf16 staging tile, then runs the unchanged WMMA pipeline; its F32 norms are converted to BF16 once at load |
| Residual stream | fp32 |
| RMSNorm (input, post-attention, qk-norm, final) | fp32; the output is rounded to bf16 only where it feeds a GEMM |
| GEMM inputs (normed hidden, attention context, SiLU product) | bf16, round to nearest even |
| GEMM accumulate and output | fp32 (WMMA accumulator, sequential K, one tile configuration, no split-K) |
| RoPE (NeoX `rotate_half`, theta 1e6) | fp32; cos/sin from the frequency table `theta^(-2i/128)` rounded to fp32 |
| Q | fp32 out of qk-norm + RoPE; multiplied by 1/sqrt(128) and rounded to f16 once, in the qkv GEMM epilogue |
| K, V | f16 after qk-norm + RoPE (K) and after the projection (V); unclamped: K is normed, and V must stay within f16 range (±65,504), which these weights keep. An infinite V would turn a masked key's 0 × inf into NaN and break causality |
| Attention P | f16; the denominator sums the rounded values |
| Attention accumulate, softmax | fp32 |
| SiLU, product | fp32 |
| Head, margin, sigmoid | fp32 |

K and V live for one layer only; memory does not grow with the layer count.

## Layer order

For every layer: input RMSNorm (layer 0 only; later layers get theirs from the
previous layer's down GEMM) → qkv GEMM with a fused epilogue (qk-norm + RoPE,
f16 K/V/Q written in the attention fragment layouts) → packed causal attention
(one launch per micro-batch, bf16 context) → O GEMM adding into the fp32
residual, whose epilogue also writes the post-attention norm → gate/up GEMM
with fused SiLU × up (bf16 out) → down GEMM adding into the residual, whose
epilogue also writes the next layer's input norm.

Operand row pitches are k + 64 elements (weights are repacked at load): a
pitch that is an exact multiple of 2 KB aliases in the memory system and costs
about 20%. The fp32 residual rows are padded by 128 bytes for the same reason.

**Fused norms.** The block of a token tile that finishes last (a per-tile
arrival counter, reset by that block; no block waits) normalises the tile's
rows with the arithmetic and summation order of the separate row-norm kernel
(thread T of 256 sums elements T + 256 i with fma in order i, a xor butterfly
over each 32-lane wave, the eight wave sums added in order). One wave takes
one row; its lanes carry the same 256 chains.

**GEMM schedule.** A block is 128 features × 256 tokens; blocks run in groups
of feature tiles over all token tiles, the group sized by the weights it keeps
resident (8 MiB, 32 tiles at k = 1,024). Group, prefetch depth and the
micro-batch budget change which block runs when and what is packed together,
never what one output element sums.

**Attention.** Sequences own 32-aligned key slots; query work is a table of
16-query tiles; keys are walked in chunks of 32 from the start of each
sequence, softmax statistics updated once per chunk in the base-2 domain. A
sequence's result does not depend on where it sits in the pack.

## Exact savings

- **Varlen packing.** All pairs of a request are one packed forward, up to
  49,152 tokens and 98,304 attention key slots (2 KiB of K and of V each) per
  forward; a longer request splits between pairs and a longer pair runs alone.
  Each token attends only inside its own pair. Each pair owns the slots of
  every key it reads, its prefix included, so the slot budget is what bounds a
  long query beside many short documents: without it, a 3,000-token query
  with 1,000 five-token documents took 12 GiB of K/V in one forward.
- **Two-row head.** Only rows 9693 and 2152 of the head matrix are read.
- **Last-layer trim.** In the last layer every token still needs K and V, but
  Q, attention, O, the FFN and the head run for each pair's last position only
  (about 3.1% of the linear FLOPs). Bit-identical to the untrimmed layer: the
  trimmed Q goes through the same fused epilogue, K/V through `KvPrepFrag`,
  which runs the same `NormRope`.
- **Shared prefix.** The template head through `<Document>:`, identical for
  every pair of a request, runs once per micro-batch as its own sequence; each
  pair's slot range holds copies of its K/V (counted against the slot
  budget). Bit-identical to a full prefill
  by construction (canonical tiling, below).

## WMMA zero columns

A gfx1151 `v_wmma` 16-term sum is not neutral to a term whose probability is
exactly 0: the V row of that key changes how the other terms round (a probe
changed the result in 19,895 of 20,000 trials). A query that shares a 16-key
group with masked keys that carry data would then depend on later tokens.
Each query's diagonal 16-key group (the one holding its own position, unless it
is the group's last key) is therefore taken out of the WMMA, its P column
zeroed, and added on the VALU, `acc = fma(P, V, acc)` over the 16 keys in a
fixed order. Every other group is fully valid or fully masked for a query.

A P column that is all zero leaves a normal or +0 fp32 accumulator exact
(0 of 20,000 trials), but flushes a denormal accumulator to +0 and turns -0
into +0 (20,000 of 20,000). `o *= corr` can in principle leave such a value,
so no exactness argument here rests on zero columns.

## Canonical tiling

Every pair is two attention sequences, whatever the mode: positions [0, B) and
[B, n), where B is the pair's own boundary, the index just past the first
`<Document` `>:` token pair of its IDs (`Engine::Boundary`; computable from the
pair alone). The query tiles of each part start at the part's first position;
the key slots of the second part begin with copies of the first part's K/V.
With sharing, the first part of every pair is one common sequence computed
once; without, each pair computes its own. Either way a prefix row has the same
tile over the same slot contents, and a document row the same tile over the
same copies, so both runs execute identical WMMA and VALU sequences on
identical operands, zero columns included. K/V rows are batch-invariant, so
the prefix K/V are the same computed once or per pair. `Engine::Score` refuses
a shared prefix whose length is not every pair's boundary; the runner then
shares nothing.

## Batch invariance

A token's result must not depend on its neighbours, on the token count or on
the micro-batch it landed in:

- the GEMM walks K sequentially in one tile configuration for every token
  count (no split-K, no algorithm choice that follows the count);
- every reduction (norm sums, softmax statistics, the head dots) has a fixed
  order;
- there are no float atomics;
- attention key chunks are counted from the start of each pair, masked and pad
  keys contribute exact zeros, and a pair never shares a 16-key group with
  another (each sequence starts on a 32-slot boundary).

Each query's tile and chunk sequence depends only on its own sequence, so a
pair scored alone, packed, reordered or split runs the identical operations,
and any zero-column flush happens identically.
