# Qwen3-Reranker-0.6B experiments

Decisions behind the current engine, made on the extension before the port
(November 27 and 28, 2026). Times are the served 40 × 1,070 request of
[BENCHMARKS.md](BENCHMARKS.md); quality rules are in [QUALITY.md](QUALITY.md).

## Taken

- **bf16 GEMM inputs with exact BF16 weights.** No weight is rounded.
- **One batch-invariant GEMM for every token count**, derived from Gufo's
  blocked BF16 WMMA GEMM: strictly sequential K, no split-K, one tile
  configuration. Served request 3.09 s to 1.96 s together with the next two
  items, with byte-identical margins.
- **Row pitch k + 64** for GEMM operands: a pitch that is an exact multiple of
  2 KB costs about 20% (16.6 against 28.1 TFLOPS in a GEMM lab). Exact.
- **Fused epilogues:** residual add in the O and down GEMMs, SiLU × up in the
  gate/up GEMM, qk-norm + RoPE + f16 K/V/Q fragment writes in the qkv GEMM.
- **Two-row head and last-layer trim.** Exact, with tests.
- **Packed varlen WMMA attention** (one launch per micro-batch) in place of
  per-pair launches of Gufo's Qwen3.8 causal kernel at d = 128: 1.96 s to
  1.53 s. It changed bits on purpose (softmax statistics per 32-key chunk in
  base 2, one 8-step QK chain, K rounded as `f16(RNE(fp32))`), so all three
  golden sets were re-qualified and a new byte baseline started.
- **Diagonal 16-key group on the VALU** ([FORWARD.md](FORWARD.md#wmma-zero-columns)):
  makes attention causally bit-invariant, attention 204 to 219 ms. Outputs
  moved by f16 rounding only; re-qualified.
- **Canonical tiling, shared prefix on by default:** the shared prefix is
  exact by construction. 0 of 447 margins changed; 1.48 s to 1.42 s.
- **Round 2, each step byte-identical** (0 of 447 margins differ, the served
  margin dump unchanged):

  | Step | Request |
  | --- | ---: |
  | Start (re-measured) | 1.41 s |
  | Row norms fused into the O and down GEMMs | 1.37 s |
  | Attention: `o *= corr` skipped when corr is 1, masks only where needed | 1.36 s |
  | Prompts tokenized on up to 8 threads (22 ms to 4 ms) | 1.34 s |
  | Attention: V fragments, then every other K fragment, read in full | 1.33 s |
  | Micro-batch 49,152 tokens (was 16,384): the request runs as one forward | 1.29 s |
  | GEMM raster group sized by weights (32 at k = 1,024, was 8) | 1.26 s |
  | Residual rows padded by 128 bytes | 1.26 s |

- **Spill-free GEMMs (core build, December 1, 2026).** With the Nix toolchain
  (ROCm 10.1, HIP Clang 24), the five 64 × 64 wave-tile GEMM instances with
  prefetch depth 3 kept 28 to 84 bytes per lane in scratch. The qkv and
  residual-norm epilogues now take depth 3 with the idle-wave skip at every
  token count, the others depth 2 (`Depth()` in `hip/rr_gemm.hpp`); no GEMM
  uses scratch. 0 of 447 margins changed; `qwen3_reranker_bench --profile`
  1.239 s to 1.217 s (`gemm_qkv` 310 to 288 ms), and the served request 2.1%
  faster than the extension build in 20 alternating pairs. Moving the token
  prefetch after the fragment build changed nothing; storing the next weight
  stage after the first K step made the spills larger.

- **GEMM operands without selects (December 26, 2026).** For every 64 WMMAs the
  GEMM loop ran about 530 other vector instructions, most of them exchanges,
  copies and selects that built the operands from half-wave halves. It now runs
  about 66, in three steps, each byte-identical (0 of 447 margins changed):
  - Weights are read whole from LDS: two loads in place of one load, four
    exchanges and eight selects.
  - A WMMA reads a token row from one half-wave only, so the partner lane holds
    the same row of the next K step, and one exchange in place brings it over.
    With one 16-byte half per register block instead, the qkv and residual-norm
    kernels spilled 60 to 540 bytes and gained at most 5%.
  - Loads take a scalar base and one 32-bit offset per lane, not a 64-bit
    pointer per row (another 2 to 4%).

  No GEMM spills, all use at most 232 VGPRs, and one kernel per epilogue serves
  every token count (short batches: see below). Four GEMM stages of the 40 × 1,070 request, same machine
  and build: 1,213 ms to 982 ms.

  | Served request (HTTP, two alternating pairs) | Before | After |
  | --- | ---: | ---: |
  | 40 documents of 600 words | 1.376 s | 1.174 s |
  | 8 documents of 600 words | 0.292 s | 0.248 s |
  | 8 documents of 600 words, 4 requests at once | 0.745 s | 0.633 s |
  | 40 documents of 60 words | 0.153 s | 0.129 s |
  | 8 documents of 60 words | 0.047 s | 0.041 s |

- **Attention operands without duplicate loads (December 26, 2026).** K and V
  fragments are WMMA A operands, read from one half-wave only. Two fragments now
  share one register block and one LDS load, with an exchange in place between
  them. The diagonal group moved to a loop of its own, so it no longer splits
  the P·V steps. Byte-identical, no spills; attention takes about 14% less time
  on 40 × 1,070 tokens (228 ms to 194 ms).

- **Attention: K and V staged in turn, loaded in one half-wave (December 26,
  2026).** Three changes, byte-identical (0 of 447 margins, packed and one by
  one), no spills. A chunk now has a K phase and a V phase, so LDS holds one
  chunk of each (16 KiB, was 32) and the kernel needs 226 VGPRs (was 251). Only
  the 16 lanes that a WMMA reads load a fragment, in place of an exchange across
  the half-waves after every second WMMA. The output rounding is a select, not
  a branch per value. In an isolated kernel the turns alone gain nothing (at
  most 1%), the turns with the half-wave loads 4 to 5%, the rounding about 1%.
  In the engine attention goes from 192 to 174 ms on 40 × 1,070 tokens and from
  467 to 441 ms on 8 × 4,000. Served (HTTP, two alternating pairs): 40 documents
  of 600 words 1.147 s to 1.122 s, 8 of them 1.4 to 1.9% faster, documents of 60
  words unchanged.

- **O and down in short batches (December 26, 2026).** The fused norm of a
  256-token tile runs in the one block that finishes last. Up to 1,280 tokens
  all blocks run at once, so the rest of the GPU waited for it, about 50 µs per
  stage. Such a batch now uses blocks of half the features and the separate norm
  kernel; the limit is two blocks per WGP. Byte-identical. One document of 130
  tokens: 13.4 ms to 10.8 ms; 8 of 130: 21.5 to 19.1; one of 1,070: 39.4 to
  36.8. Longer batches take the same path as before.

- **Residual add without a branch per element (December 26, 2026).** The O and
  down epilogues checked the row bound for each of a wave's 128 elements, so
  every residual load was waited for alone. A tile whose rows all exist now has
  no checks and loads 16 rows at a time; the last tile checks once per row. The
  bf16 rounding is a select. Byte-identical. O takes 126 ms instead of 136 on 40
  × 1,070 tokens (down unchanged), O 8.3 instead of 10.1 ms and down 11.2
  instead of 13.0 on 40 × 130.

- **Fewer instructions in the qkv epilogue (December 26, 2026).** Sine and
  cosine of an angle come from one `sincosf` (the same bits as `sinf` and
  `cosf` on all 524,288 angles), the norm's butterfly uses lane permutes instead
  of `__shfl_xor`, and a row's four stores share one address. Byte-identical;
  qkv 272 to 263 ms on 40 × 1,070 tokens. With the residual add above, served
  (HTTP, two alternating pairs, attention change included): 40 documents of 600
  words 4.2% faster, 8 of them 5.0 to 5.4%, documents of 60 words 4.7 to 7.2%.

- **Gate/up in blocks of half the features up to 256 tokens (December 26,
  2026).** One token tile is only 48 blocks for 20 WGPs. Byte-identical; the
  stage takes 2.5 instead of 2.8 ms on one document of 130 tokens, the whole
  request 5% less in the engine. Served, below 256 tokens in all: one document
  0 to 2% faster, two documents 6 to 7%, four one-document requests at once 4 to
  5%. The same blocks are slower from 512 tokens on.

- **Blocks of 128 tokens when a short batch ends in the first half of a 256-token
  tile (December 26, 2026).** Request time rose in steps of 256 tokens: 198
  tokens took 12.7 ms, 278 took 18.7, since the blocks of the last tile take as
  long as full ones with half of their waves idle. Up to 1,280 tokens, an odd
  number of 128-token tiles now runs gate/up and qkv in 128 × 128 blocks (gate/up
  27% faster at 257 to 384 tokens, qkv up to 25%), and between 513 and 1,024
  tokens O and down in 64 × 128 blocks (about 20%). Byte-identical. One document
  in the engine: 100 tokens 6 to 8% faster, 300 12%, 380 6 to 7%, 600 14 to 16%,
  850 8 to 9%, 1,150 2%; 200, 400, 700 and 1,000 tokens unchanged. Served, 278
  tokens: 18.5 to 16.6 ms, four such requests at once 11 to 12% faster. With an
  even number of tiles the same blocks lose up to 25% (gate/up at 130 to 256
  tokens) and above 1,280 tokens they queue.

## Not taken

- **hipBLASLt.** About 15% faster at some shapes, but its algorithm choice
  follows the token count, which changes bits.
- **NPU.** A BFP16 emulation fails the tolerances (`g120` mean 0.145 against
  0.030, tau 0.968, one of 8 top-1 changes), the linears alone would take 3.5
  to 5.3 s per request against 1.26 s for the whole request on the GPU, and a
  busy NPU slows the GPU reranker by 7 to 9%.
- **Q8_0 weights.** More drift (see llama.cpp in [QUALITY.md](QUALITY.md#results))
  and no compute gain.
- **Q as plain f16 rows** instead of the tile fragment layout: exact but
  slower attention (14.2 against 18.7 TFLOPS).
- **Attention with K and V straight from global memory**, without LDS and
  barriers: exact, about 5% less attention time on 1,070-token pairs (under 1%
  of the request), but 12 to 17% more on pairs of 130 and 300 tokens. Neither a
  prefetch of the first V chunk nor a diagonal step that loads one fragment
  ahead (which spills) recovers that. K alone from memory gains at most 2%, with
  a spill. Four query tiles per block instead of two: 4% slower.
- **What is left in attention.** Parts cut out of the isolated kernel, on pairs
  of 130 / 1,070 / 4,000 tokens: diagonal group 3 / 8 / 3%, exchanges 0 / 4 /
  4%, exponentials 0%, `o *= corr` 0 / 1 / 2%, barriers 1 / 4 / 4%, loading the
  next chunk and storing it to LDS 31 / 7 / 7%, all of them together 56 / 27 /
  20%. The exchanges are gone since. For the diagonal group,
  `v_dot2_f32_f16` would halve the instructions, but it does not round like two
  FMAs (38% of random sums differ, denormals are flushed). Four query tiles per
  block with K and V in turn: 3 to 4% slower than two. Loading one pair of
  fragments ahead: 8% slower.
- **The same split above 1,280 tokens:** 4 to 5% slower at 8 × 1,070, since the
  norm reads the residual from memory again. Half-size blocks alone, by features
  or by tokens: up to 60% slower for down, because every block reads its token
  rows again. Between 1,300 and 2,600 tokens the split with full-size blocks
  gains at most 2% of a request and would add a second limit.
- **qkv epilogue without the shared LDS stage.** The epilogue (qk-norm, RoPE,
  fragment writes) takes about 60 of the 275 ms of qkv at 40 × 1,070; without
  its sine and cosine about 10 ms less. Two waves that exchange their halves of
  a row, with a 4 MiB cos/sin table, are byte-identical but slower: 301 ms, 296
  ms with positions, slots and table rows loaded ahead, 348 ms as one loop over
  the rows.
- **What is left in the qkv epilogue.** Parts cut out of an isolated qkv GEMM of
  39,936 tokens, after the change above: the whole epilogue 18%, everything but
  its LDS stage 14%, sine and cosine 3%, the stores 3%. A 4 MiB table of sines
  and cosines gains nothing over computing them. Norm weights, positions and
  slots loaded ahead: no gain on 40 × 1,070, 5% more qkv time for one document
  of 130 tokens.
- **Gate/up epilogue** without row checks and with packed 32-bit stores: no gain
  (stores are not waited for). The stage runs at 41 TFLOPS.
- **A bigger GEMM wave tile:** needs more than 256 VGPRs and spills.
- **Transposing V store, interleaved qk-norm + RoPE chains** in the qkv
  epilogue: exact but slower (342 and 341 ms against 333 ms).
- **Prefetch depth 3 for every epilogue, residual pitch +256 bytes:** no gain.
- **Persistent kernel or stream-K:** change the summation order.

## Not exact, not taken

- **f16 GEMM inputs.** About 4 to 5 times lower drift in the emulation, but
  it rounds 75,227 projection weights to f16.
- **Shared prefix without canonical tiling.** Equal on all golden query sets,
  but not by construction: a zero-probability WMMA column flushes a denormal
  or -0 accumulator ([FORWARD.md](FORWARD.md#wmma-zero-columns)). Filling the
  prefix's pad slots with a pair's K/V fixed some query sets only.
- **Skipping the keys after the query inside the diagonal group:** `fma(0, v,
  -0)` is +0, and a -0 accumulator is reachable.

## Open

GEMM 74% and attention 54% of their ceilings, the whole request 67% (target
80% per path). The bounds named so far: the GEMM main loop's LDS fragment
reads, one barrier per 16 WMMAs and the 256-VGPR cap on the wave tile, plus
about 20 µs per block of epilogue work that one block per CU cannot hide (qkv
288 ms, O 156 ms and down 217 ms on the 40 × 1,070 request);
attention's register file (4 waves per SIMD), LDS reads and lane exchanges,
the diagonal VALU step (16 ms) and one barrier per 32-key chunk.
