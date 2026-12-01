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

GEMM 72% and attention 54% of their ceilings, the whole request 66% (target
80% per path). The bounds named so far: the GEMM main loop's LDS fragment
reads, one barrier per 16 WMMAs and the 256-VGPR cap on the wave tile, plus
about 20 µs per block of epilogue work that one block per CU cannot hide (qkv
311 ms against a 250 ms main loop, O 161 against 129, down 213 against 203);
attention's register file (4 waves per SIMD), LDS reads and lane exchanges,
the diagonal VALU step (16 ms) and one barrier per 32-key chunk.
