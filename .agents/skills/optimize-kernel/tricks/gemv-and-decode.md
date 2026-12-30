# Quantized GEMV & Batched Decode (`M = 1..64`)

Decode GEMVs (`M = 1`) are 80–98% DRAM-bandwidth-bound on RDNA 3.5 (`210–239 GB/s` achieved vs `240–247 GB/s` peak). Between `M = 2..64`, kernels transition from DRAM-bound → L1/L2 activation-thrash-bound → VALU-bound → WMMA territory.

## 1. Multi-row weight sharing, `kTokens` specialization & ragged/masked groups

- **Mechanism:** Reading weights once and dotting against `M = 2..8` verification or batched rows amortizes DRAM weight traffic nearly linearly until VGPRs spill or activations thrash L1/L2.
- **When it wins:**
  - **Compile-time `kTokens` specialization (`rows = 1..8`):** Removes dynamic loop overhead and cuts VGPRs (e.g., `MoeDownGroup<2..4>` dropped `100 → 73–81` VGPRs, jumping `3 → 4` blocks/WGP).
  - **Masked 16-row padded pass for `9..15` ragged rows:** Stages zeros and masks stores for padded rows, avoiding a separate 8-row + tail pass that reads weights twice (0.62–0.88× GEMM time, −7% C2 decode, bit-exact).
  - **Ragged multi-row Q8 groups (`17..36` rows):** Handles odd concurrency cohorts without dropping to slow fallbacks.
  - **2 rows/wave on long-K (`K > 4096`) multi-token calls:** Cuts `dense_down` (`3072×12288`) at `rows = 3` by −33% (`144 → 214 GB/s`).
  - **Cooperative 4 KiB LDS wave-per-token F16 `SmallGemm` (`m >= 512, k % 2048 == 0, n = 1..8`):** 44–55 VGPRs (16 waves/SIMD), 1.38×–3.32× faster across `n = 1..8`.
  - **One-row kernels extended to `rows = 2..8`:** Faster one-row kernels gave Qwen4 35B-A3B UD-Q8_K_XL +9.8% decode without a drafter, but only +1.2% with MTP and +1.3% with DFlash2, because verification passes kept the old kernels. Extending them to eight rows, with faster drafts, brought that to +5.6% and +4.8%, bit-identical.
- **Anti-patterns & reopening:**
  - 2–4 rows/wave on single-token BF16 (`171 → 106–145 GB/s`) or short-K Q4_K/Q5_K/Q6_K (1 row/warp won +1.2–1.6% AR).
  - Oversized batch specializations (e.g. `<40>` columns or `8`-way Markov screen): register/I-cache bloat regressed C8 — capping at `<20>` / `<4>` (two fast passes) won.
  - Pushing scalar `dp4a` GEMV past the compute crossover (`M = 16..32` on wide `Q6_K` heads is VALU-bound; switch to WMMA).
- **Numerics:** Every multi-row specialization must preserve the exact single-row per-element FMA/reduction tree so `AR == speculative == batched` stays bit-identical.

## 2. LDS activation staging (`sx`) at `M = 3..8` vs L1/register at `M = 1..2`

- **Mechanism:** Specializing `M = 3..8` can cut VGPRs enough to triple occupancy, causing many concurrent waves to redundantly re-read `x` and **thrash L1/L2**. Staging `x` once per workgroup into bank-conflict-free LDS cuts global `x` loads by ~8× and eliminates register spills.
- **When it wins:** `M = 3..8` dense Q8 GEMVs and `lm_head` screens (`ScreenKernel<8>` dropped from `256 VGPRs + 8 spills → 137 VGPRs, 0 spills`, `5.84 → 2.4 ms`, lifting MTP +13% and C8 +6%).
- **Anti-patterns & reopening:**
  - `M = 1..2` or narrow-K shapes where L1 already holds `x` (extra LDS barriers and hoisting `qw[kRows][16]` hurt occupancy and regressed −1.5–4%).
  - Multi-phase compact LDS staging to save a few KiB of LDS: extra barriers cost −3–5%.
- **Numerics:** Bit-exact.

## 3. Software-pipelined load-ahead (latency vs occupancy)

- **Mechanism:** Keeping 4–16 independent K-blocks in flight hides DRAM/MALL latency in single-token decode.
- **When it wins:**
  - `M = 1` Q8_0 dense GEMVs (4–5 blocks in flight), `M = 1` small MALL-cached HC down tiles (2–4 iters), vector 8-byte loads for F16/BF16 `SmallGemm` (router/alpha/beta 1.7–2.1× faster).
- **Anti-patterns & reopening:**
  - Deeper read-ahead at `M = 2..8` or on complex K-quants (`Q4_K`/`Q5_K`/`Q6_K` 2–16 block prefetch regressed −8–12% from VGPR/occupancy loss, and compile-time unrolling MoE chunk loops actually *reduced* loads in flight!).
  - Prefetching when already at 90–96% DRAM peak.
  - Loads in inline assembly whose wait is a separate statement: the compiler doesn't know that their registers are still to be written and reuses them in between (here: a wrong address, a memory fault only after an unrelated change). Put the loads and their `s_waitcnt` in one block.
  - An optional kernel argument that every block loads and tests, null for most launches (here a progress counter for a read-ahead that follows the step): 0.45% of a decode step on the model that never used it, with the same registers and scratch, so `check-kernel-resources.py` shows nothing. Make the argument's type a template parameter with an empty default, so that launches without it keep the old kernel ([measured](../../../../docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md#sampled-prose-with-dflash2-december-29-2026)).
- **Numerics:** Unrolling lets `-ffast-math` split a single accumulator into two, breaking bit-exactness — pin FMA order explicitly.

## 4. Dequantization ISA tricks & the compute crossover to INT8/FP16 WMMA

- **When it wins:**
  - **Force-inline per-format `QuantWarpBlockDot`:** Eliminating runtime sub-block type switches gained +1.2–1.6% AR across 0–128K.
  - **Exact integer multiply/mask for Q5 high bits** (removing shifts); **SWAR `__vcmpne4` + `__vsub4`** for IQ2/IQ3 sign expansion (`71 → 23` VALU); **`v_fma_mix_f32`** on single-token MXFP4; **DPP `row_xmask` + `v_permlanex16`** replacing `__shfl_xor` (avoids `ds_bpermute` LDS round trip).
  - **INT8 WMMA crossover at `M = 9..48` (`Q6_K` head & `Q8_0` verification):**
    - `Q6_K` vocab head (`248K×2048`): 32 rows/WG decoded once into LDS + INT8 WMMA runs **4× faster** than `dp4a` at 16–32 rows.
    - **1-row DRAM-roof chain companion:** Because WMMA loses at `M = 1` (`2.01 vs 1.78 ms`), pair it with a 1-row chain kernel that runs row `r`'s 128 FMAs in the exact WMMA order (`1.76 ms` at DRAM roof AND `memcmp`-identical to 2–32-row WMMA!).
    - **Packed last tile for batched `Q8_0` WMMA (`9..48` rows):** Packs two K8 partials into columns `0–7` and `8–15` of one K16 WMMA (`−10–12%` at 24 rows, bit-identical to 1-row launches).
  - **Wave64 Q4 4-token row-first FMA schedule:** Faster than Wave32 on batched Q4 gate/up (preserve separate 32-lane reductions).
- **Anti-patterns & reopening:**
  - **Branchless `v_perm_b32` LUTs replacing 64-byte L1-resident tables (`kV[16]` for MXFP4/IQ2):** Regressed end-to-end across multiple models because decode is DRAM-bound and L1 hits beat extra VALU/VGPR pressure.
  - **Zero-skip branches** (`while (bits)` / `if continue`) in MoE down dots: warp divergence regresses verify steps vs branchless loads.
  - **WMMA at `M = 1..4` verification** when split GEMV already runs at `1.00–1.10×` single-token time, or **WMMA Q4 Cauchy-Schwarz screen** (tied scalar LDS at DRAM roof while looser F16 margin grew candidate counts).
  - **Separate `k_quant` activation launch at `M = 1`:** Adds hundreds of launches/token (−3% decode); fuse into producer or quantize inline.
