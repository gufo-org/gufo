# WMMA & Prefill GEMM (Dense, Quantized, LoRA & Library vs Native)

Once batch size reaches `M >= 1024`, dense and MoE prefill GEMMs shift from DRAM-bound to **LDS → WMMA inner loop + dequant VALU + barrier cadence + VGPR occupancy** bound (remember: WMMA and VALU serialize on RDNA 3.5!).

## 1. Scale-folded FP16 WMMA beats INT8 WMMA on RDNA 3.5

- **Mechanism:** On `gfx1151`/`gfx1150`, INT8 WMMA (`56.9–59.7 TOPS`) is **not faster** than FP16 WMMA (`55.1–57.6 TFLOPS`). With per-32-element block scales, INT8 WMMA must accumulate into temporary tiles and run per-block F32 scale FMAs (serializing with WMMA, with no packed F32 ops!), capping real throughput around ~24–39 TOPS and adding activation quantization error (~4–5.5e-3). Folding the F16 block scale directly into F16 B weights lets FP16 WMMA accumulate straight into `acc`, deleting temporary tiles and all per-block scale FMAs.
- **When it wins:**
  - Dense Q8→F16 GEMMs (`29–30 → 38.6–39.5 TFLOPS`, +8–32% kernel, +9–13% prefill, ~99% of sustained TDP ceiling!).
  - MoE `block_fold` (1-block direct WMMA accum: +3.9% prefill).
  - Drafter prefill injection (replacing int8 `12–16 TOPS` with F16 WMMA `31 TFLOPS` cut time >2× AND improved accuracy/acceptance).
- **When INT8 / W8A8 still wins:** Specific narrow/HC shapes where F16 rows bloat traffic/error (e.g., `2048×8192` HC down) or wide-M `Q6_K` decode heads (`M = 16..32`). When keeping per-block F32 scales for bit-exactness, replicating 4 scale copies unlocks VOPD dual-issue (`128 → 45 dual + 39 single FMACs`).
  - **Integer sum to float without a conversion:** Start each block's `iu8` accumulator at `0x4B400000`, the bits of `1.5 × 2^23`. While the sum stays below `2^22` in magnitude, the result read as a float is exactly `1.5 × 2^23 + sum`, so one subtraction, which can dual-issue, replaces `v_cvt_f32_i32` (−1 to −4% kernel time, bit-identical). Exclude that subtraction from fast-math (`#pragma clang fp reassociate(off) contract(off)`).
- **Numerics:** Scale-folding into F16 changes rounding slightly (KL `~7e-5–1e-4`); verify against F32 oracle before keeping (chunk invariance and `spec == AR` stay exact).

## 2. Half-wave WMMA A-operand sharing & inline word-operand WMMA

- **Mechanism:**
  1. `v_wmma_f32_16x16x16_f16` reads A row `r` from only one half-wave (`r` even, `r+16` odd). Each lane decodes half a K16 fragment and exchanges the other half via `v_permlanex16` (`old = 0U`, `fi = true`) — halving dequant VALU with zero weight LDS staging.
  2. Packing 32-bit words into `struct Fragment` or inline `v_wmma_f32_16x16x16_f16` deletes 128–256 `v_bfi_b32` / `true16` packing instructions emitted by Clang 24 on `half16`.
- **When it wins:** Quantized routed/dense prefill GEMMs (`Q5_1`/`Q8_0` loop VALU/WMMA dropped `11 → 4.6`, +22% TFLOPS; `IQ1_S`/`IQ2` −2.5–5.6%, bit-identical).
- **Anti-patterns & reopening:** Do NOT apply `v_permlanex16` swaps to cheap coalesced `ds_load_b128` LDS activation reads — `ds_load_b128` is cheaper than 12 VALU ops (−5% to −29%). Use it to halve expensive *dequantization*, not LDS loads.
- **Numerics:** Bit-identical.

## 3. LDS bank-conflict XOR swizzling (beats `+16 B` padding on RDNA 3.5)

- **Mechanism:** Because RDNA 3.5 serves lanes `0–7` and `16–23` together on `ds_load_b128`, classic `+16 B` row padding (`72` halves for 64-elem rows) still suffers **~51% LDS bank conflicts** (37% of all wait cycles)! Pitch `80` is conflict-free but adds +4 KiB LDS and can drop occupancy.
- **When it wins:** Unpadded pitch `64` + **XOR swizzle `chunk ^ (row & 7)`** (16-byte chunks) eliminates bank conflicts AND shrinks LDS by ~4.6 KiB (crossing the **32 KiB** 2-WG/CU cliff!), lifting routed IQ1/IQ2 and dense Q8/Q6_K by +2–6% bit-identically.
- **Anti-patterns & reopening:** Formats reading 1 column/lane (`kShareActivations=true` like `IQ3_XXS`/`IQ3_S`) slowed +4% when swizzled — keep padded rows there. Never drop padding *without* swizzling (2.4× slower!).
- **Numerics:** Bit-identical.

## 4. Native handwritten WMMA vs `hipBLASLt` vs `hipBLAS`

- **Legacy `hipBLAS` (`hipblasGemmEx`):** Often falls back to 4–5 TFLOPS VALU paths on RDNA 3.5 BF16/FP16 — avoid for hot prefill.
- **`hipBLASLt`:** Hits 17–37 TFLOPS on plain BF16/F16, *but* heuristic rank #0 often picks poor tiles (`MT32x32x64` at 5–9 TFLOPS), picks different algorithms per `M` (breaking batch/chunk bit-invariance), drifts across ROCm upgrades, and cannot fuse dequant/SwiGLU/norm.
  - *When `hipBLASLt` is enough:* Plain BF16/F16 encoders/DiTs without strict cross-M invariance, using load-time timing per shape bucket or deterministic first workspace-free heuristic (never use noisy runtime timing if cross-process determinism is required!). Native FP16 WMMA kernels still beat it in the two encoders where they were tried, the Qwen and NemoChonk vision encoders. In the second, the projections average 46 TFLOPS over a real encode, against 33–37 for `hipBLASLt`.
- **Native handwritten WMMA:** Beats `hipBLASLt` on quantized inputs (`30–39` vs `19–26 TFLOPS`), strict batch-invariant sequential-K GEMMs (`74%` of ceiling), skinny/odd shapes, and fused epilogues (gate/up+SwiGLU+pack, QKV+norm+RoPE+pack, O/down+residual+norm).

## 5. Tile geometry, VGPR cliffs, tails, and tiled WMMA LoRA

- **Hit the 192-VGPR (2 blocks/WGP) and 32 KiB LDS cliffs:**
  - Half-block `Q6_K` prefetch cut weight state `58 → 30` VGPRs (`200 → <192`), lifting TOPS **+15–26%**.
  - Splitting `b0`/`b1` loads sequentially in `MoeRegWKernel` dropped Down `217 → 192` VGPRs (0 spills, 40 persistent blocks). Watch runtime branches (`if (ptr)`) that silently push `189 → 194` VGPRs — template boolean variants (`bool E2`)!
  - Never load a WMMA operand `col_major` (~8× slower); stage transposed in LDS.
- **Tile sizes & threshold extensions:**
  - Match tile width to `K` and batch (`128`-tok dense / `192`-tok long-K down / `256`-tok MoE from `512` tokens).
  - Lower wide-prefill thresholds down to `M > 8` (avoiding `pp1023` cliffs: +10–19% on `pp128..1023`, bit-identical).
  - **Single-wave tail kernel past 80-block WGP waves:** For `1..16` leftover tokens past 2048, switch to 1 wave/output matching the exact K-block FMA order (+1.1% on `pp2051..2062`, bit-identical).
  - **Split K across the waves of a tile when rows are few:** With one wave per tile, a GEMM over 256 rows has few loads in flight and waits for its weights. Four waves that each take a quarter of K and add their sums through LDS halved the time of two FP16 projections there: `106 → 50 µs` for 2,048 channels from K = 2,048 (weights read at 168 instead of 79 GB/s) and `308 → 140 µs` from K = 6,144. At 2,048 rows it makes no difference, and at 12,160 two of three shapes lose 5–6%. Use the same split at every row count: the summation order depends on it, and with it the bits of a row. Separate kernels that prefetch the weights were slower than the loads the GEMM schedules itself.
  - **Separate interior/tail bodies:** Checking padding inside the inner K loop breaks scheduling; use a separate body for padding waves (and keep ranged-TP templates separate from 1-host templates so register pressure doesn't bleed across).
- **Tiled F16 WMMA LoRA (`rank > 4`, 64-rank passes up to rank 512):** Replaces scalar LoRA with 16-row F16 WMMA tiles (and dense tiles per expert run for indexed MoE LoRA): **5–10× faster** on dense, **9–49× faster** on indexed MoE! Keep single-launch scalar for `rank <= 4`.
- **Anti-patterns & reopening:**
  - **Double-buffered LDS / fragment ping-pong in WMMA:** Repeatedly blew VGPRs to 253–256 + spills (−3% to −14%) across 5 models; only viable when VGPR headroom is plentiful.
  - **`BK = 1` LDS stages:** Doubles barrier count (+9.5% slower) and risks 193-VGPR cliffs.
  - **Oversized `64×64` per-wave or `160/256`-slot routed tiles:** Blows 256 VGPRs / 48 KiB LDS (+12–50% slower).
  - **Per-fragment wrapper structs** that keep all tile fragments live simultaneously (jumped 64×128 kernels `161 → 221` VGPRs, `9 → 6` waves/SIMD).
