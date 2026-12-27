# RDNA 3.5 Hardware Reality Sheet (`gfx1151` & `gfx1150`)

Measured microarchitectural facts and compiler traps across `gfx1151` (Strix Halo / Gorgon Halo) and `gfx1150` (Strix Point).

## Topology & measured ceilings

| Parameter | `gfx1151` (Strix Halo / Gorgon Halo) | `gfx1150` (Strix Point) | Engineering Consequence |
| --- | --- | --- | --- |
| Compute units | **20 WGPs / 40 CUs** (80 SIMD32s) | **8 WGPs / 16 CUs** (32 SIMD32s) | `hipGetDeviceProperties().multiProcessorCount` reports **WGPs (20)**, while CU-mask APIs use **CUs (40)**. Grids slightly above multiples of 40 or 80 pay a nearly empty tail wave. |
| Register file | **1,536 VGPRs/SIMD**, 256/lane cap, **24-VGPR granules** | **1,024 VGPRs/SIMD**, 256/lane cap | Sharp `gfx1151` occupancy cliffs at **96** (16w), **120** (12w), **144** (10w), **192** (8w = 2×8-wave blocks/WGP), **240** (6w). Crossing `192 → 193` halves occupancy; `>256` spills to scratch. On `gfx1150`, a 24-wave block (6w/SIMD) needs `<= 168` VGPRs — `HSA_OVERRIDE_GFX_VERSION` is unsafe! |
| LDS (shared memory) | **64 KiB/WG** hard cap, **128 KiB/WGP**, 32 banks × 4 B | Same per WGP | Lanes `0–7` and `16–23` are served together: power-of-2 row strides (and naive `+16 B` padding on half-wave reads) trigger 2–16-way conflicts costing 30–50% of LDS cycles. Capacity cliffs: `<= 30 KiB` (4 blocks/WGP), `<= 43.6 KiB` (3 blocks/WGP), `<= 32 KiB` (2 blocks/CU). |
| MALL (L3 cache) | **32 MiB** shared | **16 MiB** shared | Effective cacheable working set on `gfx1151` is `<= 28 MiB` (~825–950 GB/s). Streaming `>= 30 MiB` evicts dirty state lines. |
| L0 I-cache | Sensitive around **22–38 KiB** hot kernels | Same | Adding code ahead of a 22–38 KiB decode kernel in a `.hip` file can shift L0 I-cache misses (`±0.45%`). Place new kernels *after* hot decode kernels during A/B. |
| DRAM read (`gfx1151_peak.hip`) | **240–247 GB/s** (random 0.92 MiB blocks: 222–231 GB/s) | **~96 GB/s** (80% of 120 GB/s LPDDR5X-7500) | Tuned decode GEMVs reach **85–98% of DRAM roof** (`210–239 GB/s` on `gfx1151`). |
| FP16 / BF16 WMMA | **55.1–57.6 TFLOPS** burst; **39–53 TFLOPS** sustained (85–141 W) | **23.8 TFLOPS** burst (~18 TFLOPS sustained) | Sustained prefill is power/thermal-limited (clocks sag to ~1.9–2.6 GHz at 85–120 W). |
| INT8 WMMA (`iu8_w32`) | **56.9–59.7 TOPS** burst | Same ratio as FP16 | **No faster than FP16 WMMA!** Only `iu4` is 2× faster. Do not switch dense/MoE prefill from FP16 to INT8 WMMA expecting 2× compute. |
| FP32 VALU FMA | **25.8–29.4 TFLOPS** (22.5–24.7 @ 85 W) | ~12 TFLOPS | **No WMMA + VALU co-issue:** each extra dequant/scale VALU costs ~1 clock serialized with WMMA. |
| VOPD dual-issue | Dual FP32/VALU subject to `<= 1` SGPR read/pair and VGPR bank ports | Same | No packed F32 ops. Dual FMAs reading 6 VGPRs issue no faster than single FMAs; hoisting scalars to SGPRs, replicating 4 scale copies or fixing registers by bank (compiler traps below) unlocks VOPD pairing. |
| Launch gap | **1.8–4.1 µs** eager; **1.86–3.79 µs** HIP graph | Similar | Gaps spike to **6.5–10.6 µs** after streaming `>= 14 MiB` (mitigated by `hipExtAnyOrderLaunch`). |
| Hardware queues | **8 KFD compute queues** | Same | Mapping `> 4–8` queues triggers an **idle GPU spin bug** (100% busy, 2.9 GHz, 36–41 W idle). Pool streams over `<= 4` queues. |

## Hardware quirks verified empirically

- **WMMA A-operand half-wave quirk:** `v_wmma_f32_16x16x16_f16` reads row `r` of A from only one half-wave (`r` even, `r+16` odd); hardware ignores the duplicate copy. Each lane can decode half a K16 fragment and exchange the other half via `v_permlanex16`. (Both half-waves *do* read their own B copies — verified by hardware probe.)
- **WMMA C-fragment layout (wave32):** `col = lane % 16`, `row = 2 * l + (lane / 16)` (even rows in lanes 0–15, odd rows in lanes 16–31).
- **WMMA A/B symmetry:** `wmma(B, A, C^T) == wmma(A, B, C)^T` bit-identically. Swap A/B freely for coalesced stores or transposed attention.
- **Wave32 vs Wave64:** Wave32 is native for WMMA and most kernels. Wave64 wins selectively on multi-row F32-accum K-quant GEMV and paired-head verification attention (16-lane DPP without LDS). Match helper/caller wave modes per translation unit.
- **Power/thermal envelope visibility:** Firmware STAPM/PPT limits (e.g., 85 W vs 120 W vs 141 W) can differ by ~8–15% on identical `gfx1151` chips and may not appear in `amdgpu` hwmon `power1_cap`. Always log `/sys/firmware/acpi/platform_profile`, steady clock, and temperature, and cool between heavy runs.

## Clang 22 / 23 / 24 & ROCm 10.x compiler traps

- **Silent scratch spills (`private_segment_size > 0`):** Runtime-indexed local arrays, missing `__launch_bounds__(threads)` (defaults to 1024-thread 192-VGPR cap), missing `__restrict__`, or ROCm 10.2 LLVM SROA failing on HIP `uint4` aggregates silently spill to private memory (up to 3–5× slowdown!).
  - *Fixes:* Replace indexed arrays with named vectors / `#pragma unroll` + mask-blend; use explicit 16-byte `ext_vector_type` vectors; audit every build with `tools/ci/check-kernel-resources.py --compare`.
- **Scheduler load hoisting & pointer hoisting:** Clang 23/24 hoists next-K-block LDS loads above current WMMAs (blowing 256 VGPRs) or hoists dozens of 64-bit row pointers before loops.
  - *Fixes:* Targeted `__builtin_amdgcn_sched_barrier(0)` per K-block (only where verified — overusing it raises VGPRs), `#pragma unroll(BK <= 2 ? BK : 1)`, single base pointer + stride, and `-fno-slp-vectorize` on K-quant GEMM TUs if SLP packs wide scale tuples.
- **Clang 24 `true16` / `v_bfi_b32` WMMA bloat:** Constructing `half16` WMMA operands can emit 128–256 extra `v_bfi_b32` / `v_lshrrev_b32`+`v_mov_b16` ops per loop.
  - *Fix:* Pack 32-bit words via `struct Fragment` or inline `v_wmma_f32_16x16x16_f16` (do NOT blindly disable `true16` globally — that regressed clang 23 / Windows by −4 to −6%).
- **SGPR spills on unrolled selector loops (Clang 24):** Full head unrolling spilled 304 SGPRs; bounding to 1 live head cut spills `304 → 18` (`109 → 76 µs`).
- **`__builtin_amdgcn_permlanex16` copies a register per swap unless `fi` is set:** Passing `0U` as the `old` operand is not enough: with `fi = false`, inactive lanes would keep `old`, so clang still emits one `v_mov_b32` per swap. When every lane is active, pass `0U` *and* `fi = true` (same result): 8–14% fewer vector instructions in half-wave-swap GEMM loops, up to 1.4% of kernel time. Avoid inline `asm("v_permlanex16_b32 ...")` which acts as a scheduling barrier and can regress loops.
- **VOPD pairs the register allocator misses:** The two `src0` of a pair must sit in different banks (register number mod 4), so must the two `src1`, and one destination must be even and the other odd. Clang ignores this when it allocates, and left two thirds of a recurrence's FMAs single.
  - *Fix:* Inline asm with fixed registers (`"+{v[100:115]}"`) paired them (−5% kernel time). Putting the four sources in four different banks, not just the required two per slot, took off another 4%. Use `asm volatile`, which also keeps the loads of the next operands behind the last use of the current ones.
- **`__syncthreads()` also discards the L0 cache, at no measurable cost:** In WGP mode each call emits `buffer_gl0_inv`. A `local` workgroup fence around `__builtin_amdgcn_s_barrier()` leaves it out, and is correct only if the waves exchange data through LDS alone. In an attention kernel with two barriers per 16-key tile, that changed nothing: 1,740 against 1,739 ms per encode (four alternating runs each).
- **Attribute placement trap:** `} __shared__ s_work;` is silently ignored by clang (making it thread-private!); always write `__shared__ union { ... } s_work;`.
- **Sub-dword global stores:** `global_store_b16` is significantly slower than packed `uint32_t` `global_store_b32` (pack adjacent halves via `__shfl_xor` before storing).
- **Alternative LLVM schedulers (`iterative-ilp`, `max-ilp`, `iterative-minreg`):** Consistently neutral or 3–9% slower globally; only use selectively when ISA + e2e A/B proves a win.
- **Direct buffer-to-LDS:** Did not lower reliably on pinned `gfx1151` toolchains; verify ISA before relying on it.
