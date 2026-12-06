# Kernel Profiles, Stream Timelines, Resource Audit, and HSACO ISA Mix

Collected on December 6, 2026 from `gufo 0.40.0` (`616aafff`, `.#release`) via
`tools/prof/prof.py` (`rocprofv3`), `tools/ci/check-kernel-resources.py`, and
`llvm-objdump` + `tools/prof/isa_mix.py` directly on the bundled `gfx1151` HSACO
code objects.

## 1. Prefill Kernel Profiles (`pp2048`)

### 1.1 `UD-Q4_K_XL` `pp2048 @ d0` (Timed Pass 2)

- **Dispatches:** 1,142 across 2 streams (`s17` main, `s18` side)
- **Wall span:** 555.62 ms | **GPU busy:** 549.76 ms | **GPU idle:** 5.85 ms (1.1%) | **Sum kernel time:** 626.10 ms | **Overlap:** 76.34 ms

| Kernel | Calls | Total (ms) | Mean (µs) | % Sum | Grid@WG:Stream | Achieved Rate (% Peak) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `HcCombineMoeF16Kernel<true, true, true, 2u>` | 38 | 67.31 | 1,771.2 | 10.7% | `2048x1@256:s17` | 162.2 GB/s (77.6% copy; RFO scatter) |
| `DenseF16GEMMKernel<256,128,2,8,1,2,F,T>` (`ssm_in` QKV) | 30 | 55.29 | 1,842.9 | 8.8% | `16x32@256:s17` | 37.29 TFLOP/s (67.8% FP16) |
| `RoutedPairF16Kernel<Q4_K>` | 24 | 52.33 | 2,180.4 | 8.4% | `8x177..272@256:s17` | 31.52 TFLOP/s (57.3% FP16) |
| `RoutedPairF16Kernel<Q5_K>` | 16 | 40.26 | 2,516.0 | 6.4% | `8x239..270@256:s17` | 27.31 TFLOP/s (49.6% FP16) |
| `GdnPrefillKernel<kHalf>` | 30 | 38.89 | 1,296.3 | 6.2% | **`32x1@256:s17`** | **4.97 TFLOP/s (18.0% VALU; 32/40 CUs!)** |
| `RoutedDownF16Kernel<Q8_0>` (from `Q6_K`) | 24 | 37.38 | 1,557.5 | 6.0% | `16x231..272@256:s17` | 22.06 TFLOP/s (40.1% FP16) |
| `DenseF16GEMMKernel<256,128,1,4,2,2>` (`shexp_down`) | 39 | 36.27 | 930.1 | 5.8% | `16x8@256:s18` | Overlapped on side stream |
| `DenseF16GEMMKernel<256,128,1,4,2,32,T>` (`hc_up+mix`) | 77 | 34.60 | 449.4 | 5.5% | `16x32@256:s17` | 19.12 TFLOP/s (34.8% FP16) |
| `DenseF16GEMMKernel<256,128,2,8,1,2,F,T>` (`ssm_in` Z) | 30 | 30.80 | 1,026.5 | 4.9% | `16x16@256:s18` | 33.47 TFLOP/s (60.8%; `kSsmConv=true` unused) |
| `DenseF16GEMMKernel<256,128,2,8,1,4,...,T,F>` (`ssm_out`) | 30 | 29.86 | 995.4 | 4.8% | `16x8@256:s17` | 34.52 TFLOP/s (62.8% FP16) |
| `HcCombineVec4Kernel<__half, true, true, 8u>` | 39 | 28.29 | 725.3 | 4.5% | `2048x1@256:s17` | 188.1 GB/s (90.0% copy; 16 KB LDS) |
| `W8A8BlockedWmmaGEMMKernel<64,128,4,2,4,F,F>` (`shexp`) | 78 | 27.23 | 349.2 | 4.3% | `16x8@256:s18` | Overlapped on side stream |
| `W8A8BlockedWmmaGEMMKernel<64,128,4,2,4,T,F>` (`hc_down`) | 77 | 25.06 | 325.4 | 4.0% | `16x4@256:s17` | **26.39 TOP/s (46.2% I8; 64 blks/40 CUs)** |
| `DenseF16GEMMKernel<256,128,1,8,1,4,F,F,T>` (`attn_qkv`) | 10 | 23.62 | 2,361.6 | 3.8% | `16x36@256:s17` | 32.73 TFLOP/s (59.5%; 15,524 insns) |
| `RoutedDownF16Kernel<Q5_K>` | 16 | 20.76 | 1,297.5 | 3.3% | `16x177..245@256:s17` | 26.48 TFLOP/s (48.1% FP16) |
| `WmmaCausalAttentionKernel<16u,16u,F,16u>` | 9 | 17.47 | 1,941.3 | 2.8% | `128x8@256:s17` | Dense attention @ d0 |
| `DenseF16GEMMKernel<128,128,2,2,4,1,...,T>` (`router`/`ab`) | 69 | 13.89 | 201.2 | 2.2% | `16x1..3@256:s17` | Unquantized F16 router & alpha/beta |
| `W8A8BlockedWmmaGEMMKernel<128,128,2,4,2>` (`attn_out`) | 10 | 10.57 | 1,056.6 | 1.7% | `16x16@256:s17` | 32.51 TOP/s (56.9% I8) |
| `SsmConvBoundaryKernel` | 30 | 4.07 | 135.6 | 0.6% | `8x64@256:s17` | Conv1d tile edges |
| `RmsNormKernel` (uncached fallback!) | 5 | 3.75 | 749.3 | 0.6% | `8192x1@256:s17` | Misses `RmsNormCachedKernel<8/32>` |

### 1.2 `UD-Q4_K_XL` `pp2048 @ d32768` Delta (Pass 7)

- **Wall span:** 608.11 ms | **GPU busy:** 601.61 ms | **GPU idle:** 6.50 ms (1.1%) | **Delta vs d0:** +52.49 ms
- Sparse attention + Lightning Indexer kernels replacing dense attention (17.59 ms):
  - `WmmaCausalAttentionKernel<4u, 16u, true, 16u>`: **54.24 ms** (10 calls, 5,424 µs/call, 201 VGPRs, **35,120 B LDS = 1 WG/CU**)
  - `SelectScoreKernel`: **20.13 ms** (37 calls, **1.07 TFLOP/s = 3.9% VALU peak**, **18 SGPR spills**)
  - `SelectMarkKernel<256u>`: **4.36 ms** (37 calls)

### 1.3 `Q8_0` `pp2048 @ d0` (Timed Pass 2)

- **Dispatches:** 2,331 (2.04× Q4!) | **Wall span:** 1,078.49 ms | **GPU busy:** 1,067.31 ms | **GPU idle:** 11.18 ms (1.0%)

| Kernel / Fallback Group | Calls | Total (ms) | Mean (µs) | % Sum | Root Cause |
| --- | ---: | ---: | ---: | ---: | --- |
| `Cijk_..._MT32x32x64` (hipBLASLt BF16 HC GEMM) | 160 | **256.53** | 1,603.3 | 23.1% | **5.36 TFLOP/s (9.7% peak!)**; `OwnBf16` rejects `k=8192/256` |
| `qwen4exp_mmq::mul_mat_q<Q8_0, 48>` | 87 | **219.77** | 2,526.1 | 19.8% | `WmmaExperts` rejects `Q8_0` gate/up |
| `DenseF16GEMMKernel<..., kSsmConv=true>` (`ssm_in`) | 60 | 84.46 | 1,407.7 | 7.6% | Same as Q4 |
| `HcCombineVec4Kernel<float, F, F, 10u>` | 80 | **78.18** | 977.3 | 7.1% | Unfused F32 combine (`wide_mixer_=false`) |
| `qwen4exp_mmq::mul_mat_q<Q8_0, 64>` | 30 | **68.24** | 2,274.8 | 6.2% | `WmmaExperts` rejects `Q8_0` gate/up |
| `HcMixEpilogueVec4Kernel<float>` | 80 | **64.48** | 806.0 | 5.8% | Unfused F32 HC epilogue (`wide_mixer_=false`) |
| `qwen4exp_mmq::quantize_mmq_q8_1` | 120 | **48.31** | 402.6 | 4.4% | Required only by `mul_mat_q` fallback |
| `NarrowKernel<hip_bfloat16>` | 170 | **43.76** | 257.4 | 3.9% | Narrowing F32 → BF16 before hipBLASLt |
| `GdnPrefillKernel<kHalf>` | 30 | 38.50 | 1,283.3 | 3.5% | Same as Q4 (32/40 CUs) |
| `MoeEpilogueVec4Kernel<float>` | 40 | **30.56** | 764.0 | 2.8% | Unfused F32 MoE epilogue |
| `SwigluKernel` (unfused MoE SwiGLU) | 40 | **15.26** | 381.5 | 1.4% | Unfused because `RoutedPairF16` skipped |
| `mm_ids_bounds_kernel` | 120 | 3.81 | 31.8 | 0.3% | `mul_mat_q` helper |

**Fallback penalty summary in `Q8_0 pp2048`:**
- BF16 HC fallback: `256.53 + 78.18 + 64.48 + 43.76` = **442.95 ms** (vs ~155 ms fused in Q4 → **~285 ms recoverable**)
- `Q8_0` MoE `mul_mat_q` fallback: `219.77 + 68.24 + 48.31 + 30.56 + 15.26 + 3.81` = **385.95 ms** (vs ~195–210 ms in `RoutedPairF16`/`RoutedDownF16` → **~180 ms recoverable**)

## 2. Decode and MTP Kernel Profiles

### 2.1 `UD-Q4_K_XL` AR Decode (`n=1`, Warmed Pass) vs `Q8_0` AR Decode (`n=1`, Warmed Pass)

| Kernel / Stage | Q4 Calls | Q4 (ms) | Q4 Stream | Q8_0 Calls | Q8_0 (ms) | Q8_0 Stream | Notes |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| **Wall span / GPU busy / Idle** | **641** | **17.07 / 16.01 / 1.06** | 3 streams | **988** | **21.99 / 20.55 / 1.44** | 3 streams | Q8_0 launches **+347 extra kernels/tok** |
| `mul_mat_vec_q8_ahead<4>` (dense Q8_0 + Q8 head) | 80 | 5.60 | `s17` | 83 | 8.43 | `s17` | ~225 GB/s (**94.5% peak**); Q8 includes 2.32 ms head |
| `PrefetchRangesKernel` | 77 | 4.68 | `s19` | 77 | 5.33 | `s19` | Overlapped; **overruns `ssm_out`+`HcMix` by ~30 µs** |
| `HcMixQ8FusedKernel<1,2048,256>` | 78 | **2.30** | `s17` | **0** | **0.00** | — | **Q4: 152.3 GB/s (64% peak)**; Q8_0 misses completely! |
| `SmallGemmKernel<BF16,1>` + unfused HC (`HcCombine`/`Epi`/`Silu`/`MoeEpi`) | 12 | 0.39 | `s17` | **454** | **4.24** | `s17` | Q8_0 BF16 HC fallback; 81× `hc_up` misses vec path |
| `mul_mat_vec_q6k_dense<1>` (Q4 head) | 1 | 1.79 | `s17` | 0 | 0.00 | — | **232.4 GB/s (97.6% peak)** — saturated |
| `mul_mat_vec_q_moe<Q4_K/Q5_K/Q8_0, 2, true>` (gate+up) | 40 | 2.40 | `s17` | 40 | 3.77 | `s17` | Q4: 24 Q4_K (1.30 ms) + 16 Q5_K (1.11 ms) |
| `mul_mat_vec_q_moe<Q8_0/Q5_K, 4, false>` (down) | 40 | 1.59 | `s17` | 40 | 1.72 | `s17` | **Q4: 24 upcast Q8_0 layers = 1.05 ms** (16 Q5_K = 0.54 ms) |
| `mul_mat_vec_q8<1, true>` + `quant` + `down` (shared exp) | 117 | 2.18 | `s18` | 117 | 3.27 | `s18` | Overlapped on side stream `s18` |
| `GdnDecodeFusedKernel<F16, 1u>` | 30 | 0.71 | `s17` | 30 | 0.70 | `s17` | ~177 GB/s (85% copy peak) |
| `RouterFusedKernel<F16, 1u, 512u>` | 40 | 0.24 | `s17` | 40 | 0.58 | `s17` | Q4 warmed by `HcMixQ8Fused` `next` prefetch; Q8_0 not! |
| `AttentionKernel<2u>` + `Merge` (d=0) | 20 | 0.20 | `s17` | 20 | 0.20 | `s17` | At d=32,768: Q4 sparse chain adds +0.83 ms total |

### 2.2 MTP Verification Passes (`q4_mtp_real` pass 6 `n=3`, `q8_mtp_real` pass 5 `n=4`)

- **Q4 MTP verify (`n=3`):** 711 dispatches, wall 21.07 ms, busy 19.57 ms, idle 1.49 ms (7.1%).
  - `mul_mat_vec_q8<3>` (123×): 5.90 ms | `HcMixQ8FusedKernel<3>` (78×): 2.65 ms | `mul_mat_vec_q6k_dense<3>`: 1.86 ms
  - `mul_mat_vec_moe_grouped<Q4_K, 3>` (24 layers, split): **2.21 ms (92.1 µs/layer)**
  - `mul_mat_vec_moe_grouped<Q5_K, 3>` (16 layers, **unsplit, reloads weights per token!**): **1.93 ms (120.4 µs/layer)**
  - `mul_mat_vec_q_moe` `ffn_down` (no multi-token grouping!): **2.77 ms** (24 upcast `Q8_0` = 1.81 ms + 16 `Q5_K` = 0.96 ms)
  - Note: `quantize_q8_1` (`1.83 ms`) runs on `s18` overlapped inside `mul_mat_vec_moe_grouped` (`s17`) — **0 ms critical path**.
- **Q8_0 MTP verify (`n=4`):** 1,037 dispatches, wall 34.31 ms, busy 28.43 ms, idle 5.88 ms (17.1%).
  - `mul_mat_vec_q8<4>` (123×): 9.54 ms
  - `mul_mat_vec_moe_grouped<Q8_0, 4, false>` (40 layers, **unsplit, reloads weights per token!**): **8.15 ms (203.7 µs/layer = 2.16× AR!)**
  - `mul_mat_vec_q_moe<Q8_0, 4, false>` (`ffn_down`, ungrouped): **3.85 ms (96.3 µs/layer = 2.24× AR!)**
  - `SmallGemmKernel<BF16, 4u>` + unfused HC (374×): **4.70 ms**
  - Note: `quantize_q8_1` (`3.97 ms`) runs on `s18` overlapped inside `mul_mat_vec_moe_grouped` (`s17`) — **0 ms critical path**.

### 2.3 MTP Prefill Catch-Up (`pp2048`, 2,047 tokens through `blk.40`)

- **Q4 MTP catch-up (`[7329..7387]`, 26.64 ms):**
  - `mul_mat_q8_decode_batch<2, F, T>` (`nextn_fc_embedding` 1.27 ms + `nextn_fc_hidden` **5.47 ms** + `hc_attn.up` 1.33 ms + **wasted `attn_q` 5.19 ms** + `attn_k/v` 0.72 ms): **13.98 ms** (`BM=16` tile = 6.3 TFLOP/s = 11% peak!)
  - `HcMixEpilogueKernel<4u>` (non-vec4 decode epilogue): **3.16 ms**
  - Wasted `UnpackQGate` + `RmsNorm(Q)` + `Rope(Q)` + `Attention` + `attn_out` + `hc_ffn` + `RoutedF16` MoE (`cache_only=false` because `blk.40` `attn_qkv` is empty!): **3.57 ms** (total wasted dead work with `attn_q`: **8.76 ms**)
  - `qwen4exp_q8_hc_down_kernel<8>`: **1.14 ms** | `SmallGemmKernel<BF16, 8u>` (`indexer_k`): **0.85 ms** | `RmsNormKernel` (uncached): **1.87 ms** | `MtpAddEmbeddingVec4`: **0.82 ms**
- **Q8_0 MTP catch-up (26.20 ms):**
  - `SmallGemmKernel<BF16, 8u>` (`hc_attn.down` + `hc_attn.up` + `indexer_k`): **12.87 ms**
  - `mul_mat_q8_decode_batch<2, F, T>` (`nextn_fc_embedding` + `nextn_fc_hidden` + `kv`): **7.17 ms**
  - `HcMixEpilogueKernel<4u>`: **2.72 ms** | `RmsNormKernel`: **1.54 ms** | `MtpAddEmbeddingVec4`: **0.82 ms**

### 2.4 Critical micro-timeline findings

1. **`PrefetchRangesKernel` overrun (`Q4 AR decode`, layer 1):**
   - `GdnDecodeFusedKernel` (`s17`): `+175.8..+202.0 µs` (26.2 µs)
   - `PrefetchRangesKernel` (`s19`, 11.14 MB): `+177.9..+279.4 µs` (**101.6 µs**)
   - `ssm_out` (`s17`): `+203.9..+243.3 µs` (39.5 µs)
   - `HcMixQ8FusedKernel` (`s17`): `+245.3..+273.2 µs` (27.9 µs)
   - `PrefetchRangesKernel` finishes **36 µs after `ssm_out`** and **6 µs after `HcMixQ8FusedKernel`**, competing on DRAM throughout both kernels.
2. **Side-stream `quantize_q8_1` (`Q8 MTP verify n=4`, layer 1):**
   - `mul_mat_vec_moe_grouped<Q8_0, 4>` (`s17`): `+694.2..+936.9 µs` (242.7 µs, 8,192 blocks)
   - `quantize_q8_1` (`s18`, 8 blocks): `+711.9..+867.2 µs` (155.3 µs, completely overlapped inside `s17`).

## 3. Kernel Resource Audit & HSACO ISA Mix (18 Production Kernels)

Extracted directly from the `.hip_fatbin` `gfx1151` code objects of `.gufo-wrapped`:

| Kernel | VGPR | SGPR | LDS (B) | Scratch (B) | Spill V/S | Insns | WMMA | VMEM L/S | LDS L/S | Waitcnt | Barrier | Key ISA Diagnosis |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| `HcCombineMoeF16Kernel<T,T,T,2>` | 82 | 46 | 128 | 0 | 0/0 | 2,557 | 0 | 62/34 | 12/8 | 59 | 5 | 72 `s_cbranch_execz`, 104 64-bit ptr adds, scattered `Q8ActTile` writes |
| `HcCombineVec4Kernel<__half,T,T,8>` | 79 | 38 | **16,512** | 0 | 0/0 | 2,625 | 0 | 40/26 | 14/14 | 43 | 4 | 16 KB `s_xn` LDS + scattered `Q8ActTile` writes |
| `DenseF16GEMM<256,128,2,8,1,2,F,T>` (`ssm_in`) | **256** | 38 | **36,864** | 0 | 0/0 | 6,800 | 128 | 168/64 | 256/72 | 315 | 4 | **1 WG/CU** (256 VGPR + 36.8 KB LDS), 324 `s_nop` |
| `DenseF16GEMM<256,128,1,8,1,4,F,F,T>` (`attn_qkv`) | **207** | 46 | 24,576 | 0 | 0/0 | **15,524** | 32 | 350/512 | 112/72 | **1,024** | 18 | Unrolled 16× `powf`+`sincosf`+`WaveSum` epilogue bloat |
| `DenseF16GEMM<256,128,1,4,2,32,T>` (`hc_up`) | **225** | 32 | 24,576 | 0 | 0/0 | 3,083 | 32 | 46/32 | 96/152 | 131 | 18 | 138 `v_rcp` + 128 `v_exp` (4-stream sigmoid epilogue) |
| `W8A8BlockedWmma<64,128,4,2,4,T,F>` (`hc_down`) | 158 | 30 | 27,648 | 0 | 0/0 | 2,252 | 32 | 22/48 | 92/30 | 88 | 3 | Only 64 blocks on 40 CUs (1.6 waves) |
| `RoutedPairF16Kernel<Q4_K>` | 165 | 40 | 16,896 | 0 | 0/0 | 3,045 | 128 | 50/48 | 304/48 | 214 | 9 | 2 waves/SIMD; no `Q8_0` specialization |
| `RoutedPairF16Kernel<Q5_K>` | 179 | 40 | 16,896 | 0 | 0/0 | 3,366 | 128 | 54/48 | 304/48 | 214 | 9 | High-bit unpack adds +321 insns over Q4_K |
| `RoutedDownF16Kernel<Q8_0>` | 157 | 40 | 17,408 | 0 | 0/0 | 1,987 | 64 | 36/16 | 144/72 | 112 | 7 | Reads upcast Q8_0 (+29.5% bytes over native Q6_K) |
| `GdnPrefillKernel<kHalf>` | **204** | 52 | 22,688 | 0 | 0/0 | 4,867 | 0 | 38/88 | 75/38 | 82 | 4 | **32 blocks on 40 CUs**, 122 `s_mul_hi`+121 `v_mad_u64` |
| `WmmaCausalAttention<4u,16u,T,16u>` | **201** | 72 | **35,120** | 0 | 0/0 | **9,344** | 20 | 176/32 | 121/63 | 341 | 11 | **1 WG/CU** (LDS > 32 KB cliff by 2.3 KB!), 28.4% SALU |
| `SelectScoreKernel` | 164 | **106** | 0 | 0 | **0/18** | 481 | 0 | 17/1 | 0/0 | 23 | 0 | **18 SGPR spills** (`v_writelane`/`v_readlane`), 128 `v_cvt_f32_f16` |
| `HcMixQ8FusedKernel<1,2048,256>` | **141** | 88 | 936 | 0 | 0/0 | **3,910** | 0 | **172/63** | 13/25 | 130 | **25** | 80/96 blks resident; 124 `global_load_b32`; dead `kb1`/`kHeld=10` |
| `mul_mat_vec_q8_ahead<4>` | 30 | 13 | 0 | 0 | 0/0 | 116 | 0 | 16/1 | 0/0 | 8 | 0 | Clean, 94.5% DRAM peak (saturated) |
| `mul_mat_vec_q6k_dense<1>` | 23 | 14 | 0 | 0 | 0/0 | 152 | 0 | 9/1 | 0/0 | 9 | 0 | Clean, 97.6% DRAM peak (saturated) |
| `mul_mat_vec_q_moe<Q4_K,2,T>` | 43 | 26 | 16 | 0 | 0/0 | 266 | 0 | 12/1 | 1/1 | 14 | 1 | Clean wave32 decode MoE |
| `mul_mat_vec_moe_grouped<Q8_0,4,F>` | 49 | 47 | 64 | 0 | 0/0 | 675 | 0 | 24/5 | 4/4 | 30 | 2 | Reloads weights per token (`split=false`) |
| `mul_mat_q8_decode_batch<2,F,T,F>` | **184** | 18 | **32,768** | 0 | 0/0 | 772 | 8 | 9/2 | 64/64 | 37 | 4 | **1 WG/CU**, `BM=16` (11% peak on 2,047/8,188 MTP rows) |

Additional failing resource-check kernels in `qwen4exp_mmq` (from `tools/ci/check-kernel-resources.py`):
- `qwen4exp_mmq::mul_mat_q<Q8_0, 32, true, true/false, false>`: **256 VGPRs, 236 B scratch/lane, 58 VGPR spills** (`false, true/false`: **112 B scratch, 27 VGPR spills**).
- `qwen4exp_mmq::mul_mat_q<Q8_0/Q4_K, 8..120>`: 16 B scratch/lane.
- `gufo::models::qwen4exp::d2::k_gemv_q6k<4, 2, 8>`: 256 VGPRs, 100 B scratch/lane, 24 VGPR spills (DFlash2 only; Qwen4-35B-A3B does not ship a DFlash2 drafter yet).

## Profiling caveat: `rocprofv3` and HIP graph replay

On ROCm 10.1 (`rocprofiler-sdk-10.1`), `rocprofv3 --kernel-trace` stalls when
`Executor::Run` (`src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp`)
executes `hipGraphLaunch` on a decode pass, which `gufo bench` starts at three
generated tokens. `-n 2` (or `-n 4` for MTP, whose draft widths run eagerly
first) captures warmed eager passes with microsecond per-kernel timestamps and
no replay. Headline latency always comes from unprofiled runs.
