# Qwen4-35B-A3B prefill and decode work packages

Detailed implementation work packages behind the
[plan summary](../../VKE-IMPROVEMENTS.md). Each package names the files,
kernel symbols, measured baseline, root cause, step-by-step design, invariants,
promotion gate and exact commands, so it can be delegated without reading the
profiles first.

Evidence behind every number here:

- [Baselines and roofline](baselines-and-roofline.md): hardware ceilings,
  unprofiled benchmarks, serving numbers, DRAM roofline and GGUF dtype maps.
- [Kernel profiles and ISA](kernel-profiles-and-isa.md): `rocprofv3` pass
  tables, stream timelines, resource audits and HSACO instruction mixes.

## Delegation protocol and shared constraints

Every work package below must be implemented on its own branch or PR, one
mechanism at a time, following `AGENTS.md`, `docs/internal/performance.md`, and
`.agents/skills/optimize-kernel/SKILL.md`.

### Shared-engine compatibility rule

Qwen4-35B-A3B (`D=2048`, 40 layers, `hc_rank=256`, 16 Q heads, 32 GDN V heads,
256 experts, top-8, `expert_ff=512`) and Qwen3.8-Flash-Next (`D=2560`, 48
layers, `hc_rank=320`, 24 Q heads, 48 GDN V heads, 512 experts, top-10,
`expert_ff=640`) share `src/families/qwen/qwen4exp_engine/`,
`src/families/qwen/qwen4exp_kernels/`, and `src/families/qwen/qwen4exp_mmq/`.
Every kernel, dispatch guard, and unit test must preserve both geometries
(`kKnownGeometries` in `src/families/qwen/qwen4exp_model/config.hpp`).

### Checkpoints and build / test / profile commands

Export the two local checkpoints before running benchmarks:

```sh
export Q4_MODEL=~/Models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export Q8_MODEL=~/Models/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf
export Q8_MTP=~/Models/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf
```

Standard iteration commands (inside `nix develop` or the pinned ROCm 10.1 Nix
toolchain container):

```sh
# 1. Configure & build a single focused GPU operator test target
cmake --preset gpu-test
cmake --build --preset gpu-test --target <test-target> --parallel 8
ctest --preset gpu-full -R '^<ctest-name>$' --output-on-failure

# 2. Build production release binary for unprofiled timings
cmake --preset release
cmake --build --preset release --parallel 8
# or canonical Nix package (stage new files first):
nix build .#release

# 3. Kernel resource regression check (scratch / VGPR spills)
python3 tools/ci/check-kernel-resources.py ./build/release/gufo \
  --baseline tools/ci/kernel-resources.json

# 4. C++ formatting gate before commit
python3 tools/ci/check-format.py

# 5. Profiling with rocprofv3 (NOTE: use -n 2 for decode to avoid ROCm 10.1
#    rocprofv3 deadlock on hipGraphLaunch at -n >= 3!)
python3 tools/prof/prof.py run -o /tmp/prof_out --stages qwen-flash -- \
  ./build/release/gufo bench -m "$Q4_MODEL" -p 2048 -n 0 -r 2
```

### Promotion gate for every work package

1. **Operator correctness:** All listed `qwen4exp.*` CTest suites pass with
   zero relaxed tolerances, covering ragged tails (`1, 2, 3, 7, 8, 9, 32, 33, 96, 127, 128, 129, 255, 256, 2047, 2048` rows).
2. **Numerical / greedy parity:**
   - For bit-exact refactors (WP-4a, WP-7, WP-8, WP-9a exact variant, WP-10a/b/e):
     greedy `output_sha256` from `gufo bench -v` and `gufo prompt -t 0.0 --think off -v`
     must match `main` byte-for-byte.
   - For precision-changing or WMMA-route changes (WP-1, WP-2, WP-3, WP-5, WP-6b):
     verify full-vocabulary logit KL divergence to the F32 oracle via
     `qwen4_35b_a3b_gpu_probe` / `tests/families/qwen/qwen4exp/f32_reference.py`
     does not regress (existing Q4 baseline KL to F32 is `0.0289`), and run
     `gufo bench --validate-prefill 1024 -p 1024 -n 0 -r 1`.
3. **Kernel resources:** No new VGPR spills or scratch allocations in
   `tools/ci/check-kernel-resources.py` (unless explicitly removing existing
   spills such as `mul_mat_q<Q8_0, 32>` or `SelectScoreKernel`'s 18 SGPR spills).
4. **Matched A/B measurement:** Alternate unprofiled `main` and candidate runs
   (at least 3 rounds each, starting below 55 °C) on identical model, prompt,
   depth, and mode. Keep the winner as default with zero extra CLI switches or
   environment toggles.

---

## Work packages

### WP-1: Add `WeightType::kQ8_0` Support to `RoutedPairF16Kernel` and `Executor::WmmaExperts()`

- **Target:** `Q8_0` prefill (`pp128..pp4096`).
- **Measured baseline:** In `Q8_0 pp2048 @ d0` (1,078.5 ms), routed MoE takes
  **385.95 ms (35.8%)** via `qwen4exp_mmq::mul_mat_q<Q8_0, 48>` (219.77 ms) +
  `mul_mat_q<Q8_0, 64>` (68.24 ms) + `quantize_mmq_q8_1` (48.31 ms) +
  `MoeEpilogueVec4Kernel<float>` (30.56 ms) + `SwigluKernel` (15.26 ms) +
  `mm_ids_bounds_kernel` (3.81 ms). At `mmq_y=32`, `mul_mat_q<Q8_0, 32>` also
  spills **58 VGPRs (236 B scratch/lane)**.
- **Root cause:** `Executor::WmmaExperts()` in
  `src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp:1676-1686` only
  allows `kQ4_K` and `kQ5_K` for `ffn_gate_exps`/`ffn_up_exps`, even though
  `RoutedDownF16Kernel<WeightType::kQ8_0>` and
  `RoutedF16GEMMKernel<WeightType::kQ8_0>` already exist in
  `src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:990, 1882`.
  `RoutedPairF16Kernel` (`kernels_gemm.hip.cpp:1298`) and
  `RoutedGatedF16Gemm` (`kernels_gemm.hip.cpp:1909`) lack a `WeightType::kQ8_0`
  specialization.
- **Step-by-step implementation design:**
  1. **Extend `RoutedPairF16Kernel<WeightType kType>`** (`src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:1298-1560`):
     - Add `constexpr bool kQ8 = kType == WeightType::kQ8_0;`.
     - For `kQ8`, weights are laid out in 34-byte `Q8_0Block`s (`k / 32` blocks
       per row), not 256-element superblocks. Copy the exact `Q8_0` decode path
       already proven in `RoutedDownF16Kernel<WeightType::kQ8_0>`
       (`kernels_gemm.hip.cpp:1079-1115`):
       - Stage `BK = 2` K32 blocks per iteration (`for (int kb0 = 0; kb0 < num_kb; kb0 += 2)`),
         loading `w_head[2][2]` (`uint16_t` FP16 scale `d`) and `w_codes[2][2]`
         (`uint4` 16 signed int8 codes at `blk + 2 + 16 * f_c`, matching lane
         half `f_c = half_id ^ (sub_lane & 1)`).
       - Dequantize each 16-byte `uint4` to FP16 pairs using `CodesToHalves` with
         `^ 0x80808080U` sign flip and `kMagic = -1152.0F` (identical to
         `RoutedDownF16Kernel<kQ8_0>` and `DenseF16GEMMKernel`).
       - Keep the exact same `BN = 128`, `kRows = 64` (tile rows `0..7` gate,
         `8..15` up), activation LDS staging `s_act`, two-stage software
         pipelining (`fetch_stage` / `compute_stage`), and fused SwiGLU F16
         epilogue as `kQ4_K`/`kQ5_K`.
  2. **Dispatch `kQ8_0` in `RoutedGatedF16Gemm`** (`kernels_gemm.hip.cpp:1909-1916`):
     - Add `: type == WeightType::kQ8_0 ? RoutedPairF16Kernel<WeightType::kQ8_0>`
       and update the `k % 256 != 0` precondition only if needed (`K=2048` and
       `K=2560` are multiples of 256; keep `k % 64 == 0` for `kQ8_0` if wider
       tests pass `K=512`).
  3. **Update `Executor::WmmaExperts()` and `Executor::MoeExperts()`**
     (`src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp:1676-1735`):
     - Add `l.ffn_gate_exps.type == GgmlType::kQ8_0` to `WmmaExperts()`.
     - In `MoeExperts()` (line 1720), map `l.ffn_gate_exps.type` to
       `WeightType::kQ8_0` when `kQ8_0` (instead of the two-way ternary
       `kQ5_K ? kQ5_K : kQ4_K`!).
     - For non-wide matrix batches (`routed_wide_tiles_ == 0`, e.g.
       `n_tokens` in `33..95`), `RoutedF16Gemm` already instantiates
       `WeightType::kQ8_0` at `tile_rows = 16` and `48` (`kernels_gemm.hip.cpp:1870`),
       so both wide and narrow WMMA paths work cleanly.
- **Invariants and pitfalls:**
  - Do NOT touch `qwen4exp_mmq_q8_0_moe_raw` until `WmmaExperts()` is verified;
    keep `mul_mat_q<Q8_0>` as fallback for arbitrary non-aligned shapes in tests.
  - Because `kQ8_0` has `num_kb = k / 32` (64 blocks at `K=2048`), double-buffer
    only 2 blocks (`uint4 w_codes[2][2]`, `uint32_t w_head[2][2]`) instead of
    superblock arrays `raw_codes[4]`/`codes[4]` (use `if constexpr (kQ8)` to
    avoid inflating VGPRs!). Target `<= 160` VGPRs and `0` spills.
  - Preserve `row_live` zeroing of `scale` so out-of-bounds rows contribute `0.0F`.
- **Verification and promotion gate:**
  - Add a `Q8_0` test case to `tests/families/qwen/qwen4exp/routed_wmma_ops_test.cpp`
    comparing `RoutedGatedF16Gemm(..., WeightType::kQ8_0, ...)` against
    separate `RoutedF16Gemm` + `SwigluHalf` and CPU F32 reference for ragged
    buckets (`1, 7, 16, 17, 64, 128, 129` rows per expert).
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(routed_wmma_ops|moe_epilogue_ops)$'`.
  - Check `tools/ci/check-kernel-resources.py` for zero scratch/spills on
    `RoutedPairF16Kernel<WeightType::kQ8_0>`.
  - Benchmark `gufo bench -m "$Q8_MODEL" -p 512,1024,2048,4096 -n 0 -r 3` and
    `gufo bench -m "$Q8_MODEL" --validate-prefill 1024 -p 1024 -n 0 -r 1`.
  - **Expected result:** `Q8_0 pp2048` drops from `1,077 ms` to `~880–900 ms`
    (`~2,275–2,325 tok/s`, **+20–22%** standalone before WP-2).

---

### WP-2: Native BF16 Fused Hyper-Connections (Prefill and Decode)

- **Target:** `Q8_0` prefill (WP-2a) and `Q8_0` AR + MTP decode (WP-2b).
- **Measured baseline:** `OpenUncensored Q8_0` stores all 81 HC weight pairs
  (`hc_attn_down_inject`, `hc_attn_up`, `hc_ffn_down_inject`, `hc_ffn_up`,
  `output_hc_down/up`, `blk.40.hc_*`) in **`BF16`** (`684.7 MB` trunk).
  - **Prefill (`1,078.5 ms`):** `Cijk_..._MT32x32x64` hipBLASLt BF16 GEMM takes
    **256.53 ms** (160 calls, **5.36 TFLOP/s = 9.7% of BF16 peak**), plus
    `NarrowKernel<hip_bfloat16>` (**43.76 ms**), unfused
    `HcMixEpilogueVec4Kernel<float>` (**64.48 ms**), and unfused
    `HcCombineVec4Kernel<float>` (**78.18 ms**) = **442.95 ms (41.1% of Q8_0
    prefill!)**.
  - **AR Decode (`21.99 ms`, 988 launches vs Q4's 641):** `SmallGemmKernel<BF16, 1>`
    takes **3.33 ms** (81 `hc_up` calls at `K=256` miss the `k % 512 == 0`
    unchecked vector path in `LaunchSmallGemm` at `kernels_gemm.hip.cpp:2883`!),
    plus `HcCombineKernel` (0.51 ms) + `HcMixEpilogueKernel` (0.23 ms) +
    `SiluScaleKernel` (0.09 ms) + `MoeEpilogueKernel` (0.08 ms) = **4.24 ms**
    and **+347 extra kernel launches/tok** (and `RouterFusedKernel` slows from
    0.24 ms to 0.58 ms because `HcMixQ8Fused`'s `next` 1 MiB prefetch never runs!).
- **Root causes:**
  1. `OwnBf16()` (`src/families/qwen/qwen4exp_engine/rocm/blaslt.cpp:32-37`)
     only accepts `IsHiddenWidth(k)` (`2048`/`2560`), rejecting HC down
     (`m=256, k=8192`) and HC up (`m=8192, k=256`).
  2. `Executor::Create` (`src/families/qwen/qwen4exp_engine/rocm/executor.cpp:860`)
     sets `wide_mixer_` only when `hc_ffn.down.type == kQ8_0`.
  3. `Executor::HcMix` (`executor_layers.cpp:636`) requires `kQ8_0` for
     `fused_projection` (`HcDownF16Gemm` + `HcMixF16Gemm`).
  4. `Executor::FusedMixer` (`executor_layers.cpp:463`) requires `kQ8_0` for
     `HcMixQ8FusedKernel`.
  5. `LaunchSmallGemm` (`kernels_gemm.hip.cpp:2883`) checks `k % (32 * 4 * 4) == 0`
     (`k % 512 == 0`), missing `k = 256` (`hc_up`).

#### Sub-package WP-2a: BF16 Prefill Fused HC Route

1. **Immediate `OwnBf16` + `DenseBf16Gemm` expansion** (`blaslt.cpp:32-37`,
   `kernels_gemm.hip.cpp:2703-2722`):
   - Extend `OwnBf16(type, m, k)` to also match known HC shapes:
     `(m == g.hc_rank && k == 4 * g.hidden)` and
     `(m == 4 * g.hidden && k == g.hc_rank)` across `kKnownGeometries`.
   - In `DenseBf16Gemm`, for `m == 256 && k == 8192` (or `m <= 512`), launch
     `DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, false, true>`
     (gives `32 × 4 = 128` blocks on 40 CUs instead of 64 blocks!) and for
     `m == 8192 && k == 256` (`IsHcUpShape(m, k)`), use `BM=256, BN=128, BK=1, WM=4, WN=2, kRowGroup=32, kBf16=true`.
   - This eliminates hipBLASLt's `MT32x32x64` rotated-K bug and cuts the 256.5 ms
     BF16 HC GEMMs down to ~50–60 ms immediately.
2. **Full BF16 `wide_mixer_` fusion** (`executor.cpp:860`, `executor_layers.cpp:480-740`,
   `kernels.hip.cpp:480-850`, `kernels_gemm.hip.cpp:1994-2670`):
   - Generalize `wide_mixer_` to accept `kQ8_0` **or** `kBF16` (`wide_mixer_bf16_`
     flag when `hc_ffn.down.type == kBF16 && hc_ffn.up.type == kBF16`).
   - Parameterize `HcCombineVec4Kernel<XnT, ...>` and `HcCombineMoeF16Kernel` on
     output norm element type `XnT = __half | hip_bfloat16` (writing `s_.xn_half`
     as `hip_bfloat16` with `xn_q8 = nullptr` when `wide_mixer_bf16_` is true —
     zero `NarrowKernel<hip_bfloat16>` and zero `xn_q8`!). Note: `HcCombineMoeF16Kernel`
     already reads F16 `s_.down_e` from WP-1's `RoutedDownF16Kernel<Q8_0>`,
     eliminating `MoeEpilogueVec4Kernel` (30.6 ms) AND `HcCombineVec4Kernel<float>`
     (78.2 ms) together!
   - Add two thin BF16 template instantiations of `DenseF16GEMMKernel`
     (`kernels_gemm.hip.cpp`):
     - `HcDownBf16Gemm`: `kBf16 = true` + fused `SiluScale(acc * 0.25F)` written
       as `hip_bfloat16` into `s_.hc_gate` (same role as `HcDownF16Gemm`!).
     - `HcMixBf16Gemm`: `DenseF16GEMMKernel<256, 128, 1, 4, 2, 32, true, false, false, false, true>`
       (`kHcMix = true, kBf16 = true`): reads BF16 `up`, BF16 `low_rank`, BF16
       `xn`, writes `s_.x_half` (FP16 for `DenseF16` / `RoutedPairF16`!) and
       `s_.x_q8t` (when needed) in ONE launch, eliminating `HcMixEpilogueVec4Kernel<float>`
       (64.5 ms)!
   - Important: inside `DenseF16GEMMKernel`'s `kHcMix` epilogue (`kernels_gemm.hip.cpp:2425`),
     when `kBf16` is true, convert `xn` via `Load4Bf16` (`__bfloat1622float2`),
     while still emitting `mixed_half` as **`__half`** (FP16) because the
     downstream `ssm_in` / `attn_qkv` / `RoutedPairF16` / `router` kernels
     consume FP16 activations!

#### Sub-package WP-2b: BF16 Decode Fused HC Mixer (`HcMixBf16FusedKernel`)

1. **Quick fix in `LaunchSmallGemm`** (`kernels_gemm.hip.cpp:2883`):
   - Add a 2-step unchecked vector path when `aligned && k % (32 * 4 * 2) == 0`
     (`k % 256 == 0`) so `SmallGemmKernel<BF16, tokens>` uses coalesced 16-byte
     loads on `K=256` whenever the non-fused path runs (e.g. `hc_head`, `MtpHead`,
     `MtpBody`).
2. **Add `HcMixBf16FusedKernel<kTokens, kGeomHidden, kGeomRank>`** in
   `src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp` (wire through
   `Qwen4expOps` in `hc_mix.hpp` and `DefaultOps<G>`):
   - Follow the exact multi-phase persistent work-queue architecture of
     `HcMixQ8FusedKernel` (MoE epilogue -> `HcCombine` -> down tiles ->
     `SiluScale` -> up + `HcMixEpilogue` -> `next` 1 MiB prefetch), with three
     clean simplifications for BF16:
     - **No `xn_q8` / `lo_q8` quantization inside `HcCombine` or `SiluScale`!**
       Store `s_.xn` (F32) or BF16 directly, and store `SiluF(down * 0.25F)` as
       `float` (or `hip_bfloat16`) in `lo_s` in LDS (`256 × 2 B = 512 B/token`).
     - **Down phase (`256 × 8192` BF16):** 1 wave per row (`32` tiles × 8 waves),
       each lane reads `uint4` (8 BF16 weights = 16 B) and `float4` × 2 (or
       narrowed BF16 `uint4`) activations, accumulates in FP32 with `__fmaf_rn`,
       and reduces via `WaveSum`. With `8192 × 2 B = 16 KB/row` and 256 rows =
       4.19 MB, coalesced `uint4` loads reach ~220 GB/s (~19 µs vs ~40 µs
       unfused).
     - **Up phase (`8192 × 256` BF16):** 1 unit = 32 hidden channels across 4
       streams (4 waves × 32 rows = 128 rows/unit, 64 units for `D=2048`), each
       lane reads 8 BF16 weights (`uint4`, 16 B) per row (`32 lanes × 8 = 256 =
       entire K row in ONE coalesced 512-byte transaction per wave!!`).
     - Still emit `a.mixed_q8` (`QuantizeQ8_1Lane`) on output because the next
       projection (`ssm_in` / `attn_qkv` / `ffn_gate_exps`) IS `Q8_0`!
     - Use `constexpr std::uint32_t kHeld = kFusedHidden / kThreads;` (`8` for
       Qwen4, `10` for Flash-Next).
   - Update `Executor::FusedMixer()` (`executor_layers.cpp:463`) to accept
     `m.down.type == kBF16 && m.up.type == kBF16` and dispatch to
     `options_.ops->hc_mix_bf16_fused`.
- **Invariants and pitfalls:**
  - `OpenUncensored Q8_0` has `hc_attn_down_inject` (`8192 × 260` BF16) whose
    last 4 rows (`inject`) are converted to F32 by `CopyF32(m.inject)` at upload
    (`device_model.cpp:634`), so `m.inject.type == kF32` already matches
    `fused_inject = true`!
  - In `HcMixBf16FusedKernel`, match `SmallGemmKernel<BF16>`'s exact FP32
    conversion (`__bfloat162float`) and `WaveSum` order so single-token AR and
    multi-token verify (`n=2..8`) agree across widths.
  - Keep `HcMixBf16FusedKernel` VGPRs `<= 120` so all `32 + 64 = 96` blocks stay
    co-resident on 40 CUs.
- **Verification and promotion gate:**
  - Extend `tests/families/qwen/qwen4exp/blaslt_ops_test.cpp` (BF16 HC shapes +
    chunk invariance across batch 128/512/2048), `hc_mix_ops_test.cpp` (BF16
    fused decode mixer vs separate launches for `n=1..8` with and without
    `moe_out`), and `hc_route_ops_test.cpp` (BF16 wide prefill route).
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(blaslt_ops|hc_mix_ops|hc_route_ops)$'`.
  - Benchmark `Q8_0` AR & MTP `pp2048` and `tg128` (`gufo bench` + `gufo prompt`),
    plus `--validate-prefill 1024`.
  - **Expected result:** Combined with WP-1, `Q8_0 pp2048` drops from `1,077 ms`
    to `~600–640 ms` (`~3,200–3,400 tok/s`, **+68–79%**); `Q8_0` AR `tg128` rises
    from `46.88` to `~51–52.5 tok/s` (**+9–12%**).

---

### WP-3: Remove `xn_q8` Scattered RFO Writes in Prefill `HcCombine` and Move `HcDown` to FP16 WMMA

- **Target:** `UD-Q4_K_XL` prefill (`pp512..pp4096`, both d=0 and d=32K).
- **Measured baseline:** In `Q4 pp2048 @ d0` (555.6 ms), the two prefill combine
  kernels consume **95.60 ms (17.2% of total prefill!)**:
  - `HcCombineMoeF16Kernel<true, true, true, 2u>` (38 calls): **67.31 ms**
    (`1,771.2 µs/call`, 287.3 MB logical R+W -> 162.2 GB/s vs 208.9 GB/s copy
    ceiling).
  - `HcCombineVec4Kernel<__half, true, true, 8u>` (39 calls): **28.29 ms**
    (`725.3 µs/call`, 16,512 B LDS).
  - `HcDownF16Gemm` (`W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true, false>`,
    77 calls): **25.06 ms** (`325.4 µs/call`, **26.39 TOP/s = 46.2% of INT8
    peak**, grid `16×4 = 64` blocks on 40 CUs = 1.6 waves!).
- **Root cause:**
  1. Every one of the 77 combines writes **two copies** of the `2048 × 8192`
     normalized residual: `s_.xn_half` (`33.55 MB` FP16, read by `HcMixF16Gemm`)
     and `s_.xn_q8t` (`18.87 MB` `Q8ActTile`, read ONLY by `HcDownF16Gemm`).
  2. In both `HcCombineMoeF16Kernel` (`src/families/qwen/qwen4exp_engine/rocm/kernels.hip.cpp:811-838`)
     and `HcCombineVec4Kernel` (`kernels.hip.cpp:585-621`), `blockIdx.x = t`
     (1 token/CU) scatters 16-byte data slices and **4-byte float scales** into
     576-byte `Q8ActTile` structs shared across 16 tokens (`t / 16`) executing on
     16 different CUs — creating cross-CU false sharing and L2/MALL
     Read-For-Ownership (RFO) write amplification across `77 × 18.87 MB = 1.45 GB`
     of writes per `pp2048`!
  3. `HcCombineVec4Kernel` still allocates `16,512 B` of LDS (`s_xn`) to hold
     the F16 norm row for `HcInjectPart`, whereas commit `a731a5fa` already
     eliminated `s_xn` from `HcCombineMoeF16Kernel` (128 B LDS) by keeping each
     hidden chunk's 4 streams in registers (`part[4]`).
- **Step-by-step implementation design:**
  1. **Replace `HcDownF16Gemm` with a Q8_0-weight × FP16-activation WMMA kernel**
     (`src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:1731-1750` and
     `kernels.hpp`):
     - Input is `s_.xn_half` (`[n_tokens, 8192]` FP16 — already written by
       `HcCombine`!), weights are `m.down` (`[256, 8192]` Q8_0, only 2.23 MB!),
       output is `reinterpret_cast<__half*>(s_.hc_gate)` (`[n_tokens, 256]` FP16)
       with fused `SiluF(acc * 0.25F)` epilogue (`__float2half_rn`).
     - Choose a tile shape that fills all 40 CUs cleanly at `M=256, N=2048`:
       `BM=64, BN=64, BK=2, WM=2, WN=4` (`32 × 4 = 128` blocks = 3.2 waves on
       40 CUs) or `BM=32, BN=128, BK=4, WM=1, WN=8` (`16 × 8 = 128` blocks,
       matching `W8A8`'s narrow route!). Benchmark both via `qwen4exp_dense_gemm_bench`
       at `2048 × 256 × 8192` and `2048 × 320 × 10240` (Flash-Next).
     - Because `K = 8192` is large and `M = 256` is small, `m.down` (2.23 MB)
       stays 100% resident in the 32 MiB MALL; grouping token tiles (`kRowsFastest=true`,
       walking all 4/5 row tiles of a token tile together) maximizes `s_.xn_half`
       L2/MALL reuse!
  2. **Eliminate `xn_q8` writes from `HcCombineMoeF16Kernel` and
     `HcCombineVec4Kernel`** (`kernels.hip.cpp:480-845`, `executor_layers.cpp:498, 528`):
     - Pass `xn_q8 = nullptr` whenever `fused_projection` uses FP16 `HcDownF16Gemm`
       (add a compile-time `bool kWriteQ8 = false` template parameter so the
       entire `XorLane` absmax reduction, `roundf`, and `Q8ActTile` scatter store
       code is dead-code eliminated at compile time — cutting ~500 instructions
       and 1.45 GB of scattered RFO traffic!).
  3. **Eliminate `s_xn` (16 KB LDS) from `HcCombineVec4Kernel`** (`kernels.hip.cpp:487-645`):
     - Reorganize `HcCombineVec4Kernel<__half, true, true>`'s thread mapping to
       match `HcCombineMoeF16Kernel` (`c = 0..kMaxChunks-1` over `hidden`, inner
       loop `s = 0..3` over the 4 streams -> each thread holds `part[4]` in
       registers and calls `HcInjectPart` directly per chunk `c` with `128 B` LDS
       instead of `16,512 B`!).
     - Preserve the exact pinned `ss[s]` FMA accumulation order from
       `HcCombineMoeF16Kernel` (`kernels.hip.cpp:748-765`).
  4. **Check `s_.xn_q8t` scratch allocation** (`executor.cpp`): Once no caller
     reads `s_.xn_q8t` on the fused route, keep it only if fallback paths still
     require it (`!fused_projection` for `n_tokens < 96`).
- **Invariants and pitfalls:**
  - `s_.xn_half` is FP16 (10-bit mantissa) vs `s_.xn_q8t` (7-bit mantissa), so
    `HcDown` logits become *closer* to F32 reference, not worse; confirm with
    `qwen4_35b_a3b_gpu_probe` that KL to F32 is `<= 0.0289` and greedy prefill
    parity holds.
  - Retain `W8A8BlockedWmmaGEMMKernel` for `shexp_gate/up` and `attn_out` where
    `s_.x_q8t` is still consumed.
  - Ensure `HcCombineVec4Kernel` and `HcCombineMoeF16Kernel` stay bit-identical
    for `kDefer=true` vs `kDefer=false` (`hc_route_ops_test`).
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(hc_route_ops|projection_ops|moe_epilogue_ops)$'`.
  - Microbenchmark `HcDown` at `(2048, 256, 8192)` and `(2048, 320, 10240)` with
    `qwen4exp_dense_gemm_bench`.
  - Profile `Q4 pp2048` with `tools/prof/prof.py diff` before/after to verify both
    `HcCombine*` (~95.6 ms -> ~72–78 ms) and `HcDown` (~25.1 ms -> ~16–19 ms) drop.
  - Unprofiled `gufo bench -m "$Q4_MODEL" -p 512,1024,2048,4096 -n 0 -r 3`.
  - **Expected result:** **−22 to −32 ms** on `Q4 pp2048` (`3,696 -> ~3,850–3,925 tok/s`, **+4.1–6.1%**).

---

### WP-4: Fix MTP Prefill Catch-Up (`blk.40` Stacking Bug + Wide `DenseBatch`/`HcMixBatch`)

- **Target:** `UD-Q4_K_XL` and `Q8_0` MTP prefill (`pp512..pp4096` at all depths)
  plus `UD-Q4_K_XL` MTP draft steps.
- **Measured baseline:**
  - `Q4 MTP pp2048` catch-up (`MtpBody(..., kv_only=true)`, 2,047 tokens) takes
    **26.64 ms** (`554.1 ms AR -> 589.4 ms MTP`, −6.0% prefill throughput).
  - `Q8_0 MTP pp2048` catch-up takes **26.20 ms** (`1,077.0 ms AR -> 1,119.0 ms MTP`).
  - `Q4` MTP single draft step dispatches **60 kernels** (`0.99–1.09 ms`) vs
    `Q8_0`'s 54 kernels because `blk.40` lacks stacked `attn_qkv`.
- **Root causes (all three verified in source & trace):**
  1. **Missing `Q5_K` stacking in `device_model.cpp:641-674`:** `stackable()`
     rejects `t->type != kQ8_0` before `Projection()` upcasts `Q5_K` to `Q8_0`.
     Because `UD-Q4_K_XL`'s embedded `blk.40` stores `attn_q/k/v` as `Q5_K`,
     `d.attn_qkv` stays empty! That makes `cache_only = kv_only && !l.attn_qkv.empty()`
     (`src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp:2218`) evaluate
     to **`false`**, wasting **8.76 ms** on `attn_q` (5.19 ms), `UnpackQGate`/
     `RmsNorm(Q)`/`Rope(Q)` (1.25 ms), and `Attention`/`attn_out`/`hc_ffn`/
     `RoutedF16` MoE (2.32 ms) on dead catch-up rows — AND adds 6 extra kernel
     launches to every Q4 MTP draft step!
  2. **Tiny-tile decode kernels on 2,047/8,188 prefill rows (`batch.cpp:803-862`,
     `mmvq.hip.cpp:1121`):** `MtpBody` calls `DenseBatch` to preserve row-wise
     Q8_1 / K-order cache invariance between prompt chunks and decode. For Q8_0
     (`nextn_fc_hidden` = `8,188` rows, `5.47 ms`; `nextn_fc_embedding` = `1.27 ms`;
     `hc_attn.up` = `1.33 ms`), `mul_mat_q8_decode_batch<2, false, true>` uses
     `BM=16` rows/block (32,640 blocks, 184 VGPRs, 32 KB LDS = 1 WG/CU ->
     **6.3 TFLOP/s = 11% of INT8 peak!**). For BF16 (`indexer_k` = `0.85 ms` in
     Q4; `hc_attn` + `indexer_k` = **`12.87 ms`** in Q8_0!), `DenseBatch` calls
     `SmallGemmKernel<BF16, 8u>` (8-row decode kernel tiled 255×!).
  3. **Scalar decode epilogue (`batch.cpp:210`):** `HcMixBatch` calls
     `HcMixEpilogueKernel<4u>` (**3.16 ms** in Q4, **2.72 ms** in Q8_0) instead
     of `HcMixEpilogueVec4` (~0.75 ms).
- **Step-by-step implementation design:**
  1. **Stack homogeneous `Q5_K` QKV tensors on upload** (`src/families/qwen/qwen4exp_engine/rocm/device_model.cpp:641-674`):
     - Allow `stackable()` to accept `{kQ8_0}` OR homogeneous `{kQ5_K}` when
       `t->experts == 1`. In `Stack()`, when parts are `kQ5_K`, upcast each part
       to `Q8_0` directly into the contiguous stacked allocation (same arithmetic
       as calling `CopyAsQ8_0` individually, zero extra memory!).
     - Also harden `executor_passes.cpp:2218` (and `batch.cpp:381`) so
       `const bool cache_only = kv_only;` works even if `l.attn_qkv.empty()` by
       projecting only `l.attn_k` and `l.attn_v` + `RmsNorm`/`Rope`/`StoreKv` on
       K and V (skipping `l.attn_q` completely).
  2. **Route BF16 in `DenseBatch` to chunk-invariant `DenseBf16Gemm`**
     (`src/families/qwen/qwen4exp_engine/rocm/batch.cpp:808-812`):
     - When `w.type == kBF16 && rows >= 32` (and `w.cols % 32 == 0`), narrow `x`
       to BF16 and call `DenseBf16Gemm` (from `kernels_gemm.hip.cpp:2703`,
       extended in WP-2a for HC shapes — guaranteed fixed K accumulation order
       independent of batch width!).
     - Note: check `mtp_ops_test` cache-invariance test (`chunk vs full` and
       `prefill vs decode` agreement) — verify whether `SmallGemmKernel<BF16>`
       and `DenseBf16Gemm` match within the test's tolerance (if `mtp_ops_test`
       enforces strict decode-vs-prefill bit identity on BF16, use a wide-tile
       `SmallGemm` or `DenseBf16Gemm` consistently in `DenseBatch` for `rows > 8`).
  3. **Widen `mul_mat_q8_decode_batch` output tile (`BM=64, BN=32`) for wide
     `DenseBatch` (`rows >= 64, tokens >= 64`)** (`src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp:151-275, 1117-1126`):
     - Keep the **EXACT same K8 WMMA integer dot-product and reduction tree**
       per `(output_row, token)` (so every output bit is **100% bit-identical**
       to the 8-row decode vector kernel and `mul_mat_q8_decode_batch<2>`!).
     - Change block output coverage from `16 rows × 32 tokens` (184 VGPRs, 1
       WG/CU, reloading each 32-token activation slice 128×!) to `64 rows × 32
       tokens` (`4` waves × 16 rows × 2 token tiles, or `8` waves × 8 rows with
       16 KB LDS instead of 32 KB LDS -> 2 WGs/CU and **4× fewer activation reads**!).
     - Also handle `m == 256, k == 8192` (`hc_attn.down` currently hitting
       `qwen4exp_q8_hc_down_kernel<8>` for 1.14 ms) with the same wide Q8_1
       WMMA path if bit-exactness passes `mtp_ops_test`.
  4. **Use `HcMixEpilogueVec4` in `HcMixBatch` when `rows >= 32`** (`batch.cpp:200-220`):
     - When `rows >= 32 && c.hc_count == 4 && c.hidden_size % 4 == 0 && mixed_q8 == nullptr`
       (or extend `HcMixEpilogueVec4` with an optional `QuantizeQ8_1Lane` store),
       launch `HcMixEpilogueVec4` instead of scalar `HcMixEpilogueKernel<4u>`.
- **Invariants and pitfalls:**
  - Preserve `MtpBody` cache-reuse determinism: verify with `qwen4exp.mtp_ops`
    that chunked prefill catch-up (`1024 + 1024`) matches single-chunk (`2048`)
    and decode replay produces identical greedy and sampled trajectories.
  - For Q4 `blk.40`, verify stacking `Q5_K -> Q8_0` `attn_qkv` keeps the exact
    same greedy output SHA-256 and 56/100 draft acceptance on `gufo bench`!
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(mtp_ops|projection_ops|wide_verification)$'`.
  - Benchmark `Q4` and `Q8_0` MTP `pp2048` and `tg128` (`d=0, 8192, 32768`), plus
    `gufo prompt` real-prompt MTP (`n=256`).
  - **Expected result:** `Q4 MTP pp2048` gains **+18–20 ms (+3.3–3.6%)** plus
    **+0.5–0.8%** Q4 MTP decode (6 fewer launches per draft step); `Q8_0 MTP pp2048`
    gains **+19–21 ms**.

---

### WP-5: Native `Q6_K` Routed MoE Down Projection (`ffn_down_exps`, Layers 16–39)

- **Target:** `UD-Q4_K_XL` AR decode, MTP verify, prefill, model load time, and
  GPU memory (−1.45 GiB VRAM).
- **Measured baseline:** `UD-Q4_K_XL` stores layers 16–39 `ffn_down_exps`
  (`512 × 2048 × 256`) as **`Q6_K`** (`5,284.82 MB`). On upload,
  `device_model.cpp:217` upcasts them to **`Q8_0`** (`6,845.10 MB`, **+29.5%
  bytes, +1.45 GiB VRAM, +48.8 MB/tok decode traffic!**):
  - AR decode (`n=1`): `mul_mat_vec_q_moe<Q8_0, 4>` = **1.05 ms** (43.6 µs/layer
    vs 33.5 µs/layer for `Q5_K` layers 0–15).
  - MTP verify (`n=3`): `mul_mat_vec_q_moe<Q8_0, 4>` = **1.81 ms** (75.3 µs/layer
    vs 59.7 µs/layer for `Q5_K`).
  - Prefill (`pp2048`): `RoutedDownF16Kernel<Q8_0>` = **37.38 ms** (1.558 ms/layer
    vs 1.298 ms/layer for `Q5_K`).
- **Root cause:** `Uploader::Projection()` (`src/families/qwen/qwen4exp_engine/rocm/device_model.cpp:217-220`)
  unconditionally converts every `kQ6_K` tensor to `Q8_0` because neither
  `mul_mat_vec_q_moe` nor `RoutedDownF16Kernel` / `RoutedF16GEMMKernel` implements
  `Q6_K`.
- **Step-by-step implementation design:**
  1. **Keep multi-expert `Q6_K` native at upload** (`device_model.cpp:217-220`):
     - Change `if (t.type == core::GgmlType::kQ6_K || ...)` to
       `if ((t.type == core::GgmlType::kQ6_K || t.type == core::GgmlType::kQ5_K) && t.experts == 1)`.
  2. **Add `GGML_TYPE_Q6_K` to decode `mul_mat_vec_q_moe`**
     (`src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.hip.cpp:365, 415`,
     `mmvq.hip.cpp:1220-1280`):
     - `vec_dot_q6_K_q8_1` and `ggml_hip_type_traits<GGML_TYPE_Q6_K>` already
       exist in `qwen4exp_mmq` (used by `mul_mat_vec_q6k_dense`).
     - Add `GGML_TYPE_Q6_K` to the type guard in `moe_vector_projection`
       (`qwen4exp_mmq.hip.cpp:365`), `by_expert` (`qwen4exp_mmq.hip.cpp:416`),
       and `mul_mat_vec_moe_dispatch` (`mmvq.hip.cpp:1227`), launching
       `launch_moe<GGML_TYPE_Q6_K, 4>` for `down_view` (`K=512, experts_used=1`).
     - Verify `mmvq_moe_max_batch(GGML_TYPE_Q6_K)` and `get_vdr_mmvq(GGML_TYPE_Q6_K)`
       produce 0 VGPR spills and `<= 48` VGPRs.
  3. **Add `WeightType::kQ6_K` to `RoutedDownF16Kernel` and `RoutedF16GEMMKernel`**
     (`src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:990-1220, 1870-1890`,
     `executor_layers.cpp:1676-1755`):
     - `Q6_K` superblock layout (`210 B` per 256 weights): `uint8_t ql[128]`
       (low 4 bits), `uint8_t qh[64]` (high 2 bits), `int8_t scales[16]` (one
       signed int8 scale per 16 weights), `__half d` (superblock scale).
     - Note `K=512` is exactly **2 superblocks** (`num_sb = 2`, 420 bytes/row)!
     - In `RoutedDownF16Kernel<WeightType::kQ6_K>`:
       - Since `K=512` has only 2 superblocks (`16` K32 blocks), load each
         superblock's `ql`, `qh`, `scales`, `d` using aligned 32-bit/16-byte
         loads (remember 210 is 2-byte aligned, NOT 16-byte aligned — use
         `__builtin_memcpy` or split 2-byte-aligned `uint32_t` loads, as
         `Q8_0`'s 34-byte blocks do at line 1106!).
       - Each K32 block has TWO 16-element scales (`scales[2*sb32]` for lo K16,
         `scales[2*sb32 + 1]` for hi K16 — which maps 1-to-1 to lane halves
         `f_c = 0` and `f_c = 1`!!). That makes the FP16 WMMA dequantization
         exceptionally clean: lane `f_c` needs ONLY ONE scale `d * scales[2*sb32 + f_c]`
         and extracts 16 unsigned 6-bit integers `q = (ql_nib | (qh_2b << 4))` in
         `0..63`, bias `-32` via FP16 magic `-1056.0F` (`-1024 - 32`), scaled by
         `__half2` `scale2`!
     - Also add `WeightType::kQ6_K` to `RoutedF16GEMMKernel` (for `n_tokens = 33..95`
       non-wide matrix batches) and to `Executor::WmmaExperts()`
       (`executor_layers.cpp:1679`).
- **Invariants and pitfalls:**
  - `Q6_K` superblock size is `210` bytes (`210 % 4 == 2`), so **never cast**
    `w_row + sb * 210` directly to `const uint4*` (unaligned 128-bit load UB /
    hardware fault risk!). Always load via `__builtin_memcpy` into `uint32_t`
    words or `uint16_t` head + byte-offset `memcpy`.
  - Native `Q6_K` avoids the lossy intermediate re-quantization to `Q8_0` scales,
    so verify `KL to F32` via `qwen4_35b_a3b_gpu_probe` (should be equal or
    better than `0.0289`!).
- **Verification and promotion gate:**
  - Add `Q6_K` unit tests to `tests/families/qwen/qwen4exp/routed_wmma_ops_test.cpp`
    and `projection_ops_test.cpp` against CPU `dequantize_row_q6_K` F32 reference.
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(routed_wmma_ops|projection_ops)$'`.
  - Check resident model size drops from `33.75 GiB` to `~32.3 GiB` and load time
    improves.
  - Benchmark `UD-Q4_K_XL` AR `pp2048`/`tg128` and MTP `tg128` + real prompt.
  - **Expected result:** **−1.45 GiB VRAM**, **−0.22 to −0.28 ms** Q4 AR decode
    (+1.3–1.7%), **−0.35 to −0.45 ms** Q4 MTP `n=3` verify (+1.7–2.1%), and
    **−5.0 to −7.5 ms** Q4 `pp2048` (+0.9–1.4%).

---

### WP-6: Parallelize `GdnPrefillKernel` (Split-D Quick Win -> Chunkwise WY WMMA)

- **Target:** `UD-Q4_K_XL` and `Q8_0` prefill (`pp512..pp4096`).
- **Measured baseline:** `GdnPrefillKernel<GdnOutput::kHalf>` takes **38.89 ms**
  in `Q4 pp2048` (30 calls, 7.0% of wall time) and **38.50 ms** in `Q8_0 pp2048`,
  achieving only **4.97 TFLOP/s** (18.0% of 27.58 TFLOP/s VALU peak, 9.0% of
  55.01 TFLOP/s FP16 WMMA peak).
- **Root cause (`src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp:698-950`):**
  1. Launch grid is **`dim3(v_heads) = 32×1×1`** on a **40-CU GPU** — **8 CUs
     (20% of the GPU) sit completely idle** for all 38.9 ms (Flash-Next has 48 V
     heads > 40 CUs, hiding this underutilization).
  2. **204 VGPRs + 22,688 B LDS** caps occupancy to 1 WG/CU (2 waves/SIMD).
  3. Token-serial FP32 VALU recurrence has `O(T)` serial dependency per head and
     emits `122 s_mul_hi_u32 + 121 v_mad_u64_u32` addressing overhead.
  4. On `side_stream_`, `DenseF16SsmGemm` (`kernels_gemm.hip.cpp:2860`) launches
     the Z-gate tiles (`30.80 ms`) using `kSsmConv=true` (**256 VGPRs, 36.8 KB
     LDS = 1 WG/CU**) even though Z does zero convolution, blocking co-residency
     with `GdnPrefillKernel`!
- **Step-by-step implementation design (two independent milestones):**
  - **WP-6a (Bit-identical Split-D + Z-stream co-residency — land first):**
    1. In `DenseF16SsmGemm` (`kernels_gemm.hip.cpp:2858-2866`), launch the Z-gate
       tiles on `z_stream` with `kSsmConv = false` (`DenseF16GEMMKernel<256, 128, 1, 4, 2, 2>`
       or `<256, 128, 2, 8, 1, 2, false, false>`), dropping LDS from 36.8 KB to
       24.5 KB so Z tiles co-reside on the 8 idle CUs during GDN.
    2. In `GdnPrefillKernel`, notice every row `0..127` of the `128 × 128` state
       matrix `S[h]` is completely independent until `GdnEpilogueRow`'s RMSNorm!
       When `v_heads == 32` (Qwen4-35B-A3B), split each head across **2 blocks of
       64 rows** (`grid = dim3(v_heads, 2) = 64` blocks, `kRows = 1` instead of
       `2` -> cuts state VGPRs in half, from **204 -> ~118 VGPRs**, doubling
       occupancy AND utilizing all 40 CUs!).
       - To avoid a 32 MB global round-trip of `o`, write each block's 64 raw
         outputs to `out_half` (or a small scratch) or exchange the single
         partial `sum_sq` float per `(head, token)` between the two partner
         blocks in a tiny `[v_heads, n_tokens, 2]` F32 buffer (256 KB) followed
         by a lightweight vectorized `GdnEpilogueHalfKernel` (~0.9 ms across 30
         layers — net **−6 to −10 ms**!).
       - Precompute `const std::size_t ch_stride = channels;` and increment
         pointers by `kW * ch_stride` per window instead of recomputing
         `t * channels` (eliminating `121 v_mad_u64_u32`!).
  - **WP-6b (Algorithmic leap — Chunkwise Parallel WY Gated DeltaNet with WMMA):**
    1. Implement chunkwise Gated DeltaNet (`chunk_size C = 64`, 32 chunks for
       `T = 2048` -> `32 heads × 32 chunks = 1,024` parallel tiles!) in
       `kernels_gdn.hip.cpp`:
       - **Phase 1 (Per-chunk intra-chunk WY factors, grid `32 × (T/64)`):**
         Compute normalized `q`, `k`, log-decay prefix sums `g_t = sum_{i<=t} log(decay_i)`,
         lower-triangular `A = I + diag(beta) * strict_tril((K K^T) ⊙ exp(g_i - g_j))`,
         forward-substitute `T_wy = A^{-1} diag(beta)` in registers/LDS (`64 × 64`
         lower triangular, trivial in 8 waves!), and form `W = T_wy (K ⊙ exp(g))`
         and `U = T_wy V` (`64 × 128` each).
       - **Phase 2 (Inter-chunk state recurrence, grid `32 × 2` blocks):**
         For chunk `c = 0..T/64-1`: compute `U_new = U_c - W_c S_c` (`64 × 128`
         via FP16 WMMA!), update `S_{c+1} = exp(g_{last}) S_c + (K_c ⊙ exp(g_{last}-g))^T U_new`
         (`128 × 128` via FP16 WMMA!), and store `S_c` per chunk (or fuse Phase 3).
       - **Phase 3 (Output + RMSNorm + SiLU(Z) epilogue, grid `32 × (T/64)`):**
         Compute `O_c = (Q_c ⊙ exp(g)) S_c + strict_tril((Q_c K_c^T) ⊙ exp(g_i - g_j)) U_new`
         via FP16 WMMA, apply RMSNorm + `SiLU(z)` + write `GdnOutput::kHalf`!
    2. Use `tools/bench/qfn_gdn_prefill_bench.hip` (already in the repo!) to
       benchmark & validate chunkwise WY against the exact recurrent reference
       before integrating into `kernels_gdn.hip.cpp`.
- **Invariants and pitfalls:**
  - Support `GdnCheckpoint` (`checkpoint.count > 0` prefix-cache snapshots at
    arbitrary token offsets — align or fall back to recurrent kernel for the
    checkpoint-straddling chunk).
  - Verify `exp(g_i - g_j)` numerical stability: clamp masked upper-triangle
    entries to `0.0F` *before* exponentiation (never compute `exp(+inf)` then
    multiply by `0` -> `NaN`!).
  - Validate with `qwen4exp.gdn_ops` (finite outputs, state accuracy, rollback,
    checkpoints) AND `qwen4_35b_a3b_gpu_probe` (KL to F32 `<= 0.0289`).
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.gdn_ops$'`.
  - Benchmark `Q4` and `Q8_0` `pp512, 1024, 2048, 4096`.
  - **Expected result:** WP-6a saves **−6 to −10 ms**; WP-6b cuts `GdnPrefill`
    from `38.9 ms` to `~11–15 ms` (**−24 to −28 ms = +4.5–5.2% Q4 prefill**!).

---

### WP-7: Optimize `HcMixQ8FusedKernel` for Qwen4-35B-A3B (`D=2048, rank=256`) and Tune Decode Prefetch Cap

- **Target:** `UD-Q4_K_XL` AR decode (`n=1`) and MTP verify (`n=2..8`).
- **Measured baseline:**
  - `HcMixQ8FusedKernel<1, 2048u, 256u>` (78 calls) takes **2.30 ms (13.5% of
    Q4 AR wall time!)** for `78 × 4.49 MB = 350.2 MB` -> **152.3 GB/s (63.9% of
    DRAM read peak — 0.83 ms above DRAM floor!)**.
  - `HcMixQ8FusedKernel<3, 2048u, 256u>` takes **2.65 ms (12.6% of Q4 MTP `n=3`
    verify)**.
  - HSACO ISA audit: **141 VGPRs, 88 SGPRs, 3,910 instructions, 124
    `global_load_b32`, 25 barriers** -> only **80 of 96 blocks co-resident** on
    40 CUs!
  - Micro-timeline audit: `PrefetchRangesKernel` on `s19` (`11.14 MB`) runs
    `101.6 µs`, overrunning past BOTH `ssm_out` (`68 µs`) AND `HcMixQ8FusedKernel`
    (`97 µs`), fighting for DRAM bandwidth during `HcMixQ8FusedKernel`!
- **Root causes (`src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp`):**
  1. **Dead second-half loads at `rank = 256` (`hc_mix_fused.hip.hpp:506-525`):**
     For Qwen4 (`kFusedRankBlocks = 8`), `second = (lane < 0)` is compile-time
     `false`, yet `v1[kAhead][2]`, `w1[kAhead]`, `u1[kTokens][2]`, and `d11` are
     unconditionally declared and loaded (`kb1 = kb0`) instead of wrapped in
     `if constexpr (kFusedRankBlocks > 8)`!
  2. **Hardcoded Flash-Next `kHeld = 10` (`hc_mix_fused.hip.hpp:391`):** Qwen4
     has `2048 / 256 = 8` elements/thread, not `10` — wastes 6 VGPRs and issues
     2 clamped dummy loads per thread.
  3. **32-bit scalar code loads (`hc_mix_fused.hip.hpp:305`):** `FusedCodes`
     performs `__builtin_memcpy(v, qs + 4*i, 8)` on 2-byte-aligned `Q8_0Block::qs`
     (`offsetof(Q8_0Block, qs) == 2`), emitting **124 `global_load_b32`** instead
     of aligned 64-bit loads (or loading the full 34-byte block via two 64-bit
     or `uint4` loads where aligned).
  4. **Occupancy cliff (`141 VGPRs > 120 VGPRs`):** At 141 VGPRs, each 8-wave
     workgroup consumes `4 × 144 = 576 VGPRs/SIMD`, capping residency to 2
     WGs/CU (`80` blocks total), leaving 16 of the 96 blocks waiting for wave 1
     to exit before loading their `up` weights!
  5. **Flash-Next-sized `kPrefetchOutputBytes = 12 MiB` (`executor_internal.hpp:178`):**
     Sized for Flash-Next's 16.7 MB `ssm_out` and 33 µs GDN; Qwen4's `ssm_out`
     is 8.9 MB and GDN is only 23.6 µs, causing `s19` to overrun through both
     `ssm_out` and `HcMixQ8FusedKernel`.
- **Step-by-step implementation design:**
  1. **Guard all `kFusedRankBlocks > 8` arrays and loads with `if constexpr (kFusedRankBlocks > 8)`**
     (`hc_mix_fused.hip.hpp:506-600`).
  2. **Set `constexpr std::uint32_t kHeld = (kFusedHidden + kThreads - 1) / kThreads;`**
     (`8` for Qwen4, `10` for Flash-Next) at line 391, and guard `kMoeSlots`
     specialization (`8` vs `10` slots at line 346: `kMaxSlots = 10` instead of
     `16` saves another 12 VGPRs!).
  3. **Target `<= 120 VGPRs` for `<1, 2048u, 256u>` (3 WGs/CU = all 96 blocks
     co-resident!):** Check VGPR count via `tools/ci/check-kernel-resources.py`
     after steps 1–2; if still `> 120`, test `kAhead = 8` (instead of `16`) in
     `qwen4exp_hc_mix_bench` and full `gufo bench` — with all 96 blocks resident,
     every `up` unit overlaps its weight loads with the down tiles simultaneously!
  4. **Evaluate Qwen4-geometry `Prefetch` budget** (`executor_layers.cpp:1046, 1221`,
     `executor_passes.cpp:695`): sweep `kPrefetchOutputBytes` (`0, 2, 4, 6, 8, 12 MiB`)
     and `kPrefetchMixerBytes` (`0, 2, 4 MiB`) on Qwen4-35B-A3B AR `tg128` &
     MTP `tg128` (keep Flash-Next unchanged if optimal values diverge; derive
     from `Geometry`!).
- **Invariants and pitfalls:**
  - Keep `Materialize()` barriers and exact FMA sequence (`__fmaf_rn(__fmul_rn(...))`)
    untouched so greedy output stays 100% bit-identical to `main`.
  - Remember instruction-cache placement sensitivity documented in
    `docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md`: do not move code
    ahead of `HcMixQ8FusedKernel`, `GdnDecodeFusedKernel`, or `AttentionKernel`
    when comparing small decode gains.
  - Benchmark `qwen4exp_hc_mix_bench` with **cold/rotating weights > 64 MiB**
    AND validate end-to-end with unprofiled `gufo bench`.
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(hc_mix_ops|decode_graph)$'`.
  - Confirm exact greedy SHA-256 parity on `Q4` AR & MTP `gufo bench` (`d=0, 8192, 32768`).
  - Verify `HcMixQ8FusedKernel<1, 2048u, 256u>` VGPRs drop to `<= 120` with `0` spills.
  - **Expected result:** **−0.55 to −0.85 ms** on Q4 AR decode (`59.8 -> ~62–63 tok/s`,
    **+3.5–5.2%**) and **−0.5 to −0.8 ms** on Q4 MTP verify.

---

### WP-8: Multi-Token and Multi-Session MoE Weight Reuse (`Q5_K`/`Q8_0` Split-Group + Grouped `ffn_down` + Full-Batch `MoeBatch`)

- **Target:** `Q8_0` and `UD-Q4_K_XL` MTP verification (`n=2..8`) and
  multi-session serving (`C=2, 4, 8`, both AR and MTP).
- **Measured baseline:**
  - **`Q8_0` MTP verify (`n=4`, 34.31 ms):** `mul_mat_vec_moe_grouped<Q8_0, 4, false>`
    takes **8.15 ms (203.7 µs/layer = 2.16× AR!)** and `mul_mat_vec_q_moe<Q8_0, 4, false>`
    (`ffn_down`) takes **3.85 ms (96.3 µs/layer = 2.24× AR!)** = **12.00 ms
    (42% of busy GPU time)**.
  - **`Q4` MTP verify (`n=3`, 21.07 ms):** `Q5_K` gate/up (16 layers) takes
    **120.4 µs/layer** vs `Q4_K` (24 layers) **92.1 µs/layer** (+31% slower per
    layer despite only +22% larger weights!), and `ffn_down` (`mul_mat_vec_q_moe`)
    takes **2.77 ms** without multi-token expert deduplication.
  - **`Q4` Serving C=4 MTP:** Aggregate output reaches only **130.78 tok/s**
    (+18.5% over C=4 AR `110.34 tok/s`) despite 85.2% draft acceptance.
- **Root causes:**
  1. **`mul_mat_vec_moe_grouped` (`src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp:523-575`):**
     `constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;` only loads
     and decodes weights once per expert (`Q4MoeFragment`) for `Q4_K`! For
     `Q5_K` (16/40 layers of Q4) and `Q8_0` (40/40 layers of Q8_0), the `else`
     branch calls `dot(weights, ...)` **inside the `for (int t = 0; t < columns; ++t)`
     loop**, reloading and re-decoding the exact same expert weights for every
     token that hits that expert — and wastes grid slots on duplicate anchors!
  2. **`Executor::MoeBatch` (`src/families/qwen/qwen4exp_engine/rocm/batch.cpp:923-956`):**
     Full-batch cross-request expert grouping (`n_tokens > 8` at `C=2..8`) is
     hardcoded to `l.ffn_gate_exps.type == kQ4_K && l.ffn_up_exps.type == kQ4_K`
     (and `qwen4exp_mmq.hip.cpp:390` sets `max_gated_rows = MMVQ_MAX_ROUTED_BATCH`
     for `Q4_K` only!). All 16 `Q5_K` layers of Q4 and all 40 `Q8_0` layers of
     Q8_0 fall into the `for (r = 0; r < rows; r += 8)` loop, re-reading shared
     experts up to `ceil(rows / 8)` times per layer!
  3. **Ungrouped `ffn_down` (`qwen4exp_mmq.hip.cpp:415`, `mmvq.hip.cpp:1220`):**
     `mul_mat_vec_q_moe` launches 1 wave per `(token, slot)` (`by_expert` only
     sorts slots — each wave still reads the weight row independently from
     DRAM/L2 when multiple tokens hit the same expert!).
- **Step-by-step implementation design:**
  1. **Add `Q8MoeFragment` and `Q5KMoeFragment` + enable `split` for `Q8_0` and
     `Q5_K` in `mul_mat_vec_moe_grouped`** (`mmvq.hip.cpp:496-705`):
     - `Q8MoeFragment` is minimal: load 1 `uint16_t d` (`__half`) + 2 `int32_t`
       (`v[0], v[1]`) per `Q8_0Block` (3 VGPRs per row -> 6 VGPRs for `w0, w1`!),
       then loop `for (t = 0; t < columns; ++t)` computing two
       `__builtin_amdgcn_sudot4` + `__fmaf_rn` per active token `t` — reusing
       loaded weights across all tokens sharing that expert!
     - `Q5KMoeFragment` mirrors `Q4MoeFragment` plus the 1-byte high-bit nibble
       spread (already documented in `SKILL.md`: *"spreading Q5 high-bit nibbles
       with multiply/mask removed shifts without changing dequantization"*).
     - Enable `split` for `Q8_0` (`tokens >= 2`!) and `Q5_K` (`tokens >= 3`),
       qualifying both shared-expert and disjoint-expert routing (note `SKILL.md`
       caution: if splitting into two launches slows `Q5_K` disjoint mixed work,
       keep single-launch `Q5KMoeFragment` weight reuse without the two-launch
       split for `Q5_K`, while testing two-launch split on `Q8_0`!).
  2. **Extend `MoeBatch` full-batch cross-request grouping to `Q5_K` and `Q8_0`**
     (`batch.cpp:923-948`, `qwen4exp_mmq.hip.cpp:390`, `mmvq.hip.cpp:620-705`):
     - Enable `group_moe_batch_split` + `MMVQ_MAX_ROUTED_BATCH` for `GGML_TYPE_Q8_0`
       and `GGML_TYPE_Q5_K` alongside `GGML_TYPE_Q4_K`, using `Q8MoeFragment` /
       `Q5KMoeFragment` inside the multi-token batch kernel!
  3. **Add grouped multi-token `ffn_down` kernel (`mul_mat_vec_moe_down_grouped`)**
     (`mmvq.hip.cpp`, `qwen4exp_mmq.hip.cpp:415-495`):
     - Reuse the exact `groups` table produced by `group_moe_slots` /
       `group_moe_batch_split` during gate/up (or build a lightweight expert ->
       slot-list group from `sorted_ids` already produced by
       `quantize_row_q8_1_by_expert`!):
       - Each block owns 4 output rows × 1 unique expert (`group`), loads each
         `K=512` weight block (`Q8_0`, `Q5_K`, or native `Q6_K` from WP-5) **ONCE**
         into registers, and computes the dot product for all `1..8` active
         `(token, slot)` inputs routed to that expert before writing each slot's
         output to `dst[slot * M + row]`!
       - Single-token experts (`count == 1`) take a compact 1-input path (zero
         loop/register overhead!).
- **Invariants and pitfalls:**
  - Every `Dot()` helper must preserve the exact per-block FP32 rounding and
    accumulation order of `vec_dot_q*_q8_1` so greedy and sampled outputs are
    **100% bit-identical** to `main` across all widths `n=1..64`!
  - Qualify on **both** homogeneous (shared experts) and distinct (disjoint
    experts) C=4/C=8 workloads via `tools/serving/gufo-serving-bench.py --corpus-layout distinct`
    and `homogeneous`!
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(projection_ops|moe_ids_ops|wide_verification)$'`.
  - Verify byte-identical greedy hashes on `Q4` and `Q8_0` MTP (`gufo prompt -n 256`
    and `gufo bench`).
  - Run `tools/serving/gufo-serving-bench.py --concurrency 1,2,4` on `UD-Q4_K_XL`
    and `Q8_0` (AR & MTP, distinct & homogeneous).
  - **Expected result:** `Q8_0` MTP decode jumps from `62.1` to `~70–74 tok/s`
    (**+12–18%** standalone; `~75–81 tok/s` with WP-2b), `Q4` MTP decode gains
    **+2.5–4.5%**, and `C=4` serving output gains **+15–25%**.

---

### WP-9: Long-Context (`d32K+`) Sparse Selection (`SelectScoreKernel`) and Sparse Attention Occupancy

- **Target:** `UD-Q4_K_XL` and `Q8_0` prefill at context depths `>= 8,192`
  (especially `d=32,768`, `65,536`, `131,072`).
- **Measured baseline (`Q4 pp2048 @ d32768`, 608.1 ms vs 555.6 ms @ d0):**
  - `SelectScoreKernel` (37 calls): **20.13 ms** (**1.07 TFLOP/s = 3.9% of VALU
    peak!**), **164 VGPRs, 106 SGPRs, 18 SGPR spills (`v_writelane_b32`/
    `v_readlane_b32`), 128 `v_cvt_f32_f16`**, stride-256B uncoalesced reads of
    `block_k`.
  - `WmmaCausalAttentionKernel<4u, 16u, true, 16u>` (10 calls): **54.24 ms**
    (`5.42 ms/call`), **201 VGPRs, 35,120 B LDS (= 1 WG/CU!!)**, 9,344 insns,
    2,651 SALU (28.4%), 821 branches.
- **Root causes (`src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp`):**
  1. **`SelectScoreKernel` (lines 312–366):** Assigns 1 block per query token `t0`
     and 1 thread per block key `b`, holding `uint32_t key[64]` (64 VGPRs) per
     thread. Adjacent lanes read `blocks[b * 128]` with **256-byte stride**
     (zero coalescing!), every token reloads the entire `block_k` (`256 KB` at
     d32K, `1 MB` at d128K!) from L2/DRAM, every key half is converted to F32
     four times (once per head), and Clang 24 overflows the SGPR file by **18
     spills** loading the uniform 128-float query vector!
  2. **`WmmaCausalAttentionKernel<4u, 16u, true, 16u>` (lines 1195–1580):**
     Allocates **35,120 B LDS** — exceeding the 32,768 B half-CU threshold by
     only **2,352 bytes**! Specifically: `k_lds` (16×264×2 = 8,448 B) + `v_lds`
     (256×24×2 = 12,288 B) + `s_lds` (2×2×16×17×4 = 4,352 B) + `p_lds`
     (32×24×2 = 1,536 B) + `union_words` (**2,052×4 = 8,208 B**) + scalars =
     35,120 B! Combined with **201 VGPRs** (9 VGPRs above 192!), the kernel is
     strictly pinned to **1 WG/CU**!
- **Step-by-step implementation design:**
  1. **Query-tiled cooperative `SelectScoreKernel` (`kernels_attention.hip.cpp:312-370`,
     dispatched for `n_tokens >= 16`; keep scalar path for decode `n_tokens < 16`):**
     - Each 256-thread block covers **`TQ = 16` query tokens × `TB = 32` key
       blocks** (8 waves: each wave computes 2 query tokens × 32 blocks, or 16
       query tokens × 4 blocks).
     - Cooperatively load the `32 × 128` FP16 `block_k` tile into LDS as
       **100% coalesced `uint4` loads** (only `8 KB` LDS — or `16 KB` converted
       once to F32 in LDS!), eliminating the 256-byte stride completely!
     - **Option 9a (100% bit-exact to current `SelectScoreKernel`):** Stage
       converted `float s_k[32][128 + 1]` in LDS (16.5 KB) ONCE, then for each
       head `h = 0..3` load `q[t][h][0..127]` into LDS (`16 × 128 × 4 = 8 KB`,
       total 24.5 KB LDS -> 2 WGs/CU!) and compute the exact 32-lane `partial[32]`
       `fmaf` + binary reduction tree in registers — **zero SGPR spills, 16×
       fewer `block_k` reads, 4× fewer FP16→F32 converts, and 100% coalesced!**
     - **Option 9b (Fastest — FP16 WMMA `SelectScore`, if `select_ops_test`
       allows FP16 Q):** Convert `Q` tile to FP16 in LDS and run `v_wmma_f32_16x16x16_f16`
       for each head `h = 0..3`, ReLU (`fmaxf(score, 0.0F)`), sum 4 heads!
       Qualify top-k ranking parity against FP32 on real d32K prompts before
       preferring 9b over 9a — **start with 9a** because it is 100% bit-exact
       and already delivers a ~5× speedup (`20.1 ms -> ~3.5–4.5 ms`)!
  2. **Bring sparse `WmmaCausalAttentionKernel<4u, 16u, true, 16u>` below
     32,768 B LDS and `<= 192` VGPRs** (`kernels_attention.hip.cpp:1255-1365`):
     - Alias `union_words` and `k_lds`/`v_lds` or reduce `kListCapacity` from
       `4 * 512 + 4 = 2052` (8,208 B) to `1024 + 4` (4,112 B, covering up to
       `1024 × 32 × 32 = 1M` context in non-compact mode, and compact list
       overflow cleanly falls back to the existing `!compact` path!) — or reuse
       `s_lds` + `p_lds` (`5,888 B`) for the initial mask scan before the key
       loop starts! Cutting `union_words` by 4,096 B immediately drops LDS from
       **35,120 B -> 31,024 B (`< 32 KB`!)**.
     - Trim VGPRs from `201 -> <= 192` (only 9 VGPRs!) by scoping `local_words[8]`
       and `row_words[8][4]` inside the `if (sparse)` mask-building block *before*
       `q_frag[8]` is loaded (move the `q_frag` load *after* `if (sparse)` so
       their live ranges never overlap — frees ~40 VGPRs!).
     - Together, `< 32 KB` LDS + `<= 192` VGPRs **doubles occupancy from 1 WG/CU
       to 2 WGs/CU**!
- **Invariants and pitfalls:**
  - `select_ops_test` enforces exact tie ordering and FP32 ranking; do not
    break tie-breaking or causal `complete` bounds.
  - Keep `WmmaCausalAttentionKernel`'s exact softmax sum groups and `o_acc`
    rescaling order untouched (only move `q_frag` load after the mask compaction
    phase and trim LDS).
- **Verification and promotion gate:**
  - Run `ctest --preset gpu-full -R '^qwen4exp\.(select_ops|attention_ops)$'`.
  - Check `tools/ci/check-kernel-resources.py`: verify `SelectScoreKernel` drops
    from **18 SGPR spills -> 0**, and `WmmaCausalAttentionKernel<4u, 16u, true, 16u>`
    drops to `LDS <= 32768 B` and `VGPR <= 192`.
  - Benchmark `gufo bench -m "$Q4_MODEL" -p 2048 -n 0 -d 8192,32768 -r 3` and
    `qwen4exp_attn_bench`.
  - **Expected result:** **−26 to −32 ms** on `pp2048 @ d32768` (`3,368 -> ~3,520–3,560 tok/s`
    standalone, **+4.5–5.5%**, and **+10–15%+ at d64K–d128K**).

---

### WP-10: Shared-Engine Geometry and Compiler Quick Wins

Five independent, low-risk fixes (each can land as a small standalone PR):

1. **WP-10a — Add Qwen4 `RmsNormCachedKernel<8>` and `<32>`** (`src/families/qwen/qwen4exp_engine/rocm/kernels.hip.cpp:1126-1139`):
   - `RmsNormRows` only dispatches `RmsNormCachedKernel` for `10 * kThreads`
     (2560) and `40 * kThreads` (10240) — Flash-Next widths! Add
     `group_dim == 8 * kThreads` (`2048` -> `RmsNormCachedKernel<8>`) and
     `group_dim == 32 * kThreads` (`8192` -> `RmsNormCachedKernel<32>`).
   - Eliminates the second DRAM read of `x` on 3.75 ms of prefill `RmsNormKernel`
     + 1.87 ms of MTP catch-up + decode norms (**−1.5 to −2.5 ms** prefill).
   - Gate: `ctest -R '^qwen4exp\.(hc_mix_ops|hc_route_ops)$'` + exact greedy SHA-256
     parity (note `SKILL.md`: verify `RmsNormCachedKernel` uses explicit fused
     square accumulation matching `RmsNormKernel` on small unsaturated inputs!).
2. **WP-10b — Fix `DenseF16GEMMKernel<..., kAttention=true>` 15,524-instruction
   epilogue bloat** (`src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:2315-2395`):
   - Hoist loop-invariant `const float freq = powf(attention.theta, -2.0F * static_cast<float>(lane_id) / 64.0F);`
     (and `YarnFrequency`) **before** `for (int j = 0; j < kWaveTokTiles; ++j)`.
   - Replace `#pragma unroll` on `for (int j = 0; j < kWaveTokTiles; ++j)` with
     `#pragma unroll 1` (the epilogue runs once after all 64 K-blocks finish!).
   - Cuts kernel binary size from **15,524 insns -> ~2,000 insns**, eliminates
     I-cache thrashing and 1,016 `s_waitcnt`, and trims VGPRs below 192 on
     **23.62 ms** of `attn_qkv_gate` (**−2 to −4 ms** prefill).
   - Gate: `ctest -R '^qwen4exp\.(attention_ops|rope_scaling|projection_ops)$'` +
     exact greedy SHA-256 parity.
3. **WP-10c — Optimize `DenseF16GEMMKernel` `ssm_in` (`256 VGPRs, 36.8 KB LDS`,
   86.1 ms)** (`kernels_gemm.hip.cpp:2000-2280, 2850-2868`):
   - First, launch Z tiles with `kSsmConv = false` (also noted in WP-6a).
   - Second, evaluate `BK = 1` (`24,576 B` LDS instead of `36,864 B` — identical
     to the `kAttention` win documented at `kernels_gemm.hip.cpp:2624`!) on
     `ssm_in` QKV (`55.3 ms`): halves `own_a_lo/hi` from `[2]` to `[1]` (saves
     32 VGPRs -> drops from `256 -> ~224` VGPRs and `LDS < 32 KB` -> **2 WGs/CU**!).
   - Gate: `qwen4exp_dense_gemm_bench`, `ctest -R '^qwen4exp\.gdn_ops$'`, and
     unprofiled `gufo bench -p 2048 -n 0 -r 3` (retain only if unprofiled `pp2048`
     wins — `BK=1` doubles `__syncthreads()`, so verify end-to-end!).
4. **WP-10d — Eliminate `qwen4exp_mmq::mul_mat_q<Q8_0, 32>` 58-VGPR / 236 B
   scratch spill** (`src/families/qwen/qwen4exp_mmq/mmq.hpp`):
   - `tools/ci/check-kernel-resources.py` flags 4 instantiations of
     `mul_mat_q<Q8_0, 32>` spilling 27–58 VGPRs (112–236 B scratch/lane) plus
     96 other `mul_mat_q` instantiations using 16 B scratch.
   - Audit `get_mmq_y_host` / `mmq.hpp` register arrays for `mmq_y = 32` (or
     drop `mmq_y = 32` to `nwarps = 4` / `launch_bounds` tuning) so all `qwen4exp`
     kernels pass `check-kernel-resources.py` with 0 scratch spills.
5. **WP-10e — Add `mul_mat_vec_q8_ahead<8>` for Qwen4 `K = 2048, rows <= 64`**
   (`src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp:722`):
   - Line 722 checks `k % (32 * 8 * 20) == 0` (`5120`), which never fires for
     Qwen4's `ssm_alpha_beta` (`64 × 2048` Q8_0 in `UD-Q4_K_XL`). Add
     `else if (tokens == 1 && rows <= 64 && k % (32 * 8 * 8) == 0)` launching
     `mul_mat_vec_q8_ahead<8>` (all 8 K-iterations in flight for `K=2048`,
     byte-identical!).
   - Gate: `ctest -R '^qwen4exp\.projection_ops$'` + exact greedy SHA-256 parity.

---

## Explicit anti-patterns and already-exhausted directions

Do **not** delegate or spend cycles on the following items — every one is either
physically bandwidth-saturated, verified to be off the critical path, or already
tested and rejected in `docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md` or
`docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md`:

| Direction | Why to Skip | Evidence |
| --- | --- | --- |
| Optimizing `mul_mat_vec_q6k_dense<1>` (Q4 output head, 1.79 ms) or `mul_mat_vec_q8_ahead<4>` (dense Q8_0 GEMVs, 5.60 ms / Q8 head 2.32 ms) | Already at **225–232 GB/s (94.5–97.6% of measured 238.18 GB/s DRAM read ceiling)** | Live trace + `EXPERIMENTS.md` (8-block Q6_K unroll regressed MTP 75 -> 71 tok/s) |
| Wave64 W8A8 GEMM for `2048 × 4096` (`attn_output` / `ssm_out`) | Already tested on Qwen4-35B-A3B and rejected (within noise) | `docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md` |
| Optimizing `quantize_q8_1` during MTP verification (shows 1.8–4.0 ms in flat kernel tables) | Runs on side stream `s18` completely overlapped inside `mul_mat_vec_moe_grouped` on `s17` — **0 ms critical-path cost** | Stream timeline in [`kernel-profiles-and-isa.md`](kernel-profiles-and-isa.md#24-critical-micro-timeline-findings) |
| Skipping Layer 39 attention/FFN during MTP prefill (`572.5 ms` vs AR `555.6 ms`) | Mathematically required: `blk.40` MTP catch-up consumes all 2,048 rows of Layer 39's final residual | `executor_passes.cpp:625, 657` |
| Shrinking MTP draft vocabulary below 98,304 rows (e.g., 65,536) | Acceptance loss outweighs the tiny head saving | `EXPERIMENTS.md` (74.3 vs 75.4 tok/s) |
| Replacing `kMtpCosts` table alone (`src/models/qwen4_35b_a3b/traits.cpp`) | C1 is gate-limited (`0.75`), so table changes move C1 0% and regressed C4 by −1.7% | `EXPERIMENTS.md` + `traits.cpp:8-19` |
| Fusing routed `gate/up + quantize + down` into one 256-thread launch | Block barrier across 8 waves costs more than the two removed launch gaps (158 vs 153 µs) | Flash-Next `EXPERIMENTS.md` |
| Adding `__builtin_nontemporal_load` on streaming weight kernels | Bypasses Strix Halo's 32 MiB MALL and loses >50% achieved bandwidth | `docs/internal/performance.md` & `SKILL.md` |
| Microbenchmarking single projections (`4–25 MB`) in a tight loop | Fits inside 32 MiB MALL and reports fake 400–860 GB/s; always rotate `> 64 MiB` of weights | `docs/internal/performance.md` |
| Re-running `rocprofv3` with `-n >= 3` on decode | Triggers ROCm 10.1 `rocprofv3` deadlock on `hipGraphLaunch`; use `-n 2` for eager kernel traces and unprofiled runs for wall time | [`README.md`](README.md#profiling-caveat-rocprofv3--hip-graph-replay) |

