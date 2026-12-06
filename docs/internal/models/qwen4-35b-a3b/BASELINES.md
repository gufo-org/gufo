# Baselines, Hardware Ceilings, and GGUF Tensor Maps

Measured on December 6, 2026 against `gufo 0.40.0` at commit `616aafff`
(`.#release` Nix package, ROCm 10.1.0, AMD clang 24.0.0) on Strix Halo
(`gfx1151`, 40 CUs, 2.90 GHz, 125 GiB unified LPDDR5X). Idle GPU temperature
before measurements: 41 °C (12.8 W).

## 1. Measured `gfx1151` Hardware Ceilings (`tools/bench/gfx1151_peak.hip`)

Built via `nix develop -c tools/bench/build.sh gfx1151_peak` and executed
unprofiled with verified checksums:

| Metric | Measured Ceiling | Notes |
| --- | ---: | --- |
| WMMA INT8 | 57.18 TOP/s | 0 FP32 epilogue triples: 56.70 TOP/s; 4 triples: 47.65 TOP/s; 8 triples: 42.69 TOP/s |
| WMMA BF16 | 55.05 TFLOP/s | Wave32 `v_wmma_f32_16x16x16_bf16` |
| WMMA FP16 | 55.01 TFLOP/s | Wave32 `v_wmma_f32_16x16x16_f16` |
| VALU FP32 FMA | 27.58 TFLOP/s | Dual-issue FMA ceiling |
| LDS Read | 6,070.94 GB/s | On-chip shared memory |
| DRAM Read | 238.18 GB/s | Streaming large-buffer read past 32 MiB MALL |
| DRAM Write | 216.95 GB/s | Streaming large-buffer write |
| DRAM Copy (R+W) | 208.91 GB/s | Combined read + write streaming copy |

## 2. Unprofiled `gufo bench` Baselines

All `gufo bench` runs use `-r 2` (mean ± half-range).

### 2.1 Context-Depth Matrix (`-p 2048 -n 128 -d 0,8192,32768 -r 2`)

| Checkpoint | Mode | Depth | Prefill `pp2048` (tok/s) | Prefill (ms) | Decode `tg128` (tok/s) | Decode (ms/tok) | Speculative Stats |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `UD-Q4_K_XL` (33.75 GiB) | AR | 0 | 3,695.83 ± 0.70 | 554.14 | 59.77 ± 0.34 | 16.73 | — |
| `UD-Q4_K_XL` | AR | 8,192 | 3,573.59 ± 0.19 | 573.09 | 57.25 ± 0.03 | 17.47 | — |
| `UD-Q4_K_XL` | AR | 32,768 | 3,367.88 ± 0.66 | 608.10 | 57.01 ± 0.02 | 17.54 | — |
| `UD-Q4_K_XL` | MTP (built-in) | 0 | 3,474.47 ± 0.84 | 589.44 | 83.48 ± 0.39 | 11.98 | 72 cycles, 56/100 acc (0 lookup) |
| `UD-Q4_K_XL` | MTP (built-in) | 8,192 | 3,332.53 ± 10.54 | 614.55 | 221.47 ± 6.49 | 4.52 | 12 cycles, 116/117 acc (101 lookup) |
| `UD-Q4_K_XL` | MTP (built-in) | 32,768 | 3,147.46 ± 1.28 | 650.68 | 178.14 ± 0.15 | 5.61 | 17 cycles, 111/137 acc (94/118 lookup) |
| `Q8_0` (55.32 GiB) | AR | 0 | 1,901.52 ± 0.42 | 1,077.03 | 46.88 ± 0.00 | 21.33 | — |
| `Q8_0` | AR | 8,192 | 1,909.62 ± 0.69 | 1,072.46 | 44.93 ± 0.01 | 22.26 | — |
| `Q8_0` | AR | 32,768 | 1,857.14 ± 0.38 | 1,102.77 | 44.84 ± 0.02 | 22.30 | — |
| `Q8_0` | MTP (sidecar) | 0 | 1,830.25 ± 0.11 | 1,118.97 | 203.23 ± 3.27 | 4.92 | 15 cycles, 113/115 acc (102 lookup, repetitive zeros) |
| `Q8_0` | MTP (sidecar) | 8,192 | 1,831.98 ± 0.14 | 1,117.92 | 152.22 ± 4.36 | 6.57 | 16 cycles, 112/126 acc (95/106 lookup) |
| `Q8_0` | MTP (sidecar) | 32,768 | 1,779.08 ± 1.02 | 1,151.16 | 193.87 ± 0.25 | 5.16 | 10 cycles, 118/119 acc (110 lookup) |

Observed anomalies immediately visible in the unprofiled baselines:
1. **`Q8_0` prefill is 1.94× slower than `UD-Q4_K_XL`** (`1,901.52` vs `3,695.83 tok/s`, +522.9 ms).
2. **MTP adds +35.3 ms (+6.4%) to `UD-Q4_K_XL` `pp2048`** (`554.1 → 589.4 ms`) and **+41.9 ms (+3.9%) to `Q8_0` `pp2048`** (`1,077.0 → 1,119.0 ms`).
3. At depth 8,192 and 32,768 (and depth 0 for `Q8_0`), synthetic bench prompts trigger prompt-lookup copying; pure neural MTP decode must be measured on non-repetitive real prompts (Section 2.3).

### 2.2 Prompt-Length Scaling (`-p 128,512,1024,2048,4096 -n 0 -r 2`, AR)

| Prompt Length | `UD-Q4_K_XL` (tok/s) | `UD-Q4_K_XL` (ms) | `Q8_0` (tok/s) | `Q8_0` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,362.35 ± 1.00 | 93.96 | 901.49 ± 3.49 | 141.99 |
| 512 | 2,813.09 ± 3.69 | 182.01 | 1,487.77 ± 2.52 | 344.14 |
| 1,024 | 3,338.70 ± 2.54 | 306.71 | 1,667.96 ± 3.29 | 613.92 |
| 2,048 | 3,698.09 ± 5.36 | 553.80 | 1,900.40 ± 0.06 | 1,077.67 |
| 4,096 | 3,635.44 ± 2.49 | 1,126.69 | 1,942.22 ± 0.19 | 2,108.93 |

### 2.3 Real-Prompt Pure Neural MTP Decode (`gufo prompt -n 256 -t 0.0 --think off`)

Technical prose prompt with `lookup_proposed=0`, verifying exact greedy token-trace SHA-256 parity between AR and MTP:

| Checkpoint | Mode | Decode (tok/s) | ms/tok | Cycles | Drafted / Accepted | Avg ms/cycle | Cycle / AR Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL` | AR | 59.91 | 16.69 | — | — | — | 1.00× |
| `UD-Q4_K_XL` | MTP (built-in) | 89.50 | 11.17 | 122 | 134 / 239 (56.1%) | 23.45 | 1.40× |
| `Q8_0` | AR | 46.70 | 21.41 | — | — | — | 1.00× |
| `Q8_0` | MTP (sidecar) | 62.12 | 16.10 | 116 | 104 / 210 (49.5%) | 35.53 | 1.66× |

### 2.4 Multi-Session HTTP Serving (`gufo serve --sessions 4 --context 8192`, `UD-Q4_K_XL`, `--no-cache-prompt`)

Measured with `tools/serving/gufo-serving-bench.py --concurrency 1,2,4 --warmup 1 --repetitions 2 --max-tokens 128`:

| Mode | Concurrency `C` | Request p50 (ms) | ITL p50 (ms) | Prefill (tok/s) | Per-User `tg` (tok/s) | Output (tok/s) | Draft Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AR | 1 | 2,344.66 | 16.78 | 2,296.03 | 59.69 | 54.59 | — |
| AR | 2 | 3,314.63 | 23.58 | 2,270.47 | 44.55 | 76.64 | — |
| AR | 4 | 4,603.32 | 32.11 | 2,265.41 | 34.04 | 110.34 | — |
| MTP | 1 | 1,586.29 | 10.88 | 2,199.52 | 92.79 | 80.69 | 135 / 203 (66.5%) |
| MTP | 2 | 2,568.00 | 17.02 | 2,193.91 | 59.33 | 98.93 | 207 / 238 (87.0%) |
| MTP | 4 | 3,860.08 | 25.83 | 2,152.88 | 42.86 | 130.78 | 432 / 507 (85.2%) |

At `C=4`, MTP output throughput (`130.78 tok/s`) beats AR (`110.34 tok/s`) by only +18.5% despite 85.2% draft acceptance, because batched verification multiplies active expert reads without sharing `Q5_K` or `ffn_down` weights across requests.

## 3. Decode DRAM Bandwidth Roofline

Decimal MB (`10^6` B) matching `gfx1151_peak` GB/s (`10^9` B/s), at depth 0 with chained GDN state (read-only on non-flush steps):

| Component | `UD-Q4_K_XL` (MB/tok) | `Q8_0` (MB/tok) | Notes |
| --- | ---: | ---: | --- |
| Dense attn/SSM projections (`Q8_0` + `ssm_beta_alpha`) | 1,363.4 | 1,367.1 | `ssm_beta_alpha` is `Q8_0` (4.2 MB) in Q4, `BF16` (7.9 MB) in Q8_0 |
| Hyper-connections (`hc_attn`, `hc_ffn`, `output_hc`) | 363.8 | 684.7 | `Q8_0` in Q4; **`BF16` in Q8_0 (1.88× larger)** |
| Shared experts (`gate`, `up`, `down`, 40 layers) | 133.7 | 133.7 | All `Q8_0` |
| Routed experts `gate+up` (8 of 256 per layer) | 411.0 | 713.0 | Q4: 24 `Q4_K` + 16 `Q5_K`; Q8_0: 40 `Q8_0` |
| Routed experts `down` (8 of 256 per layer) | 306.2 | 356.5 | **Q4 upcasts 24 `Q6_K` layers → `Q8_0` (+48.8 MB/tok, +1.45 GiB VRAM!)** |
| Router stack (narrowed to `F16` at load) | 42.1 | 42.1 | 40 × 2048 × 257 × 2 B |
| PLE key + value | 41.9 | 22.3 | `BF16` in Q4, `Q8_0` in Q8_0 |
| Output head (`248320 × 2048`) | 417.2 | 540.3 | `Q6_K` in Q4, `Q8_0` in Q8_0 |
| GDN recurrent state read (30 × 32 × 128 × 128 × 4 B) | 62.9 | 62.9 | Chained (flushed every 16 tokens) |
| **Total Read Footprint** | **3,142.2 MB** | **3,922.7 MB** | Excludes small activations/KV at d=0 |
| **DRAM Floor @ 238.18 GB/s** | **13.19 ms (75.8 tok/s)** | **16.47 ms (60.7 tok/s)** | Physical ceiling |
| **Measured AR d=0** | **16.73 ms (59.77 tok/s)** | **21.33 ms (46.88 tok/s)** | **78.9% / 77.2% of DRAM read peak** |
| **Headroom above DRAM Floor** | **3.54 ms (+26.8%)** | **4.86 ms (+29.5%)** | Plus 0.21 ms from removing Q6_K→Q8_0 upcast in Q4 |

## 4. GGUF Tensor Dtype Differences Between Checkpoints

Parsed directly from the GGUF shard headers:

| Tensor Role | Shape | Count | `UD-Q4_K_XL` Dtype (MB) | `Q8_0` Dtype (MB) | Runtime Impact |
| --- | --- | ---: | --- | --- | --- |
| `blk.X.hc_attn_down_inject` | `8192×260` | 40 | `Q8_0` (90.5) | **`BF16` (170.4)** | Q8_0 misses `wide_mixer_`, `FusedMixer`, and `OwnBf16` |
| `blk.X.hc_attn_up` | `256×8192` | 40 | `Q8_0` (89.1) | **`BF16` (167.8)** | Q8_0 hits 5.36 TFLOP/s hipBLASLt & non-vec `SmallGemm` |
| `blk.X.hc_ffn_down_inject` | `8192×260` | 40 | `Q8_0` (90.5) | **`BF16` (170.4)** | Same |
| `blk.X.hc_ffn_up` | `256×8192` | 40 | `Q8_0` (89.1) | **`BF16` (167.8)** | Same |
| `output_hc_down`, `output_hc_up` | `8192×256` / `256×8192` | 1 each | `Q8_0` (4.5) | **`BF16` (8.4)** | Same |
| `blk.X.ffn_gate_exps`, `up_exps` | `2048×512×256` | 40 | 24 `Q4_K` + 16 `Q5_K` | **40 `Q8_0` (22,817)** | Q8_0 misses `WmmaExperts` & `RoutedPairF16Kernel` |
| `blk.X.ffn_down_exps` | `512×2048×256` | 40 | **16 `Q5_K` + 24 `Q6_K`** | 40 `Q8_0` (11,409) | Q4 upcasts 24 `Q6_K` layers → `Q8_0` (+1.45 GiB) |
| `blk.X.ssm_beta_alpha` | `2048×64` | 30 | `Q8_0` (4.2) | `BF16` (7.9) | Hits `OwnBf16` in prefill |
| `blk.X.ple_key`, `ple_value` | `2048×8192`, `2048×2048` | 1 | `BF16` (41.9) | `Q8_0` (22.3) | Hits `DenseBf16Gemm` in Q4 |
| `output.weight` | `2048×248320` | 1 | `Q6_K` (417.2) | `Q8_0` (540.3) | Both reach ~95–98% of DRAM read peak in AR |
| `blk.40.attn_q/k/v` (MTP) | `2048×8192/512/512` | 1 | **`Q5_K` (13.0)** | `Q8_0` (20.1) | Q4 `Q5_K` fails `stackable()`, disabling `cache_only` |
| `blk.40.hc_*` (MTP) | `8192×260` / `256×8192` | 1 | `Q5_K` → `Q8_0` | **`BF16` (25.2)** | Q8_0 MTP catch-up hits `SmallGemm<BF16, 8u>` (12.9 ms) |
| `per_layer_token_embd` | `128×160003584` | 1 | `IQ4_NL` (11,520) | `Q8_0` (21,760) | Streamed on demand via `NgramTable` |
