# Attention, Sparse Indexers & KV Cache

## 1. Prefill WMMA flash attention

Prefill attention on RDNA 3.5 is usually **LDS-bandwidth/bank-conflict bound** (65–78% LDS active, 12–19% bank conflicts) and **VGPR/occupancy bound** (often 4–6 waves/SIMD).

- **When it wins:**
  - **Tile geometry:** `128-query × 32-key` (or `16-key` software-pipelined) with **8 waves** (or 4 waves splitting head dim on small-head models). On vision encoders, dropping `64-key` (255 VGPRs + 36 B scratch) to `32-key` (218 VGPRs, 0 spills) + folded `exp2` scale jumped `22 → 31 TFLOPS`.
  - **Pair of waves per head on a non-causal encoder (head dim 128, 32 queries):** each wave holds half of the head's channels, so every K or V fragment it loads serves two WMMAs. Split the softmax between the waves too: each one starts the scores of 16 queries from `-base`, hands the partial sums over through LDS, and the other's WMMAs go on adding to them. Each wave then runs the exponentials of its own 16 queries only and shares the packed weights. Against the same pair adding the partial sums and computing every weight in both waves, this took `29.5 → 25.4 ms` a layer at 12,160 rows (`41.0 → 47.6 TFLOPS`) and `340 → 297 µs` at 1,216. Four waves with a quarter of the head each reached 45.4, against 48.1 for the pair. Groups of 4 or 8 pairs were 10% and 33% slower.
  - **Coalesced 128-byte V loads + 8-half XOR-swizzled `vt` + overlapping `u.s`/`u.vt` LDS union:** Drops LDS to `<= 43.6 KiB` (**3 blocks/WGP**, 0 spills), cutting attention **−14% to −29%**. Packing V once per layer into dead scratch or staging `V^T` as 32-bit key pairs via 1 DPP swap also beats scalar LDS gathers.
  - **Software pipelining with separate K and `V^T` LDS buffers:** Overlaps tile `j`'s PV with `j+1`'s S, cutting `4 → 2` barriers per 16-key tile.
  - **`amdgpu_waves_per_eu(6)` occupancy tuning:** Trimming `253 → 235` VGPRs lets 2 blocks share a CU and hide each other's barrier phases (**−19% to −26%** on 2K–8K prefill).
  - **One `expf` per token in online softmax** (`expf(0) == 1`, only compute `expf(-|m - s|)`), **skip `o *= corr` when `corr == 1`**, **far tiles without mask/bias/idle rescales** (−14.5%), **half-wave output exchange without LDS**, and **bounded QK scheduling (groups of 2)** to stop Clang hoisting all 8 K fragments (`227 → 221` VGPRs).
  - **Lane-level sparse masking:** Check the 4-key block mask once per lane so masked lanes do not burn LDS bandwidth (unconditional read was +14% slower); pin PV WMMAs before the phase barrier.
- **Anti-patterns & reopening:**
  - **Staging K through XOR-swizzled LDS** (2 extra barriers/64-key block regressed +20% — coalescing V wins, staging K loses!).
  - **Naive `vdc`/`vkp` swap on `kVStride = 72` halves:** Triggers **16-way LDS bank conflicts** (+70–75% slower!).
  - **6, 12, 16, or 32 waves** when 8 waves fits cleanly; **query LDS staging** or **K/V register prefetch** (exceeds 64 KiB LDS or 256 VGPRs); **duplicating unmasked interior bodies** (I-cache bloat −2–3%).
  - **Halving sparse union list capacity** to drop below 32 KiB LDS if it triggers non-compact fallback walks at deep context.
- **Numerics:** Use **canonical tiling + VALU diagonal 16-key group** for causal/prefix bit-invariance (`gfx1151` WMMA zero-probability columns flush denormals and `-0` accumulators!). Pin softmax denominator FMA order (`fmaf(den, factor, last_exchange) + partial`) so `waves_per_eu` cannot flip 1 ULP under `-ffast-math`. Split dense vs sparse strictly at the indexer budget for chunk invariance.

## 2. Decode & verification attention (GQA sharing, split-KV, Wave64)

At deep context (`8K–1M`), decode attention is strictly **DRAM-bandwidth-bound** on KV cache reads.

- **When it wins:**
  - **GQA shared-KV blocks:** Read each KV row once for all query heads in the GQA group (e.g., GQA-16 `splits=32`, 16-key LDS tiles cut KV traffic 16×: +7% AR, +13% MTP, **+35% C8**; 6 query heads sharing 4-pos KV tile: +2.9% d32K AR; 2–4 heads on smaller groups).
  - **Grouping verification rows by KV partition:** Each session's verification rows share one KV pass (**2.95–3.66× faster** 8-token attention at 32K–64K, +16–20% HTTP TG).
  - **Wave64 multi-row verification attention:** 3 wave64 waves per even KV-head pair (four 16-lane heads/wave, 16-lane DPP row reduction without LDS) cut partials+reduce **−22% to −28%** (+6% d32K TG, byte-exact!). Keep Wave32 for `rows = 1` and odd KV head counts.
  - **CU-aligned split-KV counts:** Size partitions to fit CU waves (e.g., 16 partitions × 4 KV heads = 64 blocks beat 25 partitions = 100 blocks by **1.7×** due to wave quantization!). Keep split counts fixed across batch sizes to preserve `AR == spec == batched`.
  - **Short-context tweaks:** Paired KV loads + DPP reduction (−12.6% attn time), 128-thread short attention (`2–32` keys), wave-shuffle `fmaxf` softmax max (bit-exact because `fmaxf` is order-independent).
  - **Pure compressed-KV split fast path (MLA):** Exact FP16 pairs in LDS + single-`expf` softmax (−14–16% deep decode attention).
- **Anti-patterns & reopening:**
  - **Over-splitting KV (`64–128` splits):** Writeback and reduce overhead slows decode +13–36%.
  - **Folding split-reduction into the last split block:** Single block combining all heads loses what the launch saved (+0.3 ms/step).
  - **Decode K/V register prefetch or K LDS staging** when already DRAM-bound (LDS halves blocks/CU; FP32 KV staging costs more LDS than it saves).

## 3. Long-context sparse indexers & exact sampled-threshold filtering (64K–1M)

At `64K–1M` context, dense `O(L^2)` indexer scoring and `O(L)` FP32 score-matrix DRAM traffic dominate both prefill and decode (hundreds of MB/step).

- **When it wins:**
  - **WMMA indexer scoring + occupancy tuning:** Replace VALU/WaveSum scoring with F16 WMMA (`2.92×` faster decode indexer) and `2×2` WMMA (`32×32`) with swapped A/B for 100% coalesced 16-float stores (`2.08×` faster prefill). Tune `amdgpu_waves_per_eu(10)` (`224 → 144` VGPRs, 0 spills, 2×16-wave blocks/WGP: **−32% to −38%** at 20K–120K). Use fixed-grid grid-stride decode `SelectScore` instead of sizing grids for 1M max context.
  - **Exact sampled-threshold filtered selection (zero approximation!):**
    1. Score a shared causally-valid sample of keys (**sink + local + non-periodic / pseudo-random shared offsets**) on WMMA to find the exact `k`-th largest score as a rigorous lower bound (minus exact WMMA error bound if needed).
    2. Sweep all keys in `8–16` (prefill) or `64` (decode) split candidate buffers (zero global atomics!), emitting only keys `>= threshold` with ballot-skipping on empty tiles — eliminates **90–95% of score-matrix DRAM traffic**.
    3. Run exact `TopKCandKernel` with guaranteed overflow-free sizing (zero host sync) and exact dense fallback if overflow occurs.
    - *Measured wins:* **+18% to +32.4%** at 512K–1M prefill and **+21% to +47%** at 256K–1M decode, **100% bit-identical**!
  - **Fast exact radix TopK & compaction:** 12-bit Pass-0 histogram (`4096` bins reusing LDS, +8% at 256K), `float4` loads + 2-way `hist[2][256]` + zero-barrier `in_lds` + bitonic sort, multi-block decode TopK (`32–64` splits reusing idle score scratch tail), and one-pass 4-word mask compaction.
- **Anti-patterns & reopening:**
  - **Evenly spaced sample strides:** Alias periodic prompts and spike dense fallback rate to 9%+ — always mix sink + local + non-periodic shared offsets.
  - **Per-row independent hashed samples:** Destroys key sharing across query rows (reads ~1 GiB extra keys/launch).
  - **Oversized filter chunks (`fchunk = 1024`) shrinking per-split capacity:** Silently overflows into dense fallback above 500K (−27% at 1M!). Always audit dense-fallback call counts in `prof.py` at 128K–1M!
  - **U16 BF16 score matrices:** `global_store_b16` partial-sector writes + LDS histogram atomic conflicts make U16 slower than FP32.
  - **2×2 WMMA on DRAM-write-bound dense `< 64K` scorer:** Loses occupancy — use 2×2 WMMA on the compute-bound *filtered* scorer only.
  - **Reusing multi-GiB idle buffers as score scratch:** Hurts TLB (−1.3%); bound score scratch to working set (~20 MiB vs 128 MiB).
