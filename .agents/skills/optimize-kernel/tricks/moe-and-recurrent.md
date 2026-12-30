# MoE Routing, NVMe Streaming, Fusion & Recurrent Layers (GDN / SSM / Conv)

## 1. MoE prefill amortization, layout & decode expert grouping

- **Prefill amortization & padding:** At small batches (`512` rows), routed MoE is DRAM-bound and 16-row WMMA buckets waste ~1.54× compute on padding. At `2048–4096+` rows, padding drops to `1.08–1.18×` and routed experts become WMMA + dequant bound:
  - **Larger passes (`4K`, or `8K–32K` when scratch is transient):** +5–11% over 2K; **adaptive `128`-slot tiles** when `avg_slots >= 64` (−8% at 8K), keeping `64`-slot below that.
  - **Fixed `128`-tok paired gate/up + `64`-tok down tiles** beat complex mixed-tile splits (+11.6% slower when split).
  - **Chunk-major MXFP4 expert storage** (128-value chunks contiguous across rows, 256 B padded planes, 1 wave per 32 rows): **−22%** MoE down time, **+5.9% `pp2048`**, faster verify.
  - **Coalesced 16-byte `Q5_1` raw LDS staging:** Cut VGPRs `103 → 96` (unlocking 16 waves/SIMD vs 12).
  - **Prune last-layer non-logit routes:** +1.2–1.9% AR prefill.
  - *Anti-patterns:* Mixed/alternating tile launches, balanced MoE token splits, side-stream tail classes beside saturated 96-tok tiles (+11–18% slower), atomic in-place weighted combine in down epilogue (breaks exact slot sum order).
- **Decode expert grouping (collision-rate rule):** Grouping decode/verify rows by expert wins *only* when collision rate (`rows × top_k / num_experts`) is high (e.g., C8 or `>= 16` slots: ~215 GB/s on distinct bytes, +12–15%). At low collision (`M = 2..4` over 256–512 experts), L2 already deduplicates occasional hits and grouping overhead regresses.
  - **Split gate/up into separate waves of a 64-thread block** (2 rows/wave) wins for Q5_K `> 8` rows and Q4_K single-token groups, *loses* 10–15% for Q4_K multi-token groups.
  - **LDS staging on MoE down runs** wins for 16-byte-aligned formats (`Q5_K`) and *loses* on non-16B-aligned formats (`Q6_K` 210-byte blocks, `MXFP4` 16-byte regions).
  - **Multi-token router preload + per-token top-k** (1 block/token instead of serial in last block): **3.3× faster** at `n = 8` (keep original kernel at `n = 1`).

## 2. NVMe expert streaming & storage-tier engineering

When MoE weights exceed UMA capacity, NVMe queue depth, drive power states, and controller throttling dominate:

- **When it wins:**
  - **Parallel `1 MiB` read tasks / 16–32 workers** (`512 KiB` for small demand bursts `<= 128 MiB`, matching 1 OS NVMe command): +19% decode over `32 MiB / 8 workers`.
  - **NVMe keep-warm heartbeat:** Idle NVMe drives sleep after **24–33 ms** (turning `0.15 ms` reads into `0.95 ms`!). Issuing one 4 KiB direct read every **10 ms** (stopping 250 ms after last decode) eliminated GPU idle stalls on 63/64 steps (gather wait `1.03 → 0.22 ms`).
  - **Overlap resident experts (or attention/Mamba on Shortcut-MoE) with NVMe miss prefetch:** Hides storage latency bit-identically.
  - **Wide streamed prefill passes (`16K` rows) + in-pass checkpoints + dynamic wide gate (`>= 12 MiB/row` measured reads & saved wait `> 2×` GTT map cost):** 2× faster streamed prefill without regressing mostly-cached models (`0.6–0.8 GB/s` GTT map rate).
  - **Adaptive prefill prefetch (`> 1/64` miss rate) & NO decode prefetch:** Speculative next-layer decode prefetch (~21% hit rate) delays demand reads — turning it off boosted streamed DSpark **+22.5%**!
  - **Phase-sized worker wakeups** (`min(workers, tasks)`), **1-row-per-worker Engram claims**, and **OS page-cache / 256 MiB host cache** for hot n-gram/Engram rows.
- **Critical storage anti-patterns:**
  - **DRAM-less SSD command-count throttling:** Cutting tasks to `128 KiB` multiplied command rate 8× (`10–19K cmds/s`) and triggered controller throttling that collapsed bandwidth `3.5 → 0.7 GiB/s` for 65–75 s!
  - **Too many workers (48–128):** Starves demand expert reads and causes pool-lock contention ahead of GPU launch threads.
  - **Native AIO (`io_submit`)** does not fix drive power-state sleep; **size-class-isolated eviction** starves prefill (−35–47%).

## 3. Kernel fusion, epilogues & persistent chaining

- **High-payoff fusions:**
  - **Producer-written `Q8_1` activations** in GDN, routed gate/up, or HC combine epilogues (eliminates full launch + DRAM pass; +5–7% decode when combined with DPP). *Exception:* Do not fuse `Q8_1` quantization into large GEMM epilogues if it triples kernel time.
  - **Fused multi-phase single-grid mixers** (`combine + down/up + SiLU + epilogue`, with MoE epilogue as an *independent Phase-0 work-item range* inside the same grid): +3.6–4.6% decode.
  - **Deferred attention residual update:** Keep residual update in registers for the norm, store only stream weights, reapply FMA in FFN combine (−126 MB/layer traffic).
  - **Fused gate/up + SwiGLU + next-input packing** (deletes hundreds of MiB intermediate tensor), **fused QKV + RMSNorm + RoPE + packing**, **residual add into next RMSNorm**, **one-wave norm finalization** (cut barriers 10 → 5 using `__shfl_down` for the last 6 levels, preserving the descending sum tree!).
  - **Persistent two-matrix chained decode GEMVs** (48 persistent WGs claiming tiles from atomic counters across `o_a → o_b` or shared expert): removes inter-launch DRAM ramp/drain bit-identically.
  - **Gate, up and down experts in one launch with waves that stay** (each always has its next rows loading): +2.4% decode where a wave per row had lost. Never let a phase wait for rows of a workgroup that may not have started: 40 blocks beside a four-block reader hung on 20 WGPs, and so did two processes that each had some of theirs on the GPU, only after minutes. Mark each block's start and let finished blocks do the missing ones' part; taking work from blocks that are only slower cost up to 1%. Test it with most of the GPU held by another launch (`OccupyGpu`), which shows the fault at once ([measured](../../../../docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md#one-launch-for-the-experts-and-a-reader-for-every-step-december-30-2026)).
- **When fusion LOSES (anti-patterns):**
  - **VGPR spill across fused phases:** Folding MoE epilogue *inside* HC combine items spilled at 256 VGPRs and crashed AR `31.5 → 23.6 tok/s` (putting it as a separate Phase-0 block range in the same grid won!). Same for folding query prologue into merged GEMM or chaining routed gate/up + down.
  - **Serial tail stuck behind the slowest parallel GEMV block:** Folding router top-k or attention split-combine into the last block of a parallel GEMV (`49.4 µs` fused vs `37.3 µs` apart!) or 1,290 blocks spinning on one exit atomic.
  - **Destroying side-stream overlap** or **too few blocks at small batch** (`< 512` tokens).

## 4. Recurrent layers (Gated DeltaNet / SSM) & native convolutions

- **Single-launch fused prefill & decode GDN:**
  - Prefill: 1 8-wave block/value-head computing norms & gates per 4-token window in LDS, **uniform 3 loads/thread** (prevents in-order `vmcnt` stalls), LDS-only barriers, SGPR decay (+29 VOPD dual-issues), and **named register vectors** instead of indexed arrays (eliminates 112 B scratch).
  - Decode: Consecutive block ranges in one grid (`conv → norm → recur → epilogue` + `alpha/beta`) while recurrence blocks pre-stream their 3.1 MiB state in parallel; **publish raw outputs BEFORE storing non-temporal state** so the epilogue doesn't wait on state drain.
  - *Anti-patterns:* Dispatching recurrence blocks first (starves alpha/beta), multi-wave LDS prefill recurrence replacing barrier-free 1-wave blocks, DPP butterfly replacing LDS in `GdpRecur` (**5.4× slower** due to compiler dependency-chain pathology on `gfx1151`!), `float4` state unpack bloat, overlapping Z projection with GDN when it contends on DRAM (overlap only when Z is not needed until epilogue and DRAM is not saturated).
- **Chained / deferred recurrent state & zero-copy rollback (`GdnChainWords`):**
  - Append tiny per-token update vectors `(k, decay, beta, err)` to a 24-slot ring and replay them in registers on the next pass, flushing the 112 MiB full state only every `<= 16` rows (sweet spot; `8` and `24` equal or worse). Rollback simply decrements chain length — **bit-identical**, +1.4–3.6% decode, within 0.1 tok/s of the skip-all-stores ceiling! Materialize before wide passes, prefills, and snapshots.
- **Why chunked parallel WY GDN/GDP prefill failed 3× (and reopening rule):**
  - F16 WMMA operands degraded relative RMS **500×** (flipping greedy tool decisions); mid-chunk splits broke chunk invariance; F32 WY had no fewer state FMAs than sequential; 2-kernel WMMA hit a DRAM floor slower than sequential; single-kernel WY serialized prep barriers and spilled 1,172–1,400 B/lane!
  - *Reopen only if* a model has far larger head-dim/state ratios where sequential VALU dwarfs DRAM, split/F32 precision passes multi-domain NLL, and chunk boundaries align strictly with checkpoints.
- **Native convolutions (without MIOpen):** LDS im2col + lossless weight packing (matching teacher K rotation), implicit aligned-strip 3×3 convs, polyphase transposed convs (avoiding multi-GiB im2col buffers), incremental causal conv over new rows only (skipping im2col for `k = 1`), and `float4` 4-channel boundary SSM convs.
