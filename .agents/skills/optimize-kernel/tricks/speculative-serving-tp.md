# Speculative Decoding, HIP Graphs, Serving & USB4 RDMA TP=2

## 1. Speculative decoding (MTP, DFlash2, DSpark, prompt lookup & trees)

- **Draft head compression & shortlist rescoring:**
  - Scoring a 200K–248K Q8_0 vocab costs 2.6–3.9 ms/draft. **2-bit sketch + exact rescore within margin** (`SketchQ4K` / `Q2_K` shortlist: 99.4–100% top-16 recall, 100% argmax match) or **4-bit symmetric/prefix + dynamic per-request/per-script table** (covering Latin/Cyrillic/Han/Kana/Arabic) cuts head time 2–3×.
  - **CRITICAL TRAP — Token IDs are NOT frequency-ordered!** Taking the first 65,536 token IDs covered only 25% of prose on one model (control tokens sat at the end, −35%!). Always select rows by measured frequency/weight mass, and **empty covered slots on dynamic table extension** to prevent duplicate-row probability mass bugs in sampled verification!
  - *Anti-patterns:* 1-bit sketches or SVD low-rank heads (top-16 recall collapses to 0.65–0.86); over-quantizing drafter *body* weights (4-bit/Q2_K bodies lost acceptance/speed; Q4_K_M body beat Q8_0).
- **Width policies, calibration & sampling correctness:**
  - **CRITICAL SAMPLING-BIAS RULE (Stopping Rule):** Never choose sampled draft width using the *drawn* token's probability or lookahead — that biases the target distribution by up to **5% total variation**! Width decisions may use only information known *before* each draw (e.g., top-candidate probability).
  - **Calibrate sampled priors to actual serving temperature/top-k/top-p** (+7.9% sampled C1); add **censored saturation probes** so saturated repetitive history probes wider blocks; use **depth-aware verify-row slopes** (adding `max(0, measured_slope - short_slope)` so deep full-context verify doesn't over-draft and underperform AR); account for **cohort batch cost cliffs** at C2–C8 (+10–29% aggregate TG).
  - **Full-attention drafter sink-row pinning (`S = 256`):** Drafters without a sliding window collapse once positions `0..255` rotate out of the KV ring (`S = 16` is insufficient!). Pinning the first 256 rows and saving them in checkpoints restores full deep-context acceptance and beats enlarging the whole ring.
  - **Binary search for `q`'s support** in sampled block verification fixes `O(V × 64)` linear scans when `top_k == 0` (**+22% to +29%**, byte-identical). **Block verification** wins on long blocks (+3%) and is neutral on short gated chains.
  - **Grammar-forced multi-token verification:** Verify deterministic JSON/schema forced token spans directly in AR (no drafter needed: **−22% to −54% decode latency**, byte-identical!).
  - *Anti-patterns:* Fixed confidence cutoffs tuned on `gufo bench` (biases toward easy/repetitive text and regresses real prose/markdown!); sharper proposal temperature (`0.5×T`) or extra draft top-k/top-p; Gumbel/full-vocab coupling (rejection sampling already achieves maximal coupling); extending drafter window beyond trained context; early-layer logit-lens pruning (6–33% agreement).
- **Dynamic verification trees (fast-verify vs MoE roofline):**
  - Wins when marginal sibling row cost is small relative to runner-up hit rate (e.g., 0-VRAM dynamic 4-row tree packing 1 runner-up branch saved a draft call on 40% of steps → **+4.1%**, bit-identical).
  - Loses on sparse MoEs where each extra row loads ~70% new experts (`5–13 ms/row`), sitting below break-even.
- **Prompt lookup & agentic copy drafting:**
  - Require **12-token greedy / 24-token sampled** minimum matches (24-token match + neural-first on unestablished sources; copy only from prompt/existing context during sampling, NOT own output!).
  - **LZ77 self-extending repetition**, **wide 64-row verification** (widening only after **2 consecutive full copies**, reverting to 8 on rejection: +40–55% rewrites), **line-number-stripped prompt views** for `cat -n` / numbered tool outputs (**2.25× faster**!), and **message-boundary guards** (rejecting matches ending at user tags). Cap copies inside mixed copy+new-text C8 batches to avoid 180+ ms tail stalls.

## 2. HIP graphs, launch gaps, queues, SDMA & serving concurrency

- **ROCm 10.1/10.2 `hipGraphInstantiate` null-stream fence-dirty bug:** `hipGraphInstantiate` dirties the null stream's fence flag, forcing every subsequent call on any blocking stream to inject a system-scope barrier (`WaitActiveStreams`). **One-line fix:** call `hipStreamQuery(nullptr)` right after `hipGraphInstantiate`!
- **When HIP graphs help (and when they don't):**
  - Eager HIP launches (`1.8–4.1 µs`) are close to graph replay (`1.86–3.79 µs`). Graphs win on fast/thin decode loops and drafters (e.g., `Dflash2::Propose`, TTS talker/predictor) — especially when **overlapping graph recording with execution** (eliminates 5–10 ms short-request spikes), using **thread-local capture** (so async snapshot workers don't break peer graphs), pre-creating stable descriptors, and keying graphs with monotonic `graph_id` (prevents freed-address aliasing).
  - Graphs are flat (`<= 0.7%`) on slow 30–50 ms/tok decode steps already `>97%` GPU-busy — fuse kernels instead.
- **Short graphs lose their side stream:** HIP runs a graph without at least five levels of dependent forks on one stream (`ShouldCollapseToSingleStream`), with no error. A launch meant to run beside the others then runs in line. A reader in a one-layer graph gave up that way and cost DFlash2 3%, while decoding without a drafter gained ([measured](../../../../docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md#one-launch-for-the-experts-and-a-reader-for-every-step-december-30-2026)).
- **`hipExtAnyOrderLaunch` empty bridge kernel:** Inserting an empty any-order launch after streaming `>= 14 MiB` cuts the anomalous `6.5–10.6 µs` post-streaming gap by `~4 µs` (skip after smaller launches or persistent chained kernels).
- **4-queue hardware pool (idle spin bug):** Exceeding 4–8 KFD hardware queues keeps `gfx1151` spinning at **100% busy / 2.9 GHz / 36–41 W** when idle! Pool streams round-robin over `<= 4` queues (0% busy / 11 W idle). Avoid `hipStreamCreateWithPriority` (neutral or doubled C4 latency!).
- **SDMA async restores beside running decoders:** Use `hsa_amd_memory_async_copy_on_engine` with **CPU as source agent** (`~60 GB/s` vs `40 GB/s` GPU source!), zero extra compute queues, no cross-stream events, and route beside decode only when restore exceeds `max(10 ms, decode_round)` (cut 76K decode pauses `680 → 180 ms`).
- **VMM `RemapBarrier` + instant translation flush:** Remapping freed VA ranges on ROCm without flushing silently writes to stale pages; a 4 MiB `hipMalloc`/`hipFree` flush replaces a 400 µs idle wait (take stamps *after* `unmap`).
- **Serving & CPU hot paths:**
  - Shortest-remaining-prefill **with aging** (pure SRPT regresses realistic `>= 512`-token cohort makespan +18–33%!).
  - Keep image requests in solo batches (mixing images slows text medians −8.5%).
  - Deduplicate chat-template rendering and release the model mutex between renders; use flat sorted vectors + aggregate ledger charges instead of `std::map` (−78% cache RSS, 15 min → ms reclaim); use block-skipping GPU/CPU sampling (`top-64 + penalized` compact download, skipping 64-logit blocks below cutoff, AVX2 vs AVX-512 A/B — AVX-512 lost −4–38% on greedy scan while winning on int16×int8 code predictor!).
  - Never call non-thread-safe HTTP `is_cancelled` callbacks from GPU worker threads; wrap every worker thread in top-level `try/catch`; isolate per-slot OOM failures.

## 3. Two-host TP=2 over USB4 RDMA

- **Exact row split + resident experts:** Preserves 100% bit-identity with 1 host (avoid K-split partial sums which break bit-identity; never leave SSD streaming active when experts fit across 2 hosts!).
- **`hipDeviceScheduleBlockingSync`:** Prevents HIP host spin-waits from starving kernel per-CPU USB4 RDMA completions (cuts `<= 64 KiB` exchange p99 **`1–8 ms → 80–350 µs`**!).
- **Exclude NIC/verbs `msi_irqs` CPUs + SMT siblings for the whole rank process:** Prevents Gufo threads from preempting RDMA completion IRQs (`tx_wr` p99 `2.05 → 0.48 ms`, +8% AR, +5% DSpark; worker-only pinning does not work).
- **Monotonic / fixed small-message padding (`32 KiB`, or per-scope high-water up to `1 MiB`):** USB4 RDMA keeps receive credits *only* when consecutive SENDs keep identical length; changing length forces credit release + 1–2 ms sleep! Padding jumped AR **+27%** and DSpark **+22.7%**.
- **Pipelined 2-half / ranged-sorted prefill gathers** (+7–25% prefill; never overwrite an in-flight gather's rows), **equal row splits** (eliminates rank skew), **`grid_on_pass_ends`** (prevents 2K checkpoints from slicing 8K TP passes: +10–16% prefill), and **`--tp-transport rdma`** for control frames.
- *Anti-patterns:* 3–4 gather parts; chunking verify logits into `8m` small exchanges; splitting Engram/n-gram tables across ranks (drains GPU stream, −3–4% warm prefill); manual 2nd-cable striping (driver already stripes rails); heavy disk/build IO during active TP=2 runs (triggers `-ENOMEM` in contiguous DMA-BUF allocs and quarantines rails).
