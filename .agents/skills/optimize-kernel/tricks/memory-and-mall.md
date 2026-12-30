# Memory Hierarchy, MALL (32 MiB), Padding, Lossless Packing & UMA

## 1. Non-temporal stores vs non-temporal loads (`dlc` vs `slc dlc`)

- **Mechanism:** Large write-only buffers (e.g., ~3 MiB/layer recurrent state or rollback snapshots) written with cacheable stores sit dirty in the 32 MiB MALL until subsequent weight streaming evicts them, contending with DRAM reads. Non-temporal stores (`__builtin_nontemporal_store`) bypass MALL cleanly. Conversely, `__builtin_nontemporal_load` emits `slc dlc`, bypassing L1/L2 where half-waves or adjacent blocks share weight/KV lines (and halving bandwidth on 34/36-byte GGML blocks!).
- **When it wins:**
  - Non-temporal **stores** for large write-only state outputs followed by streaming GEMVs (downstream expert latency dropped ~7–8 µs/layer).
  - Raw buffer loads with **`dlc`-only** (NOT `slc dlc`) when streaming huge cold weights so an ≤ 8 MiB hot prefetched set survives in MALL.
- **Anti-patterns & reopening:** Normal `__builtin_nontemporal_load` regressed across 5+ models (KV decode, MoE, paired Q4, TTS, ASR — up to +35% slower) and even caused divergence when half-waves shared reads. Reopen only for `dlc`-only streaming or strictly unshared single-pass buffers verified end-to-end.
- **Reopened with a reader:** Once one side launch reads a step's weights ahead into the MALL, nontemporal loads win in every launch behind it (Qwen4 UD-Q4 74.3 → 75.9 tok/s; plain expert loads cost Flash-Next 8%): the cache stays the reader's. Keep the reader at least 4 MiB ahead of the step, or it and the launch both fetch the same weights from DRAM. Up to about 64 MiB of such loads leave 16 MiB of read-ahead alone; past that, wait for them ([measured](../../../../docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md#one-launch-for-the-experts-and-a-reader-for-every-step-december-30-2026)). Only for weights nothing reads again soon: a wide pass that runs a projection in several launches needs plain loads in all but the last (eight users of Qwen4 UD-Q8 lost up to 2.5%, one user gained), so measure two, four and eight users as well. And size a read-ahead window for two processes: two of 28 MiB overflow the cache.
- **Numerics:** Bit-exact (cache hint only).

## 2. MALL-aware chunking & grouped rasterization (`GroupedRasterTile`)

- **Mechanism:** When activation + output working sets exceed 32 MiB MALL, linear row/column grids re-read activations or weights from DRAM on every sweep. Sweeping blocks in MALL-sized groups preserves reuse.
- **When it wins:**
  - **Grouped rasterization** in wide prefills (`4096`-row token groups sweeping all output tiles before advancing; `256` tokens for matrices `<= 8 MiB`, `1024` tokens for `> 8 MiB` gated to `batch >= 4096`).
  - **Capping drafter prefill injection chunks to MALL** (`1024` rows beat `2048` and `4096`, which spilled out of 32 MiB MALL).
  - **Token-major grids** for long-context indexer scoring so compressed keys stay hot across adjacent query tiles.
- **Anti-patterns & reopening:** Tile-major block order on routed down projections doubled activation re-reads (2× slower); gating `1024`-token raster groups to small `1.5K–2K` prompts regressed short prefill; static 16K scratch bloated GTT by +4 GiB (only use wide passes when transient/dynamic or when amortizing NVMe streaming).
- **Numerics:** Bit-exact.

## 3. Opportunistic MALL weight prefetching (strict contention rule)

- **Mechanism:** MALL delivers ~825–950 GB/s vs ~240 GB/s DRAM, so preloading 1–2 MiB of the next projection during a DRAM-idle window can hide latency.
- **When it wins:**
  - Idle tail blocks of a fused kernel preloading `<= 1 MiB` of the next router/projection once down tiles finish.
  - Shallow-context side-stream prefetch with enough blocks (`~40` blocks; `12` blocks cannot saturate DRAM in time and regresses).
  - **Explicitly turning prefetch OFF at deep context (`ctx >= 8192`) or sparse attention:** stops prefetched weights from fighting KV/indexer DRAM reads and getting evicted before use (+1.2–1.65% deep decode).
- **Anti-patterns & reopening:** Prefetching `> 2 MiB`; side-stream prefetch inside latency-bound drafters (doubled attention/norm latency); side-stream prefetch beside DRAM-saturated routed experts or concurrent DFlash2 verification (−5% to −12.5%); prefetching into MALL on coarse-grain managed weights where `WeightAllocator` bypasses MALL reuse (test with the production allocator, never `hipMalloc` alone!).
- **Numerics:** Bit-exact.

## 4. Stride padding against DRAM / L2 channel aliasing

- **Mechanism:** Row pitches that are exact multiples of a few KiB (**2, 4, 5, 8 and 16 KiB** measured) hit partition camping on `gfx1151`: the rows a tile gathers together share a few channels.
- **When it wins:**
  - Adding `+64` elements (`k + 64`) to BF16 GEMM operand pitches (+69% lab TFLOPS), `+512 B` (256 halves) to 8 KiB F16 rows (`103 → 203 GB/s`, +97%), `+128 B` to residual rows, or `+32` halves to SSM outputs.
  - **F16 rows that a kernel gathers many of at once:** `+64` halves (128 B) on a dense GEMM's activation rows (4 KiB pitch: `11.3 → 9.9 ms`; 5 KiB: `8.5 → 7.3 ms`; `64` to `192` halves do equally well), and `+128` halves (256 B) on rows of four 4 KiB streams (`1.55 → 1.21 ms`) or on the 4 KiB expert rows a combine sums per token (`4.85 → 4.46 ms`). These are 8,192-token passes; the first GEMM gained only 2% at 2,048 tokens.
- **Anti-patterns & reopening:** Over-padding (`+256 B` residual or `64/128/256` half SSM padding lost to `+32` halves); strided attention paths (2× slower than unpadded); output rows a large GEMM only writes, tiled Q8 activations, and the same combine at a 5 KiB pitch (all within 1–2%).
- **Numerics:** Bit-exact (zero/ignore padding elements), but every reader of the buffer needs the new stride ([numerics-and-measurement.md](numerics-and-measurement.md), section 3).

## 5. Lossless packing & precision narrowing for bandwidth-bound passes

- **Mechanism:** On strictly DRAM-bound passes (decode GEMVs, HC combines, WMMA-only intermediates), shrinking bytes read yields near-linear speedups when unpack VALU stays hidden behind DRAM latency.
- **When it wins:**
  - **Lossless 2-bit UE8M0 scale packing** (base byte + 24×2-bit deltas packed into `uint2`): cuts MXFP4 scale working set 3× and replaces 6 scattered loads with 1 coalesced `uint2` load, bit-identical.
  - **Lossless 12-bit BF16 decode packing** (sign + 4-bit relative exponent codebook + 7-bit mantissa + escape table, packed on GPU in ~0.3 s): −20% decode wall time and fits matrices inside 32 MiB MALL (only worthwhile when extra VRAM is acceptable — rejected when `+2.15 GiB` bought only +2%).
  - **In-place planar Q8_0 head + rigorous upper-bound screening:** splits upper/lower nibbles with 3-bit error code in unused scale bits (0 extra VRAM); upper nibbles prune >99% of vocab rows while rescoring exact survivors, cutting 1-row head time ~44% bit-identically.
  - **Lossless F16 narrowing of WMMA-only intermediates:** when every consumer immediately rounds to F16/BF16 (HC reads, gated norms, MoE latents, skipped unused F32 copies), bit-identical.
  - **Keeping native weight formats (e.g., native `Q6_K` vs load-time upcast to `Q8_0`):** saves memory, upload time, decode bandwidth, and avoids double-rounding.
- **Anti-patterns & reopening:** Entropy coding Q8_0 (codes already carry 7.5+ bits/weight); lossy BF16 prefill residuals without multi-domain NLL/KL gating (improved one model, degraded tool-prompt NLL `+0.044 nats` on another).
- **Numerics:** Lossless encodings must be bit-identical; any lossy narrowing requires paired F32-oracle KL across prose, code, chat, and tool prompts.

## 6. UMA placement, host-coherent memory, and Linux KFD compaction

- **Host-coherent (fine-grained) memory is UNCACHED on GPU:** Never read a host-coherent scratch buffer directly from a multi-wave GEMM (every weight wave re-reads uncached memory — copying once to device memory cut PLE projection `3.8 ms → 0.43 ms`, 8× faster!). Direct host-coherent read wins only for single-pass linear reads.
- **Mapped vs device-copied weights:** Small/medium BF16/F16 models (ASR, TTS, DiT) run much faster on device copies than host-mapped (mapped ASR was 58% slower); huge quantized LLMs do better host-mapped (complete device copy was 3–8% slower), while huge-page-backed immutable weights gave ~2% AR decode on 27B.
- **Defeating Linux KFD queue suspension:** Host-memory compaction can migrate registered pages and suspend every GPU queue for seconds. Use nonpaged runtime buffers, long-term pins via `io_uring` buffer registration (split at Linux's 1 GiB/buffer cap), and a 2-segment / 2 GiB free cache reserve prepared *before* readiness and prefill chunks (never allocate/pin during capture or decode).
- **Startup & footprint hygiene:** Unmap checkpoint files after GPU upload (drops dead file-backed RSS); prepare cold kernels and `hipBLASLt` plans before HTTP readiness (eliminates ~100 ms first-request pauses); grow batch KV slots on demand and release on idle; never mix HIP (`ROCr`) and Loom (`libamdf`) in the same Linux process (both bind `/dev/kfd` VM).
