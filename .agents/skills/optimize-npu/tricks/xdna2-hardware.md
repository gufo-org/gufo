# XDNA2 (AIE2P) Hardware Limits, DMA & Math Costs

Empirically verified hardware constraints for AMD XDNA2 NPUs (8×4 AIE2P array, 32 compute cores, 64 KiB local memory/tile) accessed via XRT and IRON (`mlir-aie`).

## 1. Array topology, channels, and shim DMA limits

- **Compute & memory tiles:** 8 columns × 4 compute rows = 32 cores (64 KiB data memory/tile, ~16 KiB program memory — decode attention cores at ~16.2 KB text have zero room to merge extra kernels).
- **Channel visibility:** Shared memory buffers must be accessible to both producer and consumer cores: **own tile plus north, south, and west** neighbors.
- **DMA worker cap per column:** Each shim tile has **2 MM2S + 2 S2MM** engines; allow **at most 2 DMA-issuing workers per column** (DMA paths count per `(worker, local tile, direction)`).
- **DMA-only strands need no compute core:** Simple affine ingress, `channel.fanout`, `channel.copy`, and memory-tile rings feeding multiple compute tiles run purely on DMA engines.
- **Buffer Descriptor (BD) hardware limits:**
  - Inner wrap dimensions (`d0`, `d1`) are at most **1023**.
  - Iteration repeat count is at most **64** (`queue repeat = s3 - 1`).
  - Only the **outermost (iteration) dimension** may have stride `0`.
  - A step is at most **2^20 words** (4 MiB): repeats that lie further apart fail when the instructions are generated, so split them into jobs.
  - Offsets are **int32 words**, keeping single buffers under **2 GiB** (use multi-buffer or 4 GiB arena addressing carefully where supported).

## 2. DRAM bandwidth, contiguous bursts, and firmware limits

- **Contiguous DRAM reads + local scatter beat strided DMA by ~3×:**
  - Small-burst strided shim DMA runs ~3× slower than contiguous bursts. Reading DRAM in long contiguous runs and scattering on the local tile made NPU attention **2.7× faster**.
  - Raw NPU DRAM read ceiling measured on Strix Halo: **~51–58 GB/s** (`Q8Gemm` ~57 GB/s; `BfpGemm` shim stream ~4.4 GB/s per core row).
- **`BfpGemm` is data-movement bound, not MAC bound:**
  - Removing the matrix multiply from `bfpgemm.cc` runs at the exact same speed (~12–14 TFLOPS on `512×2048×4096`). Do not spend time micro-scheduling inner MACs without first reducing bytes moved or raising shim stream utilization.
- **`host_only` XRT BOs are uncached on CPU:**
  - Reading elements directly out of a `host_only` BO for unpacking thrashes uncached memory. Copy out into a normal cached buffer before host unpacking.
- **Firmware 64 MiB heap limit (`EAGAIN` in `memory_create`):**
  - Queueing too many dispatches before `finish` (e.g., ~200 in-flight dispatches) exhausts the 64 MiB firmware heap. Cap in-flight dispatches (e.g., **32** in flight) to prevent `EAGAIN`.
- **xclbin hardware context switching (~2–3 ms each way):**
  - One xclbin = one hardware context. Switching contexts mid-frame costs ~2–3 ms per direction — keep an entire inference phase inside one xclbin (e.g., all layers of prefill or decode, or concatenating all jobs of a phase into one `BfpGemm`/`Q8Gemm` run).
  - A run of one operation that changes nothing does the whole switch (2.4 ms; 0.1 ms where the program is there already), so it can pass beside CPU work: `Program::Enter`. A wrong guess costs the next user two switches.
- **Per-dispatch reconfiguration overhead:**
  - Cold invocation 0 reconfiguration costs ~25 µs + ~1.5 µs/KB of transaction (firmware `BLOCKWRITE` at ~0.65 GB/s; program memory is 50–65% of bytes). Repeat resident invocations drop from ~189 µs to ~48 µs, while dropping program-memory writes after a core reset hangs firmware (`state 8 = TIMEOUT`).

## 3. AIE2P vector math & scheduling facts

- **BF16/F32 elementwise multiply costs:**
  - `vector.mulf` on BF16 is rejected by the AIE2P math policy; on F32 it expands to **~10 KB of code per multiply**!
  - Practical vector multiply is `fmul2` (BF16 splits + `dot2f`), though row kernels still run ~30 cycles/element — which is why host AVX2/FMA `host_ops.cpp` frequently beats running tiny elementwise ops on AIE2P.
- **Vector width & legalization:**
  - 64-lane F32 adds are **3.3× cheaper per element** than 16-lane adds.
  - 64-lane `dot2f` splits do not legalize.
- **Matrix loop & scheduler:**
  - Typical inner loop runs ~106 cycles per 32 MMAs and 40 grouped pops (grouped loads share one FIFO; 12 `ex` registers). Reordering pairs/block-major inside an already-saturated loop does not help.
  - Use **resource-stall scheduling** for AIE2P leaves containing `mma`, and source order for other leaves.
- **Precision pitfalls:**
  - `logisticf<afn>` SwiGLU degraded teacher-forced KL (`1.14e-2 → 1.51e-2`) — rejected.
  - BFP16 (`BfpGemm`, ~1% relative error/product) passes embeddings/audio encoders but failed reranker quality — always gate BFP16 per model against FP64/F32 oracles.
