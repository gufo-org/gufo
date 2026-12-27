# IRON Designs, Build-Time Hygiene & Small Kernels vs Custom Bundles

## 1. Keeping IRON (`mlir-aie`) build times fast and deterministic

- **Always use IRON `range_` loops — never Python `range`:**
  - Expanding 28 layers in Python `range` bloats MLIR verification and generated host C++ (`7.19 MB`, **292 s** cold build with GCC, **22 GiB RSS** with Clang!).
  - Keeping the schedule in IRON `range_` with a checked `DispatchTime[np.int32]` layer-count bound (host passes fixed depth, `require` rejects mismatches) keeps the loop un-unrolled through C++ emission: generated C++ shrinks `7.19 → 0.84 MB`, cold build drops **`292.7 s → 9.8 s`** (Clang `4.3 s`, **217 MiB RSS**), with **byte-identical** core ELFs and identical DMA/RTP/lock traces!
  - Note: a *constant-bound* `range_` shrinks initial MLIR but can still be unrolled before C++ emission — use a checked `DispatchTime` bound when host C++ emission blows up.
- **Verify phase plans without IRON or an NPU:**
  - Keep a fast CPU plan test (like `npu_prefill_plan_test`, ~1 ms) verifying every phase's weight, norm, KV, and reused activation scratch offsets against the host layout across all supported row counts (`M = 256, 512, 1024`).
- **Verify `dispatch_abi`:**
  - Always check IRON's `dispatch_abi` before calling a compiled dispatch library so mismatched scalar signatures fail cleanly rather than corrupting memory.
- **Gzip-compress unrolled instruction streams when `mlir-aie` blocks retained loops:**
  - When a pinned `mlir-aie` version hits DMA length errors, compiler crashes, or BD-reuse warnings with retained loops (e.g., `qwen3pre`), store the lowered instruction streams gzip-compressed (`*.bin.gz`, **~16× smaller**, e.g. `16.3 MB → ~1 MB`) and inflate on `Open` (`gufo-gzip`, CRC32 + ISIZE checked, byte-identical output).

## 2. Installed small kernels (`Q8Gemm` / `BfpGemm`) vs custom model IRON bundles

Choose the simplest design architecture that hits the target:

| Approach | Strengths | Trade-offs |
| --- | --- | --- |
| **Installed generic kernels (`Q8Gemm` + `BfpGemm` + `host_ops`)** | No per-model IRON compile step; works out of the box for extensions; `Q8Gemm` (`int16 × Q8_0`, `acc64`, block scales as int16 fractions of row max) achieves ~4e-5 vs F32, better KL (`8.2e-3` vs `3.17e-2`), and ~57 GB/s; `BfpGemm` shares one xclbin across all matrix shapes via dispatch-time RTPs. | Higher dispatch count + host row-op overhead between products (~10–20% lower peak throughput than a whole-layer fused custom IRON bundle on small LLMs). |
| **Fused multi-layer IRON bundle (`qwen3dec` / `qwen3pre`)** | Whole prefill or whole decode token in **one dispatch** (eliminates host↔NPU round trips and xclbin switches); hands K/V cache directly from prefill to decode. | Model-specific xclbin + dispatch library build; larger binary/cache footprint; tighter local memory & BD constraints. |

## 3. Proven NPU kernel & arena techniques

- **Concatenate all jobs of a `Run` into one instruction stream:**
  - In `BfpGemm` and `Q8Gemm`, generate instruction streams once per job shape and patch A, W, and C offsets linearly (asserting linear patchability on first use). Concatenate multiple jobs/parts/row-groups into a single transaction (`[info0, info1, ops, bytes] + ops`) to amortize the ~60–90 µs dispatch floor.
- **Batch short products across constant arena strides (`b_rep`):**
  - `bfpgemm_s` serves runs of short products in 128-row bands; batching one band from several calls whose weights lie at a constant stride `b_rep` avoids per-call dispatch overhead.
- **Lossless decode levers inside fused IRON designs:**
  - `Dot4` mmul; splitting ConvIn (all streams) + weight-free ConvMix; broadcast streams with parity skip; memtile depth 16; unpadded down records (e.g., 16 rows packed into 15 records); hi/lo BF16 attention MACs; pre-generating the next instruction stream with token-id patching; overlapping host next-decode prep with NPU finish.
- **Caller-owned weight arenas (`UseArena` / `FreeArena` / `ArenaManifest`):**
  - Placing packed weights in caller-allocated memory lets direct file reads populate the arena without re-encoding on every startup (direct reads fail on XRT's own BOs!) and lets idle models release memory cleanly (`FreeArena`).
  - Persist an `ArenaManifest` digest derived from packing a small probe matrix (so packing changes or model-weight changes cleanly invalidate cached arenas without manual version bumps).
  - **Flush after direct reads:** Encrypted disks (`dm-crypt`) write through the CPU cache — explicitly flush/sync before NPU consumption.
- **Split prefill row variants cleanly (`M = 128, 256, 512, 1024`):**
  - Keep a smaller prefill variant (e.g., `M = 128` or `256`) so short prompts do not pay full 1024-row padding; always rebuild *every* variant when changing shared schedules (stale variants silently break).
- **Whole encoders of any length in one dispatch (`gemma2enc`):**
  - All row variants share one xclbin and differ in their instruction streams, so changing the length is free. Let a core take any number of row sweeps (a counter, not a power of two): 15 variants instead of 11 took a 2,292-token text from 156 to 118 ms.
  - Describe a phase's transfers while the phase before runs: the command processor needs longer for them than the cores for a short phase (25.3 → 24.0 ms at 512 rows).
  - Give the memory tiles descriptors that send only the used part of a core's output. The array writes to memory at ~40 GB/s, so padding costs time (20.1 → 19.1 ms at 512 rows).
  - In windowed attention, transfer only the band of keys that a row sweep can reach (4,096 rows: 220 → 169 ms, same bits).
- **Masked is not absent:** a masked key's weight e^-87 is 2^-126, and 2^-126 × inf is NaN. Give rows past the text valid inputs, and never let bfp16 scratch of one variant lie where another variant reads bf16. A NaN written once stays in the buffers, so test variants in mixed order, long before short.
- **Check a runtime sequence without the NPU:** run the design's Python with stand-ins for IRON's `Program`, FIFOs and tasks, record every buffer descriptor, and replay them in order. That finds reads of stale or half-written data, transfers that cross a buffer's end and wrong object counts in seconds; a hang on the device tells nothing.
- **Fold a norm's factor into the next matrix only with balanced channels:** columns that share a bfp16 exponent lose the bits of the small ones (it doubled the loss for EmbeddingGemma 2). Else apply it on the core.
