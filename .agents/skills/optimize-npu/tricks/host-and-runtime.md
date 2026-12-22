# Host Staging, Thread Pools, Cross-OS Sync & CPU Offload

Between NPU dispatches, host packing, unpacking, page faults, cache syncs, and row ops often dominate wall time (especially on Windows).

## 1. Staging lanes, lazy allocation & memory pooling

- **Dual-lane (or multi-lane) staging overlap:**
  - Let one thread pack/unpack and run CPU row ops while another thread's NPU `Run` executes on the array.
- **Allocate lane 1 eagerly, lanes 2..N lazily on first use:**
  - Eagerly allocating all 6 `BfpGemm` staging lanes wastes ~768 MiB (over 1.1 GiB across two instances) that single-request workloads never touch.
  - **Critical caveat:** Keep **lane 1** (128 MiB) eager at `Open` — making lane 1 lazy too added `+16–18 ms` to the first request! Making lanes 2..6 lazy saved >1.1 GiB RAM and sped up startup (`5.70 → 5.49 s`) with zero first-request penalty.
- **Reuse uninitialized scratch buffers (`PooledVector`):**
  - Re-allocating tens of MB per chunk/layer causes OS page faults and zero-fill clears on every pass (especially brutal on Windows, where large allocations map/unmap and re-fault every page). Keep per-request scratch across layers and requests without zero-initializing overwritten output regions.

## 2. Host thread pools & AVX2/FMA placement

- **Keep row loops in `src/platform/npu/host_ops.cpp`:**
  - `host_ops.cpp` is compiled with AVX2 + FMA; placing row ops (norms, RoPE, attention, activations, bf16 conversion) there ensures vectorization AND identical results across callers.
- **Right-size worker counts — do NOT wake all 32 threads for small host ops:**
  - Spreading small host work across 32 threads wastes time on wake-ups and cache bouncing. Using **8 threads** (and waking only `min(workers, chunks)` via `host::ParallelFor`, calling `fn` inline with zero `std::function`/wake-up cost for 1 chunk or nested calls) cut NPU speech-decoder host CPU time by **−43%** (`0.601 → 0.342` CPU s/audio s) and first streamed audio by **−10%** (`513 → 460 ms`) byte-identically!
- **Give each concurrent NPU encoder part its own host pool** so parallel stages do not deadlock or contend on one pool.
- **Eliminate redundant host conversions:**
  - Encode scratch operands directly from BF16 rows (`Spec::weights16`), never through an intermediate F32 copy.
  - Share encoded full-attention K/V across sequence parts instead of re-encoding per part.
  - In causal convolutions (`NpuConv`), convert each input row to BF16 **once** and copy to taps (instead of converting up to 7× per tap), and skip gathering completely for `kernel_size == 1`.

## 3. Output cache syncs & Linux vs Windows XRT differences

- **Share output cache syncs between workers on Linux, coalesce on Windows (`Buffer::kConcurrentSync`):**
  - On Linux, parallel workers can each call `SyncFromDevice` on their own output tile slice, sharing cache-invalidation cost and skipping unused rows (capture any exception and rethrow on the calling thread — pool workers must never throw!).
  - **Windows trap:** Overlapping `SyncFromDevice` calls on the same XRT buffer leave **stale rows** on the Windows driver! On Windows (`!Buffer::kConcurrentSync`), the calling thread must invalidate each tile's used rows before workers start, coalescing adjacent tiles into one call.
- **Windows NPU wait floor:** XRT wait latency on Windows is ~145 µs/dispatch (vs ~90 µs on Linux); polling the run or reusing `xrt::run` objects does not shorten it — batch more work per dispatch instead.
- **Dynamic XRT loading & library order:** On Linux, load XRT dynamically from a module on first NPU use so non-NPU builds/runs do not pull XRT at startup, and preserve resolved library order in packaged artifacts so XRT locates the NPU cleanly.

## 4. When to offload a tiny NPU sub-model to bounded CPU threads

- **Criterion:** When a sub-model inside an `--npu` pipeline is tiny and bandwidth-starved on the NPU (e.g., 16 NPU dispatches reading 81 MB at only 34 GB/s, taking 37.8 ms/frame vs 31.3 ms for the much larger talker), a small bounded CPU path can transform real-time viability while keeping CPU usage low.
- **Proven pattern (`CpuPredictor`):**
  - Run int8 weights × int16 inputs with **AVX-512 VNNI** on **4 threads split evenly across CCDs** (2 per L3 cache group, sleeping between frames), sharing one pass across the first two positions → boosted `--npu` TTS **+50%** (`1.02× → 1.53×` real time) for ~0.44 CPU s/s (offset by host savings elsewhere).
- **Mandatory safety guards:**
  - **Check `AllowedCpus` group sizes before pinning threads to cache groups!** Blindly pinning when `taskset` restricts available CPUs caused a `9 ms → >2.4 s` livelock.
  - Find the last-level cache by cache level (`index3`/max level), never hardcode topology, and fall back cleanly to the NPU path when AVX-512 VNNI or >= 4 allowed CPUs are unavailable.
  - Always report the net **host CPU s/work-unit** tradeoff alongside latency/RTF so `--npu` never silently turns into a CPU-heavy hybrid.
