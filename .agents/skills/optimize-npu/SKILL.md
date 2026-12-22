---
name: optimize-npu
description: Optimize Gufo inference on AMD XDNA2 NPUs (Strix Halo / Gorgon Halo / Strix Point via XRT and IRON) using host-vs-NPU profiling, XDNA2 hardware limits, generalized IRON/DMA/host tricks plus first-principles discovery, build-time guards, cross-OS parity, and independent numerical checks.
metadata:
  origin: gufo
---

# Optimize XDNA2 NPU designs and host paths

Read [docs/internal/npu.md](../../../docs/internal/npu.md), the affected model's `docs/internal/models/<model>/{BENCHMARKS,QUALITY,EXPERIMENTS}.md`, and the NPU runtime/design sources (`src/platform/npu/`, `src/families/qwen/npu/`, or `src/models/<model>/npu/`) before changing anything. Follow the user's machine, time, and VCS instructions.

## Guiding principles

1. **Nothing is gospel.** A past rejection holds only for the `mlir-aie`/XRT version, model shapes, and host/NPU split it was measured on. Reopen an idea whenever one of those changes, and state which condition changed.
2. **Design host + NPU data flow end to end.** On XDNA2 APUs, host packing, unpacking, row ops, cache syncs, and xclbin context switches often cost as much as or more than the AIE array itself. Judge every change by end-to-end latency, CPU utilization (the core value proposition of `--npu`), and memory footprint.
3. **Cheapest tool first.** Verify phase plans (`npu_prefill_plan_test`), compile-time IR/C++ size, and host unit tests (`npu_host_ops_test`) on CPU before touching hardware; run isolated NPU product benches before full-model sweeps.
4. **Lossless and deterministic by default.** Never silently trade audio, text, or embedding quality for NPU throughput. BFP16/int16 approximations must be qualified against independent FP64/F32 oracles on real model workloads.

## 1. Pre-flight and safety gates

Check these before running any NPU binary or IRON compile:

1. **Runtime PM check (`power/control=on`):** Check `/sys/bus/pci/drivers/amdxdna/*/power/control` on Linux before starting. If it is `auto`, ask the user to set it to `on` (per `docs/install/`). **Never kill an NPU process while it is opening `/dev/accel/accel0`** when runtime PM is `auto` — interrupting `aie2_hw_resume` triggers a kernel oops (`-EINTR`) that wedges `/dev/accel/accel0` in uninterruptible sleep until reboot. Always wait for model load before stopping an NPU server.
2. **Memory and timeout containment:** Always run IRON (`mlir-aie`) builds, compiler experiments, and NPU test binaries under a memory cap and timeout. An uncapped experimental design compile can exhaust host RAM.
3. **Never initialize HIP before opening the NPU:** On hosts/runners where ROCr/HIP initialization holds `/dev/accel/accel0`, calling any HIP query before NPU services open the device causes `EBUSY` (`err=-16`). Keep `--npu` startup paths HIP-free.
4. **Exclusive NPU timing:** NPU designs time-share the entire AIE array. Ensure no other NPU process is active while timing, and do not time GPU workloads concurrently with NPU workloads (shared DRAM/power slows concurrent GPU inference by ~7–9%).

## 2. Profile and check XDNA2 ceilings first

Before editing a design or host path, establish where wall time actually goes:

1. **Per-dispatch breakdown:** Run with `GUFO_NPU_PROFILE=1` to separate **host pack**, **NPU execute**, and **host unpack** per dispatch, plus host CPU time (`user + sys` per audio/request second).
2. **Isolated shape bench:** Use `npu_bfp_device_test <design-dir> bench n k rows` (and `npu_device_test` for `Q8Gemm`) to isolate matrix shapes from host pipeline overhead.
3. **Compare against measured Strix Halo XDNA2 ceilings:**

| Path / Operation | Measured Ceiling / Cost | Primary Limiter |
| --- | --- | --- |
| `Q8Gemm` (32 cores, int16 × Q8_0) | **~51–58 GB/s** DRAM read; **~60–90 µs**/dispatch | DRAM bandwidth + dispatch floor |
| `BfpGemm` (32 cores, bf16 → bfp16 × bfp16ebs8) | **~12–14 TFLOPS**; **~90 µs** Linux / **~145 µs** Windows wait; ~1% rel err/product | Data movement (~4.4 GB/s per shim stream), NOT MACs |
| Hardware context (xclbin) switch | **~2–3 ms** each way | Firmware reconfiguration |
| Strided small-burst DMA vs contiguous | **~3× slower** when strided | Shim DMA burst efficiency |
| Tiny sub-model bandwidth (`< 40 GB/s` on NPU) | e.g., 81 MB @ 34 GB/s across 16 dispatches | Dispatch floor + shim utilization; evaluate CCD-pinned CPU offload vs `--npu` CPU budget |

4. **Amdahl check:** Rank phases (pack, NPU GEMM, xclbin switches, host row ops, sync/copy, memory faults) by milliseconds per step/frame. Attack the largest phase first.

## 3. Two-phase optimization loop

Test **one mechanism at a time** so regressions are immediately attributable.

### Phase A — Catalog search (known XDNA2 / IRON / host tricks)

Load only the topic file(s) matching the active bottleneck:

- AIE2P array limits, shim DMA, firmware heap, math costs: [tricks/xdna2-hardware.md](tricks/xdna2-hardware.md)
- IRON design schedules, `range_` build time, installed kernels vs custom bundles: [tricks/iron-and-designs.md](tricks/iron-and-designs.md)
- Host staging, `PooledVector`, thread pools, Windows/Linux sync, CPU offload: [tricks/host-and-runtime.md](tricks/host-and-runtime.md)

Check `EXPERIMENTS.md` first so previously rejected approaches are reopened only when a blocking condition changed.

### Phase B — Beyond the catalog (first-principles discovery)

**Do not stop simply because catalog tricks are exhausted** if a phase remains well off its ceiling:

1. **Trace every byte across host ↔ shim ↔ memtile ↔ core:** Identify redundant bf16/f32 conversions, uncached `host_only` reads, strided DMA accesses that can become contiguous reads + local scatters, or unnecessary xclbin switches.
2. **Run diagnostic ablations:** For example, run a zero-MAC variant of an IRON kernel (to verify DMA vs compute bound), time a single dispatch with repeated vs cold invocation, or measure host pack/unpack with the NPU call stubbed out.
3. **Consider structural & boundary changes:** Consolidating jobs into one concatenated instruction stream, batching short products across `b_rep` arena strides, overlapping host pack/unpack with NPU execution on dual staging lanes, or moving genuinely tiny bandwidth-starved sub-models onto bounded CPU threads (when it stays within `--npu`'s CPU budget).

## 4. Build-time, cross-OS, and quality gates

Before keeping any NPU change:

1. **IRON build-time and IR hygiene (mandatory when changing `kernels/`):**
   - Keep repeated layer schedules in IRON `range_` loops with checked `DispatchTime[np.int32]` bounds — **never** expand them in Python `range` (which explodes MLIR verification and generated C++ compile time from seconds/hundreds of MiB to minutes/tens of GiB).
   - Measure **both a cold affected-design build (empty IRON cache) and cache reuse**.
   - Preserve verification and compiler optimization; compare phase layouts (`npu_prefill_plan_test`), all 32 core ELFs, and emitted DMA/RTP/lock traces against the baseline.
   - Verify `dispatch_abi` compatibility so stale signatures fail cleanly.
2. **Execution-hit & multi-lane tests:**
   - Run `npu_host_ops_test` (CPU), `npu_prefill_plan_test` (CPU), `npu_device_test`, and `npu_bfp_device_test`.
   - Ensure multi-lane/concurrent staging tests exercise **more threads than lanes** (e.g., 8 threads for 6 lanes) and include a 1-mutant negative control so lane-0-only tests do not hide concurrency bugs.
3. **Numerical & functional parity:**
   - Compare outputs against independent FP64/F32 references (and real model metrics: KL/top-1 for LLMs, cosine/L2 for embeddings, WER/ASR for audio). Verify **streamed == buffered** output byte-identically where applicable.
   - Confirm BFP16 (~1% product error) meets the model's quality bar before using `BfpGemm` (BFP16 is unsuitable for precision-sensitive rerankers/logits).
4. **Windows & Linux parity:**
   - Respect `Buffer::kConcurrentSync` (overlapping per-tile syncs of one buffer leave stale rows on Windows; coalesce adjacent tiles into one sync call on Windows).
   - Reuse per-request host buffers across layers/requests (Windows faults every page of fresh large allocations).
   - Keep Windows OS/XRT specifics behind `src/platform/os/` and `.dll` dispatch library conventions.
5. **Memory & CPU accounting:**
   - Measure system available-memory drop (at startup, after 1 request, and under concurrency) AND host CPU seconds per unit of work (audio second / request). Never trade away `--npu`'s low-CPU benefit silently.

## 5. Recording and end-of-optimization skill review

- Keep winning changes as default without extra runtime switches; delete dead routes.
- Record **both kept and rejected** attempts in `docs/internal/models/<model>/EXPERIMENTS.md` (with cold build times when IRON designs changed), update `BENCHMARKS.md` and `QUALITY.md` when affected, and update [docs/internal/npu.md](../../../docs/internal/npu.md) when shared NPU runtime contracts change.
- **Proposed Skill Updates:** Before finishing, check whether the session uncovered a new generalizable XDNA2/AIE2P hardware constraint, IRON/mlir-aie compiler quirk, XRT Windows/Linux difference, or host-NPU optimization pattern. If yes, propose concise updates to `.agents/skills/optimize-npu/SKILL.md` or `tricks/<topic>.md` with measured evidence (general lessons only, no personal host setup). If nothing generalizable emerged, say so in one line.
