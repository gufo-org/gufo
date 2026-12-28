---
name: optimize-kernel
description: Optimize Gufo inference on RDNA 3.5 GPUs (gfx1151 Strix Halo / Gorgon Halo, gfx1150 Strix Point) using hardware rooflines, per-bucket profiles, generalized RDNA 3.5 tricks plus first-principles discovery beyond the catalog, strict numerical/mutation/UMA gates, and matched end-to-end A/B measurements.
metadata:
  origin: gufo
---

# Optimize RDNA 3.5 kernels

Read the affected model's `docs/internal/models/<model>/{BENCHMARKS,QUALITY,EXPERIMENTS}.md` and its launch code before editing anything. Follow the user's machine, time, and VCS instructions.

## Guiding principles

1. **Nothing is gospel.** A past rejection ("did not help") holds only for the device, shapes, compiler, and surrounding data flow it was measured on. Reopen any trick whenever one of those conditions changes, and state which condition changed.
2. **Top-down data flow, fused by default.** Data locality (registers → LDS → 32 MiB MALL → DRAM) dominates performance. Judge designs by DRAM bytes moved and bucket milliseconds, never by launch count or GPU busy % alone. Un-fuse only where a measured necessity (register/LDS cliff, grid-wide sync, or lost A/B) forces a boundary.
3. **Big fishes first; cheapest tool first.** Establish the hardware roofline before touching code. Escalate along the tool ladder only when the cheaper rung cannot answer: static/resource inspection → ISA/compiler report → isolated microbench/ablation → per-kernel profile → unprofiled end-to-end A/B.
4. **Lossless and invariant by default.** Correctness is a gate, never a trade-off. Keep outputs bit-identical and batch/chunk/warm-cold invariant by default; any intentional precision change requires calibrated KL + FP32/FP64 oracle evidence and explicit approval.

## 1. Pre-flight and roofline

1. **Host & binary hygiene:** Verify the GPU is idle (no other resident servers or leftover profiler processes), record `/sys/firmware/acpi/platform_profile` and idle GPU temperature, and confirm enough disk space. Use production release builds (`nix build` or `cmake --build --preset release`) with the exact same compiler/toolchain for baseline and candidate; test builds (`gpu-test`) keep assertions and are for correctness only.
2. **Roofline first:** Run [the roofline skill](../roofline/SKILL.md) (`scripts/roofline.py`) against the model weights and host `tools/bench/gfx1151_peak.hip` ceilings (at the host's sustained power envelope, not burst spec).
3. **Profile the baseline:** Capture a steady-state profile with `tools/prof/prof.py` (`--passes` / `--pass` to exclude model load and lazy-allocation warmup). Convert stage totals into per-bucket floors (`budget = floor / 0.9`) and rank buckets by **milliseconds over budget**. For decode, also profile a drafted, a JSON and a non-English request: they can run launches that a plain English prompt never does.
4. **Amdahl gate:** Before writing code, verify `bucket_measured_ms - bucket_floor_ms` can plausibly move the headline row by more than measurement noise (typically ≥ 1–3%). Do not chase a kernel representing 1% of wall time while a 20% bucket sits far off its roof.

## 2. Two-phase optimization loop

Work the largest over-budget bucket first. Test **one mechanism at a time** — bundling 4–5 untested edits causes regressions that waste cycles bisecting.

### Phase A — Catalog search (known RDNA 3.5 tricks)

Load only the topic file(s) matching the active bottleneck (never load all of them blindly):

- Hardware, VGPR/LDS/MALL cliffs, and Clang/ROCm traps: [tricks/rdna35-hardware.md](tricks/rdna35-hardware.md)
- Memory hierarchy, MALL, padding, lossless packing, UMA: [tricks/memory-and-mall.md](tricks/memory-and-mall.md)
- Quantized GEMV and batched decode (`M = 1..64`): [tricks/gemv-and-decode.md](tricks/gemv-and-decode.md)
- WMMA, prefill GEMM, `hipBLASLt` vs native, LoRA: [tricks/wmma-and-prefill.md](tricks/wmma-and-prefill.md)
- Prefill/decode attention and long-context sparse indexers: [tricks/attention-and-indexer.md](tricks/attention-and-indexer.md)
- MoE routing, NVMe streaming, GDN/SSM/convolutions: [tricks/moe-and-recurrent.md](tricks/moe-and-recurrent.md)
- Speculative decoding, HIP graphs, serving, USB4 TP=2: [tricks/speculative-serving-tp.md](tricks/speculative-serving-tp.md)
- Precision, invariance, mutation tests, measurement traps: [tricks/numerics-and-measurement.md](tricks/numerics-and-measurement.md)

Check `EXPERIMENTS.md` for what was already tried on this model; reopen a prior rejection only if its blocking condition changed.

### Phase B — Beyond the catalog (first-principles discovery)

**Do not stop simply because the existing catalog tricks are exhausted.** Whenever an over-budget bucket still sits above `floor / 0.9` after Phase A, pivot to first-principles discovery:

1. **Map the whole layer's data flow:** List every tensor produced and consumed across adjacent stages. Ask what can stay in registers/LDS/MALL, what can be fused into producer/consumer epilogues, or what can be chained in persistent workgroups.
2. **Read the emitted ISA and resource report:** Run `tools/ci/check-kernel-resources.py --compare BASE CAND` (zero-GPU check for scratch spills, VGPR/SGPR spills, and VGPR occupancy drops) and `tools/prof/isa_mix.py` on `.s` disassembly. Look for hidden `private_segment_size > 0` spills, 192-VGPR or 32 KiB LDS cliffs, `s_waitcnt` serialization, pointer hoisting, load sinking, or sub-dword global stores.
3. **Measure the premise with a diagnostic ablation:** Before building a complex new kernel, measure an upper bound (skip a stage, idealize a gather, run conflict-free LDS, fake a sync) — remembering the power-throttling trap on zero/dummy WMMA operands ([tricks/numerics-and-measurement.md](tricks/numerics-and-measurement.md)).
4. **Design 2–3 structurally different candidates:** Consider algorithmic and data-representation levers (e.g., exact sampled-threshold filtering, lossless scale/weight packing, zero-copy state chaining, split-KV / wave64 / A-B WMMA symmetry), not just unroll factors or tile tweaks. Price each candidate against the bucket floor.

### Optional: parallel regime ideation

For deep multi-round campaigns across an entire model, split read-only ideation across 3–4 independent angles (for example: Prefill WMMA, Decode GEMV + Speculative, Attention + Long-Context Indexer, Graphs + Serving/Runtime). Give every angle the roofline table and `EXPERIMENTS.md` first so dead ends are not repeated, then implement and A/B winning ideas **one lever at a time** on the single GPU.

### External-idea triage

When adapting optimization ideas from external engines, repos, or papers (e.g., Loom, `llama.cpp`, community kernels), filter every idea in 4 steps before coding:
1. **Already in Gufo?** Inspect current launch code and `EXPERIMENTS.md` first.
2. **Workload & hardware match?** Check dense vs MoE, quant format, HIP vs IR runtime, and RDNA 3.5 traits (e.g., INT8 WMMA ≈ FP16 WMMA, no WMMA+VALU co-issue).
3. **Roofline & precision contract?** Verify the targeted bucket has real headroom and whether the idea preserves Gufo's exactness/invariance rules.
4. **Isolated A/B + record:** Prototype cheapest-first, A/B end-to-end, and log the outcome (*Integrated / Already Present / Rejected + why*) in `EXPERIMENTS.md`.

## 3. Fast experiment and verification loop

1. **Static pre-flight (no GPU):** Build the affected target and run `tools/ci/check-kernel-resources.py --compare BASE_BIN CAND_BIN` to catch silent scratch spills and occupancy cliffs immediately.
2. **Standalone microbench (when iterating on a single kernel):** Use `tools/bench/build.sh <name>`. Rotate weight buffers beyond the 32 MiB MALL (≥ 64–512 MiB), match production `-ffast-math` flags and allocator type (coarse-grain managed vs `hipMalloc`), use realistic data (never all-zero WMMA operands), and check correctness alongside throughput.
3. **Profile separately:** Use `tools/prof/prof.py diff BEFORE.db AFTER.db`. Never judge end-to-end speed from a profiled run (`rocprofv3` distorts small-kernel gaps and overlap; if `rocprofv3` hangs on captured HIP graphs, profile with a temporary eager-mode probe and remove it before committing).
4. **Matched unprofiled A/B:** Alternate `BASE -> CAND -> CAND -> BASE` under identical model, prompt, depth, quantization, sampling, cache history, concurrency, and power profile, cooling down between heavy runs. For prefill, first run the same command once and discard the result ([why](tricks/numerics-and-measurement.md#4-measurement--benchmarking-anti-traps)). Compare `gufo bench` AND real `gufo serve` workloads when changing speculative policies, schedulers, graphs, or serving paths. A microbenchmark gain must survive the unprofiled end-to-end path.
5. **Keep one clean default:** Make the winning implementation the default without adding runtime/env-var switches. Delete rejected or dead code paths.

## 4. Quality, invariance, mutation, and UMA gates

Before keeping any optimization:

- **Independent oracle & precision ladder:** Verify against an independent FP32/FP64 operator formula or pinned upstream teacher (two Gufo paths agreeing does not prove upstream parity). Never relax tolerances or replace goldens to accept a speedup. For intentional non-bit-identical changes, measure full-vocab KL (mean/median/p99/max) against an unrounded oracle + a `1 + 2^-20` perturbation control, add explicit analytic bounds, and bump continuation/plan identity only for affected plans.
- **Invariance:** Verify `single == batched`, `AR == speculative`, `serial == concurrent`, `chunk_A == chunk_B`, and `warm cached == cold`, plus awkward/ragged tails (`1/8/9/32/33` rows) ended at allocation boundaries.
- **Every pass width:** Time a decode kernel and compare its outputs at every width from 1 to 8 rows. Drafted decoding verifies several rows per pass, so a kernel for one row alone leaves it behind ([example](tricks/gemv-and-decode.md#1-multi-row-weight-sharing-ktokens-specialization--raggedmasked-groups)).
- **Execution-hit & 1-mutant check:** Every new optimization test must assert that the new fast path actually executed and fail when a 1-line mutant breaks its math, mask, or bound. Verify GPU ctests do not silently skip with exit 0 and assertions are active.
- **Broad impact check:** Check all callers of shared engines/headers (sibling models, Q4 + Q8, AR + speculative, text LoRA, multi-seed default sampling, thinking on/off, C1 + C2/C4/C6/C8, and TP=2 when touched). For stock/feature-off paths, require zero VGPR/scratch/speed regression.
- **UMA memory audit:** Measure `gpu_device_used_mib` / GTT and RSS at **load, peak burst, and post-idle** under default serving flags (`--context`, `--sessions 8`, default output limits). Never leak gigabytes of transient scratch or idle KV slots.

## 5. Stop criteria, recording, and PR hygiene

- Stop working a lever or bucket only when a concrete stop reason from [the roofline skill](../roofline/SKILL.md#stop-reasons-when-a-lever-or-bucket-is-done) is met with measured numbers.
- **Record wins AND rejections:** Add concise rows for both kept and rejected experiments in `docs/internal/models/<model>/EXPERIMENTS.md`, update `BENCHMARKS.md` and `QUALITY.md` when applicable, and never commit raw evidence JSONs or temporary traces.
- **PR structure:** Bundle cohesive single-model wins into one clean PR with atomic commits (avoid spamming many stacked PRs). Include:
  1. An **Original `main`** baseline column alongside intermediate/final numbers,
  2. The **full affected benchmark matrix** (all depths, AR and speculative modes, relevant concurrencies — even unchanged rows), and
  3. An explicit **Memory Impact** section (load / peak / post-idle GTT & RSS).
- Run `nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py` and the smallest focused test suite covering the change before publishing.

## 6. End-of-optimization skill review

At the end of every optimization session (before closing out), briefly audit whether the run uncovered anything worth feeding back into `.agents/skills/optimize-kernel/` or `.agents/skills/roofline/`:

- A new generalizable RDNA 3.5 trick or algorithmic pattern (with measured proof numbers and domain boundaries),
- A newly discovered compiler/ROCm/driver quirk or measurement anti-trap,
- A concrete reopening condition for a previously rejected trick, or
- A sharper measured roofline ceiling or achieved efficiency.

If yes, include a short **Proposed Skill Updates** section naming the exact file (`SKILL.md`, `tricks/<topic>.md`, or `../roofline/SKILL.md`) and the concise lesson + evidence to add. Propose only general hardware/engineering lessons — never model-only anecdotes or personal host setup. If nothing generalizable emerged, say so in one line.
