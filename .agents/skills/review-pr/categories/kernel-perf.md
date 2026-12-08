# Kernels and performance

This covers HIP kernels, quantized GEMM/GEMV and MoE, scheduling, HIP graphs,
and any `perf(...)` PR. Read `.agents/skills/optimize-kernel/SKILL.md` for the
measurement method. Run one model process at a time, and let the GPU cool
between legs.

## Check in the diff

- **Precision.**
  - Activations stay F16 and accumulation stays F32, with no BF16 or int8
    substitution unless the PR is explicitly lossy and opt-in.
  - Layout, tiling and scheduling changes must keep logits byte-identical to
    main.
  - Changes to reduction or FMA order must keep the error against the F32
    oracle from growing.
- **Bit-exactness across shapes.**
  - Merged partials or split-K can make wide-verify rows differ from
    single-row results, and make output change between runs (#1321).
  - Identical inputs at different tile columns must agree (#624).
  - Results must not depend on batching or chunking (#1410, #1674).
- **Compiler surprises.**
  - A hoist can change FP contraction: a `res` hoist changed 11 of 30
    outputs (#1410). Moving FP32 expressions into a device helper carries the
    same risk.
  - `#pragma unroll` may not unroll (#667).
  - Check VGPRs, spills and scratch in the ISA of both builds
    (`tools/prof/isa_mix.py`, `check-kernel-resources.py`; #255, #459).
- **Who else runs this kernel.** A gain on one model can slow a sibling model
  or another shape.
  - The Flash-Next prefetch hunk was reverted (#1688).
  - Raster groups were gated to `batch >= 4096` (#1759).
  - Check C1 and concurrent C2/C4/C8, since batching changes weight reuse
    (#969, #1321).
- **Buffers.** Ragged tails, scratch sized for sidecars (#777), and bounds on
  remapped IDs (#849).
- **Graphs and arenas.**
  - A HIP graph that never replays only adds code, so remove it (#1321).
  - Arenas start small and grow in blocks, without moving pointers a captured
    graph holds (#740).
- **Error paths.** Executor state resets after a failed forward (#1596). A
  fallback must not leave a sticky HIP error behind (#460).
- **Costs beyond speed.** Report added startup time, memory, scratch or
  threads; #470 added 1.34 GiB of scratch and 96 reader threads. Some costs
  are accepted, but always stated (#499).
- **Platform tables.** Windows-only tuning stays separate from the Linux path
  (#1122).
- **No switches.** A proven optimization becomes the default; a losing one is
  removed, not hidden behind a flag.

## Evidence

- **Operator tests.** The existing operator tests plus a new case covering the
  changed shapes, for example `qwen4exp_routed_wmma_ops_test`, the
  `qwen38_flash_next.*` tests or `blaslt_ops` (`gpu-test` preset).
  - Negative control: main's kernel with the PR's test should fail (#875,
    #1696).
  - Prefer bit-for-bit comparison against per-token launches.
- **Precision.**
  - Use `gpu_probe --dump` for byte-identical logits, `gpu_probe --reference`
    against the F32 oracle, and `gufo bench --validate-prefill`.
  - A drift that flips greedy output needs a diagnosis, such as a near-tie
    token and its KL, and a documented decision (#1712).
- **Timing.**
  - Release builds (`nix build`) of main and the PR with the same toolchain,
    on the current ROCm, in rotated or alternating order, with three or more
    runs per leg. Report the median of each leg.
  - Cover pp and tg at the depths the change reaches (for example
    `-p 2048 -d 0,...`), and C1 plus concurrent runs.
  - Use rotating weights beyond the 32 MiB MALL so the cache doesn't flatter
    the kernel.
  - Report every leg, and revert any part that loses (#877, #1688).
- **Profiles.** rocprof kernel times before and after for the kernels that
  changed (#667).
- **Docs.** Update the model's `BENCHMARKS.md` rows, the `QUALITY.md` entry,
  and a retained or rejected row in `EXPERIMENTS.md` (#292, #622).

## Common rejections

- Microbenchmark gains that do not survive end to end (#198, #231).
- Lossy changes in the default path (#1321).
- Regressions hidden by testing only one ROCm version, one platform or one
  shape (#624, #740).
- Kernels that are never selected, or graphs that never run (#1295, #1321).
