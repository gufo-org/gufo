# Numerics, Invariance, Mutation Testing & Measurement Anti-Traps

## 1. Precision & `-ffast-math` discipline

- **Exact / bit-identical is the default.** Layout, scheduling, tiling, and launch optimizations must stay `memcmp` / SHA-256 identical to `main`.
- **Silent `-ffast-math` / `-ffp-contract=fast` reassociation:** Changing an unroll factor, moving an expression into a device helper, changing `amdgpu_waves_per_eu`, or inlining a GEMV into a chained kernel silently reorders FMAs and breaks `AR == spec == batched` by 1 ULP!
  - *Fix:* Pin accumulation order explicitly (`fmaf`, `__fmaf_rn`, `__fmul_rn`, `#pragma clang fp reassociate(off)`, empty `asm` barriers against `v_fma_mix`, or a separate `-fno-fast-math -ffp-contract=off` TU for reference quantizers). Keep stock code structurally identical inside `if constexpr (kFeature)`.
- **`gfx1151` WMMA signed-zero (`-0.0`) & zero-column flush quirks:**
  - Skipping `-0 → +0` canonicalization in MXFP4 moved thousands of F16 outputs by 1 ULP.
  - Zero-probability WMMA columns flush denormals / `-0` accumulators (`fma(0, v, -0) == +0`), breaking causal/prefix invariance → use canonical tiling + a VALU diagonal 16-key group.
- **Over-precision can drift *further* from upstream:** Match upstream's exact BF16/F16 cast boundaries and test over full multi-step/multi-block runs (a 1-block improvement can worsen 50-block error!).
- **Routers & AR attention are precision-sensitive:** Keep MoE routers in exact FP32/BF16 (F16/BF16-WMMA routers flip routing decisions); test AR prefill separately from NAR/encoder paths.
- **Calibrated KL gate for intentional precision trade-offs:**
  - Never hide rounding inside the oracle! Read original FP32/FP64 weights in the oracle, add an explicit analytic slack bound, and verify that removing the slack fails a negative-control test.
  - Measure full-vocab KL (mean, median, p99, max) across **multi-domain prompts** (prose, code, chat, tool calls — single-prompt perplexity hides severe tool-call regressions!) against an unrounded oracle AND a `1 + 2^-20` scale-perturbation control.
  - Always bump continuation/plan identity whenever numerics change — and ONLY for plans whose arithmetic changed.

## 2. Batch, chunk, width, and warm-cold invariance

- Explicitly verify:
  - `single_row == batched_rows` (`M = 1` vs `2..8` vs `9..15` vs `16..64`),
  - `AR == speculative` (greedy token IDs identical; sampled seeded replay exact),
  - `serial == concurrent` (never pack requests in a non-batch-invariant GEMM that lets peers change outputs!),
  - `chunk_A == chunk_B` (e.g., `77` vs `512` vs `2048` vs `4096`; split dense/sparse exactly at the indexer budget),
  - `warm_cached == cold` (if an approximate kernel activates only for `rows >= 16`, warm continuations diverge from cold prefills!).
- Test awkward/ragged shapes (`1/8/9/32/33` rows, non-multiple-of-256 `K`) with inputs ended right at allocation boundaries (oversized shared scratch conceals out-of-bounds reads).
- Repeat across **fresh processes/reloads** as well as cached sessions (reference caching once hid an unsynchronized speaker-softmax scratch race that failed on real 1536-channel shapes!).

## 3. Mutation testing & execution-hit proofs (avoiding blind tests)

Every new optimization test must pass two sanity checks:
1. **Execution-hit proof:** Assert or trace that the new fast path actually fired (e.g., `PeakDecodeBatchSize() > 1`, KV growth count `> 0`, chunk handle `> 2 MiB`, depth `> 2K` so sparse indexers actually run, `> 6` lanes on multi-lane NPU/CPU paths, GPU ctest didn't silently exit 0 with `Skipped`, and `assert()` wasn't compiled out by missing `-UNDEBUG`!).
2. **1-mutant negative control:** Temporarily corrupt the new kernel's math, mask, bound, or fallback (or verify against non-zero output fill) and confirm the test **fails**. Use realistic unsaturated inputs (not all-ones norms or exact integers that pass any reduction order).

**When a shared buffer's row stride or order changes**, find every reader, optional ones included, and run the model tests that reach them. After a mixer's output rows were padded, 18 operator tests passed and per-position log-likelihoods stayed byte-identical on three models, but text LoRA still read the rows as packed. Only the `*_text_lora_test` model tests, which load an adapter, failed.

## 4. Measurement & benchmarking anti-traps

| Trap | What goes wrong | Guard / Fix |
| --- | --- | --- |
| **Dummy / zero F16 WMMA operands** | Zero/dummy data draws less switching power on power-limited RDNA 3.5, clocking 10–14% higher and faking a speedup. | Always benchmark WMMA kernels with realistic weight/activation bit patterns. |
| **32 MiB MALL cache illusion** | Repeatedly reading a small buffer in a microbench hits 825–950 GB/s MALL instead of 240 GB/s DRAM. | Rotate weight buffers across `>= 64–512 MiB` to bust MALL, and validate end-to-end. |
| **Wrong allocator or compiler flags** | `hipMalloc` hits MALL differently than coarse-grain managed weights; `-O3` without `-ffast-math` flips microbench winners. | Match production compiler flags (`-ffast-math`) and production memory allocation type. |
| **Profiler distortion (`rocprofv3`)** | Adds ~6 µs/small-kernel overhead, fabricates fake multi-ms gaps, and hides/distorts side-stream overlap. | Use `prof.py` to find bottlenecks; judge speed *only* from unprofiled alternating ABBA runs. |
| **L0 I-cache code-layout shift** | Adding a new kernel *before* a 22–38 KiB hot decode kernel shifts I-cache misses by `±0.45%`. | Place experimental kernels *after* hot decode kernels during A/B comparisons. |
| **Power / thermal / desktop drift** | Sustained prefill or 3-min decode heats APU to 90–100 °C (−3% to −8% clock sag); 85 W / 120 W / 141 W hosts behave differently; stray resident servers contaminate VRAM/timings. | Verify GPU idle (no resident servers or hung `rocprofv3`), cool to baseline temp between runs, alternate `BASE -> CAND -> CAND -> BASE`, log power profile / sclk / temp. |
| **TFLOPS without the clock** | A kernel that waits and a kernel held back by the power limit show the same low TFLOPS. A clock averaged over a benchmark that pauses between kernels reads too low (2.2 GHz instead of the 2.4–2.7 GHz held at 137–152 W) and makes the kernel look closer to its ceiling than it is. | Sample the clock every 50 ms and keep only the samples near peak power. Clocks per F16 WMMA = SIMDs × 8,192 FLOP × clock / measured FLOPS; compare with 33 + 1.25 per other vector instruction in the loop ([measured](../../../../docs/internal/models/nemochonk-nano/EXPERIMENTS.md)). The excess is waiting: padding one GEMM's rows took it from 43.5 to 39.3. |
| **Kernel win that the model loses** | Two 4-wave blocks per head instead of one 8-wave block made a recurrence 10% faster in its own bench at 48 heads. In the model, prefill was 1.0–1.4% slower on a Q8 file, 0.5% slower on Q4 and unchanged on a second model. | Before keeping a kernel, run the full model on every quantization and shape it serves. |
| **Synthetic prompt / stub bias** | `gufo bench` inflates speculative acceptance; 8-token stubs hide cohort makespan regressions; random-word prompts trigger cold SSD n-gram/Engram misses instead of GPU compute. | Validate speculative/scheduler changes on diverse real prose/code, `>= 256–512` token outputs, multi-seed default sampling, thinking on/off, and C1 + C4/C8. |
| **Profiling only plain English prompts** | Some launches run only for certain requests. Once a reply leaves English and code, Qwen4's small draft head scores up to 51,158 more rows on every draft. A plain English profile never shows that launch. | For decode, also profile a drafted request, a non-English one and JSON with accented names. |
| **First prefill run of a series** | At 32K depth, Qwen4's first run read 3,715–3,758 tok/s and every later one 3,612–3,655, whichever build went first (three series). `BASE -> CAND -> CAND -> BASE` doesn't cancel this: it adds 1.4–1.8% to the two-run mean of the side that starts. The cause wasn't measured. | Run the same command once and discard the result; a shorter run at 8K depth wasn't enough. Then repeat the series with the other build first. |
| **Throttled or cold SSD under a table read from disk** | N-gram/Engram rows are read during decode. After a large load or many small reads a drive can answer 4 KiB reads in 4 ms instead of 0.2: one served comparison lost up to 10% that way and looked like a regression in the new build. | Time a few random 4 KiB direct reads before a series and rest the drive if they are slow, or read the table into the page cache first and confirm it with `fincore`. Alternate the builds. |
| **Synthetic trajectory divergence** | Unconstrained speculative decode can change token trajectory and fake a 2× jump or −2.6% loss. | Always inspect `ms/step`, `accepted/drafted`, and `output_sha256` alongside `tok/s`. |
| **Proxy metrics instead of wall time** | Optimizing bytes zeroed or instruction count can still regress wall time +20–25%. | Never ship on a proxy metric; require matched unprofiled wall-time A/B. |
| **Repeat-prompt server state** | Repeating the exact same ~2K prompt inside one server even with `cache_prompt:false` can shift run-2 timing/logprobs on `main`. | Compare like-ordered requests or fresh servers per arm. |
| **Hidden UMA / GTT growth** | Testing with `--context 4096` or `max_new_tokens=64` hides multi-GiB GTT leaks at default serving flags (`--sessions 8`, default context). | Always check load, peak burst, and post-idle GTT + RSS under default serving flags. |
