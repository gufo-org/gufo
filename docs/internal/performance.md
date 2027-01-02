# Performance engineering

The measurement and promotion rules for performance work on RDNA 3.5, and the
commands that support it. Current model numbers belong in
`docs/internal/models/<model>/BENCHMARKS.md` under the
[benchmark methodology](benchmarks.md); experiment history stays in issues and
local artifacts. The [kernel optimization skill](../../.agents/skills/optimize-kernel/SKILL.md)
applies these rules step by step.

## Target

The production targets are Linux x86-64 on AMD RDNA 3.5 integrated GPUs:

- `gfx1151` (Strix Halo, Radeon 8060S/8050S, 40 CU, LPDDR5X 256-bit) or
  `gfx1150` (Strix Point, Radeon 890M, 16 CU, DDR5 128-bit), using Wave32 HIP
  kernels. Both share the instruction set; they differ in CU count and memory
  bandwidth, which is what separates their measured numbers.
- Unified memory shared by CPU and GPU (LPDDR5X on Strix Halo, DDR5 on
  Strix Point).
- Nix-provided compilers, libraries, profilers, and test tools.

Runtime probes, not assumed peak specifications, determine the available CUs,
memory, firmware, and power mode.

## Optimization Loop

1. Define the numerical and mutable-state contract.
2. Measure the complete workload and identify the dominant phase.
3. Classify it as bandwidth, compute, launch, synchronization, or scheduling
   limited.
4. Build a focused reproducer with a trusted oracle.
5. Change one mechanism at a time.
6. Reject candidates that lose focused correctness or measured performance.
7. Run broader quality and integration gates only for the retained candidate.
8. Record the current result, not the full experiment diary.

Optimize end-to-end request behavior. A faster isolated kernel is not a win if
packing, synchronization, or state management erase the gain.

## Measurement Contract

Comparable runs use the same:

- Source revision and Nix build mode.
- Model revision, artifact, quantization, and KV representation.
- Prompt tokens, generated-token count, batch, depth, and concurrency.
- GPU route and dispatch configuration.
- Driver, firmware, ROCm, power mode, and memory configuration.
- Warmup policy and repetition count.

Alternate baseline and candidate runs on the same machine. Report medians and
tail values rather than the best sample. Record the starting state for
long model runs; do not attribute an increasing-length sweep when the shared
APU runs materially slower between cases.

Headline latency comes from an unprofiled run. Use separate profiler runs for
kernel timing, counters, occupancy, VGPR, LDS, and scratch because tracing
changes timing.

Benchmark artifacts may include a privacy-safe machine fingerprint. They must
not include hostnames, usernames, local paths, prompts, generated text,
credentials, process secrets, or raw token IDs.

## Workload Guide

| Workload | Typical limit | First measurements |
| --- | --- | --- |
| Single-token decode | Weight and KV bandwidth, launch count | Effective bytes/s, kernel count, context scaling |
| Prompt prefill | GEMM utilization, attention reuse, packing | Projection and attention share, batch scaling |
| Long-context attention | KV traffic and parallelism | Per-layer attention time at 4K/8K/12K/16K |
| Speculative verification | Checkpoint, rollback, acceptance | Accepted tokens, replay time, baseline token parity |
| HTTP serving | Admission, queueing, session reuse | TTFT, inter-token latency, cancellation cleanup |

For decode GEMV, reduce bytes read before chasing peak matrix throughput. For
prefill GEMM, measure reuse and matrix-instruction utilization. For every
heterogeneous route, include shared-memory-bandwidth contention and transfer
cost in the result.

## Implementation Rules

### Host runtime

- Use RAII for mappings, streams, events, graphs, contexts, and allocations.
- Allocate model, KV, recurrent, graph, and scratch resources before serving.
- Avoid general heap allocation in decode dispatch.
- Keep hot scheduler data compact and ownership explicit.
- Prefer single-owner state machines and bounded message passing.
- Do not hold a process-wide mutex while waiting for a device.
- Reject size and offset overflow before allocating or launching.

### HIP

- Compile production kernels for the RDNA 3.5 target (`gfx1151` or `gfx1150`)
  and treat Wave32 as explicit.
- Prove alignment before vector loads and provide bounded tail paths.
- Track VGPR, LDS, occupancy, and scratch for retained kernels.
  `kernel_resources_test` fails if a kernel uses more scratch than
  `tools/ci/kernel-resources.json` allows (see "Kernel resource check").
- Keep distinct decode and prefill routes where their reuse differs.
- Read only live KV spans and reuse GQA/MQA K/V across query heads.
- Retain hipBLASLt or rocBLAS as the baseline for supported matrix shapes.
- Do not inherit launch geometry from CUDA or another RDNA target without a
  new measurement on the target part. Launch geometry tuned for 40 CU does not
  transfer to 16 CU; measure on the part you ship.

### Quantization

- Report artifact size and effective bits per weight, including metadata.
- Fuse unpacking, scale application, and zero correction when practical.
- Avoid materializing dequantized weights in global memory.
- Verify full-vocabulary logits before reporting speed.
- Use separate kernel strategies when metadata or group shape changes.

## Commands

### Build and quality gate

Nix must see new files, so stage them before building:

```sh
git add <changed-files>
nix build
nix flake check
```

Run focused tests during iteration. Run the full hardware or full-logit suite
when a retained kernel, numerical route, state transition, or model dispatch
changes.

### End-to-end model benchmark

```sh
MODEL=models/<model>/<artifact>.gguf

./result/bin/gufo bench \
  --model "$MODEL" \
  --n-prompt 128,512,1024,2048,4096 \
  --n-gen 0 \
  --repetitions 3

./result/bin/gufo bench \
  --model "$MODEL" \
  --n-prompt 2048 \
  --n-gen 128 \
  --n-depth 4096,8192,12288,16384 \
  --repetitions 1

./result/bin/gufo bench \
  --model "$MODEL" \
  --validate-prefill 1024 \
  --n-prompt 1024 \
  --n-gen 0 \
  --repetitions 1
```

Keep current per-model results and matching third-party commands in that
model's benchmark README.

### Canonical serving benchmark

Build and start the release server with enough resident sessions for the
largest requested concurrency:

```sh
MODEL=models/<model>/<artifact>.gguf

./result/bin/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 4 \
  llm \
  --model "$MODEL" \
  --context 4096
```

In another shell, run the canonical C=1/C=2/C=4 harness:

```sh
tools/serving/gufo-serving-bench.py \
  --base-url http://127.0.0.1:8080 \
  --concurrency 1,2,4 \
  --warmup 1 \
  --repetitions 3 \
  --max-tokens 128 \
  --output artifacts/serving/benchmark.json

./result/bin/gufo diagnose \
  --validate-artifact artifacts/serving/benchmark.json
```

For speculative decoding, run the shared categorized corpus. `distinct` pairs
different request types in each wave; `homogeneous` runs C copies of each case
to measure the best case for shared draft behavior:

```sh
tools/serving/gufo-serving-bench.py \
  --base-url http://127.0.0.1:8080 \
  --suite docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json \
  --corpus-layout distinct \
  --concurrency 1,2,4,6,8 \
  --max-tokens 128 \
  --output artifacts/serving/speculative-distinct.json

tools/serving/gufo-serving-bench.py \
  --base-url http://127.0.0.1:8080 \
  --suite docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json \
  --corpus-layout homogeneous \
  --concurrency 2 \
  --max-tokens 128 \
  --output artifacts/serving/speculative-homogeneous-c2.json
```

The report keeps these metrics separate:

- Prefill throughput: actual uncached prefill tokens divided by server
  prefill time.
- TTFT: both scheduler-observed and client-observed time to first useful
  streamed output.
- Decode `tg`: completion tokens divided by server decode time.
- ITL: scheduler-observed token-to-token latency; client SSE event spacing is
  retained separately.
- Whole-request throughput: actual prefill plus completion tokens divided by
  client request wall time.
- Aggregate throughput: summed useful tokens divided by the synchronized
  C=1, C=2, or C=4 round span.
- Draft acceptance: target-accepted support tokens divided by support tokens
  proposed. Also inspect drafted tokens per output token: high acceptance with
  very low proposal coverage cannot materially change end-to-end throughput.
- Category and case summaries: acceptance, proposal coverage, decode speed,
  and generated-text SHA-256 counts. The hashes support exact A/B comparison
  without storing generated text; compare counts for homogeneous waves because
  equivalent trajectories may exchange request slots.

Raw per-request samples and p50/p95/p99 summaries are retained. Endpoint hosts,
prompt text, generated text, model paths, timestamps, and token IDs are never
written to the artifact. `gufo bench` remains the direct model-path
microbenchmark; use this serving harness for TTFT, ITL, queueing, and
concurrency decisions.

### Interface benchmark

Use the interface harness against the same server to separate transport and
HTTP framing from model speed. It reports connect, first byte, client TTFT,
token-arrival gaps and events per read, and compares fresh with reused
connections on a small overhead request:

```sh
tools/serving/gufo-interface-bench.py \
  --base-url http://127.0.0.1:8080 \
  --model "$MODEL" \
  --requests 20 \
  --concurrency 1,2,4 \
  --max-tokens 128 \
  --output artifacts/serving/interface.json
```

Add `--no-cache-prompt` when prompt-cache hits would hide prefill in TTFT.

Compare it with the server's `usage.gufo.ttft_ms` before attributing a stall to
generation.

### Kernel resource check

The check reads the code objects in a binary. It does not use a GPU. The Nix
package build runs it, except when the package has extensions added with
`override`. For a quicker answer after a kernel change, run it alone. In a Nix
package `bin/gufo` is a wrapper script, and the binary is `bin/.gufo-wrapped`:

```sh
python3 tools/ci/check-kernel-resources.py result/bin/.gufo-wrapped \
  --baseline tools/ci/kernel-resources.json
```

To compare two builds, for example two compilers, use `--compare`. It lists
each kernel that has more scratch, more spilled VGPRs or less VGPR occupancy
than in the base build:

```sh
python3 tools/ci/check-kernel-resources.py new/bin/.gufo-wrapped --compare old/bin/.gufo-wrapped
```

A kernel whose parameters changed is compared with the kernel of the same
function name and template arguments. This needs `c++filt` or `llvm-cxxfilt` on
`PATH`. The exit status is 1 if the scratch of a kernel increases, or if a
kernel without a partner in the base build uses scratch. That includes a new
kernel whose scratch the baseline allows, so read the list before you treat
the status as a regression.

Change the baseline only after you decide that a new allowance is correct.
Use `--write-baseline` and record the reason with `--note`.

The allowances are measured per target, so the committed baseline is only
meaningful for the toolchain and architecture that produced it: the Nix
release build for `gfx1151`. A local build against a different ROCm, or a
build for `gfx1150`, reports higher scratch for many kernels and fails the
check. That is a property of the comparison, not a regression: register
allocation differs between compiler versions, and `gfx1150` and `gfx1103` have
1024 VGPRs per SIMD against 1536 on `gfx1151`. Compare such a build with `--compare`
against a binary built the same way, or write a separate baseline for that
target.

### HIP allocation diagnostic

Compare allocation, mapped-registration, first-touch, warm-access, copy,
advice/prefetch, synchronization, teardown, fault, and checksum behavior:

```sh
./result/bin/gufo diagnose \
  --benchmark allocation \
  --working-set-mib 64,1024 \
  --warmup 2 \
  --repetitions 5 \
  --json \
  --output artifacts/diagnostics/hip-allocation.json
```

The command aborts before a requested size that cannot preserve its memory
headroom; it never silently substitutes a smaller working set. The production
Qwen3.8-27B loader registers mapped GGUF shards directly with HIP; see
[the model's state ownership](../../src/models/qwen/README.md#state-and-arithmetic).

### Focused HIP benchmark

List cases, then run the smallest relevant matrix:

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target gufo-kernel-bench tune_hipblaslt
./build/gpu-test/gufo-kernel-bench --help

./build/gpu-test/gufo-kernel-bench \
  --case decode-attention \
  --context 4096,8192,12288,16384 \
  --warmup 5 \
  --repetitions 30 \
  --json
```

The report includes raw HIP-event samples, summary latency, correctness
sentinels, dispatch choices, and the privacy-safe machine fingerprint.

### Roofline calibration

Score every kernel against measured ceilings, not spec-sheet numbers. Build the
standalone microbenchmarks and run the calibrator:

```sh
nix develop -c tools/bench/build.sh              # all of tools/bench/*.hip -> /tmp
nix develop -c tools/bench/build.sh gfx1151_peak # or one by name
/tmp/gfx1151_peak
```

It reports sustained WMMA INT8/BF16/FP16 and VALU FP32 FMA rates, a mixed
WMMA/epilogue instruction probe, LDS reads, and DRAM read/write/copy bandwidth.
Every thread writes a checksum covering every accumulator; host references
check them before timing. Distinct WMMA chains and volatile LDS reads keep
the measured work live. Compute loops use registers; memory probes read the
named memory space.

Record calibration beside the model experiment, with its power state and
compiler. When changing this tool, inspect the emitted instruction counts as
well as the checksums: a correct result alone cannot detect hoisted work.
Calibration from the earlier gated-sink implementation is invalid.

`tools/bench/build.sh` exists because `hipcc` invokes the raw HIP clang++ rather
than the Nix cc wrapper, so it forwards the include and library paths that
`nix develop` exports through `NIX_CFLAGS_COMPILE` / `NIX_LDFLAGS`. It also
prints per-kernel VGPR, occupancy, spill, and LDS usage into
`/tmp/<name>.res.txt`.

### Kernel design iteration

Fast probes live in `tools/bench/` and model-specific tool folders. The Qwen27B
probes use production kernels; standalone design experiments keep their own
references. Each reports correctness beside component timings. Use release
model comparisons before retaining a change: a microbenchmark can improve
while the model gets slower.

```sh
nix develop -c tools/bench/build.sh tools/qwen27b/prefill_gemm_bench.hip
/tmp/prefill_gemm_bench q5 17408 5120 2048 12
/tmp/prefill_gemm_bench q8-swiglu 2048 12

/tmp/bf16_gemm_bench -b 2048     # hipBLAS / hipBLASLt bar to beat
/tmp/asr_decode_gemv_bench       # batch-one decode GEMV vs the DRAM ceiling
/tmp/low_rank_bench              # LoRA prefill update per site
/tmp/low_rank_bench --indexed --rows 16384 --ranks 4,5,16,64
/tmp/low_rank_bench --decode --ranks 1,4,8,16,64 --rows 1,8  # decode/verify, both launches above rank 4
/tmp/low_rank_bench --ranks 16,64 --rows 2048 --threads 512   # the F16 tile with another block size
/tmp/low_rank_bench --ranks 64,128,256,512 --rows 2048          # the tile's passes of 64 ranks
```

The dense LoRA probe checks each site against FP64 using the stored factors. Rows must be bit-identical across batch sizes within a regime. Pass `--decode` for decode and verification, or omit it for matrix work, including short prefill tails. Above rank 4 the decode time includes both the shrink and the expand.

Above rank 4, a dense term's matrix work takes a row-tiled F16 WMMA kernel when both factors are stored as F16, the input width is a nonzero multiple of 16, the multiplier's magnitude lies in [2^-80, 2^24], and `x` and `A` are 16-byte aligned. It is one launch per term, with one block per 16 rows and no scratch. FP32 input wider than 2,048 keeps the original kernel below rank 16, where the tile measured slower on gfx1151 on most wide sites (27B FFN down was already faster at ranks 8 and 12). The tile reads F16 input as is. It scales FP32 input per class of inputs, and the rank vector per row, by a power of two before rounding them to F16, so its bound against FP64 is wider than the original kernel's. The bound holds for finite activations with |x| below 2^64. Larger activations already overflow RMSNorm's float32 sum of squares, and the base prefill projections convert activations to F16. Beyond that limit a row's results may be nonfinite, and NaN or infinity stays in its own row. A row's bits do not depend on its tile, its position in the tile or the block size; the probe's `--threads` changes only the time. Above rank 64 the tile runs in passes of 64 ranks. Each pass scales its own part of the rank vector and adds its term to the widened output in order, which is rounded once. Ranks up to 64 take a separate instantiation with one pass, whose arithmetic is unchanged.

Indexed expert updates use the same prefill tile and eligibility rules when the caller supplies the device offsets of each expert's run. Inkling passes compact input and scatters through the original pair map. Qwen4 gathers and scatters through its 16-padded slot map. Each block finds its run from the offsets and processes up to 16 rows of one expert. The caller still weights the updated F16 rows in the combine. Decode, verification, ungrouped updates and embeddings keep the original kernel. The `--indexed` probe times FP32 input and output on both expert widths with a prebuilt padded slot map.

The tile is lossy. Against FP64 on gfx1151 with F16 factors, the relative L2 error of the update increased as follows across the sites of three adapters. The synthetic probe routed 140 cells to the tile at 128 and 2,048 rows, with median error 2.2e-4 and maximum 3.3e-4.

| Adapter | Rank | Rows | Original mean | Tile mean | Tile worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pi `attn_output` | 48 | 128 | 1.8e-7 | 2.3e-4 | 3.2e-4 |
| trial-217 | 50 | 128 | 5.2e-8 | 7.1e-5 | 2.6e-4 |
| AtomicChat | 16 | 32 | 1.1e-7 | 2.9e-4 | 3.9e-4 |

The oracle checks each output individually. `TileSlack` accounts for half rounding of FP32 inputs and the rank vector, including subnormals after scaling, plus FP32 accumulation. After subtracting the original FP32 tolerance, the largest error in the dense sweep used 5.40% of this allowance and the multi-tile cases used up to 13.83%. A rank-5 dot product of 1 + 2^-11 with F16 input, width 16 and unit output weight rounded to 1, using 97.60%. This halfway case requires the full half-ulp term even when aggregate relative L2 is smaller.

Cache and snapshot tags use v3 for any selection with an eligible indexed pair, v2 for an eligible dense pair alone and v1 otherwise. Embeddings never qualify. Registration checks for rank above 4, two F16 factors and a positive input width divisible by 16. The identity covers every possible input type and batch size of the selected plan.

A slot that supports text LoRA reserves one FP32 buffer for 64 verification rows at the maximum rank (128 KiB at rank 512). Admission includes it even with no adapter selected because a caller may register adapters later. Dense updates share the buffer in stream order. In qwen4exp the shared expert waits for the mixer and rejoins before the next dense update. The next active plan waits for the previous plan's submission event before reusing the buffer.

The Qwen prefill probe calls the production kernels and requires exact bytes,
including quantization scales and sums. Other probes report their numerical
error beside timings. Retained changes are validated with Nix release model
measurements and the affected operator checks.

**Size the working set like the model does.** RDNA 3.5 parts have a 32 MB MALL, and a
single decoder projection is 4-25 MB. Timing one shape in a repeat loop leaves it
cache resident and reports 400-860 GB/s for a kernel that sustains 124 GB/s in
the model. A decode-bandwidth harness must therefore allocate the whole per-token
weight footprint and time a full token pass, which is what
`tools/bench/asr_decode_gemv_bench.hip` does. The same caveat applies in reverse
to non-temporal loads: `__builtin_nontemporal_load` bypasses the MALL, and on
every streaming kernel measured so far it has cost more than half the achieved
bandwidth rather than helping.

### Text LoRA factor storage

Use `low_rank_bench --factors f16` (the default) or `--factors f32` to compare dense and indexed launches at the two factor widths.

On December 12, 2026, a scan of these F32 files compared two rules for rounding to F16. The strict rule keeps a whole tensor in FP32 if any nonzero value rounds to zero. The [registration rule](../cli/text.md) allows that rounding up to 2^-11 of the tensor’s largest magnitude. Both reject overflow. In these files each affected tensor switches to F16, and the largest value rounded to zero was at most 1.32e-6 of its tensor’s peak. A uniformly tiny tensor stays FP32.

| Adapter | Tensors stored as F16 | Tensors with values rounded to zero | Values rounded to zero | Resident bytes, strict → relative cutoff |
| --- | ---: | ---: | ---: | ---: |
| Flash-Next HUIHUI-V2, rank 1 | 192 / 192 | 2 | 2 | 1,167,360 → 1,142,784 |
| Inkling 2 Mini AtomicChat Uncensored, rank 1 | 98 / 98 | 2 | 2 | 22,488,192 → 21,898,368 |
| Qwen4 rockerBOO trial-217, rank 50 | 160 / 160 | 19 | 25 | 40,396,800 → 34,816,000 |
| Qwen4 OS-Software Heretic, rank 200 | 80 / 80 | 65 | 386 | 134,963,200 → 69,632,000 |
| Qwen4 Japanese fix, ranks 200–265 plus routed rank 2 | 98 / 98 | 65 | 484 | 196,608,000 → 117,596,160 |
| Qwen3.8 27B SoloSpec, rank 512 | 128 / 128 | 127 | 734 | 1,470,103,552 → 738,197,504 |
| Inkling 2 Mini electroglyph, rank 100 | 48 / 48 | 14 | 20 | 32,716,800 → 25,804,800 |

The byte counts include 16-byte alignment per tensor. This file scan is independent of the runtime rank limit. The Japanese fix omits `output.weight`. SoloSpec and electroglyph use GGUF conversions from PEFT. Clef’s 96 supported tensors fit under both rules (441,030,656 bytes). F16 files keep every bit, including subnormal values.

### Profiling

`tools/prof/prof.py` wraps `rocprofv3` and answers the three questions a flat kernel
table cannot: which pipeline stage owns the time, whether the GPU is actually
busy, and what changed between two runs.

```sh
# profile a command and analyze in one step
nix develop -c python3 tools/prof/prof.py run --stages qwen -- \
  ./result/bin/gufo bench --model "$MODEL" -p 2048 -n 0 -r 1

# re-analyze an existing database
nix develop -c python3 tools/prof/prof.py show /tmp/prof/prof_results.db --top 20

# list the passes separated by idle gaps over 5 ms, then analyze only pass 3
nix develop -c python3 tools/prof/prof.py show /tmp/prof/prof_results.db --passes 5
nix develop -c python3 tools/prof/prof.py show /tmp/prof/prof_results.db --passes 5 --pass 3

# A/B two runs, per stage and per kernel
nix develop -c python3 tools/prof/prof.py diff before_results.db after_results.db

# H3: one real-weight block, without generating a video
GUFO_H3_MODEL_ROOT=/var/llms/huggingface/MiniMax-H3 \
  nix develop -c python3 tools/prof/prof.py run --stages h3 -- \
  ./build/gpu-test/minimax_h3_dit_hip_test --profile-7136-fused
```

A benchmark trace holds several passes (model upload, a warm-up prefill, the
timed prefill, decoding); the first pass over freshly uploaded weights ran up to
ten times slower than the timed one, so attribute kernels within the timed pass.
`run` and `show` print a pipeline-stage rollup (kernel names grouped by model
stage), a per-kernel table with launch geometry, GPU-busy-versus-wall-span with
the idle percentage, and the largest idle gaps attributed to the dispatch on
either side. Each stage reports summed time and the wall time it owns: union is
the wall time the stage has any kernel running, exclusive is the wall time only
that stage runs, and the table is ordered by exclusive because that bounds what
a change to the stage can save. A large idle share means launch- or host-bound;
a small one means the remaining work is genuinely in the kernels. `--stages ''`
disables grouping for a non-Qwen workload; `--json` emits the same data for
scripting.

For raw rocprofv3 with counters or ROCTx markers:

```sh
nix develop -c rocprofv3 \
  --kernel-trace \
  --marker-trace \
  --scratch-memory-trace \
  --stats \
  --summary \
  --output-directory /tmp/gufo-profile \
  -- ./build/gpu-test/gufo-kernel-bench \
    --case decode-attention \
    --context 16384 \
    --warmup 1 \
    --repetitions 3
```

Use the emitted ROCTx case marker to isolate the measured region. Add selected
PMC counters only in a separate diagnostic pass.

### Instruction mix

When a kernel is off its roofline, the instruction mix says why. `tools/prof/isa_mix.py`
groups one kernel's emitted instructions into matrix, VALU, LDS, global memory,
and wait/barrier categories:

```sh
nix develop -c hipcc -O3 --offload-arch=gfx1151 -std=c++20 \
  -I. --cuda-device-only -S -o /tmp/k.s tools/qwen27b/prefill_gemm_bench.hip
nix develop -c python3 tools/prof/isa_mix.py /tmp/k.s            # list kernels
nix develop -c python3 tools/prof/isa_mix.py /tmp/k.s W8A8BlockedWmmaGEMMKernel
```

Read the counts with care: the listing covers a whole kernel, so a once-per-block
store epilogue is counted alongside the K loop that repeats hundreds of times.
Attributing epilogue instructions to the inner loop led to one rejected
experiment (`opt-c163-lowoverhead`); confirm a hypothesis with an ablation in the
microbenchmark before acting on the mix.

### Offline tuning and replay

Each hipBLASLt GEMM object logs one line at start-up, for example
`event=hipblaslt plan_cache instance=arena enabled=true path=<file>
status=loaded entries=<n>`. A configured database path wins over
`GUFO_HIPBLASLT_PLAN_CACHE`; `status` is `disabled`, `loaded`, `not_found`,
`invalid` or `incompatible`, and `incompatible` means the file was tuned on
other hardware or another ROCm or hipBLASLt version.

```sh
./build/gpu-test/tune_hipblaslt \
  --out /tmp/gufo-hipblaslt-plans.bin \
  --warmup 3 \
  --repetitions 10

GUFO_HIPBLASLT_PLAN_CACHE=/tmp/gufo-hipblaslt-plans.bin \
  ./result/bin/gufo bench ...

nix develop -c tools/bench/build.sh tools/qwen27b/deltanet_bench.hip
/tmp/deltanet_bench 8 48

nix develop -c tools/bench/build.sh tools/qwen27b/attention_bench.hip
/tmp/attention_bench
/tmp/attention_bench rope
```

The recurrence probe checks exact outputs/state with a rotating 144 MiB state
working set. The Qwen27B model suite checks full-logit rollback, including
replay-ring wraparound; `gufo bench` measures actual speculative throughput.

Generated profiler, plan, and replay artifacts stay outside the repository.

### Dispatch telemetry

```sh
GUFO_DISPATCH_TELEMETRY=1 ./build/gpu-test/gufo-kernel-bench ...
```

Telemetry is diagnostic JSONL. It records semantic dispatch decisions and
must not contain prompts, tokens, model paths, or machine identity.

## Promotion Gates

A performance change is retained only when:

- Focused correctness passes against the canonical oracle.
- Full-vocabulary logits remain finite and within the accepted envelope.
- Greedy output keeps the required token parity.
- Request state, rollback, cancellation, and cleanup remain correct.
- The declared workload improves outside measurement noise.
- Memory, startup, and tail latency do not regress unexpectedly.
- Required Nix checks pass on the exact staged source.

Document the winning route, current measurements, reproduction command, and
remaining gap. Keep rejected alternatives to a short summary or the relevant
issue discussion.
