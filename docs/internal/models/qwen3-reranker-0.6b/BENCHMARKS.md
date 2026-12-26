# Qwen3-Reranker-0.6B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Official BF16 weights
(revision `e61197ed`). Measured December 1, 2026 on a core
`cmake --preset release` build (`BUILD_TESTING=OFF`) of Gufo `9ed257a7` with
this model, in the Nix dev shell (ROCm 10.1). On the same build and toolchain
the extension this port comes from (`c9fe5fd`) gives byte-identical margins;
with the spill-free GEMMs ([EXPERIMENTS.md](EXPERIMENTS.md)) the port is 2.1%
faster than it (1.286 s against 1.312 s median over 20 alternating requests).
[Quality](QUALITY.md) · [Forward pass](FORWARD.md)

## Workload

One request of one query and 40 documents, each a 600-word section of Gufo's
`docs/*.md` at `194db882`, which the template and tokenizer turn into 42,780
prompt tokens (about 1,070 per pair). Query: "how do I enable prefix caching and what does
it cost in memory". The 8-document rows use the first eight sections.
`gufo serve rerank` over HTTP: one warm-up, then three timed requests per row,
median; at C = 4, four identical requests per burst, median over every request.
Time is the HTTP round trip of the whole request. The GPU is dedicated to the
run.

The served-request, loading and memory tables are from 2026-12-26, Linux
gfx1151 (Strix Halo), the Nix `release` build of `252a582c`, measured with
`nix develop -c tools/bench/bench-model.py qwen3-reranker-0.6b` (see
[benchmark methodology](../../benchmarks.md#model-benchmark-driver)).

## Served request

<!-- bench:requests -->
| Documents per request | Concurrent requests | Gufo Total (s) | llama.cpp Total (s) | Gain | Gufo Input throughput (ktok/s) | llama.cpp Input throughput (ktok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 0.233 | TODO | TODO | 38 | TODO | TODO |
| 8 | 4 | 0.591 | TODO | TODO | 37 | TODO | TODO |
| 40 | 1 | 1.065 | N/A | N/A | 40 | N/A | N/A |
<!-- /bench -->

Gufo runs the BF16 weights, llama.cpp Q8_0. The reference is to run with the
same payload and
`--reranking -c 73728 -np 8 -b 8192 -ub 8192` (the reranking path needs a
whole pair in one ubatch, and an 8,192-token pair needs more than 8,192 tokens
of slot context). It is N/A because `.#llama-cpp-reference` did not build at
`9ed257a7` on this host: its `hipblaslt-10.1` dependency stops in `postPatch`
(`substitute(): ERROR: file 'shared/origami/cmake/dependencies.cmake' does not
exist`), and no ad-hoc build replaces the pinned recipe. Over 20 alternating
requests, as the GPU warmed, both Gufo builds drifted by about 0.06 s.
For orientation only, unpinned builds measured
before the port on the same machine: llama.cpp Vulkan, Q8_0, 3.64 s (best
run); a llama.cpp HIP build 5.78 s. llama.cpp scores the 40 pairs as 40 serial
graphs.

## Share of the ceiling

Ceilings for this request: GEMM 0.754 s at 50 TFLOPS, attention 0.105 s,
elementwise about 0.05 s; best achievable about 0.83 s. From GPU event
timings (`qwen3_reranker_bench --profile`), summed over the 28 layers:

| Path | Time (s) | Share of ceiling |
| --- | ---: | ---: |
| GEMM (norms fused into the O and down GEMMs) | 0.904 | 83% |
| GEMM and elementwise together | 0.910 | 88% of 0.804 s |
| Attention | 0.169 | 62% |
| Whole request | 1.08 | 77% of 0.83 s |

Per stage (ms per request, medians of five repetitions, averaged over two runs, on
the payload's token IDs, shared prefix 76 tokens as the server computes it): `gemm_qkv` 259.7,
`qkv_prep` 3.5, `attention` 169.2, `gemm_o` 122.8, `norm` 1.3, `gemm_gate_up`
337.2, `gemm_down` 184.6, `embed` 1.0 (December 26, 2026). `gemm_qkv`
includes qk-norm, RoPE and the K/V/Q fragment writes; `gemm_gate_up` the SiLU
product; `gemm_o` and `gemm_down` the residual add and the following row norm,
so `norm` is layer 0's input norm only.

With the shared prefix off (every pair recomputes its 70 to 80 prefix tokens)
the same request took 1.32 s with the same margins (extension build,
November 28, 2026; not re-measured).

## Loading and memory

Loading is HTTP readiness with the model's files dropped from the page cache.
Memory is the peak device-global HIP memory in use (`hipMemGetInfo` total minus
free, every 100 ms) over three requests of the 40-document workload, minus the use before the server started.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 | 1.57 |
<!-- /bench -->

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 40 documents | 2.97 |
<!-- /bench -->
