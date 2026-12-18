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
`docs/*.md` at `194db882`, which the template and tokenizer turn into 42,765
prompt tokens (about 1,069 per pair). Query: "how do I enable prefix caching and what does
it cost in memory". `gufo serve rerank` over HTTP: one 4-document warm-up,
then 3 timed requests of 40 documents; the table shows the median of the two
warm requests. Time is the HTTP round trip of the whole request. The GPU is
dedicated to the run.

## Served request

<!-- bench:requests -->
| Documents per request | Concurrent requests | Gufo Total (s) | llama.cpp Total (s) | Gain | Gufo Input throughput (ktok/s) | llama.cpp Input throughput (ktok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 1 | 1.24 | N/A | N/A | 34.4 | N/A | N/A |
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
| GEMM (norms fused into the O and down GEMMs) | 1.015 | 74% |
| GEMM and elementwise together | 1.021 | 79% of 0.804 s |
| Attention | 0.194 | 54% |
| Whole request | 1.24 | 67% of 0.83 s |

Per stage (ms per request, the second of three warm repetitions on the
payload's token IDs, shared prefix 76 tokens as the server computes it):
`gemm_qkv` 287.8, `qkv_prep` 3.4, `attention` 194.4, `gemm_o` 156.4, `norm`
1.3, `gemm_gate_up` 354.1, `gemm_down` 217.0, `embed` 0.9. `gemm_qkv`
includes qk-norm, RoPE and the K/V/Q fragment writes; `gemm_gate_up` the SiLU
product; `gemm_o` and `gemm_down` the residual add and the following row norm,
so `norm` is layer 0's input norm only.

With the shared prefix off (every pair recomputes its 70 to 80 prefix tokens)
the same request took 1.32 s with the same margins (extension build,
November 28, 2026; not re-measured).
