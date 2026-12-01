# Qwen3-Reranker-0.6B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 7.14. Official BF16
weights (revision `e61197ed`). Measured on the extension build this port comes
from (extension commit `f79ca8d`, November 28, 2026); the port changes no
arithmetic or launch configuration and must be re-measured on a core
`BUILD_TESTING=OFF` build before these cells are updated. **TODO** means
unmeasured. [Quality](QUALITY.md) · [Forward pass](FORWARD.md)

## Workload

One request of one query and 40 documents, each a 600-word section of Gufo's
`docs/`, which the template and tokenizer turn into 42,765 prompt tokens
(about 1,069 per pair). Query: "how do I enable prefix caching and what does
it cost in memory". `gufo serve rerank` over HTTP: one 4-document warm-up,
then 3 timed requests of 40 documents; the table shows the median of the two
warm requests. Time is the HTTP round trip of the whole request. The GPU is
dedicated to the run.

## Served request

| Engine | Weights | Request (s) | Tokens/s | Gain |
| --- | --- | ---: | ---: | ---: |
| Gufo | BF16 | 1.26 | 33.9k | |
| llama.cpp HIP (`.#llama-cpp-reference`) | Q8_0 | **TODO** | **TODO** | **TODO** |

The reference column is to be measured with the pinned ROCm build, the same
payload and `--reranking -c 73728 -np 8 -b 8192 -ub 8192` (the reranking path
needs a whole pair in one ubatch, and an 8,192-token pair needs more than
8,192 tokens of slot context). For orientation only, unpinned builds measured
before the port on the same machine: llama.cpp Vulkan, Q8_0, 3.64 s (best
run); a llama.cpp HIP build 5.78 s. llama.cpp scores the 40 pairs as 40 serial
graphs.

## Share of the ceiling

Ceilings for this request: GEMM 0.754 s at 50 TFLOPS, attention 0.105 s,
elementwise about 0.05 s; best achievable about 0.83 s. From GPU event
timings (`qwen3_reranker_bench --profile`), summed over the 28 layers:

| Path | Time (s) | Share of ceiling |
| --- | ---: | ---: |
| GEMM (norms fused into the O and down GEMMs) | 1.051 | 72% |
| GEMM and elementwise together | 1.057 | 76% of 0.804 s |
| Attention | 0.195 | 54% |
| Whole request | 1.26 | 66% of 0.83 s |

Per stage (ms per request): `gemm_qkv` 313.4, `qkv_prep` 3.4, `attention`
194.9, `gemm_o` 163.2, `norm` 1.5, `gemm_gate_up` 359.8, `gemm_down` 215.0,
`embed` 0.9. `gemm_qkv` includes qk-norm, RoPE and the K/V/Q fragment writes;
`gemm_gate_up` the SiLU product; `gemm_o` and `gemm_down` the residual add
and the following row norm, so `norm` is layer 0's input norm only.

With the shared prefix off (every pair recomputes its 70 to 80 prefix tokens)
the same request took 1.32 s with the same margins.
