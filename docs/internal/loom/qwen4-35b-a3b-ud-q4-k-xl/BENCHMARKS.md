# Qwen4 35B-A3B UD-Q4_K_XL (Loom) benchmarks

Gufo's core loom extension serving [`loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom`](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom) at revision `da36484`, compared with llama.cpp on the package's GGUF.
Gufo measured on Strix Halo (gfx1151) on December 22, 2026, greedy, without the package's drafter (`--speculative off`), one warmed sample per point (three at depth 262,144). llama.cpp was not run, so its cells read **TODO**. Loading starts from cold model files.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,822.72 | TODO | TODO | 51.70 | TODO | TODO |
| 4,096 | 3,620.37 | TODO | TODO | 51.75 | TODO | TODO |
| 8,192 | 3,613.23 | TODO | TODO | 52.45 | TODO | TODO |
| 12,288 | 3,673.22 | TODO | TODO | 52.51 | TODO | TODO |
| 16,384 | 3,655.00 | TODO | TODO | 52.66 | TODO | TODO |
| 32,768 | 3,594.36 | TODO | TODO | 53.11 | TODO | TODO |
| 65,536 | 3,493.01 | TODO | TODO | 54.38 | TODO | TODO |
| 131,072 | 3,328.83 | TODO | TODO | 51.93 | TODO | TODO |
| 262,144 | 3,270.13 ± 26.96 | TODO | TODO | 51.75 ± 0.58 | TODO | TODO |
| 524,288 | 3,180.86 | TODO | TODO | 50.83 | TODO | TODO |
| 1,000,000 | 2,929.75 | TODO | TODO | 49.89 | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Summed decode of concurrent users, pp2048 / tg128.

<!-- bench:multi-ar -->
| Concurrent requests | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 53.39 | TODO | TODO |
| 2 | 104.34 | TODO | TODO |
| 4 | 187.74 | TODO | TODO |
| 6 | 251.24 | TODO | TODO |
| 8 | 310.16 | TODO | TODO |
<!-- /bench -->

## Loading time

Cold start until the server answers.

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| `loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom` | 10.45 | TODO | TODO |
<!-- /bench -->

## Memory occupation

Peak device memory of the server process. Loom allocates its KV pool at startup, so the peak does not grow with the prefix.

<!-- bench:memory -->
| Workload | Gufo Peak device memory (GiB) | llama.cpp Peak device memory (GiB) | Gain |
| --- | ---: | ---: | ---: |
| 16K prefix, pp4096 + tg128 | 39.42 | TODO | TODO |
| pp2048 + tg128 | 39.42 | TODO | TODO |
<!-- /bench -->
