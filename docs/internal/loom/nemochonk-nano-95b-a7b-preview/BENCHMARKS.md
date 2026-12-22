# NemoChonk Nano 95B-A7B Preview (Loom) benchmarks

Gufo's core loom extension serving [`loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom`](https://huggingface.co/loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom) at revision `511734a`, compared with llama.cpp on the package's GGUF.
Gufo measured on Strix Halo (gfx1151) on December 22, 2026, greedy, without the package's drafter (`--speculative off`), one warmed sample per point. llama.cpp was not run, so its cells read **TODO**. Loading starts from cold model files.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,934.17 | TODO | TODO | 43.28 | TODO | TODO |
| 4,096 | 2,853.21 | TODO | TODO | 42.86 | TODO | TODO |
| 8,192 | 2,830.74 | TODO | TODO | 42.84 | TODO | TODO |
| 12,288 | 2,818.09 | TODO | TODO | 42.68 | TODO | TODO |
| 16,384 | 2,792.42 | TODO | TODO | 42.60 | TODO | TODO |
| 32,768 | 2,726.30 | TODO | TODO | 42.28 | TODO | TODO |
| 65,536 | 2,583.74 | TODO | TODO | 41.77 | TODO | TODO |
| 131,072 | 2,354.67 | TODO | TODO | 40.70 | TODO | TODO |
| 262,144 | 2,093.91 | TODO | TODO | 38.75 | TODO | TODO |
| 524,288 | 1,697.31 | TODO | TODO | 35.42 | TODO | TODO |
| 1,000,000 | 1,234.81 | TODO | TODO | 30.72 | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Summed decode of concurrent users, pp2048 / tg128.

<!-- bench:multi-ar -->
| Concurrent requests | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 43.29 | TODO | TODO |
| 2 | 80.86 | TODO | TODO |
| 4 | 144.86 | TODO | TODO |
| 6 | 182.47 | TODO | TODO |
| 8 | 221.19 | TODO | TODO |
<!-- /bench -->

## Loading time

Cold start until the server answers.

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| `loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom` | 19.62 | TODO | TODO |
<!-- /bench -->

## Memory occupation

Peak device memory of the server process. Loom allocates its KV pool at startup, so the peak does not grow with the prefix.

<!-- bench:memory -->
| Workload | Gufo Peak device memory (GiB) | llama.cpp Peak device memory (GiB) | Gain |
| --- | ---: | ---: | ---: |
| 16K prefix, pp4096 + tg128 | 60.55 | TODO | TODO |
| pp2048 + tg128 | 60.55 | TODO | TODO |
<!-- /bench -->
