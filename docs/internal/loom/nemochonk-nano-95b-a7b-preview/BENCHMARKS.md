# NemoChonk Nano 95B-A7B Preview (Loom) benchmarks

Gufo's core loom extension serving [`loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom`](https://huggingface.co/loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom) at revision `511734a`, compared with llama.cpp on the package's GGUF.
Gufo measured on Strix Halo (gfx1151) on December 24, 2026, greedy, one warmed sample per point. The autoregressive and memory tables run without the package's drafter (`--speculative off`); the MTP and loading tables serve the package as it is. llama.cpp was not run, so its cells read **TODO**. Loading starts from cold model files.
Gufo's Loom code was checked again on December 30, 2026, without a new measurement: since these runs it changed only for `--cache-disk` ([#2685](https://github.com/gufo-org/gufo/pull/2685)), which they don't use.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,929.64 | TODO | TODO | 43.83 | TODO | TODO |
| 4,096 | 2,839.27 | TODO | TODO | 43.42 | TODO | TODO |
| 8,192 | 2,815.92 | TODO | TODO | 43.24 | TODO | TODO |
| 12,288 | 2,804.68 | TODO | TODO | 43.20 | TODO | TODO |
| 16,384 | 2,775.45 | TODO | TODO | 43.15 | TODO | TODO |
| 32,768 | 2,660.09 | TODO | TODO | 42.78 | TODO | TODO |
| 65,536 | 2,502.36 | TODO | TODO | 42.28 | TODO | TODO |
| 131,072 | 2,250.04 | TODO | TODO | 41.19 | TODO | TODO |
| 262,144 | 1,908.01 | TODO | TODO | 39.18 | TODO | TODO |
| 524,288 | 1,474.80 | TODO | TODO | 35.84 | TODO | TODO |
| 1,000,000 | 916.47 | TODO | TODO | 30.98 | TODO | TODO |
<!-- /bench -->

## Single user, MTP

The package's own MTP drafter, as served by default. Workloads are mixed prose and a request to repeat a passage; at 0 tokens of context the package answers both with reasoning text, even with thinking off, and the drafter gets about 1.1 to 1.6 tokens accepted per step in either workload.

<!-- bench:single-drafter -->
| Depth (tokens) | Workload | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | mixed | 2,966.40 | TODO | TODO | 77.25 | TODO | TODO |
| 0 | repetitive | 2,972.27 | TODO | TODO | 76.34 | TODO | TODO |
| 4,096 | mixed | 2,873.95 | TODO | TODO | 77.25 | TODO | TODO |
| 4,096 | repetitive | 2,888.40 | TODO | TODO | 76.55 | TODO | TODO |
| 8,192 | mixed | 2,850.90 | TODO | TODO | 69.17 | TODO | TODO |
| 8,192 | repetitive | 2,861.30 | TODO | TODO | 71.87 | TODO | TODO |
| 12,288 | mixed | 2,838.65 | TODO | TODO | 73.82 | TODO | TODO |
| 12,288 | repetitive | 2,833.85 | TODO | TODO | 69.43 | TODO | TODO |
| 16,384 | mixed | 2,780.43 | TODO | TODO | 69.97 | TODO | TODO |
| 16,384 | repetitive | 2,788.99 | TODO | TODO | 68.47 | TODO | TODO |
| 32,768 | mixed | 2,679.00 | TODO | TODO | 68.35 | TODO | TODO |
| 32,768 | repetitive | 2,676.06 | TODO | TODO | 74.17 | TODO | TODO |
| 65,536 | mixed | 2,509.78 | TODO | TODO | 70.09 | TODO | TODO |
| 65,536 | repetitive | 2,524.19 | TODO | TODO | 72.38 | TODO | TODO |
| 131,072 | mixed | 2,314.49 | TODO | TODO | 67.55 | TODO | TODO |
| 131,072 | repetitive | 2,330.23 | TODO | TODO | 66.81 | TODO | TODO |
| 262,144 | mixed | 2,067.96 | TODO | TODO | 68.14 | TODO | TODO |
| 262,144 | repetitive | 2,099.28 | TODO | TODO | 70.18 | TODO | TODO |
| 524,288 | mixed | 1,682.58 | TODO | TODO | 62.56 | TODO | TODO |
| 524,288 | repetitive | 1,688.83 | TODO | TODO | 53.70 | TODO | TODO |
| 1,000,000 | mixed | 1,222.88 | TODO | TODO | 52.31 | TODO | TODO |
| 1,000,000 | repetitive | 1,232.17 | TODO | TODO | 57.04 | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Summed decode of concurrent users, pp2048 / tg128.

<!-- bench:multi-ar -->
| Concurrent requests | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 43.73 | TODO | TODO |
| 2 | 82.55 | TODO | TODO |
| 4 | 148.91 | TODO | TODO |
| 6 | 189.01 | TODO | TODO |
| 8 | 227.45 | TODO | TODO |
<!-- /bench -->

## Multiple users, MTP

The same drafter with concurrent users, against one user without a drafter. For mixed text, the output matches the run without the drafter at every concurrency. For repetitive text it matches with 1 and 2 users. With 4 users it differs from token 51 on, so the repetitive cells from 4 users up stay **TODO** ([#2488](https://github.com/gufo-org/gufo/issues/2488)); 6 and 8 users were not run.

<!-- bench:multi-drafter -->
| Concurrent requests | Workload | Decoding mode | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | mixed | ar | 43.80 | TODO | TODO |
| 1 | mixed | mtp | 76.92 | TODO | TODO |
| 1 | repetitive | ar | 43.71 | TODO | TODO |
| 1 | repetitive | mtp | 70.02 | TODO | TODO |
| 2 | mixed | mtp | 129.46 | TODO | TODO |
| 2 | repetitive | mtp | 116.85 | TODO | TODO |
| 4 | mixed | mtp | 201.94 | TODO | TODO |
| 4 | repetitive | mtp | TODO | TODO | TODO |
| 6 | mixed | mtp | 253.64 | TODO | TODO |
| 6 | repetitive | mtp | TODO | TODO | TODO |
| 8 | mixed | mtp | 282.06 | TODO | TODO |
| 8 | repetitive | mtp | TODO | TODO | TODO |
<!-- /bench -->

## Loading time

Cold start until the server answers, with the drafter loaded.

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| `loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom` | 19.86 | TODO | TODO |
<!-- /bench -->

## Memory occupation

Peak device memory of the server process. Loom allocates its KV pool at startup, so the peak does not grow with the prefix.

<!-- bench:memory -->
| Workload | Gufo Peak device memory (GiB) | llama.cpp Peak device memory (GiB) | Gain |
| --- | ---: | ---: | ---: |
| 16K prefix, pp4096 + tg128 | 58.67 | TODO | TODO |
| pp2048 + tg128 | 58.67 | TODO | TODO |
<!-- /bench -->
