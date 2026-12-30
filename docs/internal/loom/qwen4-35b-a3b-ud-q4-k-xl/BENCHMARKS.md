# Qwen4 35B-A3B UD-Q4_K_XL (Loom) benchmarks

Gufo's core loom extension serving [`loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom`](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom) at revision `da36484`, compared with llama.cpp on the package's GGUF.
Gufo measured on Strix Halo (gfx1151) on December 24, 2026, greedy, one warmed sample per point. The autoregressive and memory tables run without the package's drafter (`--speculative off`); the MTP and loading tables serve the package as it is. llama.cpp was not run, so its cells read **TODO**. Loading starts from cold model files.
Gufo's Loom code was checked again on December 30, 2026, without a new measurement: since these runs it changed only for `--cache-disk` ([#2685](https://github.com/gufo-org/gufo/pull/2685)), which they don't use.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,743.93 | TODO | TODO | 58.26 | TODO | TODO |
| 4,096 | 3,626.12 | TODO | TODO | 57.93 | TODO | TODO |
| 8,192 | 3,550.84 | TODO | TODO | 57.76 | TODO | TODO |
| 12,288 | 3,594.02 | TODO | TODO | 57.80 | TODO | TODO |
| 16,384 | 3,597.70 | TODO | TODO | 57.67 | TODO | TODO |
| 32,768 | 3,605.38 | TODO | TODO | 57.37 | TODO | TODO |
| 65,536 | 3,522.40 | TODO | TODO | 57.12 | TODO | TODO |
| 131,072 | 3,408.90 | TODO | TODO | 56.72 | TODO | TODO |
| 262,144 | 3,484.99 | TODO | TODO | 56.39 | TODO | TODO |
| 524,288 | 3,245.90 | TODO | TODO | 55.90 | TODO | TODO |
| 1,000,000 | 2,988.57 | TODO | TODO | 54.27 | TODO | TODO |
<!-- /bench -->

## Single user, MTP

The package's own drafters, with its default `drafter:auto`: MTP for prose and from 8,192 tokens of context, DFlash2 for short structured or repetitive requests. Workloads are mixed prose and repetitive text. How much of the repetitive text the drafter predicts varies with the prompt: most rows accept about 6 tokens per step, depths 4,096 and 1,000,000 about 1.

<!-- bench:single-drafter -->
| Depth (tokens) | Workload | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | mixed | 3,985.24 | TODO | TODO | 110.15 | TODO | TODO |
| 0 | repetitive | 4,022.47 | TODO | TODO | 272.99 | TODO | TODO |
| 4,096 | mixed | 3,638.37 | TODO | TODO | 96.44 | TODO | TODO |
| 4,096 | repetitive | 3,732.34 | TODO | TODO | 100.65 | TODO | TODO |
| 8,192 | mixed | 3,617.45 | TODO | TODO | 98.73 | TODO | TODO |
| 8,192 | repetitive | 3,600.35 | TODO | TODO | 260.66 | TODO | TODO |
| 12,288 | mixed | 3,800.40 | TODO | TODO | 93.77 | TODO | TODO |
| 12,288 | repetitive | 3,612.09 | TODO | TODO | 183.35 | TODO | TODO |
| 16,384 | mixed | 3,619.30 | TODO | TODO | 89.97 | TODO | TODO |
| 16,384 | repetitive | 3,639.09 | TODO | TODO | 262.73 | TODO | TODO |
| 32,768 | mixed | 3,560.18 | TODO | TODO | 111.58 | TODO | TODO |
| 32,768 | repetitive | 3,589.16 | TODO | TODO | 258.69 | TODO | TODO |
| 65,536 | mixed | 3,459.58 | TODO | TODO | 90.02 | TODO | TODO |
| 65,536 | repetitive | 3,467.92 | TODO | TODO | 257.06 | TODO | TODO |
| 131,072 | mixed | 3,432.45 | TODO | TODO | 92.50 | TODO | TODO |
| 131,072 | repetitive | 3,343.35 | TODO | TODO | 250.82 | TODO | TODO |
| 262,144 | mixed | 3,316.10 | TODO | TODO | 88.37 | TODO | TODO |
| 262,144 | repetitive | 3,356.37 | TODO | TODO | 246.90 | TODO | TODO |
| 524,288 | mixed | 3,073.65 | TODO | TODO | 86.89 | TODO | TODO |
| 524,288 | repetitive | 3,122.74 | TODO | TODO | 245.00 | TODO | TODO |
| 1,000,000 | mixed | 2,806.19 | TODO | TODO | 83.42 | TODO | TODO |
| 1,000,000 | repetitive | 2,833.82 | TODO | TODO | 85.93 | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Summed decode of concurrent users, pp2048 / tg128.

<!-- bench:multi-ar -->
| Concurrent requests | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 58.05 | TODO | TODO |
| 2 | 101.84 | TODO | TODO |
| 4 | 185.01 | TODO | TODO |
| 6 | 250.17 | TODO | TODO |
| 8 | 309.01 | TODO | TODO |
<!-- /bench -->

## Multiple users, MTP

The same drafters with concurrent users, against one user without a drafter. The text matches the run without the drafter at every concurrency.

<!-- bench:multi-drafter -->
| Concurrent requests | Workload | Decoding mode | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | mixed | ar | 58.34 | TODO | TODO |
| 1 | mixed | mtp | 86.46 | TODO | TODO |
| 1 | repetitive | ar | 58.50 | TODO | TODO |
| 1 | repetitive | mtp | 276.49 | TODO | TODO |
| 2 | mixed | mtp | 163.53 | TODO | TODO |
| 2 | repetitive | mtp | 313.52 | TODO | TODO |
| 4 | mixed | mtp | 273.33 | TODO | TODO |
| 4 | repetitive | mtp | 519.27 | TODO | TODO |
| 6 | mixed | mtp | 362.38 | TODO | TODO |
| 6 | repetitive | mtp | 408.57 | TODO | TODO |
| 8 | mixed | mtp | 435.68 | TODO | TODO |
| 8 | repetitive | mtp | 529.64 | TODO | TODO |
<!-- /bench -->

## Loading time

Cold start until the server answers, with the drafters loaded.

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| `loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom` | 8.48 | TODO | TODO |
<!-- /bench -->

## Memory occupation

Peak device memory of the server process. Loom allocates its KV pool at startup, so the peak does not grow with the prefix.

<!-- bench:memory -->
| Workload | Gufo Peak device memory (GiB) | llama.cpp Peak device memory (GiB) | Gain |
| --- | ---: | ---: | ---: |
| 16K prefix, pp4096 + tg128 | 34.29 | TODO | TODO |
| pp2048 + tg128 | 34.29 | TODO | TODO |
<!-- /bench -->
