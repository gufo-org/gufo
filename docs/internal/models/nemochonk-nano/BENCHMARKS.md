# NemoChonk-Nano-95B-A7B benchmarks

Strix Halo (gfx1151), Unsloth UD-Q4_K_XL target with its MTP Q8_0 sidecar, greedy, seed 1.
Gorgon Halo (`gfx1151`, Radeon 8065S) results are in [their own section](#gorgon-halo-gfx1151-radeon-8065s).
Reference: llama.cpp `630552ef9` (ROCm), the first pin with NemoChonk support.
Strix Halo tables: Ryzen AI Max+ 395, Radeon 8060S, Gufo at `c9d91a33`
(December 20, 2026), one warmed sample per point; depth 0 and llama.cpp were
not run, so those cells read `TODO`.
Positive gain favors Gufo. **TODO** means unmeasured.
Quality and measurement details belong in `QUALITY.md`.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 2244.95 | TODO | TODO | 38.37 | TODO | TODO |
| 8,192 | 2223.55 | TODO | TODO | 38.28 | TODO | TODO |
| 12,288 | 2216.11 | TODO | TODO | 38.21 | TODO | TODO |
| 16,384 | 2206.54 | TODO | TODO | 38.11 | TODO | TODO |
| 32,768 | 2142.41 | TODO | TODO | 37.86 | TODO | TODO |
| 65,536 | 2068.09 | TODO | TODO | 36.94 | TODO | TODO |
| 131,072 | 1927.73 | TODO | TODO | 36.09 | TODO | TODO |
| 262,144 | 1777.74 | TODO | TODO | 34.41 | TODO | TODO |
| 524,288 | 1565.11 | TODO | TODO | 31.61 | TODO | TODO |
| 1,000,000 | 1302.32 | TODO | TODO | 27.78 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, speculative

One table per quantization: shared pp, separate mixed/repetitive tg and gains.
pp is the highest measured rate per engine and depth across both text types.

<!-- bench:single-drafter -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 2217.70 | TODO | TODO | 61.44 | TODO | TODO | 66.19 | TODO | TODO |
| 8,192 | 2203.62 | TODO | TODO | 60.77 | TODO | TODO | 65.61 | TODO | TODO |
| 12,288 | 2184.20 | TODO | TODO | 62.58 | TODO | TODO | 64.36 | TODO | TODO |
| 16,384 | 2160.54 | TODO | TODO | 63.99 | TODO | TODO | 65.44 | TODO | TODO |
| 32,768 | 2081.23 | TODO | TODO | 62.00 | TODO | TODO | 66.29 | TODO | TODO |
| 65,536 | 2001.20 | TODO | TODO | 62.88 | TODO | TODO | 61.08 | TODO | TODO |
| 131,072 | 1896.55 | TODO | TODO | 59.27 | TODO | TODO | 62.83 | TODO | TODO |
| 262,144 | 1761.22 | TODO | TODO | 61.84 | TODO | TODO | 59.11 | TODO | TODO |
| 524,288 | 1546.00 | TODO | TODO | 54.14 | TODO | TODO | 47.60 | TODO | TODO |
| 1,000,000 | 1303.86 | TODO | TODO | 51.96 | TODO | TODO | 51.91 | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 38.60 | TODO | TODO |
| 2 | 72.59 | TODO | TODO |
| 4 | 123.91 | TODO | TODO |
| 6 | 157.64 | TODO | TODO |
| 8 | 188.37 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, speculative

Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding.
One table and figure per quantization.

<!-- bench:multi-drafter -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 71.33 | TODO | TODO | 66.51 | TODO | TODO |
| 2 | 115.05 | TODO | TODO | 104.70 | TODO | TODO |
| 4 | 125.78 | TODO | TODO | 125.50 | TODO | TODO |
| 6 | 157.17 | TODO | TODO | 156.25 | TODO | TODO |
| 8 | 183.72 | TODO | TODO | 182.78 | TODO | TODO |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter.svg)

## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness.

<!-- bench:loading -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 16.30 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

AR, context capacity 133121 tokens on both servers.

<!-- bench:memory -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 60.63 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 70.49 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Streamed experts

As of December 20, 2026, Gufo streaming experts on `b65e95db`, Strix Halo, UD-Q4_K_XL with
the MTP sidecar, one session. Chat rows are greedy 300-token answers over
HTTP to a 37-token prompt, one sample each, in order from a cold cache.
Prompt rows are the oracle's 3,200 teacher-forced tokens in 4,096-row passes.
With 38 GB available, as on a 64 GB system, serving granted a 22.8 GiB cache.

| Workload | Expert cache | tok/s |
| --- | ---: | ---: |
| Chat decode with MTP, requests 1, 2 and 3 | 22.8 GiB | 22.0, 28.2, 31.9 |
| Chat decode with MTP, request 2 | 14.9 GiB | 17.0 |
| Prompt, warm cache | 18.6 GiB | 562 |
| Prompt, all experts resident | none | 2,176 |

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 188 GiB of unified memory. They measure Gufo over HTTP with
Unsloth UD-Q4_K_XL and the Q8_0 MTP sidecar, greedy, seed 1 (`perf/nemochonk-dynamic-tree-verify`
rebased on `e90ba178`, December 20, 2026). llama.cpp was not run on this host,
so its cells read `TODO`.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2383.09 | TODO | TODO | 38.43 | TODO | TODO |
| 4,096 | 2248.72 | TODO | TODO | 38.35 | TODO | TODO |
| 8,192 | 2256.83 | TODO | TODO | 38.29 | TODO | TODO |
| 12,288 | 2250.59 | TODO | TODO | 38.22 | TODO | TODO |
| 16,384 | 2247.86 | TODO | TODO | 38.07 | TODO | TODO |
| 32,768 | 2172.44 | TODO | TODO | 37.85 | TODO | TODO |
| 65,536 | 2073.23 | TODO | TODO | 36.90 | TODO | TODO |
| 131,072 | 1983.82 | TODO | TODO | 36.14 | TODO | TODO |
| 262,144 | 1890.38 | TODO | TODO | 34.49 | TODO | TODO |
| 524,288 | 1669.47 | TODO | TODO | 31.76 | TODO | TODO |
| 1,000,000 | 1393.53 | TODO | TODO | 28.00 | TODO | TODO |
<!-- /bench -->

### Single user, speculative

<!-- bench:single-drafter@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2366.78 | TODO | TODO | 68.39 | TODO | TODO | 63.51 | TODO | TODO |
| 4,096 | 2262.82 | TODO | TODO | 62.34 | TODO | TODO | 65.84 | TODO | TODO |
| 8,192 | 2252.99 | TODO | TODO | 60.48 | TODO | TODO | 65.27 | TODO | TODO |
| 12,288 | 2245.64 | TODO | TODO | 62.29 | TODO | TODO | 64.03 | TODO | TODO |
| 16,384 | 2225.86 | TODO | TODO | 63.64 | TODO | TODO | 65.11 | TODO | TODO |
| 32,768 | 2158.57 | TODO | TODO | 61.64 | TODO | TODO | 65.97 | TODO | TODO |
| 65,536 | 2117.52 | TODO | TODO | 62.55 | TODO | TODO | 60.82 | TODO | TODO |
| 131,072 | 2024.02 | TODO | TODO | 58.99 | TODO | TODO | 62.60 | TODO | TODO |
| 262,144 | 1886.53 | TODO | TODO | 61.62 | TODO | TODO | 59.30 | TODO | TODO |
| 524,288 | 1664.75 | TODO | TODO | 54.48 | TODO | TODO | 47.97 | TODO | TODO |
| 1,000,000 | 1388.78 | TODO | TODO | 52.07 | TODO | TODO | 52.05 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 38.44 | TODO | TODO |
| 2 | 72.25 | TODO | TODO |
| 4 | 123.28 | TODO | TODO |
| 6 | 156.89 | TODO | TODO |
| 8 | 186.41 | TODO | TODO |
<!-- /bench -->

### Multiple users, speculative

<!-- bench:multi-drafter@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 70.79 | TODO | TODO | 66.11 | TODO | TODO |
| 2 | 114.47 | TODO | TODO | 104.22 | TODO | TODO |
| 4 | 125.04 | TODO | TODO | 124.67 | TODO | TODO |
| 6 | 155.62 | TODO | TODO | 155.24 | TODO | TODO |
| 8 | 181.29 | TODO | TODO | 180.87 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 18.04 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 56.42 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 66.27 | TODO | TODO |
<!-- /bench -->
