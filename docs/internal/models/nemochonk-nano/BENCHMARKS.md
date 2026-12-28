# NemoChonk-Nano-95B-A7B benchmarks

Strix Halo (gfx1151), Unsloth UD-Q4_K_XL target with its MTP Q8_0 sidecar, greedy, seed 1.
Gorgon Halo (`gfx1151`, Radeon 8065S) results are in [their own section](#gorgon-halo-gfx1151-radeon-8065s).
Reference: llama.cpp `630552ef9` (ROCm), the first pin with NemoChonk support.
Strix Halo tables: Ryzen AI Max+ 395, Radeon 8060S, Gufo at `722812fb`
(December 24, 2026), one warmed sample per point. The llama.cpp
autoregressive cells were measured on the same machine with the same workload
on December 19, 2026, without a record of its power profile. Its loading,
memory and depths beyond 131,072 tokens were not measured and read `TODO`.
Positive gain favors Gufo. **TODO** means unmeasured, **N/A** not comparable.
Quality and measurement details belong in `QUALITY.md`.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2678.53 | 322.42 | +730.8% | 52.39 | 28.45 | +84.1% |
| 4,096 | 2581.12 | 315.88 | +717.1% | 51.97 | 28.10 | +84.9% |
| 8,192 | 2566.47 | 311.46 | +724.0% | 51.83 | 27.83 | +86.2% |
| 12,288 | 2563.72 | 307.29 | +734.3% | 51.68 | 27.67 | +86.8% |
| 16,384 | 2529.81 | 301.80 | +738.2% | 51.49 | 27.47 | +87.4% |
| 32,768 | 2449.82 | 277.71 | +782.2% | 50.93 | 26.83 | +89.8% |
| 65,536 | 2379.05 | 238.97 | +895.5% | 49.15 | 25.77 | +90.7% |
| 131,072 | 2226.71 | 190.58 | +1068.4% | 47.68 | 24.01 | +98.6% |
| 262,144 | 2034.53 | TODO | TODO | 44.80 | TODO | TODO |
| 524,288 | 1774.28 | TODO | TODO | 40.21 | TODO | TODO |
| 1,000,000 | 1439.00 | TODO | TODO | 34.22 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, speculative

One table per quantization: shared pp, separate mixed/repetitive tg and gains.
pp is the highest measured rate per engine and depth across both text types.
llama.cpp reads `N/A`: on the mixed text, its greedy MTP output differs from
its own autoregressive output at 7 of the 8 depths up to 131,072 tokens, so
its MTP speed is not compared.

<!-- bench:single-drafter -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2623.63 | N/A | N/A | 85.13 | N/A | N/A | 79.15 | N/A | N/A |
| 4,096 | 2543.74 | N/A | N/A | 78.01 | N/A | N/A | 83.79 | N/A | N/A |
| 8,192 | 2530.50 | N/A | N/A | 76.18 | N/A | N/A | 77.39 | N/A | N/A |
| 12,288 | 2513.27 | N/A | N/A | 77.84 | N/A | N/A | 79.24 | N/A | N/A |
| 16,384 | 2486.54 | N/A | N/A | 81.22 | N/A | N/A | 80.49 | N/A | N/A |
| 32,768 | 2406.97 | N/A | N/A | 75.78 | N/A | N/A | 78.65 | N/A | N/A |
| 65,536 | 2336.82 | N/A | N/A | 76.88 | N/A | N/A | 76.19 | N/A | N/A |
| 131,072 | 2194.55 | N/A | N/A | 72.91 | N/A | N/A | 73.89 | N/A | N/A |
| 262,144 | 1979.40 | N/A | N/A | 73.49 | N/A | N/A | 67.10 | N/A | N/A |
| 524,288 | 1720.16 | N/A | N/A | 66.34 | N/A | N/A | 58.73 | N/A | N/A |
| 1,000,000 | 1442.82 | N/A | N/A | 60.84 | N/A | N/A | 60.25 | N/A | N/A |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 52.47 | 28.45 | +84.4% |
| 2 | 95.90 | 48.96 | +95.9% |
| 4 | 169.48 | 78.96 | +114.6% |
| 6 | 207.73 | 100.86 | +106.0% |
| 8 | 255.95 | 111.00 | +130.6% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, speculative

Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding.
One table and figure per quantization. llama.cpp reads `N/A` for the reason
given for one user.

<!-- bench:multi-drafter -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 92.38 | N/A | N/A | 78.56 | N/A | N/A |
| 2 | 155.51 | N/A | N/A | 137.76 | N/A | N/A |
| 4 | 236.64 | N/A | N/A | 210.36 | N/A | N/A |
| 6 | 260.36 | N/A | N/A | 226.63 | N/A | N/A |
| 8 | 301.78 | N/A | N/A | 260.95 | N/A | N/A |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter.svg)

## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness.

<!-- bench:loading -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 12.35 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

AR, context capacity 133121 tokens on both servers.

<!-- bench:memory -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 59.66 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 69.53 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Images

As of December 26, 2026, Strix Halo, the BF16 projector. "Before" is Gufo
`12fc67413`. Encoding times are means of two runs of three with both versions
in turn; decoding and resizing ran in turn without GPU work, medians of 15:

| Image | Tokens | Decode and resize before | Now | Encode before | Now | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 × 5 | 2 | 0 ms | 0 ms | 20 ms | 17 ms | 1.2x |
| 224 × 224 | 72 | 1 ms | 1 ms | 55 ms | 22 ms | 2.5x |
| 448 × 336 | 204 | 4 ms | 2 ms | 122 ms | 65 ms | 1.9x |
| 640 × 480 | 432 | 8 ms | 3 ms | 249 ms | 137 ms | 1.8x |
| 1,024 × 683 | 950 | 20 ms | 6 ms | 606 ms | 356 ms | 1.7x |
| 1,024 × 1,024 | 1,406 | 32 ms | 10 ms | 965 ms | 577 ms | 1.7x |
| 1,920 × 1,080 | 1,736 | 62 ms | 18 ms | 1,288 ms | 788 ms | 1.6x |
| 4,032 × 3,024 | 2,352 | 330 ms | 112 ms | 1,899 ms | 1,193 ms | 1.6x |
| 1,540 × 1,540 | 3,080 | 68 ms | 21 ms | 2,716 ms | 1,782 ms | 1.5x |

The encoder runs at the chip's power limit: within a second the package falls
from 158 to 140 W and the clock with it. In a loop that encodes without a
break for minutes, it gets up to 6% slower; the encoder before did not.

Time to the first token over HTTP, default settings with MTP, one request at a
time, means of two servers each:

| Request | Prompt tokens | Before | Now |
| --- | ---: | ---: | ---: |
| 400 × 600 | 376 | 0.49 s | 0.39 s |
| 1,920 × 1,080 | 1,758 | 2.03 s | 1.49 s |
| 3,200 × 2,400 | 2,374 | 2.86 s | 2.07 s |
| 4,032 × 3,024 | 2,374 | 2.89 s | 2.09 s |
| 4 images | 5,967 | 4.25 s | 3.22 s |
| 8 images | 14,759 | 5.12 s | 4.34 s |
| Text only | 29 | 0.13 s | 0.13 s |

With two sessions, the longest pause of a text reply while another request's
image is encoded:

| Image | Before | Now |
| --- | ---: | ---: |
| 1,920 × 1,080 | 1.51 s | 0.29 s |
| 1,900 × 1,200 | 1.73 s | 0.22 s |
| 1,540 × 1,540 | 2.88 s | 0.19 s |

One encode of the largest image allocates 328 instead of 735 MB beside the
weights and the output. Over the requests above, the server's peak falls from
70.6 to 70.1 GiB.

## Streamed experts

As of December 26, 2026, UD-Q4_K_XL with the MTP sidecar on the Gorgon Halo host
below, from a DRAM-less NVMe drive that reads about 2 GB/s at random. Greedy,
low reasoning effort, one session, over HTTP, against `ab0b71cf6`. Both builds
give the same text. Runs alternated, with rests: the drive halves its rate for
minutes after sustained reads, and runs caught by that are left out.

On a 64 GB system the size of the cache follows from `--context`: the memory a
session's context may take is kept free, 11.3 GiB for the default 1M tokens. These
rows ran with 57 to 59 GiB of the host's memory available before loading, of
44.7 GiB of experts. Chat is three requests of 200 tokens on a new server.

| Context | Expert cache | Workload | `ab0b71cf6` (tok/s) | Now (tok/s) |
| ---: | ---: | --- | ---: | ---: |
| 1M | 34.1 GiB | Chat decode | 30.0 | 40.3 |
| 1M | 34.1 GiB | Prompt, 4,674 tokens | 584 | 669 |
| 1M | 34.1 GiB | Prompt, 8,359 tokens | 755 | 880 |
| 128K | 42 GiB | Chat decode | 33.0 | 62.3 |
| 128K | 42 GiB | Prompt, 4,674 tokens | 1,153 | 1,873 |
| 128K | 42 GiB | Prompt, 8,359 tokens | 1,439 | 1,977 |
| 128K | 43.9 GiB | Chat decode | 58.3 | 68.2 |
| 128K | 43.9 GiB | Prompt, 4,674 tokens | 2,009 | 2,284 |
| 128K | 43.9 GiB | Prompt, 8,359 tokens | 2,159 | 2,333 |

With less memory:

| Workload | Expert cache | `ab0b71cf6` (tok/s) | Now (tok/s) |
| --- | ---: | ---: | ---: |
| Chat decode, 4 requests of 256 tokens, 2 rounds | 22.8 GiB | 19.0, 19.0 | 23.2, 23.2 |
| Chat decode, first 160 tokens, requests 1 and 2 | 7.5 GiB | 5.3, 5.4 | 6.0, 5.9 |
| Prompt, 4,687 tokens | 22.8 GiB | 268 | 415 |
| Prompt, 8,372 tokens | 22.8 GiB | 328 | 591 |
| Prompt, 8,372 tokens, cache lends 3.3 GiB | 18 GiB | 269, 271 | 512, 509, 516 |
| Decode after it, 400 tokens | 18 GiB | 15.5, 15.5 | 18.2, 18.1, 18.0 |

The 18 GiB rows ran with all but 43 GiB of the host's memory held by another
process. With two sessions and a 22.8 GiB cache, an 8,372-token prompt that
arrives while a chat decodes answers after 22.1 s instead of 44.8 s.

## Text LoRA on Strix Halo (December 28, 2026)

Does adding LoRA support change stock throughput? On the same host in the
`quiet` profile, all stock decode rates differed by less than 1% between
`main` (`761e3558`) and the LoRA build (`07564bb3`) with no adapter loaded.
These are [paired build measurements](QUALITY.md#text-lora), one warmed sample
per point, not a comparison with the `performance` profile above.

Single user, MTP, mixed text, in tok/s. Both builds returned the same output
at every depth. Here pp is for mixed text alone, not the faster of two inputs.

| Cached tokens | Main pp | LoRA build pp | Main decode | LoRA build decode |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2032.86 | 2036.45 | 81.51 | 81.44 |
| 4,096 | 1968.68 | 1970.49 | 74.79 | 74.76 |
| 8,192 | 1947.98 | 1950.74 | 72.96 | 72.84 |
| 16,384 | 1921.75 | 1923.54 | 76.22 | 76.20 |
| 32,768 | 1856.81 | 1876.30 | 72.59 | 72.57 |
| 65,536 | 1747.80 | 1724.91 | 74.31 | 74.33 |
| 131,072 | 1640.04 | 1636.87 | 70.47 | 70.45 |

Multiple users, mixed text, sum of active decode rates in tok/s after
prefilling every session. **Stock** and **scale 1** use the same LoRA build,
without an adapter and with the rank-3 adapter active, respectively. The
one-user row here uses a prepared session, unlike the depth sweep.

| Users | Main AR | Stock AR | Scale 1 AR | Main MTP | Stock MTP | Scale 1 MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 51.51 | 51.25 | 41.06 | 91.85 | 91.84 | 70.87 |
| 2 | 92.32 | 92.30 | 75.82 | 153.78 | 153.61 | 124.52 |
| 4 | 157.53 | 157.95 | 134.99 | 227.57 | 227.91 | 189.79 |
| 6 | 191.79 | 192.20 | 170.08 | 239.77 | 240.52 | 210.24 |
| 8 | 233.65 | 235.58 | 209.99 | 276.76 | 277.47 | 240.66 |

The adapter changed the output and draft acceptance. At depth zero, MTP
decode changed from 81.44 to 66.74 tok/s on mixed text and from 75.67 to
83.86 tok/s on repetitive text. These rates include the effect of generating
different text. They do not isolate the cost of the LoRA kernels.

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
