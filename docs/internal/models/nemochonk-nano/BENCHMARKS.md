# NemoChonk-Nano-95B-A7B benchmarks

**The Gufo rows for Strix Halo are the Gorgon Halo values, copied.** They were
measured on Gorgon Halo only (Ryzen AI Max+ PRO 495, Radeon 8065S, about
188 GiB of unified memory, Linux 7.3.7, ROCm 10.1, GCC 16.2, `performance` power
profile) on December 30, 2026, with the Nix release build of main `5efa445e`
and `tools/bench/bench-model.py`. The next Strix Halo run replaces them. The
llama.cpp rows are measured on Strix Halo.

Unsloth UD-Q4_K_XL target with its MTP Q8_0 sidecar, HTTP, greedy, seed 1, one
warmed sample per point. Reference: llama.cpp `630552ef9` (ROCm), the first pin
with NemoChonk support, measured with the same workload on a Ryzen AI Max+ 395
on December 19, 2026, without a record of its power profile. Its loading,
memory and depths beyond 131,072 tokens were not measured and read `TODO`.
Positive gain favors Gufo. **TODO** means unmeasured, **N/A** not comparable.
Quality and measurement details belong in `QUALITY.md`.

The gains over llama.cpp therefore also contain the difference between the two
machines. Against the last Gufo rows measured on Strix Halo (December 24, 2026,
`722812fb`), which differ in machine and in Gufo version, the copied rows are:

- AR decode 7.6–12.1% faster and AR prefill 5.6–11.8% faster for one user, and
  AR decode 9.1–16.9% faster for several users.
- MTP decode 8.2–22.0% faster and MTP prefill 5.6–12.5% faster for one user, and
  MTP decode 11.7–16.7% faster for several users.
- Peak memory 2.6–3.1% lower.
- Loading 22.0 s instead of 12.35 s, see [loading time](#loading-time).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2994.18 | 322.42 | +828.7% | 57.20 | 28.45 | +101.1% |
| 4,096 | 2813.84 | 315.88 | +790.8% | 57.17 | 28.10 | +103.5% |
| 8,192 | 2870.48 | 311.46 | +821.6% | 57.10 | 27.83 | +105.2% |
| 12,288 | 2849.05 | 307.29 | +827.2% | 57.02 | 27.67 | +106.1% |
| 16,384 | 2755.51 | 301.80 | +813.0% | 56.90 | 27.47 | +107.1% |
| 32,768 | 2675.93 | 277.71 | +863.6% | 56.28 | 26.83 | +109.8% |
| 65,536 | 2544.50 | 238.97 | +964.8% | 55.08 | 25.77 | +113.7% |
| 131,072 | 2398.64 | 190.58 | +1158.6% | 53.19 | 24.01 | +121.5% |
| 262,144 | 2224.99 | TODO | TODO | 49.69 | TODO | TODO |
| 524,288 | 1874.48 | TODO | TODO | 43.97 | TODO | TODO |
| 1,000,000 | 1528.74 | TODO | TODO | 36.82 | TODO | TODO |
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
| 0 | 2952.76 | N/A | N/A | 95.38 | N/A | N/A | 90.68 | N/A | N/A |
| 4,096 | 2741.18 | N/A | N/A | 86.70 | N/A | N/A | 94.31 | N/A | N/A |
| 8,192 | 2725.50 | N/A | N/A | 85.95 | N/A | N/A | 88.16 | N/A | N/A |
| 12,288 | 2700.81 | N/A | N/A | 87.63 | N/A | N/A | 89.45 | N/A | N/A |
| 16,384 | 2662.55 | N/A | N/A | 87.85 | N/A | N/A | 90.10 | N/A | N/A |
| 32,768 | 2579.23 | N/A | N/A | 84.10 | N/A | N/A | 90.45 | N/A | N/A |
| 65,536 | 2489.65 | N/A | N/A | 85.43 | N/A | N/A | 84.49 | N/A | N/A |
| 131,072 | 2339.03 | N/A | N/A | 80.35 | N/A | N/A | 83.65 | N/A | N/A |
| 262,144 | 2168.45 | N/A | N/A | 82.63 | N/A | N/A | 75.05 | N/A | N/A |
| 524,288 | 1882.37 | N/A | N/A | 72.92 | N/A | N/A | 71.66 | N/A | N/A |
| 1,000,000 | 1524.28 | N/A | N/A | 67.08 | N/A | N/A | 67.99 | N/A | N/A |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 57.26 | 28.45 | +101.3% |
| 2 | 107.54 | 48.96 | +119.6% |
| 4 | 190.89 | 78.96 | +141.8% |
| 6 | 238.65 | 100.86 | +136.6% |
| 8 | 299.10 | 111.00 | +169.5% |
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
| 1 | 103.20 | N/A | N/A | 91.42 | N/A | N/A |
| 2 | 175.89 | N/A | N/A | 158.39 | N/A | N/A |
| 4 | 269.70 | N/A | N/A | 242.77 | N/A | N/A |
| 6 | 295.96 | N/A | N/A | 259.37 | N/A | N/A |
| 8 | 349.97 | N/A | N/A | 304.49 | N/A | N/A |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter.svg)

## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness. Loading
reads the 57 GB of the model and its sidecar from the drive, so it follows the
drive of the host. After this row, six more cold starts on the same host,
alternating between this build and the one behind its row of December 20
(18.04 s then), took 21.8 to 21.9 s and 21.7 to 22.1 s: the build makes no
difference. The last Strix Halo host took 12.35 s with `722812fb` (December 24,
2026).

<!-- bench:loading -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 22.02 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

AR, context capacity 133121 tokens on both servers.

<!-- bench:memory -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 57.82 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 67.69 | TODO | TODO |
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

Does adding LoRA support change stock throughput? On one Strix Halo host in
the `quiet` profile, all stock decode rates differed by less than 1% between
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

The measured values that the tables above copy: Ryzen AI Max+ PRO 495, Radeon
8065S, about 188 GiB of unified memory, December 30, 2026, `5efa445e`. They
replace the rows of December 20, 2026. llama.cpp was not run on this platform,
so its cells and the gain cells read `TODO`: a reference result can only be
recorded from a run on the same platform.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2994.18 | TODO | TODO | 57.20 | TODO | TODO |
| 4,096 | 2813.84 | TODO | TODO | 57.17 | TODO | TODO |
| 8,192 | 2870.48 | TODO | TODO | 57.10 | TODO | TODO |
| 12,288 | 2849.05 | TODO | TODO | 57.02 | TODO | TODO |
| 16,384 | 2755.51 | TODO | TODO | 56.90 | TODO | TODO |
| 32,768 | 2675.93 | TODO | TODO | 56.28 | TODO | TODO |
| 65,536 | 2544.50 | TODO | TODO | 55.08 | TODO | TODO |
| 131,072 | 2398.64 | TODO | TODO | 53.19 | TODO | TODO |
| 262,144 | 2224.99 | TODO | TODO | 49.69 | TODO | TODO |
| 524,288 | 1874.48 | TODO | TODO | 43.97 | TODO | TODO |
| 1,000,000 | 1528.74 | TODO | TODO | 36.82 | TODO | TODO |
<!-- /bench -->

### Single user, speculative

<!-- bench:single-drafter@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2952.76 | TODO | TODO | 95.38 | TODO | TODO | 90.68 | TODO | TODO |
| 4,096 | 2741.18 | TODO | TODO | 86.70 | TODO | TODO | 94.31 | TODO | TODO |
| 8,192 | 2725.50 | TODO | TODO | 85.95 | TODO | TODO | 88.16 | TODO | TODO |
| 12,288 | 2700.81 | TODO | TODO | 87.63 | TODO | TODO | 89.45 | TODO | TODO |
| 16,384 | 2662.55 | TODO | TODO | 87.85 | TODO | TODO | 90.10 | TODO | TODO |
| 32,768 | 2579.23 | TODO | TODO | 84.10 | TODO | TODO | 90.45 | TODO | TODO |
| 65,536 | 2489.65 | TODO | TODO | 85.43 | TODO | TODO | 84.49 | TODO | TODO |
| 131,072 | 2339.03 | TODO | TODO | 80.35 | TODO | TODO | 83.65 | TODO | TODO |
| 262,144 | 2168.45 | TODO | TODO | 82.63 | TODO | TODO | 75.05 | TODO | TODO |
| 524,288 | 1882.37 | TODO | TODO | 72.92 | TODO | TODO | 71.66 | TODO | TODO |
| 1,000,000 | 1524.28 | TODO | TODO | 67.08 | TODO | TODO | 67.99 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 57.26 | TODO | TODO |
| 2 | 107.54 | TODO | TODO |
| 4 | 190.89 | TODO | TODO |
| 6 | 238.65 | TODO | TODO |
| 8 | 299.10 | TODO | TODO |
<!-- /bench -->

### Multiple users, speculative

<!-- bench:multi-drafter@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 103.20 | TODO | TODO | 91.42 | TODO | TODO |
| 2 | 175.89 | TODO | TODO | 158.39 | TODO | TODO |
| 4 | 269.70 | TODO | TODO | 242.77 | TODO | TODO |
| 6 | 295.96 | TODO | TODO | 259.37 | TODO | TODO |
| 8 | 349.97 | TODO | TODO | 304.49 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 22.02 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| NemoChonk-Nano-95B-A7B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 57.82 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 67.69 | TODO | TODO |
<!-- /bench -->
