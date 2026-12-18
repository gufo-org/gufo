# Qwen27B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Gufo versus llama.cpp
`b11069`, using the same Q4_K_XL / Q8_K_XL targets and Q4_K_M DFlash2 draft.
Gufo uses its adaptive controller. HTTP, greedy, thinking off.

The Gufo Q4 rows were re-measured December 18, 2026 on `04e41f8a` (Nix
release build, Performance profile). Against the October 19 rows they replace,
AR prefill is 0.5–7.4% faster and AR decode is flat, DFlash2 repetitive
decode is 35–118% faster, and peak memory is 14% and 25% lower. The
December 18 rows ran with GCC 16.2, ROCm 10.1 and Linux 7.3.7; the October 19
Gufo rows and the llama.cpp rows ran with GCC 15.3, ROCm 7.2.3 and Linux
7.1.8. These changes and the Q4 gains over llama.cpp therefore include the
toolchain change as well as Gufo's code. The Q8 rows
keep their October 19 measurement on `11813e51` (wave64 verification
attention, rebased on main `23fd87dc`): no Q8 weights were available for the
refresh. All llama.cpp measurements are unchanged. A Gorgon Halo host's Q4
results are in [their own section](#gorgon-halo-gfx1151-radeon-8065s).

The [component-cache refresh](artifacts/component-cache-review.json) has separate
per-request short-history controls and remains under qualification. These
throughput tables retain their dates and do not qualify the new cache wiring.

Positive gain favors Gufo.
[Quality and measurement details](QUALITY.md) · [Model identities](artifacts/model-identities.json)

## October 21 focused prefill and sampling comparison

Main `0c03748a` versus `perf/qwen27b-dflash2-speed`, with the same production
CMake release preset, Nix toolchain (GCC 15.3 / ROCm 7.2.3), weights and
HTTP benchmark. Q4 target / Q4 DFlash2 draft, C1, pp2048/tg128, greedy,
thinking off; one warmed sample per cell. Context capacity is 133760.
This is a two-depth comparison; it predates the December 18 Q4 sweep below.

| Mode / workload | Cached depth | Main pp (tok/s) | Candidate pp (tok/s) | Main tg (tok/s) | Candidate tg (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 0 | 634.59 | 635.34 | 12.37 | 12.37 |
| AR | 32,768 | 452.62 | 460.92 | 11.13 | 11.13 |
| DFlash2 mixed | 0 | 585.54 | 582.53 | 26.98 | 26.91 |
| DFlash2 mixed | 32,768 | 413.72 | 422.05 | 21.75 | 21.74 |
| DFlash2 repetitive | 0 | 584.43 | 576.56 | 64.96 | 76.51 |
| DFlash2 repetitive | 32,768 | 442.15 | 450.42 | 24.02 | 53.93 |

Every completion hash and prompt/cache count matches main. Prompt lookup
skips neural drafting for verified copies: repetitive generation improves
17.8% at d0 and 124.5% at 32K. Mixed generation stays within 0.3%; prefill
changes range from −1.3% to +2.0%. AR retains the first-stage measurements;
the later changes affect speculative proposals and four-token verification.
Mixed rows retain the pre-boundary-fix measurements: those requests have no
lookup copies. Repetitive rows use the final build.
The bounded sampling selector separately takes 84–86 µs versus 125–128 µs
for the full vocabulary sort; these greedy rows do not measure that gain.

Default-sampled public workflow substitutes use the same frozen 8K archive.
Extraction produces the same 720 tokens at 68.90 → 68.95 tok/s. Generated URI
tests pass against correct code and three injected bugs at 59.48 → 62.59
tok/s (465 → 449 output tokens). A file-edit tool call produces identical
187-token contents at 55.83 → 59.84 tok/s; both builds omit the required final
newline, so that strict fixture fails and its later agent steps are unqualified.
These observations are not a complete agent benchmark.

A separate matched default-sampled copying fixture improves 70.40 → 77.15
tok/s. Two/four concurrent copies improve approximately 50.4 → 54.9 and
27.5 → 30.0 tok/s per request, with identical outputs and cache work.

The October 19 repetitive 32K row (since replaced by the December 18 sweep)
was a different history and completion:
32,733 cached / 2,023 prefilled tokens and 109/114 accepted drafts, versus
32,767 / 2,055 and 84/182 on current main. The candidate accepts 108/120
proposals on that same current history. The older 51.20 tok/s therefore
is not a matched control for current main's 24.02 tok/s.
Functional timing limitations are recorded in [QUALITY.md](QUALITY.md#october-21-prefill-and-sampling-review).

## October 21 sampled coding and prose follow-up

The five-token IQ4_XS verification change is measured against the previous
branch commit `77c82ecb`, with the same Q4 target/draft, release toolchain,
HTTP requests, seed 31 and default sampling. Thinking is off for these two
requests; each follows a one-token warm request and completes before its
1,536-token output limit. These are fresh code/prose generation, not literal
copying workloads.

| Request | Output tokens | Previous branch tg (tok/s) | Candidate tg (tok/s) |
| --- | ---: | ---: | ---: |
| Implement interval merging and its tests | 720 | 54.07 | 54.12 |
| Explain throughput and latency | 347 | 24.67 | 24.84 |

Outputs, draft counts and cache work are identical. Coding remains effectively
flat; prose improves about 0.7%. A focused coding replay measures
54.09 → 54.16 tok/s. Its earlier maximum-token-pause flag remains inconclusive;
see [quality](QUALITY.md#october-21-coding-and-prose-follow-up).
The request-bounded diagnostic profiles account for roughly 97% of wall time
in kernels. Faster cold-weight five-token FFN projections therefore translate
to a small complete-model gain, not their isolated 7–14% improvement.

Against original main `0c03748a`, the complete branch measures code generation
at 54.91 → 54.11 tok/s (817 → 720 output tokens) and prose at
21.99 → 24.81 tok/s (348 → 347 tokens). Those sampled completions differ;
they are workload observations, not the identical-output kernel comparison
above. A finished thinking/code request matches main exactly at 3,377 tokens,
47.46 → 47.53 tok/s. The interval and retry implementations pass independent
behavior checks.

The final standard pp2048/tg128 mixed controls retain main's complete output,
prompt/cache and draft counts. No full sweep was repeated:

| Cached depth | Main pp (tok/s) | Candidate pp (tok/s) | Main tg (tok/s) | Candidate tg (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 585.54 | 579.34 | 26.98 | 27.01 |
| 32,768 | 413.72 | 420.90 | 21.75 | 21.83 |

These focused controls are not re-measured; the tables below hold the
December 18 Q4 sweep, the October 19 Q8 sweep and unchanged llama.cpp rows.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar-q4 -->
| Qwen27B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 651.99 | 357.54 | +82.4% | 12.31 | 12.06 | +2.1% |
| 4,096 | 626.07 | 330.42 | +89.5% | 12.13 | 11.88 | +2.1% |
| 8,192 | 605.10 | 316.09 | +91.4% | 11.97 | 11.73 | +2.0% |
| 12,288 | 576.33 | 302.54 | +90.5% | 11.80 | 11.59 | +1.8% |
| 16,384 | 562.73 | 290.23 | +93.9% | 11.66 | 11.44 | +1.9% |
| 32,768 | 491.70 | 246.97 | +99.1% | 11.07 | 10.89 | +1.7% |
| 65,536 | 367.53 | 193.61 | +89.8% | 10.08 | 9.93 | +1.5% |
| 131,072 | 276.23 | 135.95 | +103.2% | 8.51 | 8.46 | +0.6% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q4.svg)

---

<!-- bench:single-ar-q8 -->
| Qwen27B Q8 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 479.25 | 337.08 | +42.2% | 7.19 | 7.20 | -0.1% |
| 4,096 | 463.03 | 317.96 | +45.6% | 7.14 | 7.14 | +0.0% |
| 8,192 | 451.42 | 306.22 | +47.4% | 7.08 | 7.08 | +0.0% |
| 12,288 | 426.61 | 289.19 | +47.5% | 7.01 | 7.02 | -0.1% |
| 16,384 | 407.95 | 276.91 | +47.3% | 6.95 | 6.97 | -0.3% |
| 32,768 | 363.22 | 236.32 | +53.7% | 6.76 | 6.76 | +0.0% |
| 65,536 | 293.26 | 186.67 | +57.1% | 6.37 | 6.38 | -0.2% |
| 131,072 | 228.10 | 133.34 | +71.1% | 5.72 | 5.74 | -0.3% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q8.svg)

## Single user, DFlash2

pp is the highest measured rate per engine and depth across mixed/repetitive
text. Output-consistency controls and their dated scope are recorded in
the [quality details](QUALITY.md#meaning-of-exact).

<!-- bench:single-drafter-q4 -->
| Qwen27B Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 586.03 | 347.51 | +68.6% | 26.47 | 23.40 | +13.1% | 88.16 | 35.86 | +145.8% |
| 4,096 | 563.28 | 316.58 | +77.9% | 25.25 | 23.03 | +9.6% | 84.06 | 34.47 | +143.9% |
| 8,192 | 541.69 | 302.47 | +79.1% | 24.97 | 21.73 | +14.9% | 86.31 | 34.73 | +148.5% |
| 12,288 | 521.72 | 289.98 | +79.9% | 25.26 | 23.05 | +9.6% | 85.75 | 34.19 | +150.8% |
| 16,384 | 492.72 | 278.53 | +76.9% | 25.66 | 21.84 | +17.5% | 79.18 | 33.75 | +134.6% |
| 32,768 | 436.27 | 239.21 | +82.4% | 25.26 | 18.88 | +33.8% | 81.04 | 31.75 | +155.2% |
| 65,536 | 359.88 | 190.92 | +88.5% | 24.77 | 18.53 | +33.7% | 69.50 | 26.33 | +164.0% |
| 131,072 | 262.05 | 133.37 | +96.5% | 17.48 | 14.58 | +19.9% | 63.02 | 22.93 | +174.8% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q4.svg)

---

<!-- bench:single-drafter-q8 -->
| Qwen27B Q8 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 445.02 | 333.85 | +33.3% | 16.44 | 15.00 | +9.6% | 47.69 | 23.83 | +100.1% |
| 4,096 | 407.55 | 310.23 | +31.4% | 16.71 | 16.12 | +3.7% | 41.47 | 23.59 | +75.8% |
| 8,192 | 389.48 | 292.86 | +33.0% | 16.04 | 15.27 | +5.0% | 42.61 | 23.21 | +83.6% |
| 12,288 | 380.40 | 280.40 | +35.7% | 15.50 | 13.21 | +17.3% | 41.75 | 22.10 | +88.9% |
| 16,384 | 370.43 | 269.03 | +37.7% | 14.87 | 13.83 | +7.5% | 40.92 | 22.56 | +81.4% |
| 32,768 | 332.88 | 231.89 | +43.6% | 15.17 | 14.44 | +5.1% | 37.88 | 21.16 | +79.0% |
| 65,536 | 283.99 | 185.73 | +52.9% | 12.38 | 12.62 | -1.9% | 27.70 | 19.03 | +45.6% |
| 131,072 | 216.84 | 131.80 | +64.5% | 10.06 | 11.62 | -13.4% | 26.80 | 17.23 | +55.5% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q8.svg)

## Multiple users, autoregressive

Context 4096 per user, tg128. Throughput sums individual request decode rates,
excluding prefill and scheduling. One AR workload per concurrency. These rows
predate the profile's pp2048 workload: they ran the short prompts of
`artifacts/speculative-corpus.json` cold. `bench.json` now sends the
single-user d0 prompts to prepared sessions, and the next re-measurement
replaces them.

<!-- bench:multi-ar-q4 -->
| Qwen27B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 12.35 | 12.20 | +1.2% |
| 2 | 23.74 | 22.58 | +5.1% |
| 4 | 43.88 | 38.94 | +12.7% |
| 6 | 60.61 | 47.45 | +27.7% |
| 8 | 74.01 | 50.14 | +47.6% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q4.svg)

---

<!-- bench:multi-ar-q8 -->
| Qwen27B Q8 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 7.21 | 7.24 | -0.4% |
| 2 | 14.45 | 13.71 | +5.4% |
| 4 | 27.79 | 25.32 | +9.8% |
| 6 | 39.89 | 34.64 | +15.2% |
| 8 | 51.63 | 41.57 | +24.2% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q8.svg)

## Multiple users, DFlash2

Mixed prompts and repetitive output, context 4096 per user, up to 128 output
tokens. Rates sum individual request decode rates. No prompt-cache hits. Like
the AR table, these rows come from the earlier short-prompt corpus until the
pp2048 re-measurement.

<!-- bench:multi-drafter-q4 -->
| Qwen27B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.98 | 27.15 | +39.9% | 94.45 | 37.56 | +151.5% |
| 2 | 61.30 | 40.04 | +53.1% | 109.25 | 51.65 | +111.5% |
| 4 | 74.46 | 74.43 | +0.0% | 124.87 | 93.38 | +33.7% |
| 6 | 82.19 | 77.19 | +6.5% | 140.93 | 97.52 | +44.5% |
| 8 | 91.79 | 71.71 | +28.0% | 159.10 | 113.56 | +40.1% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q4.svg)

---

<!-- bench:multi-drafter-q8 -->
| Qwen27B Q8 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.04 | 17.54 | +42.8% | 51.69 | 24.09 | +114.6% |
| 2 | 44.50 | 31.64 | +40.6% | 87.02 | 41.60 | +109.2% |
| 4 | 53.02 | 43.88 | +20.8% | 107.08 | 58.92 | +81.7% |
| 6 | 58.97 | 53.14 | +11.0% | 115.36 | 72.40 | +59.3% |
| 8 | 66.63 | 60.64 | +9.9% | 123.47 | 86.25 | +43.2% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q8.svg)

## Loading time

C1, context capacity 262144, DFlash2. Cold target/draft files to HTTP readiness.
The December 18 Q4 row evicts the files with `POSIX_FADV_DONTNEED` and checks
them with a random-read latency probe, because `mincore` cannot verify
residency on the read-only model store; the earlier rows dropped the page
cache. Part of the change from 6.27 s to 7.92 s may come from this method
rather than from the code.

<!-- bench:loading -->
| Qwen27B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 7.92 | 23.33 | +194.6% |
| Q8 | 8.59 | 36.47 | +324.6% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 262144, AR. Peak memory reported by HIP. The Q4 rows are
December 18 on `04e41f8a`. The October 19 note for the Q8 rows: main `23fd87dc`
gave the same peaks, Gufo loaded the vision projector by default and HIP
counted retained RAM prompt snapshots; with `--cache-ram-bytes 1073741824`, Q4
then peaked at 39.14 GiB in both rows.

<!-- bench:memory-q4 -->
| Qwen27B Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 34.52 | 36.19 | +4.8% |
| 16K prefix, pp4096 + tg128 | 37.52 | 36.62 | -2.4% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4.svg)

---

<!-- bench:memory-q8 -->
| Qwen27B Q8 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 53.15 | 48.60 | -8.6% |
| 16K prefix, pp4096 + tg128 | 63.22 | 49.02 | -22.5% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q8.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory. They repeat the Q4 Strix Halo
workloads above with the same Gufo build (`04e41f8a`, December 18, 2026),
Performance power profile, HTTP, greedy, thinking off. Q8 is not measured: no
Q8 weights were available, so the Q8 loading row is empty. llama.cpp was not
run on this platform, and no run is planned until its pinned reference build
is updated. Its cells and the gain cells read `TODO` because a reference
result can only be recorded from a run on this platform. The Strix Halo
llama.cpp numbers do not apply to this host.

The platform is not uniformly faster for this model. Against the December 18
Strix Halo rows, AR decode is about 1–3% slower (single user and concurrent),
AR prefill is within 1% at short depth and up to 4% faster at 131,072 tokens,
DFlash2 prefill is 1–9% faster, and peak memory is about 6–7% lower.
Single-user DFlash2 repetitive decode matches the Strix Halo rows within about
2% at every depth, so the jump over the October numbers reproduces on a second
host. Cold loading takes 8.50 s against 7.92 s, with the same
`POSIX_FADV_DONTNEED` method as the Strix Halo Q4 row. The fast model
correctness suite passed 8/8 on this host before measuring.

### Single user, autoregressive

<!-- bench:single-ar-q4@gorgon-halo -->
| Qwen27B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 658.75 | TODO | TODO | 11.95 | TODO | TODO |
| 4,096 | 631.42 | TODO | TODO | 11.79 | TODO | TODO |
| 8,192 | 605.13 | TODO | TODO | 11.63 | TODO | TODO |
| 12,288 | 581.19 | TODO | TODO | 11.48 | TODO | TODO |
| 16,384 | 557.53 | TODO | TODO | 11.35 | TODO | TODO |
| 32,768 | 489.83 | TODO | TODO | 10.82 | TODO | TODO |
| 65,536 | 374.25 | TODO | TODO | 9.89 | TODO | TODO |
| 131,072 | 286.81 | TODO | TODO | 8.44 | TODO | TODO |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter-q4@gorgon-halo -->
| Qwen27B Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 616.86 | TODO | TODO | 25.98 | TODO | TODO | 89.38 | TODO | TODO |
| 4,096 | 570.75 | TODO | TODO | 24.88 | TODO | TODO | 83.11 | TODO | TODO |
| 8,192 | 546.98 | TODO | TODO | 24.49 | TODO | TODO | 87.02 | TODO | TODO |
| 12,288 | 530.40 | TODO | TODO | 24.77 | TODO | TODO | 86.49 | TODO | TODO |
| 16,384 | 511.47 | TODO | TODO | 25.55 | TODO | TODO | 79.65 | TODO | TODO |
| 32,768 | 450.58 | TODO | TODO | 25.66 | TODO | TODO | 81.93 | TODO | TODO |
| 65,536 | 371.90 | TODO | TODO | 24.94 | TODO | TODO | 70.51 | TODO | TODO |
| 131,072 | 272.03 | TODO | TODO | 17.36 | TODO | TODO | 63.89 | TODO | TODO |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar-q4@gorgon-halo -->
| Qwen27B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 11.95 | TODO | TODO |
| 2 | 23.09 | TODO | TODO |
| 4 | 43.07 | TODO | TODO |
| 6 | 59.60 | TODO | TODO |
| 8 | 72.04 | TODO | TODO |
<!-- /bench -->

### Multiple users, DFlash2

<!-- bench:multi-drafter-q4@gorgon-halo -->
| Qwen27B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36.73 | TODO | TODO | 93.31 | TODO | TODO |
| 2 | 59.96 | TODO | TODO | 112.80 | TODO | TODO |
| 4 | 73.09 | TODO | TODO | 124.40 | TODO | TODO |
| 6 | 80.39 | TODO | TODO | 140.05 | TODO | TODO |
| 8 | 90.07 | TODO | TODO | 157.65 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| Qwen27B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 8.50 | TODO | TODO |
| Q8 | TODO | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory-q4@gorgon-halo -->
| Qwen27B Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 32.14 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 35.14 | TODO | TODO |
<!-- /bench -->

## Strix Point (`gfx1150`) reference

The tables before the Gorgon Halo section are Strix Halo (`gfx1151`, 40 CU,
LPDDR5X 256-bit). This section records one Strix Point run for scale: Ryzen AI
9 HX 470, Radeon 890M (`gfx1150`, 16 CU), DDR5-5600 dual channel, 128-bit bus.
Same Q4_K_XL target and Q4_K_M DFlash2 draft, greedy, thinking off: direct
(not HTTP) pp2048 and tg128 at depth 0 with `-r 1`, against llama.cpp `b11069`
`llama-bench`.

<!-- bench:direct-q4@strix-point -->
| Decoding mode | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 143.17 ± 0.32 | 106.70 ± 1.19 | +34.2% | 4.41 ± 0.08 | 3.93 ± 0.00 | +12.2% |
| dflash2 | 133.11 ± 0.17 | N/A | N/A | 8.23 ± 0.04 | N/A | N/A |
<!-- /bench -->

DFlash2 gives 1.87× over autoregressive generation on this part (4.41 → 8.23
tok/s), against +2.6% for AR on Strix Halo (October 19 rows). On a
memory-bound host the draft verifies several tokens per weight read, so
speculative decoding is the dominant lever; kernel-level tuning is not.

The absolute numbers are a hardware ceiling, not a kernel defect. A HIP
read-bandwidth probe on the same host measures 87.3 GB/s against a DDR5-5600
128-bit theoretical peak of 89.6 GB/s (97%). Token generation reads every
weight per token, so the ceiling is `bandwidth / model_size`:

| Host | Measured bandwidth | Ceiling `87.3/17.56` | Measured tg128 | Ratio to Strix Halo |
| --- | ---: | ---: | ---: | ---: |
| Strix Point `gfx1150` | 87.3 GB/s | 4.97 tok/s | 4.41 | 1.00× |
| Strix Halo `gfx1151` | ~240 GB/s | 13.67 tok/s | 12.37 | 2.80× |

The Strix Halo tg128 is the October 19 row; the December 18 re-measure
(12.31 tok/s) gives 2.79×. The 2.80× generation gap tracks the 2.75× bandwidth
gap, not the 2.5× CU gap. Prefill is compute-bound as well, so its gap is
wider (4.43×).

llama.cpp `llama-bench` has no speculative mode, so the DFlash2 rows have no
reference counterpart. `Q4_0` does not load: gufo does not accept Q4_0 for
`token_embd.weight`, which is an engine limitation unrelated to the GPU.

## Cache cost calibration (November 12, 2026)

Diagnostic least-squares fits of the retained single-user pp2048 depth sweeps
above, using `tools/cache/fit_cost.py`. These reuse the dated measurements;
they are not a new speed qualification. For interval `[a,b)`, seconds are
`d*(b-a) + e*(b-a)*(b+a)/200000`. Policy thresholds remain unchanged.

| Sweep | d (s/token) | e (s/token) | Maximum fit error |
| --- | ---: | ---: | ---: |
| [single-ar-q4](artifacts/cache-cost-single-ar-q4.csv) | 0.001546656847 | 0.001801318560 | 6.01% |
| [single-dflash2-q4](artifacts/cache-cost-single-dflash2-q4.csv) | 0.001803122153 | 0.001717645411 | 5.52% |

Restore estimates use the [measured 96 GB/s RAM control](../../design/cache-redesign/RFC.md#measured-constants)
and the [3.3 GB/s disk observation](../../cache.md). Both are approximate hardware
controls. Other quantizations, cold files and concurrent work can differ; inspect
the `cost_estimate` event beside actual request timings before using the estimates.

## Text LoRA factor storage (December 12, 2026)

UD-Q4_K_XL, 48 generated tokens. Registration now stores each factor tensor as F16 where it fits (see the [CLI](../../../cli.md)). One-session `gufo serve` legs of release builds of this change and its parent on gfx1151 in the balanced power profile, a 16,384-token context, `--speculative off` and the adapter registered without applying; each request selected it at scale 1e-20, so both builds emitted the same text, and decoded greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts after a short warm-up. Three rounds per adapter, each pair back to back. The rank-64 rows come from a run of only those pairs, each under one lock hold, the parent first in rounds 1 and 3. The Heretic rows come from an earlier run of all four adapters on the preceding revision of the change (storage and kernels are identical for that file), the parent first in rounds 1 and 3. The table gives the mean paired difference against the parent, ± standard error over rounds.

| Adapter | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| Heretic, rank 3 (F16 file) | −0.8 ± 0.3% / −0.3 ± 0.5% | −0.02 ± 0.03% / −0.01 ± 0.03% (parent 84.1 / 86.7 ms per token) |
| Synthetic rank 64 at all 128 sites (F16 file) | −1.0 ± 0.1% / −1.5 ± 0.7% | −1.59 ± 0.05% / −1.66 ± 0.02% (parent 95.9 / 98.9 ms per token) |

Desktop GPU use overlapped 4 of the 12 Heretic requests (all above 20 ms, at most 36 ms) and all 12 rank-64 requests (8 above 20 ms, at most 271 ms). The new build decoded faster in every rank-64 pair: by 1.47 to 1.67 ms per token in these rounds, all with desktop overlap. In the earlier run the one pair without desktop overlap saved 0.41 and 0.48 ms per token and the other pairs 1.51 to 2.26. These observations do not bound the true gain; read it as a direction.

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 48 greedy tokens with top-5 logprobs. Heretic ran at scale 1 and synthetic F16 adapters at all 128 sites ran at 1e-20. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 24 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| Heretic, rank 3 | +0.05% / +0.03% | 83.70 → 83.77 (+0.09%) | 86.41 → 86.50 (+0.11%) |
| Synthetic rank 16 | −0.02% / −0.20% | 85.62 → 83.92 (−1.99%) | 88.49 → 86.82 (−1.88%) |
| Synthetic rank 64 | +0.14% / +0.58% | 93.65 → 84.54 (−9.73%) | 96.55 → 87.08 (−9.80%) |

With slot-owned scratch, a separate 27B check repeated one pair per adapter against the parent of the split decode change under the same conditions. The base ran first for Heretic and second for rank 64. In prompt order, Heretic took 83.70 → 83.88 (+0.22%) and 86.46 → 86.54 (+0.08%) ms/token. Synthetic rank 64 took 93.60 → 84.60 (−9.62%) and 96.68 → 87.19 (−9.82%) ms/token. The returned choices including logprobs matched byte for byte, and all eight measured requests recorded 0 ms of desktop GPU time.

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 16 greedy tokens with top-5 logprobs. Heretic ran at scale 1 and synthetic F16 adapters at all 128 sites ran at 1e-20; their returned choices, logprobs included, matched byte for byte. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. All 36 measured requests recorded 0 ms of desktop GPU time. All 3,671 existing GPU function entries of the base release are byte-identical in the tiled release, which adds six tile kernels. A second dense tile build routes the same tiles with the same arithmetic: its replies to these requests (one leg per adapter) matched these byte for byte, and its per-site kernel times stayed within 0.4% (median per rank) of the first tiled build.

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| Heretic, rank 3 | 3115.06 → 3116.30 (+0.04%) | 3478.08 → 3484.86 (+0.19%) | +0.04% / +0.18% |
| Synthetic rank 16 | 3175.93 → 3119.35 (−1.78%) | 3543.35 → 3488.23 (−1.55%) | −0.00% / +0.11% |
| Synthetic rank 64 | 3498.38 → 3173.46 (−9.29%) | 3902.57 → 3502.29 (−10.26%) | −0.00% / −0.28% |

Heretic takes the unchanged kernel; its rounds ranged from −0.27% to +0.32%.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 16 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 2993.4 | 3413.1 | 83.68 / 85.01 |
| Clef (F16, ranks 239–320) at 48 attention output, FFN down and recurrent output sites | 3062.0 (+2.3%) | 3545.0 (+3.9%) | +1.18 / +2.59 |
| NVIDIA SoloSpec (PEFT F32, rank 512) at 16 attention output and 48 recurrent output sites | 3290.5 (+9.9%) | 3746.4 (+9.8%) | +5.83 / +5.90 |

Both are shape tests. Clef is probably an embedding fine-tune, so a scratch copy kept only the sites Gufo accepts. SoloSpec is a drafter adapter. Its PEFT factors were written to GGUF unchanged, except that the `lora_a` columns of `ssm_out` were permuted from grouped to tiled value-head order (16 key heads, head size 128) to match the base weight. In SoloSpec, 734 values in 127 tensors round to zero within the [storage cutoff](../../../cli.md#text-models). All 128 tensors are stored as F16 and all 64 pairs take the tile. Resident factors take 441,030,656 bytes for Clef and 738,197,504 for SoloSpec.

## Text LoRA at the mixer inputs (December 12, 2026)

Same setup as above with a UD-Q4_K_XL release build that also accepts `attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_gate`, `ssm_alpha` and `ssm_beta`. Each server registered four adapters: a file with input sites and its output-only counterpart, twice. Two legs, the second in reverse order. The table gives the mean of the two legs and the mean paired change against stock. Desktop GPU time stayed at 0 ms on every request.

| Adapter | Pairs | Resident bytes | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | | | 3016.5 | 3445.6 | (83.77 / 85.06) |
| Clef without FFN gate and up (F16, ranks 21–320) | 138 | 788,074,112 | 3235.2 (+7.3%) | 3693.4 (+7.2%) | +5.24 / +5.11 |
| Clef output sites only | 48 | 441,030,656 | 3162.3 (+4.8%) | 3566.1 (+3.5%) | +3.73 / +2.57 |
| harness-hub super-adapter without FFN gate and up (rank 96) | 128 | 402,653,184 | 3151.9 (+4.5%) | 3584.3 (+4.0%) | +3.14 / +2.91 |
| super-adapter output sites only | 80 | 311,427,072 | 3135.9 (+4.0%) | 3552.9 (+3.1%) | +1.94 / +1.94 |

| Synthetic adapter (F16, every site of the kind) | Pairs | Prefill, 1,917 tokens | Prefill, 2,120 tokens | Decode change, ms/token |
| --- | ---: | ---: | ---: | ---: |
| Stock | | 3028.1 | 3428.9 | (83.86 / 85.49) |
| Mixer inputs, rank 3 | 240 | 3121.1 (+3.1%) | 3545.4 (+3.4%) | +2.63 / +1.48 |
| Output sites, rank 3 | 128 | 3189.9 (+5.4%) | 3575.8 (+4.3%) | +2.56 / +1.01 |
| Mixer inputs, rank 64 | 240 | 3123.1 (+3.2%) | 3559.1 (+3.8%) | +3.90 / +2.54 |
| Output sites, rank 64 | 128 | 3165.0 (+4.5%) | 3589.1 (+4.7%) | +1.95 / +1.74 |

An input site adds its update to the projection buffer and keeps the projection's fused kernel, so its prefill cost is mostly the update itself. Below the FP16 route, an adapted layer's attention norm writes FP32 rows and quantizes them in a second launch. An output site splits its GEMM from the residual add, which is why the rank-3 output file costs more prefill than the rank-3 input file. On the 1,917-token prompt the two legs of some rows differ by up to 5.4 points (super-adapter input file: +7.2% and +1.8%). The 2,120-token prompt agrees within 0.4 points. All adapters kept the stock greedy text, and both legs returned identical choices, logprobs included. These are shape tests: Clef is probably an embedding fine-tune.

Heretic (output sites only, rank 3) returned byte-identical choices, including top-5 logprobs, from the release builds before and after this change, as did stock. Full logits were not compared. Each of two legs per build registered Heretic alone and sent the same requests in a fixed order. A rerun of the four legs above on a release build with the FP32 norm fix returned byte-identical replies.

## Text LoRA at FFN gate and up (December 12, 2026)

UD-Q4_K_XL release build on gfx1151, ROCm 10.1, balanced power profile. Each leg started a fresh server with one adapter registered at zero default scale or with no adapter. After an eight-token stock warm-up, each prompt ran at scale zero and scale one, with file and request order reversed on the second leg. One session, 16,384 tokens of context, speculative decoding off, prompt lookup disabled with `cache_prompt: false`, capture enabled, 16 greedy tokens, EOS ignored and top-5 logprobs. Desktop GPU time stayed at 0 ms on all requests.

The table gives two-leg means. The stock row uses a server without an adapter. Changes against stock use the paired scale-zero request in the same process. Decode numbers follow the two prompt lengths in order. Peak GTT is the absolute device counter sampled every 20 ms from launch through shutdown, including registration. The stripped files omit only FFN gate and up.

| File | Pairs | Resident bytes | Peak GTT (MiB) | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode (ms/token) | Decode change from stock (ms/token) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 0 | 21,987.2 | 2,980.8 | 3,327.2 | 82.62 / 83.33 | — |
| Clef stripped | 138 | 788,074,112 | 22,740.3 | 3,204.4 (+7.9%) | 3,671.1 (+7.1%) | 87.50 / 90.23 | +5.03 / +5.06 |
| Clef whole | 186 | 1,335,910,016 | 23,264.3 | 3,481.9 (+17.1%) | 3,977.0 (+16.0%) | 92.52 / 94.42 | +9.69 / +9.43 |
| Super-adapter stripped | 128 | 402,653,184 | 22,372.3 | 3,118.3 (+5.0%) | 3,567.9 (+4.2%) | 85.20 / 87.93 | +2.47 / +2.91 |
| Super-adapter whole | 256 | 956,301,312 | 22,900.3 | 3,531.1 (+19.2%) | 3,999.0 (+16.8%) | 89.79 / 92.03 | +7.04 / +6.95 |

Adding gate and up to Clef (F16, ranks 21–320, 24 layers with these updates) cost 277.5 / 306.0 ms of prefill (+8.7% / +8.3%), 5.02 / 4.19 ms per decode token and 524 MiB of peak GTT over the stripped file. For the harness-hub super-adapter (F16, rank 96, all 64 layers) the increases were 412.8 / 431.1 ms (+13.2% / +12.1%), 4.58 / 4.10 ms per token and 528 MiB. The two legs agreed within 0.5 percentage points on all four prefill changes. These differences include both the extra updates and the cost of splitting the projections from SwiGLU.

All adapters kept the stock greedy text on these prompts. This measures file compatibility and cost. Heretic (rank 3, outputs only) and stock returned byte-identical choices including top-5 logprobs before and after the change, with two runs per build.
