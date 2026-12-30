# Qwen27B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Gufo versus llama.cpp
`b11069`, using the same Q4_K_XL / Q8_K_XL targets and Q4_K_M DFlash2 draft.
Gufo uses its adaptive controller. HTTP, greedy, thinking off.

The Gufo Q4 rows were re-measured December 30, 2026 on main `5efa445e` with
`tools/bench/bench-model.py` (Nix release build, performance CPU governor),
one warmed sample per point, from 0 to 258,048 tokens. Against the rows of
December 24 (`33cb475f`):

- AR decode is within 0.2% for one user and 0.6% for several.
- DFlash2 decode is 2.2% slower to 4.7% faster for one user, and 1.8% slower to
  0.3% faster for several.
- DFlash2 prefill is 3.6% slower to 5.8% faster, AR prefill 6.2% slower to 3.5%
  faster. The two largest losses, 6.2% at 4,096 and 12,288 tokens,
  are single samples and no slowdown of the code: in four more runs on the same
  host, alternating between both builds with three samples per depth, the
  December 24 build reached 618–619 and 546–547 tok/s there, this build 617–638
  and 546–552.

The Gufo rows ran with GCC 16.2, ROCm 10.1 and Linux 7.3.7;
the llama.cpp rows ran with GCC 15.3, ROCm 7.2.3 and Linux 7.1.8, so the Q4
gains over llama.cpp include the toolchain change as well as Gufo's code. The Q8 rows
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
This is a two-depth comparison; it predates the December 30 Q4 sweep below.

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
December 30 Q4 sweep, the October 19 Q8 sweep and unchanged llama.cpp rows.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar-q4 -->
| Qwen27B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 656.54 | 357.54 | +83.6% | 12.30 | 12.06 | +2.0% |
| 4,096 | 615.23 | 330.42 | +86.2% | 12.13 | 11.88 | +2.1% |
| 8,192 | 575.77 | 316.09 | +82.2% | 11.96 | 11.73 | +2.0% |
| 12,288 | 548.42 | 302.54 | +81.3% | 11.79 | 11.59 | +1.7% |
| 16,384 | 529.69 | 290.23 | +82.5% | 11.65 | 11.44 | +1.8% |
| 32,768 | 464.63 | 246.97 | +88.1% | 11.07 | 10.89 | +1.7% |
| 65,536 | 381.57 | 193.61 | +97.1% | 10.05 | 9.93 | +1.2% |
| 131,072 | 274.74 | 135.95 | +102.1% | 8.53 | 8.46 | +0.8% |
| 258,048 | 171.02 | TODO | TODO | 6.46 | TODO | TODO |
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
| 0 | 601.20 | 347.51 | +73.0% | 26.16 | 23.40 | +11.8% | 92.87 | 35.86 | +159.0% |
| 4,096 | 557.43 | 316.58 | +76.1% | 25.46 | 23.03 | +10.6% | 89.06 | 34.47 | +158.4% |
| 8,192 | 524.53 | 302.47 | +73.4% | 23.82 | 21.73 | +9.6% | 87.70 | 34.73 | +152.5% |
| 12,288 | 504.48 | 289.98 | +74.0% | 23.83 | 23.05 | +3.4% | 86.64 | 34.19 | +153.4% |
| 16,384 | 488.02 | 278.53 | +75.2% | 23.19 | 21.84 | +6.2% | 85.10 | 33.75 | +152.1% |
| 32,768 | 432.37 | 239.21 | +80.7% | 23.12 | 18.88 | +22.5% | 81.44 | 31.75 | +156.5% |
| 65,536 | 357.88 | 190.92 | +87.5% | 21.22 | 18.53 | +14.5% | 69.92 | 26.33 | +165.6% |
| 131,072 | 260.75 | 133.37 | +95.5% | 19.24 | 14.58 | +32.0% | 63.41 | 22.93 | +176.5% |
| 258,048 | 164.76 | TODO | TODO | 13.72 | TODO | TODO | 41.12 | TODO | TODO |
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

Context 4096 per user, pp2048 + tg128 per user on prepared sessions.
Throughput sums individual request decode rates, excluding prefill and
scheduling. One AR workload per concurrency.

<!-- bench:multi-ar-q4 -->
| Qwen27B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 12.31 | 12.20 | +0.9% |
| 2 | 23.64 | 22.58 | +4.7% |
| 4 | 43.52 | 38.94 | +11.8% |
| 6 | 59.63 | 47.45 | +25.7% |
| 8 | 71.96 | 50.14 | +43.5% |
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

Context 4096 per user, pp2048 + up to 128 output tokens per user on prepared
sessions; mixed is prose, repetitive asks for repeated output. Rates sum
individual request decode rates. Since December 18 the Q4 mixed rows
use the pp2048 prose prompt. They are not comparable with older mixed rows, whose
nine short, distinct corpus prompts (code, JSON, reasoning) let DFlash2 accept
more drafts.

<!-- bench:multi-drafter-q4 -->
| Qwen27B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.69 | 27.15 | -1.7% | 92.74 | 37.56 | +146.9% |
| 2 | 42.71 | 40.04 | +6.7% | 106.10 | 51.65 | +105.4% |
| 4 | 51.78 | 74.43 | -30.4% | 116.28 | 93.38 | +24.5% |
| 6 | 62.04 | 77.19 | -19.6% | 116.67 | 97.52 | +19.6% |
| 8 | 73.94 | 71.71 | +3.1% | 118.73 | 113.56 | +4.6% |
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
The December 30 Q4 row (7.89 s on `5efa445e`) evicts the files with `POSIX_FADV_DONTNEED` and checks
them with a random-read latency probe, because `mincore` cannot verify
residency on the read-only model store; the earlier rows dropped the page
cache. Part of the change from the October 6.27 s may come from this method rather than from
the code.

<!-- bench:loading -->
| Qwen27B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 7.89 | 23.33 | +195.7% |
| Q8 | 8.59 | 36.47 | +324.6% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 262144, AR. Peak memory reported by HIP. The Q4 rows are
December 30 on `5efa445e`. That is 11.8–12.7% below
the December 24 rows (36.11 and 39.11 GiB), which included 3.97 GiB that were
in use on the GPU before the server started. Measured again on December 30 on
the same host, the December 24 build peaked at 32.14 and 35.14 GiB, so the code
accounts for 0.6 GiB.
The October 19 note for the Q8 rows: main `23fd87dc`
gave the same peaks, Gufo loaded the vision projector by default and HIP
counted retained RAM prompt snapshots; with `--cache-ram-bytes 1073741824`, Q4
then peaked at 39.14 GiB in both rows.

<!-- bench:memory-q4 -->
| Qwen27B Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 31.51 | 36.19 | +14.9% |
| 16K prefix, pp4096 + tg128 | 34.51 | 36.62 | +6.1% |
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
workloads above on an earlier Gufo build (`f87cc9d2`, December 18, 2026),
Performance power profile, HTTP, greedy, thinking off. Q8 is not measured: no
Q8 weights were available, so the Q8 loading row is empty. llama.cpp was not
run on this platform; its cells and the gain cells read `TODO` because a
reference result can only be recorded from a run on this platform. The Strix
Halo llama.cpp numbers do not apply to this host.

The platform is not uniformly faster for this model. Against the newer Strix
Halo rows (`5efa445e`), AR decode is 0.9–2.8% slower up to 131,072 tokens
(single user) and 1.4–2.8% slower concurrent. AR prefill is 3.3–5.0% faster,
DFlash2 prefill 2.6–4.6% faster. Single-user DFlash2 decode is within 1.6%.
Peak memory is 1.8–2.0% higher. Cold loading takes 8.43 s against
7.89 s, with the same `POSIX_FADV_DONTNEED` method. These differences include
the change of build.

### Single user, autoregressive

<!-- bench:single-ar-q4@gorgon-halo -->
| Qwen27B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 636.25 | TODO | TODO | 11.79 | TODO | TODO |
| 8,192 | 594.62 | TODO | TODO | 11.64 | TODO | TODO |
| 12,288 | 575.97 | TODO | TODO | 11.48 | TODO | TODO |
| 16,384 | 555.25 | TODO | TODO | 11.36 | TODO | TODO |
| 32,768 | 486.38 | TODO | TODO | 10.82 | TODO | TODO |
| 65,536 | 397.14 | TODO | TODO | 9.90 | TODO | TODO |
| 131,072 | 284.75 | TODO | TODO | 8.45 | TODO | TODO |
| 258,048 | 176.75 | TODO | TODO | 6.48 | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter-q4@gorgon-halo -->
| Qwen27B Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 572.08 | TODO | TODO | 25.51 | TODO | TODO | 88.89 | TODO | TODO |
| 8,192 | 542.77 | TODO | TODO | 24.20 | TODO | TODO | 88.03 | TODO | TODO |
| 12,288 | 525.43 | TODO | TODO | 23.96 | TODO | TODO | 86.92 | TODO | TODO |
| 16,384 | 507.83 | TODO | TODO | 22.94 | TODO | TODO | 85.73 | TODO | TODO |
| 32,768 | 447.74 | TODO | TODO | 22.89 | TODO | TODO | 82.33 | TODO | TODO |
| 65,536 | 369.24 | TODO | TODO | 21.03 | TODO | TODO | 70.65 | TODO | TODO |
| 131,072 | 271.23 | TODO | TODO | 19.14 | TODO | TODO | 64.07 | TODO | TODO |
| 258,048 | 170.39 | TODO | TODO | 13.78 | TODO | TODO | 41.68 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar-q4@gorgon-halo -->
| Qwen27B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 11.96 | TODO | TODO |
| 2 | 23.15 | TODO | TODO |
| 4 | 42.72 | TODO | TODO |
| 6 | 58.82 | TODO | TODO |
| 8 | 70.50 | TODO | TODO |
<!-- /bench -->

### Multiple users, DFlash2

<!-- bench:multi-drafter-q4@gorgon-halo -->
| Qwen27B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.03 | TODO | TODO | 92.87 | TODO | TODO |
| 2 | 41.60 | TODO | TODO | 105.82 | TODO | TODO |
| 4 | 50.57 | TODO | TODO | 116.94 | TODO | TODO |
| 6 | 60.82 | TODO | TODO | 114.12 | TODO | TODO |
| 8 | 72.32 | TODO | TODO | 115.58 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| Qwen27B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 8.43 | TODO | TODO |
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

UD-Q4_K_XL, 48 generated tokens. Registration now stores each factor tensor as F16 where it fits (see the [CLI](../../../cli/README.md)). One-session `gufo serve` legs of release builds of this change and its parent on gfx1151 in the balanced power profile, a 16,384-token context, `--speculative off` and the adapter registered without applying; each request selected it at scale 1e-20, so both builds emitted the same text, and decoded greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts after a short warm-up. Three rounds per adapter, each pair back to back. The rank-64 rows come from a run of only those pairs, each under one lock hold, the parent first in rounds 1 and 3. The Heretic rows come from an earlier run of all four adapters on the preceding revision of the change (storage and kernels are identical for that file), the parent first in rounds 1 and 3. The table gives the mean paired difference against the parent, ± standard error over rounds.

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

Both are shape tests. Clef is probably an embedding fine-tune, so a scratch copy kept only the sites Gufo accepts. SoloSpec is a drafter adapter. Its PEFT factors were written to GGUF unchanged, except that the `lora_a` columns of `ssm_out` were permuted from grouped to tiled value-head order (16 key heads, head size 128) to match the base weight. In SoloSpec, 734 values in 127 tensors round to zero within the [storage cutoff](../../../cli/text.md). All 128 tensors are stored as F16 and all 64 pairs take the tile. Resident factors take 441,030,656 bytes for Clef and 738,197,504 for SoloSpec.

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

## Image encoding (December 26, 2026)

Qwen3.8 27B, Flash-Next and Qwen4 35B-A3B share the encoder and differ only in
the width of its last projection. Median encoder time with the Qwen4 sidecar on
gfx1151 (`qwen_vision_bench`, synthetic images, main `980c94b92`, alternating
order):

| Image | Tokens | Main ms | New ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 256x256 | 64 | 17.1 | 7.5 | 2.3x |
| 448x448 | 196 | 52.2 | 20.4 | 2.6x |
| 640x480 | 300 | 74.9 | 29.8 | 2.5x |
| 1024x1024 | 1,024 | 392.7 | 136.2 | 2.9x |
| 1280x960 | 1,200 | 497.4 | 169.4 | 2.9x |
| 1920x1088 | 2,040 | 1,148.8 | 377.1 | 3.0x |
| 2048x2048 | 4,096 | 3,856.8 | 1,179.7 | 3.3x |
| 3200x2400 | 7,500 | 11,675.4 | 3,483.2 | 3.4x |
| 4096x4096 | 16,384 | 53,043 | 15,686 | 3.4x |

Time to the first token over HTTP, with default server settings and one request
each. Four images are 2048x1365, 640x480, 400x600 and 3000x3002 pixels:

| Model | 3200x2400 main | new | Four images main | new |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B Q4, MTP | 13.6 s | 5.6 s | 21.7 s | 8.9 s |
| Qwen4 35B-A3B Q8, MTP | 13.8 s | 5.8 s | 21.9 s | 9.2 s |
| Flash-Next Q4, MTP | 16.0 s | 8.0 s | 25.5 s | 12.6 s |
| Qwen3.8 27B Q4 | 22.8 s | 14.7 s | 36.8 s | 24.1 s |

Peak device memory of the bench process fell from 1,301 to 1,116 MiB at
640x480 and from 2,469 to 1,594 MiB at 3200x2400.
