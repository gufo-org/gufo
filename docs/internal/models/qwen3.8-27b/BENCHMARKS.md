# Qwen27B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Gufo versus llama.cpp
`b11069`, using the same Q4_K_XL / Q8_K_XL targets and Q4_K_M DFlash2 draft.
Gufo uses its adaptive controller. HTTP, greedy, thinking off.

All Gufo rows were refreshed October 19, 2026 on `11813e51` (wave64
verification attention, rebased on main `23fd87dc`). DFlash2 completions match
the earlier October 19 rows at every depth; decode gains grow with depth.
AR pp, multi-user rates and memory match matched main controls; their changes
from September predate this revision. All llama.cpp measurements are unchanged.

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
This is a two-depth comparison; the October 19 sweep and llama.cpp data below
retain their original date.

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

The older repetitive 32K row below is a different history and completion:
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

The October 19 sweep and all llama.cpp rows remain unchanged.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar-q4 -->
| Qwen27B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 648.89 | 357.54 | +81.5% | 12.37 | 12.06 | +2.6% |
| 4,096 | 608.70 | 330.42 | +84.2% | 12.20 | 11.88 | +2.7% |
| 8,192 | 586.09 | 316.09 | +85.4% | 12.03 | 11.73 | +2.6% |
| 12,288 | 565.92 | 302.54 | +87.1% | 11.87 | 11.59 | +2.4% |
| 16,384 | 546.20 | 290.23 | +88.2% | 11.71 | 11.44 | +2.4% |
| 32,768 | 469.28 | 246.97 | +90.0% | 11.13 | 10.89 | +2.2% |
| 65,536 | 342.31 | 193.61 | +76.8% | 10.07 | 9.93 | +1.4% |
| 131,072 | 259.73 | 135.95 | +91.0% | 8.51 | 8.46 | +0.6% |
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
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q8.svg)

## Single user, DFlash2

pp is the highest measured rate per engine and depth across mixed/repetitive
text. Output-consistency controls and their dated scope are recorded in
the [quality details](QUALITY.md#meaning-of-exact).

<!-- bench:single-dflash2-q4 -->
| Qwen27B Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 579.58 | 347.51 | +66.8% | 26.91 | 23.40 | +15.0% | 64.74 | 35.86 | +80.5% |
| 4,096 | 527.39 | 316.58 | +66.6% | 27.99 | 23.03 | +21.5% | 54.04 | 34.47 | +56.8% |
| 8,192 | 502.57 | 302.47 | +66.2% | 26.44 | 21.73 | +21.7% | 63.83 | 34.73 | +83.8% |
| 12,288 | 487.00 | 289.98 | +67.9% | 24.88 | 23.05 | +7.9% | 55.72 | 34.19 | +63.0% |
| 16,384 | 471.44 | 278.53 | +69.3% | 24.80 | 21.84 | +13.6% | 52.23 | 33.75 | +54.8% |
| 32,768 | 413.41 | 239.21 | +72.8% | 19.77 | 18.88 | +4.7% | 51.20 | 31.75 | +61.3% |
| 65,536 | 339.15 | 190.92 | +77.6% | 18.61 | 18.53 | +0.4% | 31.85 | 26.33 | +21.0% |
| 131,072 | 246.56 | 133.37 | +84.9% | 15.30 | 14.58 | +4.9% | 29.93 | 22.93 | +30.5% |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-dflash2-q4.svg)

---

<!-- bench:single-dflash2-q8 -->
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
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-dflash2-q8.svg)

## Multiple users, autoregressive

Context 4096 per user, tg128. Throughput sums individual request decode rates,
excluding prefill and scheduling. One AR workload per concurrency.

<!-- bench:multi-ar-q4 -->
| Qwen27B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 12.42 | 12.20 | +1.8% |
| 2 | 23.83 | 22.58 | +5.5% |
| 4 | 44.27 | 38.94 | +13.7% |
| 6 | 61.02 | 47.45 | +28.6% |
| 8 | 74.95 | 50.14 | +49.5% |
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
tokens. Rates sum individual request decode rates. No prompt-cache hits.

<!-- bench:multi-dflash2-q4 -->
| Qwen27B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.19 | 27.15 | +37.0% | 71.55 | 37.56 | +90.5% |
| 2 | 57.20 | 40.04 | +42.9% | 105.08 | 51.65 | +103.4% |
| 4 | 74.29 | 74.43 | -0.2% | 113.45 | 93.38 | +21.5% |
| 6 | 83.30 | 77.19 | +7.9% | 117.03 | 97.52 | +20.0% |
| 8 | 91.27 | 71.71 | +27.3% | 128.42 | 113.56 | +13.1% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-dflash2-q4.svg)

---

<!-- bench:multi-dflash2-q8 -->
| Qwen27B Q8 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.04 | 17.54 | +42.8% | 51.69 | 24.09 | +114.6% |
| 2 | 44.50 | 31.64 | +40.6% | 87.02 | 41.60 | +109.2% |
| 4 | 53.02 | 43.88 | +20.8% | 107.08 | 58.92 | +81.7% |
| 6 | 58.97 | 53.14 | +11.0% | 115.36 | 72.40 | +59.3% |
| 8 | 66.63 | 60.64 | +9.9% | 123.47 | 86.25 | +43.2% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-dflash2-q8.svg)

## Loading time

C1, context capacity 262144, DFlash2. Cold target/draft files to HTTP readiness.

<!-- bench:loading -->
| Qwen27B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 6.27 | 23.33 | +272.1% |
| Q8 | 8.59 | 36.47 | +324.6% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 262144, AR. Peak memory reported by HIP. Main `23fd87dc`
gives the same peaks. Gufo now loads the vision projector by default, and HIP
counts retained RAM prompt snapshots: with `--cache-ram-bytes 1073741824`, Q4
peaks at 39.14 GiB in both rows.

<!-- bench:memory-q4 -->
| Qwen27B Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 40.20 | 36.19 | -10.0% |
| 16K prefix, pp4096 + tg128 | 50.27 | 36.62 | -27.2% |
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

## Strix Point (`gfx1150`) reference

The tables above are Strix Halo (`gfx1151`, 40 CU, LPDDR5X 256-bit). This
section records one Strix Point run for scale: Ryzen AI 9 HX 470, Radeon 890M
(`gfx1150`, 16 CU), DDR5-5600 dual channel, 128-bit bus. Same Q4_K_XL target
and Q4_K_M DFlash2 draft, greedy, thinking off: direct (not HTTP) pp2048 and
tg128 at depth 0 with `-r 1`, against llama.cpp `b11069` `llama-bench`.

<!-- bench:direct-q4@strix-point -->
| Decoding mode | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 143.17 ± 0.32 | 106.70 ± 1.19 | +34.2% | 4.41 ± 0.08 | 3.93 ± 0.00 | +12.2% |
| dflash2 | 133.11 ± 0.17 | N/A | N/A | 8.23 ± 0.04 | N/A | N/A |
<!-- /bench -->

DFlash2 gives 1.87× over autoregressive generation on this part (4.41 → 8.23
tok/s), against +2.6% for AR on Strix Halo. On a memory-bound host the draft
verifies several tokens per weight read, so speculative decoding is the
dominant lever; kernel-level tuning is not.

The absolute numbers are a hardware ceiling, not a kernel defect. A HIP
read-bandwidth probe on the same host measures 87.3 GB/s against a DDR5-5600
128-bit theoretical peak of 89.6 GB/s (97%). Token generation reads every
weight per token, so the ceiling is `bandwidth / model_size`:

| Host | Measured bandwidth | Ceiling `87.3/17.56` | Measured tg128 | Ratio to Strix Halo |
| --- | ---: | ---: | ---: | ---: |
| Strix Point `gfx1150` | 87.3 GB/s | 4.97 tok/s | 4.41 | 1.00× |
| Strix Halo `gfx1151` | ~240 GB/s | 13.67 tok/s | 12.37 | 2.80× |

The 2.80× generation gap tracks the 2.75× bandwidth gap, not the 2.5× CU gap.
Prefill is compute-bound as well, so its gap is wider (4.43×).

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
