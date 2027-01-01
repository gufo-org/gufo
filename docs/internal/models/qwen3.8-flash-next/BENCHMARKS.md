# Qwen3.8 Flash-Next benchmarks

Unsloth `UD-Q4_K_XL` target with incoai's Q4_K_M DFlash2 drafter or the
shared-Q8_0 MTP head; adaptive drafting. HTTP, greedy, thinking off.

The one-host Gufo rows were measured on December 30, 2026 on Strix Halo (Ryzen
AI Max+ 395, Radeon 8060S, 128 GB of unified memory, Linux 7.3.9, ROCm 10.1,
`performance` power profile) with `tools/bench/bench-model.py --all-drafters`
and the Nix release build `28444b8d`, whose code is `main` at `76e50187`. One
warmed sample per point. The rows they replace were Gorgon Halo values from
December 24, 2026 (`f1e62536`). Against those, with a different machine and a
newer Gufo, so not a speedup of the code alone:

- AR decode for one user is 1.2–9.8% faster, and AR prefill between 0.6% slower
  and 16.9% faster.
- DFlash2 and MTP decode for one user are 3.2–8.8% faster on mixed text and
  within -1.3% to +0.1% on repetitive text.
- For one to eight users starting together, AR is between 3.3% slower and 9.8%
  faster, and drafted decode between 6.2% slower and 8.1% faster.
- Cold loading takes 12.9 s instead of 23.8 s, and peak memory is 3% higher.

[Two-host](#two-hosts-over-rdma) and llama.cpp rows are measured on Strix Halo.
llama.cpp ran September 22–23, 2026 (`b11069` for AR and memory, `6fcaa16f` for
MTP and loading), on the earlier `38bb39ee` revision of the same quantization;
Gufo ran `d9620119`. Both ran on Strix Halo, with different compilers, ROCm and
Linux versions. Positive gain favors Gufo. For loading, Gufo starts with DFlash2 and
llama.cpp with MTP.
[Quality and measurement details](QUALITY.md#benchmark-method) · [Model identities](artifacts/model-identities.json)

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.
Context capacities differ between engines; see the measurement details.

<!-- bench:single-ar -->
| Flash-Next Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 489.59 | TODO | TODO | 22.20 | TODO |
| 4,096 | 1881.53 | 455.24 | +313.3% | 36.89 | 21.21 | +73.9% |
| 8,192 | 1889.20 | 428.85 | +340.5% | 37.64 | 20.40 | +84.5% |
| 12,288 | 1890.76 | 400.21 | +372.4% | 35.14 | 19.64 | +78.9% |
| 16,384 | 1892.26 | 375.89 | +403.4% | 37.58 | 18.95 | +98.3% |
| 32,768 | 1845.64 | 301.31 | +512.5% | 36.39 | 16.54 | +120.0% |
| 65,536 | 1767.75 | 221.94 | +696.5% | 37.20 | 11.62 | +220.1% |
| 131,072 | 1730.50 | 144.78 | +1095.3% | 36.70 | 7.98 | +359.9% |
| 258,048 | 1682.82 | TODO | TODO | 35.36 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

DFlash2 is the drafter `gufo serve` runs by default, so these are the
comparable drafter tables. llama.cpp has no DFlash2 run.

<!-- bench:single-drafter -->
| Flash-Next Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1933.50 | TODO | TODO | 55.66 | TODO | TODO | 152.61 | TODO | TODO |
| 8,192 | 1928.60 | TODO | TODO | 58.72 | TODO | TODO | 174.07 | TODO | TODO |
| 12,288 | 1927.96 | TODO | TODO | 61.47 | TODO | TODO | 162.10 | TODO | TODO |
| 16,384 | 1913.89 | TODO | TODO | 53.73 | TODO | TODO | 171.62 | TODO | TODO |
| 32,768 | 1861.84 | TODO | TODO | 51.58 | TODO | TODO | 174.31 | TODO | TODO |
| 65,536 | 1805.98 | TODO | TODO | 56.12 | TODO | TODO | 163.59 | TODO | TODO |
| 131,072 | 1779.93 | TODO | TODO | 54.15 | TODO | TODO | 173.10 | TODO | TODO |
| 258,048 | 1613.83 | TODO | TODO | 61.23 | TODO | TODO | 157.44 | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter.svg)

## Single user, MTP

MTP is optional (`--speculative mtp`); its tables stay outside the category
comparison. pp is the highest measured rate per engine and depth across
mixed/repetitive text, including Gufo predictor catch-up.

<!-- bench:single-drafter-mtp -->
| Flash-Next Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 468.76 | TODO | TODO | 31.73 | TODO | TODO | 48.12 | TODO |
| 4,096 | 1892.15 | 423.79 | +346.5% | 54.43 | 34.48 | +57.9% | 167.32 | 45.71 | +266.0% |
| 8,192 | 1904.90 | 394.98 | +382.3% | 58.86 | 32.20 | +82.8% | 174.04 | 44.31 | +292.8% |
| 12,288 | 1889.88 | 365.91 | +416.5% | 59.69 | 32.32 | +84.7% | 172.19 | 43.53 | +295.6% |
| 16,384 | 1890.73 | 341.98 | +452.9% | 60.22 | 32.07 | +87.8% | 166.84 | 43.66 | +282.1% |
| 32,768 | 1833.51 | 277.61 | +560.5% | 55.28 | 25.41 | +117.6% | 171.71 | 39.28 | +337.1% |
| 65,536 | 1770.11 | 208.04 | +750.9% | 55.09 | 19.65 | +180.4% | 166.51 | 27.75 | +500.0% |
| 131,072 | 1698.09 | 135.42 | +1153.9% | 52.29 | 14.63 | +257.4% | 167.53 | 20.96 | +699.3% |
| 258,048 | 1595.72 | TODO | TODO | 57.53 | TODO | TODO | 155.88 | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
All sessions prefilled before timed decoding; throughput sums individual rates.
llama.cpp re-evaluates its four-token checkpoint tail.

<!-- bench:multi-ar -->
| Flash-Next Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 37.59 | 22.34 | +68.3% |
| 2 | 64.12 | 37.08 | +72.9% |
| 4 | 106.13 | 54.82 | +93.6% |
| 6 | 141.98 | 65.34 | +117.3% |
| 8 | 159.26 | 68.79 | +131.5% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DFlash2

<!-- bench:multi-drafter -->
| Flash-Next Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50.86 | TODO | TODO | 171.92 | TODO | TODO |
| 2 | 87.52 | TODO | TODO | 206.29 | TODO | TODO |
| 4 | 132.76 | TODO | TODO | 277.87 | TODO | TODO |
| 6 | 158.47 | TODO | TODO | 294.90 | TODO | TODO |
| 8 | 177.91 | TODO | TODO | 306.95 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter.svg)

## Multiple users, MTP

Same pp2048 mixed/repetitive prompts as single-user d0, tg128, context 4096
per user. All sessions prefilled before timed decoding; rates sum individual
request decode rates. C1 cross-checks the single-user table.

<!-- bench:multi-drafter-mtp -->
| Flash-Next Q4 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.80 | 31.77 | +66.2% | 182.96 | 46.93 | +289.9% |
| 2 | 88.45 | 42.79 | +106.7% | 204.71 | 52.57 | +289.4% |
| 4 | 135.72 | 48.78 | +178.2% | 271.15 | 48.23 | +462.2% |
| 6 | 166.97 | 52.59 | +217.5% | 291.44 | 48.51 | +500.8% |
| 8 | 188.14 | 61.92 | +203.8% | 305.43 | 58.13 | +425.4% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter-mtp.svg)

## Two hosts over RDMA

A TP=2 pair runs the model on two Strix Halo hosts: each holds half of every
split weight block, and they sum their partial results over RDMA after each
mixer and MoE block ([setup](../../server.md#tp2-across-two-hosts)). The
workloads are those of the one-host tables; "Gufo" is the same build on one
host, and gain is the pair over it. With twice the memory, a single user also
reaches depths one host cannot hold (context 262,144).

Measured on December 16, 2026: a release build of `e8a2407b` on two Strix
Halo hosts (Ryzen AI MAX+ 395, 128 GB) linked by two USB4 cables at Gen3
through thunderbolt-ibverbs; the one-host column is the same build on rank 0's
host. The pair prefills 14–27% faster than one host: each rank runs one host's
prefill kernels on its half, and a prompt pass runs as two batches whose
exchanges overlap the other batch's compute. Decode gains 15–26% in AR and
12–42% with MTP, including a single user on repetitive text, where the ranks
agree on the copy verification width. Every MTP completion matched the same
topology's AR control. A TP=2 pair refuses a DFlash2 drafter.

### Single user, autoregressive

<!-- bench:single-ar-tp2 -->
| Flash-Next Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain | Gufo tg (tok/s) | Gufo RDMA tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1681.19 | 1921.88 | +14.3% | 31.30 | 35.89 | +14.7% |
| 4,096 | 1572.01 | 1848.59 | +17.6% | 31.19 | 36.67 | +17.6% |
| 32,768 | 1514.42 | 1822.61 | +20.4% | 31.25 | 36.59 | +17.1% |
| 65,536 | 1475.96 | 1803.41 | +22.2% | 31.08 | 37.25 | +19.9% |
| 131,072 | 1502.07 | 1817.72 | +21.0% | 30.83 | 36.28 | +17.7% |
| 258,048 | — | 1659.22 | — | — | 36.48 | — |
<!-- /bench -->

![Single user, autoregressive, one host and RDMA](artifacts/charts/single-ar-tp2.svg)

### Single user, MTP

<!-- bench:single-drafter-mtp-tp2 -->
| Flash-Next Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | Gufo RDMA tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | Gufo RDMA tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1778.02 | 2034.61 | +14.4% | 44.50 | 60.92 | +36.9% | 163.88 | 224.06 | +36.7% |
| 4,096 | 1558.26 | 1879.22 | +20.6% | 49.06 | 57.72 | +17.7% | 163.16 | 213.61 | +30.9% |
| 32,768 | 1475.13 | 1812.13 | +22.8% | 45.54 | 60.45 | +32.7% | 148.39 | 197.56 | +33.1% |
| 65,536 | 1432.78 | 1822.79 | +27.2% | 50.69 | 56.70 | +11.9% | 145.98 | 183.02 | +25.4% |
| 131,072 | 1454.60 | 1774.86 | +22.0% | 53.56 | 62.21 | +16.2% | 150.69 | 194.62 | +29.2% |
| 258,048 | — | 1642.23 | — | — | 58.26 | — | — | 176.44 | — |
<!-- /bench -->

![Single user, MTP, one host and RDMA](artifacts/charts/single-drafter-mtp-tp2.svg)

### Multiple users, autoregressive

<!-- bench:multi-ar-tp2 -->
| Flash-Next Q4 AR<br>Users | Gufo AR (tok/s) | Gufo RDMA AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 31.21 | 37.91 | +21.5% |
| 2 | 57.59 | 68.54 | +19.0% |
| 4 | 98.12 | 118.38 | +20.6% |
| 6 | 122.94 | 149.26 | +21.4% |
| 8 | 139.41 | 175.87 | +26.2% |
<!-- /bench -->

![Multiple users, autoregressive, one host and RDMA](artifacts/charts/multi-ar-tp2.svg)

### Multiple users, MTP

<!-- bench:multi-drafter-mtp-tp2 -->
| Flash-Next Q4 MTP<br>Users | Gufo mixed (tok/s) | Gufo RDMA mixed (tok/s) | Gain | Gufo repetitive (tok/s) | Gufo RDMA repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 44.78 | 63.67 | +42.2% | 176.53 | 234.37 | +32.8% |
| 2 | 78.64 | 98.28 | +25.0% | 187.04 | 235.14 | +25.7% |
| 4 | 123.83 | 146.86 | +18.6% | 244.76 | 304.57 | +24.4% |
| 6 | 145.48 | 182.66 | +25.6% | 258.39 | 328.45 | +27.1% |
| 8 | 166.86 | 206.73 | +23.9% | 264.50 | 343.12 | +29.7% |
<!-- /bench -->

![Multiple users, MTP, one host and RDMA](artifacts/charts/multi-drafter-mtp-tp2.svg)

## DFlash2 against MTP (December 1, 2026)

HTTP decode, gfx1151, UD-Q4_K_XL target; DFlash2 is incoai's Q4_K_M drafter,
MTP the shared Q8_0 head on main `9ed257a7`. One matched run per cell. Eight chat prompts (code, prose,
Italian, JSON, C++, math, rewrite, reasoning; thinking on), geometric mean of
per-request decode tok/s; concurrent rows are the aggregate of each wave
(`--sessions 8 --context 65536`: MTP does not fit eight 262,144-token
sessions). Greedy outputs are identical across AR, MTP and DFlash2 in every
cell.

| Workload | AR | MTP | DFlash2 | DFlash2 vs MTP |
| --- | ---: | ---: | ---: | ---: |
| C1 greedy, 400 tokens | 31.9 | 63.11 | 66.55 | +5.4% |
| C1 sampled (default), seeds 100 / 200 / 300 / 400 | | 56.7 / 57.9 / 55.4 / 58.7 | 61.9 / 67.2 / 61.2 / 64.3 | +11.3% (geomean) |
| C4 greedy, 300 tokens (two waves) | | 75.5 / 82.4 | 86.6 / 87.3 | +10.1% |
| C4 sampled, seed 9 (two waves) | | 66.6 / 70.4 | 88.6 / 76.3 | +20.3% |
| C8 greedy, 300 tokens | 81.9 | 90.3 | 102.7 | +13.8% |
| C8 sampled, seed 9 | | 81.7 | 99.9 | +22.2% |
| C1 greedy, 8K shared context | | 62.85 | 65.24 | +3.8% |
| C1 greedy, 30K shared context | | 62.21 | 62.47 | +0.4% |
| C4 greedy, 30K (aggregate / per-request geomean) | | 83.1 / 24.3 | 86.0 / 28.0 | +3.5% / +15.2% |
| 4 interleaved 3-turn chats, turn 1 / 2 / 3 | | 58.5 / 52.4 / 55.4 | 60.7 / 54.2 / 53.2 | +3.7% / +3.5% / −4.0% |
| Copy prompts after 3K tokens of code (copy / code / edit, thinking on) | | 78.8 / 65.3 / 69.8 | 76.5 / 67.4 / 72.7 | +1.4% |
| Verbatim copies, thinking off (raw / renamed), 800 tokens | | 194.5 / 164.4 | 186.6 / 156.9 | −4.3% |

A verbatim copy of text more than 2,048 tokens back starts with a few
cycles the drafter cannot predict (it sees the last 2,048 positions) until
the prompt lookup's 12-token match takes over; MTP's head predicts them.
Once a request's copies mostly fail, a new copy source must match 24
tokens before it replaces the drafter's proposal (thinking-heavy copy
prompts +5.5%). Sampled outputs differ between modes (the same distribution, different
draws), so sampled cells compare different texts of the same prompts; a
single seed moves by up to ±7%.

A C1 greedy cycle spends 93% of its time in verification (37.0 / 41.7 /
45.9 / 50.0 / 53.5 / 58.3 / 63.0 ms for 2..8 rows), 2.2 ms proposing seven
tokens (drafter layers 1.4 ms, the draft-vocabulary Q2_K shortlist 0.4 ms,
the rest small kernels), 0.24 ms injecting the kept rows and about 0.2 ms in
host gaps; MTP pays about 4.8 ms per proposal. At 30K tokens verification
costs only about 1 ms more. Eight sessions share a 5.6 ms draft pass (3.3%
of their cycle), and a verification of n sessions costs 31.6 (1) .. 95.5
(8) ms plus about 4.2 ms per further row. Read at full DRAM bandwidth the
drafter's 377 MB per cycle would take 1.6 ms: at most 2% is left in the
drafter. Where MTP leads (follow-up turns that rework earlier answers), its
full-context head accepts more of its drafts (for example 69% against 51%
in the third turn of the JSON chat).

### Round 4 (December 1, 2026)

Same harness, prompts and settings, against the build of the table above
(`41683779`). Block verification decides each sampled block jointly (+1.6
points of kept drafts); batched decode passes chain their recurrent state
instead of storing it (and its first-row snapshot) every pass; ungated
batched projections take one matrix launch per 32 rows. Greedy outputs are
byte-identical in every greedy cell.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| C1 greedy | 66.54 | 66.60 | flat |
| C1 sampled, seeds 100 / 200 / 300 / 400 | 62.0 / 67.2 / 61.2 / 64.2 | 64.4 / 65.4 / 63.7 / 68.6 | +3.0% (geomean) |
| C2 greedy (sum of four waves) | 298.3 | 305.8 | +2.5% |
| C2 sampled, seed 9 (sum of four waves) | 295.1 | 291.4 | −1.2% |
| C4 sampled, seed 9 (two waves) | 85.1 / 76.3 | 93.2 / 87.5 | +11.9% |
| C8 greedy | 103.3 | 107.4 | +4.0% |
| MTP C8 greedy | 89.8 | 95.9 | +6.7% |

The sampled concurrent cells compare different draws of the same prompts. At
C8 a pass of 23.8 rows takes 147 ms: routed experts 95 ms (at the
distinct-expert byte floor), dense projections and head 40 ms (about twice
their byte floor at 24 rows; at 1-8 rows the vector kernels are at it),
recurrent layers 8.6 ms and attention 3.4 ms.

Width-policy replays of full-width traces (every draft verified) put the
calibrated policy within 1% of the best fixed gate and 16% below a perfect
predictor; faster-forgetting calibrations, per-position calibration and cost
scaling were all within ±0.5%. Proposal temperatures 0.5x and 0.7x the
request's lowered sampled acceptance from 62% to 53-57%; 1.25x and 1.5x
did not raise it. Restoring the cached drafter window gained
3–4% on interleaved chats' later turns and nothing measurable on single
deep prompts. Capturing the drafter's proposal as a HIP graph did not change
C1 speed (65.57 against 65.55): the GPU is not launch bound there.

## Short repeated cycles (December 3, 2026)

Raw `/v1/completions`, greedy, `ignore_eos`, 256 tokens: `buffer = [` +
`"0, "` × 300 continues with `0, 0, ...` and `seq = [` + `"1, 2, "` × 200
with `1, 2, ...`. The newest, longest match of a short cycle is one period
back, and copies stopped at the end of the committed history: one period a
cycle, too short for the copy-first gate (3 tokens) or a wide copy. A greedy
copy now continues past the history from the chain and its own proposals
(the repetition's period); sampled copies stay within the prompt. Decode
tok/s (second run, cached prompt), main → change:

| Prompt | MTP cycles | MTP | DFlash2 cycles | DFlash2 |
| --- | --- | --- | --- | --- |
| `0, ` cycle | 83 → 10 | 66.8 → 208.2 | 32 → 10 | 122.3 → 208.9 |
| `1, 2, ` cycle | 43 → 10 | 103.8 → 205.6 | 42 → 10 | 105.0 → 206.2 |

With MTP and 8 sessions (`--context 16384`), 512 tokens per user of the two
cycles and `'abab...`, aggregate tok/s went from 66.2 / 91.7 / 136.3 to
220.8 / 211.2 / 247.9 at C1 / C4 / C8. Outputs are identical in every cell.
Code continuation, a 584-space prompt, a dash line, a counted colour list
and three chat prompts (code, verbatim copy, table) keep the same cycles,
outputs and timings in both modes; `tests/functional/prompt_lookup.py`
passes with MTP and DFlash2.

## Decode with a screened head (December 22, 2026)

`main` `e355a35d8` against the screened head, weight prefetch and draft
survival changes ([experiments](EXPERIMENTS.md#screened-head-weight-prefetch-and-draft-survival-december-22-2026)),
UD-Q4_K_XL, release builds, gfx1151, one user.

Served at the default settings (decode tok/s; greedy is the geometric mean of
seven requests, with the same text in both builds; default sampling pools ten
kinds of request, thinking on and off, without a seed):

| Drafter | Greedy, main | Greedy | Change | Default sampling, main | Default sampling | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 31.84 | 33.91 | +6.5% | 32.08 | 34.17 | +6.5% |
| DFlash2 | 78.50 | 81.14 | +3.4% | 69.06 | 73.23 | +6.0% |
| MTP | 74.47 | 76.44 | +2.6% | 65.39 | 71.51 | +9.3% |

Without a drafter the default-sampling column is one 200-token request (the
same text in both builds). The MTP default-sampling run compared `29f0ddc4c`
with the revision before the DFlash2 width change, which MTP does not use.

`gufo bench -p 2048 -n 96 -r 2 --speculative off`, means of two alternating
runs:

| Depth | main pp2048 | pp2048 | main tg96 | tg96 | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,958 | 1,955 | 32.01 | 34.08 | +6.5% |
| 8,192 | 1,848 | 1,843 | 31.42 | 33.46 | +6.5% |
| 32,768 | 1,785 | 1,773 | 31.31 | 33.34 | +6.5% |

GPU memory after a long prompt: 88.85 → 88.84 GiB without a drafter, 90.60 →
90.60 with DFlash2; peak host memory is unchanged at 1.47–1.48 GiB.

## Decode at depth with the two-bit head sketch (December 23, 2026)

`main` `e355a35d8` against the [head sketch and sampled
copies](EXPERIMENTS.md#two-bit-head-sketch-and-sampled-copies-december-23-2026)
on top of the changes above, UD-Q4_K_XL, release builds, gfx1151, one user,
`gufo serve` at its default settings. After a long prompt, a greedy request
explains how a refrigerator works (400 tokens, decode tok/s). Every greedy text is the
same in both builds.

| Prompt tokens | AR, main | AR | DFlash2, main | DFlash2 | MTP, main | MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,517 | 31.39 | 34.35 (+9.4%) | 63.21 | 66.64 (+5.4%) | 60.05 | 63.84 (+6.3%) |
| 35,567 | 31.34 | 34.26 (+9.3%) | 59.47 | 65.10 (+9.5%) | 53.57 | 60.48 (+12.9%) |
| 111,048 | 31.05 | 33.92 (+9.3%) | 61.01 | 64.86 (+6.3%) | 57.96 | 60.94 (+5.2%) |
| 297,240, YaRN | 30.35 | 33.09 (+9.0%) | 58.59 | 60.98 (+4.1%) | 53.34 | 56.91 (+6.7%) |

The last row runs with `--enable-yarn --context 409600`. Prefill takes the same
time in both builds. A request that then rewrites 60 lines of code at the
default sampling with DFlash2 now copies like a greedy one: 109.91 → 198.66,
159.60 → 197.33 and 108.29 → 195.51 tok/s in the first three rows (one request
each).

Four users share a queue of 48 requests with DFlash2 (average of two alternating
rounds, total tok/s): 103.6 → 110.3 at the default sampling (+6.5%) and 112.4 →
113.4 greedy (+0.9%).

## Routed text LoRA (January 1, 2027)

On gfx1151 in the balanced power profile with UD-Q4_K_XL, release builds of
`main` (`01cc695c`) and the routed `ffn_down_exps` change served the same
greedy requests over HTTP (`gufo serve llm --sessions 1 --context 16384`, no
prompt cache, top-5 logprobs, 128 tokens; 32 for the 4,096-token prompt).
Three rounds in rotated order, a fresh server per leg. Without an adapter, all
replies and logprobs matched `main` byte for byte in AR, MTP and DFlash2, and
no request differed by more than 1.7%.

The adapter is the rank-1 hierophant file from
[quality](QUALITY.md#routed-expert-text-lora-january-1-2027) with 72 dense and
36 routed sites. The table compares it with stock requests on the same server,
at scale 1e-20, which runs every update and leaves the text unchanged. Cells
are prefill, then decode time per token.

| Prompt tokens | AR | MTP | DFlash2 |
| ---: | ---: | ---: | ---: |
| 512 | +4.3%, +9.7% | +4.6%, +3.5% | +4.3%, +2.0% |
| 2,048 | +7.7%, +9.4% | +7.9%, +1.7% | +7.4%, +1.0% |
| 2,120 | +7.6%, +9.4% | +7.4%, +2.6% | +7.5%, +1.4% |
| 4,096 | +8.4%, +8.6% | +8.5%, +1.8% | +8.6%, +2.1% |

A copy without the routed pairs, which `main` also accepts, separates the two
parts in AR: the routed sites add about 6% to prefill and 0.2 ms/token to
decode. The other 2.6 ms/token is the dense sites' cost, the same on `main`.

## Loading time

C1, context capacity 262144. Cold target/drafter files to HTTP readiness
with DFlash2; the files are evicted with `POSIX_FADV_DONTNEED` first.

<!-- bench:loading -->
| Flash-Next Q4<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 12.94 | 117.83 | +810.6% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 133121, AR. Peak memory reported by HIP.

<!-- bench:memory -->
| Flash-Next Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 88.41 | 84.84 | -4.0% |
| 16K prefix, pp4096 + tg128 | 93.77 | 85.31 | -9.0% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

**These rows are the Strix Halo values above, copied, not measured on Gorgon
Halo.** The next Gorgon Halo run replaces them. The last build measured on both
platforms (`f87cc9d2`, December 18, 2026) differed on Strix Halo as follows:

- cold loading took 18.3 s instead of 26.2 s, and peak memory was 4–5% higher;
- AR prefill was 3–9% faster up to 32,768 tokens and within 2.3% deeper;
- AR decode was 1–2.5% slower, and DFlash2 prefill was within 5.3% either way.

llama.cpp was not run on this platform; its cells and the gain cells read
`TODO`.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| Flash-Next Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1881.53 | TODO | TODO | 36.89 | TODO | TODO |
| 8,192 | 1889.20 | TODO | TODO | 37.64 | TODO | TODO |
| 12,288 | 1890.76 | TODO | TODO | 35.14 | TODO | TODO |
| 16,384 | 1892.26 | TODO | TODO | 37.58 | TODO | TODO |
| 32,768 | 1845.64 | TODO | TODO | 36.39 | TODO | TODO |
| 65,536 | 1767.75 | TODO | TODO | 37.20 | TODO | TODO |
| 131,072 | 1730.50 | TODO | TODO | 36.70 | TODO | TODO |
| 258,048 | 1682.82 | TODO | TODO | 35.36 | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter@gorgon-halo -->
| Flash-Next Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1933.50 | TODO | TODO | 55.66 | TODO | TODO | 152.61 | TODO | TODO |
| 8,192 | 1928.60 | TODO | TODO | 58.72 | TODO | TODO | 174.07 | TODO | TODO |
| 12,288 | 1927.96 | TODO | TODO | 61.47 | TODO | TODO | 162.10 | TODO | TODO |
| 16,384 | 1913.89 | TODO | TODO | 53.73 | TODO | TODO | 171.62 | TODO | TODO |
| 32,768 | 1861.84 | TODO | TODO | 51.58 | TODO | TODO | 174.31 | TODO | TODO |
| 65,536 | 1805.98 | TODO | TODO | 56.12 | TODO | TODO | 163.59 | TODO | TODO |
| 131,072 | 1779.93 | TODO | TODO | 54.15 | TODO | TODO | 173.10 | TODO | TODO |
| 258,048 | 1613.83 | TODO | TODO | 61.23 | TODO | TODO | 157.44 | TODO | TODO |
<!-- /bench -->

### Single user, MTP

<!-- bench:single-drafter-mtp@gorgon-halo -->
| Flash-Next Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1892.15 | TODO | TODO | 54.43 | TODO | TODO | 167.32 | TODO | TODO |
| 8,192 | 1904.90 | TODO | TODO | 58.86 | TODO | TODO | 174.04 | TODO | TODO |
| 12,288 | 1889.88 | TODO | TODO | 59.69 | TODO | TODO | 172.19 | TODO | TODO |
| 16,384 | 1890.73 | TODO | TODO | 60.22 | TODO | TODO | 166.84 | TODO | TODO |
| 32,768 | 1833.51 | TODO | TODO | 55.28 | TODO | TODO | 171.71 | TODO | TODO |
| 65,536 | 1770.11 | TODO | TODO | 55.09 | TODO | TODO | 166.51 | TODO | TODO |
| 131,072 | 1698.09 | TODO | TODO | 52.29 | TODO | TODO | 167.53 | TODO | TODO |
| 258,048 | 1595.72 | TODO | TODO | 57.53 | TODO | TODO | 155.88 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| Flash-Next Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 37.59 | TODO | TODO |
| 2 | 64.12 | TODO | TODO |
| 4 | 106.13 | TODO | TODO |
| 6 | 141.98 | TODO | TODO |
| 8 | 159.26 | TODO | TODO |
<!-- /bench -->

### Multiple users, DFlash2

<!-- bench:multi-drafter@gorgon-halo -->
| Flash-Next Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50.86 | TODO | TODO | 171.92 | TODO | TODO |
| 2 | 87.52 | TODO | TODO | 206.29 | TODO | TODO |
| 4 | 132.76 | TODO | TODO | 277.87 | TODO | TODO |
| 6 | 158.47 | TODO | TODO | 294.90 | TODO | TODO |
| 8 | 177.91 | TODO | TODO | 306.95 | TODO | TODO |
<!-- /bench -->

### Multiple users, MTP

<!-- bench:multi-drafter-mtp@gorgon-halo -->
| Flash-Next Q4 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.80 | TODO | TODO | 182.96 | TODO | TODO |
| 2 | 88.45 | TODO | TODO | 204.71 | TODO | TODO |
| 4 | 135.72 | TODO | TODO | 271.15 | TODO | TODO |
| 6 | 166.97 | TODO | TODO | 291.44 | TODO | TODO |
| 8 | 188.14 | TODO | TODO | 305.43 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| Flash-Next Q4<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 12.94 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| Flash-Next Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 88.41 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 93.77 | TODO | TODO |
<!-- /bench -->

## Cache cost calibration (November 12, 2026)

Diagnostic least-squares fits of the October 18, 2026 single-user pp2048 depth
sweeps (`fec4759d`), using `tools/cache/fit_cost.py`. These reuse the dated measurements;
they are not a new speed qualification. For interval `[a,b)`, seconds are
`d*(b-a) + e*(b-a)*(b+a)/200000`. Policy thresholds remain unchanged.

| Sweep | d (s/token) | e (s/token) | Maximum fit error |
| --- | ---: | ---: | ---: |
| [single-ar](artifacts/cache-cost-single-ar.csv) | 0.000573457239 | 0.000058015348 | 3.39% |
| [single-mtp](artifacts/cache-cost-single-mtp.csv) | 0.000591766466 | 0.000067029640 | 2.79% |

Restore estimates use the [measured 96 GB/s RAM control](../../design/cache-redesign/RFC.md#measured-constants)
and the [3.3 GB/s disk observation](../../cache.md). Both are approximate hardware
controls. Other quantizations, cold files and concurrent work can differ; inspect
the `cost_estimate` event beside actual request timings before using the estimates.

## Text LoRA overhead (December 11, 2026)

UD-Q4_K_XL on gfx1151 in the balanced power profile, `gufo serve` with one session, a 16,384-token context and the RAM cache off for these requests (`cache_prompt: false`). Main `7172d597` served stock requests. This branch, rebased onto it, served the same requests with the HUIHUI-V2 adapter registered and selected at scale 1e-20, which leaves every token ID and logprob byte-identical to main and so isolates the adapter's cost. Each server first answered a short stock request, which captures a decode graph, then decoded 128 greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts, twice each. Main and branch servers alternated over six rounds per mode, in an order rotated each round, and no request overlapped desktop GPU use. The table gives the mean paired difference against main at the same request position, over both positions of each prompt (12 pairs).

| Mode | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| AR | +2.6% / +2.8% | +0.6% / +0.4% (main 32.3 / 32.9 ms per token) |
| MTP | +1.8% / +2.0% | −2.6% / −0.8% (accepted/drafted 117/135, 118/129) |
| DFlash2 | +2.0% / +2.1% | −2.7% / +1.5% (accepted/drafted 116/135, 120/120) |

Adapted targets run without decode graphs. Since #1935, an eager pass after a stock graph capture runs as fast as before it, so the AR cost no longer depends on whether the server has served a stock request. Each paired standard error is under 0.3 points, except DFlash2 decode on the 2,120-token prompt. There the second request accepted 119 of 120 drafts on the branch against 120 of 120 on main in all six rounds, with the same tokens and logprobs, and its extra verification step made it 3.7% slower; the first request of that prompt measured −0.7%.

## Text LoRA factor storage (December 12, 2026)

UD-Q4_K_XL, 128 generated tokens. Registration now stores each factor tensor as F16 where it fits (see the [CLI](../../../cli/README.md)). One-session `gufo serve` legs of release builds of this change and its parent on gfx1151 in the balanced power profile, a 16,384-token context, `--speculative off` and the adapter registered without applying; each request selected it at scale 1e-20, so both builds emitted the same text, and decoded greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts after a short warm-up. Three rounds per adapter. Each pair ran back to back under one lock hold, the parent first in rounds 1 and 3. The rank-64 rows are from the earlier F16-file run. The table gives the mean paired difference against the parent, ± standard error over rounds.

| Adapter | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| HUIHUI-V2, rank 1 (F32 file, all 192 tensors stored as F16) | +0.41 ± 0.32% / +0.01 ± 0.20% | +0.04 ± 0.02% / +0.02 ± 0.05% (parent 33.05 / 33.57 ms per token) |
| Synthetic rank 64 at all 96 sites (F16 file) | −2.1 ± 0.7% / −2.2 ± 0.3% | −1.25 ± 0.07% / −1.26 ± 0.04% (parent 36.6 / 37.2 ms per token) |

The refreshed HUIHUI-V2 run recorded no desktop GPU time on any request. In the earlier rank-64 run the desktop overlapped all 12 requests, three above 20 ms (at most 27 ms). Excluding them preserves the direction of the changes.

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 128 greedy tokens with top-5 logprobs. HUIHUI-V2 ran at scale 1 and synthetic F16 adapters at all 96 sites ran at 1e-20. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 24 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| HUIHUI-V2, rank 1 | 1052.79 → 1052.87 (+0.01%) | 1174.71 → 1174.55 (-0.01%) | -0.04% / -0.02% |
| Synthetic rank 16 | −0.58% / −0.12% | 32.96 → 32.66 (−0.91%) | 33.51 → 33.19 (−0.96%) |
| Synthetic rank 64 | −0.34% / +0.01% | 35.78 → 32.85 (−8.19%) | 36.40 → 33.39 (−8.28%) |

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change, both with the revised F16 storage cutoff, served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. HUIHUI-V2 ran at scale 1. HUIHUI-V2 is rank 1 and stays on the original kernel. The synthetic rows below use unchanged F16 files and come from the earlier comparison of the same kernels at scale 1e-20. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. In the refreshed run the maximum desktop GPU time per request was 0 ms (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| HUIHUI-V2, rank 1 | 1058.90 → 1051.28 (−0.72%) | 1171.95 → 1174.01 (+0.18%) | +0.06% / −0.03% |
| Synthetic rank 16 | 1069.48 → 1057.39 (−1.13%) | 1193.40 → 1175.90 (−1.47%) | −0.02% / −0.05% |
| Synthetic rank 64 | 1170.39 → 1064.57 (−9.04%) | 1306.27 → 1185.41 (−9.25%) | −0.06% / −0.05% |

## Text LoRA above rank 64 (December 12, 2026)

Two synthetic F16 adapters cover all 96 dense sites at rank 64 and 512 with alpha equal to the rank: standard normal A over the square root of the input width and B times 0.02 over the square root of the rank, from NumPy `default_rng(30)`. On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap before the revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. The 12 timed requests and two warm-ups recorded 0 ms of desktop GPU time.

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 1032.4 | 1143.6 | 32.17 / 32.70 |
| Synthetic rank 64 | 1057.3 (+2.4%) | 1178.8 (+3.1%) | +0.70 / +0.71 |
| Synthetic rank 512 | 1192.0 (+15.5%) | 1327.1 (+16.1%) | +5.26 / +5.29 |

The rank-512 factors take 558 MiB. In separate legs, the rank-64 adapter returned byte-identical choices, logprobs included, from the release builds before and after the rank-cap change; prefill differed by +0.56% and −0.14%.

## Attention and GDN input adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders. Each had one session, context 16,384 and four adapters registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was off, with zero reused tokens and snapshot capture enabled.

The three prompt-length columns give AR prefill time at the indicated prompt lengths, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens. The rank-1, 32 and 96 files are synthetic F16 pairs on every new input site with alpha equal to rank. Zero B forces the adapted routes at rank 1, so it includes the low-rank launches and eager decode. The two nonzero synthetic files and the stripped adapter can change the continuation and the acceptance rate.

On Flash-Next UD-Q4_K_XL the runs used the shared Q8_0 MTP sidecar and the incoai Q4_K_M DFlash2 drafter. The stripped file omits 96 shared-expert gate and up pairs from `nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA`. The remaining 204 rank-32 pairs cover 108 inputs and 96 outputs.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 432.9 | 1140.2 | 2149.6 | 31.93 | 15.56 | 98/118 (83.1%) | 12.78 | 100/112 (89.3%) |
| Zero B, rank 1 | 463.1 (+7.0%) | 1242.5 (+9.0%) | 2355.3 (+9.6%) | 32.78 (+0.85) | 14.25 (−1.31) | 98/118 (83.1%) | 12.97 (+0.18) | 100/114 (87.7%) |
| Rank 32 | 457.1 (+5.6%) | 1251.8 (+9.8%) | 2373.4 (+10.4%) | 33.06 (+1.12) | 15.65 (+0.09) | 96/126 (76.2%) | 13.15 (+0.37) | 100/118 (84.7%) |
| Rank 96 | 462.3 (+6.8%) | 1269.4 (+11.3%) | 2400.0 (+11.6%) | 33.67 (+1.74) | 13.33 (−2.23) | 104/122 (85.2%) | 12.99 (+0.21) | 102/120 (85.0%) |
| Swift 1.5 stripped | 461.7 (+6.6%) | 1287.4 (+12.9%) | 2419.0 (+12.5%) | 33.53 (+1.60) | 15.46 (−0.10) | 96/122 (78.7%) | 13.36 (+0.58) | 100/118 (84.7%) |

At 4,096 tokens, the rank-1 zero-B file already added 9.6% to prefill. Stripped Swift added 12.5% and raised AR decode by 1.60 ms/token. The MTP result is sensitive to order. Stock took 17.15 and 13.97 ms/token with the same 49/59 acceptance in each leg, and Swift's paired changes were −2.03 and +1.82 ms/token. These two observations do not establish an MTP speedup. At each prompt length, stock and zero B returned byte-identical choices including top-5 logprobs. All three decode modes agreed on those bytes for each selection.

## Shared-expert gate and up adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders, with the AR prompt lengths reversed as well. Each had one session, context 16,384 and every file of the table registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was disabled with `cache_prompt: false` and snapshot capture stayed enabled; every response reported zero reused tokens.

The three prompt-length columns give AR prefill time, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens over both legs. A stripped file is the original without its shared-expert gate and up pairs; its other tensors and alpha are byte-identical to the original. The stripped Swift file is the one measured for the [input sites](#attention-and-gdn-input-adapters-december-12-2026). A layer with a gate or up update runs its shared projections, updates and SwiGLU separately in decode and verification. These figures are paired adapter costs on one prompt; they do not qualify stock speed or speculative acceptance for output-only adapters.

The runs used the shared Q8_0 MTP sidecar and the incoai Q4_K_M DFlash2 drafter on UD-Q4_K_XL. `nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA` has 300 rank-32 F16 pairs; the whole file adds 96 shared gate and up pairs on all 48 layers to the 204 of the stripped one. The synthetic file has rank 32 at the same 300 sites, F16, with alpha equal to rank.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 437.1 | 1145.8 | 2157.7 | 32.41 | 14.12 | 98/118 (83.1%) | 12.64 | 100/112 (89.3%) |
| Swift 1.5 stripped | 478.9 (+9.6%) | 1291.8 (+12.7%) | 2443.2 (+13.2%) | 33.96 (+1.55) | 15.39 (+1.26) | 96/122 (78.7%) | 13.23 (+0.59) | 100/118 (84.7%) |
| Swift 1.5 whole | 471.7 (+7.9%) | 1305.8 (+14.0%) | 2490.6 (+15.4%) | 34.43 (+2.01) | 15.50 (+1.38) | 96/122 (78.7%) | 13.43 (+0.79) | 100/122 (82.0%) |
| Synthetic rank 32, all Swift sites | 472.2 (+8.0%) | 1300.8 (+13.5%) | 2498.3 (+15.8%) | 34.47 (+2.06) | 13.51 (−0.61) | 104/128 (81.2%) | 12.18 (−0.46) | 104/118 (88.1%) |

Paired in each leg, whole Swift minus stripped Swift was +2.2% and +1.7% of prefill at 4,096 tokens, +0.46 and +0.48 ms/token in AR, +0.08 and +0.15 in MTP and +0.16 and +0.23 in DFlash2. At 512 tokens the two legs disagreed in sign (−3.9% and +0.9%). Each selection returned the same choices, top-5 logprobs included, in both legs and all three modes.
