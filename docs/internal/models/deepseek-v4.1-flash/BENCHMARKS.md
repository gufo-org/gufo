# DeepSeek V4.1 Flash benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 10.1. Unsloth
`UD-IQ2_XXS` (revision `dfcee0ec`) with its `Q5_K` Engram as the sixth shard,
and Lucebox's Q2_K/Q4_K DSpark drafter (`ba58445f`). The 154 GiB backbone
does not fit memory: dense weights stay resident and routed experts stream
from a Samsung 990 PRO, with the `.expert-tails` sidecar on a second NVMe
drive. HTTP, greedy, thinking off. Measured December 4, 2026. Single-user
rows are the mean ± standard deviation of three runs; other tables, one warmed
run. llama.cpp cannot run this build here, so its cells are N/A
([reason](QUALITY.md#benchmark-method)).
[Quality and measurement details](QUALITY.md#benchmark-method)

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1071.83 ± 37.86 | N/A | N/A | 18.48 ± 0.79 | N/A | N/A |
| 4,096 | 1086.21 ± 12.49 | N/A | N/A | 19.24 ± 0.07 | N/A | N/A |
| 8,192 | 1100.04 ± 13.51 | N/A | N/A | 19.28 ± 0.13 | N/A | N/A |
| 12,288 | 1023.64 ± 64.45 | N/A | N/A | 19.46 ± 0.12 | N/A | N/A |
| 16,384 | 1033.82 ± 43.19 | N/A | N/A | 19.36 ± 0.13 | N/A | N/A |
| 32,768 | 975.88 ± 43.10 | N/A | N/A | 19.29 ± 0.22 | N/A | N/A |
| 65,536 | 934.37 ± 49.75 | N/A | N/A | 18.33 ± 0.45 | N/A | N/A |
| 131,072 | 898.97 ± 23.46 | N/A | N/A | 18.75 ± 0.08 | N/A | N/A |
| 262,144 | TODO | TODO | TODO | TODO | TODO | TODO |
| 524,288 | TODO | TODO | TODO | TODO | TODO | TODO |
| 1,040,384 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DSpark

pp2048 / tg128 as above. Mixed text asks for a summary and a story; at
65,536 tokens it asks for a story only, which the drafter predicts less well.
Repetitive text asks the model to repeat the passage; prompt lookup proposes
most of its tokens. Greedy DSpark output equals AR at every depth.

<!-- bench:single-drafter -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1079.36 ± 30.66 | N/A | N/A | 26.04 ± 1.21 | N/A | N/A | 64.57 ± 7.07 | N/A | N/A |
| 4,096 | 1075.97 ± 6.80 | N/A | N/A | 26.64 ± 0.55 | N/A | N/A | 69.57 ± 1.33 | N/A | N/A |
| 8,192 | 1098.10 ± 11.96 | N/A | N/A | 28.33 ± 0.92 | N/A | N/A | 71.92 ± 0.38 | N/A | N/A |
| 12,288 | 1045.50 ± 37.80 | N/A | N/A | 26.71 ± 1.21 | N/A | N/A | 68.85 ± 1.51 | N/A | N/A |
| 16,384 | 1032.35 ± 34.17 | N/A | N/A | 28.02 ± 0.61 | N/A | N/A | 67.03 ± 0.96 | N/A | N/A |
| 32,768 | 992.37 ± 61.22 | N/A | N/A | 27.68 ± 2.73 | N/A | N/A | 64.10 ± 1.30 | N/A | N/A |
| 65,536 | 938.07 ± 23.55 | N/A | N/A | 21.51 ± 1.18 | N/A | N/A | 63.03 ± 2.08 | N/A | N/A |
| 131,072 | 923.89 ± 25.50 | N/A | N/A | 25.83 ± 0.34 | N/A | N/A | 61.24 ± 3.06 | N/A | N/A |
| 262,144 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 524,288 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 1,040,384 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.

<!-- bench:multi-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 16.83 | N/A | N/A |
| 2 | 31.30 | N/A | N/A |
| 4 | 53.01 | N/A | N/A |
| 6 | 69.41 | N/A | N/A |
| 8 | 81.77 | N/A | N/A |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark

Same prompts as single-user d0, tg128, context 4096 per user. All sessions
prefill before timed decoding; rates sum the requests' decode rates. Every
completion equals its isolated single-user AR run.

<!-- bench:multi-drafter -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.93 | N/A | N/A | 52.96 | N/A | N/A |
| 2 | 42.80 | N/A | N/A | 77.16 | N/A | N/A |
| 4 | 65.18 | N/A | N/A | 95.85 | N/A | N/A |
| 6 | 73.95 | N/A | N/A | 104.90 | N/A | N/A |
| 8 | 85.85 | N/A | N/A | 105.75 | N/A | N/A |
<!-- /bench -->

![Multiple users, DSpark](artifacts/charts/multi-drafter.svg)

## TP2 pair

Measured December 16-17, 2026 on two Strix Halo `gfx1151` hosts with 128 GiB
each, joined by two USB4 cables (one USB4 RDMA device, GID 1;
[setup](ROCM.md#tp2-pair)), against one of them alone. Unsloth `UD-Q2_K_XL`
(185.8 GiB, `Q5_K` Engram on disk), Lucebox's DSpark drafter, HTTP, greedy,
thinking on, `--context 32768 --sessions 1`. The pair runs with
`--cache-ram-bytes 4294967296` and keeps every expert resident; one host
streams its experts through a 90 GiB expert cache (84 GiB with the drafter).
Decode is 12 chat prompts × 400 tokens, one run each, and every reply is
identical between the pair and one host. One host's rows are from December
16 (2,817 / 7,934 / 28,499-token prompts, one cold prompt per size). The
pair's rows are from December 17 with the driver's default parameters and
rank 0's host's power limits raised to rank 1's (STAPM 120 W, slow PPT 140 W,
fast PPT 160 W, set with `ryzenadj`; its firmware sets 85 / 85 / 120 W and the
change does not survive a reboot). Prefill sends every request with its own
leading text so nothing is reused (2,820 / 7,942 / 28,501 tokens),
`max_tokens` 1; the range covers the warm requests of three servers (a
server's first request is a cold outlier). Decode is one server, alternated
with the previous build.

| Workload | One host | TP2 pair | Gain |
| --- | ---: | ---: | ---: |
| Decode, AR, median (range) | 11.41 (9.22-13.21) tok/s | 26.97 (26.64-27.32) tok/s | 2.36× |
| Decode, DSpark, median (range) | 12.51 (10.39-14.40) tok/s | 44.43 (35.27-54.89) tok/s | 3.55× |
| Prefill, ~2.8K tokens | 205.8 tok/s | 1,740-1,750 tok/s | 8.5× |
| Prefill, ~7.9K tokens | 298.6 tok/s | 2,051-2,115 tok/s | 7.0× |
| Prefill, ~28.5K tokens | 566.0 tok/s | 2,126-2,135 tok/s | 3.8× |

With rank 0's firmware power limits, the build before the router, attention
and indexer changes in [EXPERIMENTS.md](EXPERIMENTS.md#tp2-pair) measured AR
26.27 (25.75-26.59) and DSpark 41.43 (34.10-52.22) tok/s, prefill 1,585-1,609
/ 1,905-1,960 / 1,920-1,924 tok/s; with the raised limits it measures AR
27.02, DSpark 43.13-44.42 (medians of two servers) and prefill 1,730-1,731 /
2,075-2,086 / 2,099 tok/s. The same pair before the other changes dated
December 17, measured the same way with the firmware limits: AR 24.12, DSpark
39.24 tok/s (medians), prefill 1,296-1,402 / 1,603-1,621 / 1,864-1,868 tok/s.
With exchanges skipped (wrong output, timing only) that build prefilled
1,642-1,726 / 2,110-2,123 / 1,923-1,930 tok/s: the 28.5K prompt is
compute-bound on the slower rank.

The pair's first AR reply (21.2 tok/s) runs while its kernels warm up; its
median and range exclude it. One host's AR row is the branch leg of the
alternated `main` / branch run. Prefill under sustained load runs a few
percent below prefill after idle: the first ~7.9K request of a server reached
1,952-1,960 tok/s against 1,905-1,915 for its repeat, and on December 16 a
pair that had just served the 12 decode replies prefilled 3.6-4.8% lower than
a fresh one; on December 17, plain decode right after the prefill set gave
20.8-20.9 tok/s on two of four replies against 26.1 on a fresh pair. With its firmware power limits, rank 0's host runs the same kernels ~8%
slower than rank 1's under sustained load, so rank 0 sets the pace: its
firmware holds the package near 86 W where rank 1's (AMD PMF `performance`
platform profile) draws 109 W ([EXPERIMENTS.md](EXPERIMENTS.md#tp2-pair));
with the raised limits it draws 97-115 W under the same load. Every reply is
compared by hash with one host's ([exactness](QUALITY.md#tp2-exactness)).

## Text LoRA overhead

As of December 16, 2026, on Strix Halo: the 1214 `UD-IQ2_XXS`, streamed, one
session, autoregressive and greedy, without the prompt cache. The adapter has
rank 1 on all 122 accepted projections. Each value is the mean of two to four
server runs' medians, in balanced order, after warm-up requests.

| Workload | No adapter | Adapter at scale 1 | Change |
| --- | --- | --- | --- |
| Prefill of a long document | 1,093.6 tokens/s | 1,075.4 tokens/s | −1.7% |
| Decode after it | 19.19 tokens/s | 18.84 tokens/s | −1.8% |
| Decode after a short prompt | 19.77 tokens/s | 19.45 tokens/s | −1.6% |

With DSpark the drafter keeps its original weights, so an adapter can also
change how many of its tokens are accepted. Six prompts (code, document
summary, explanation, maths, story, chat) of up to 256 reply tokens, two
rounds, at scale 1. One prompt's speed varied by up to 23% between rounds.

| Adapter | Accepted | Tokens per round | Decode | Change |
| --- | --- | --- | --- | --- |
| None | 71.4% | 2.66 | 29.1 tokens/s | |
| Rank 1, all projections | 70.3% | 2.58 | 28.8 tokens/s | −1.0% |
| Rank 8, 14 layers | 69.6% | 2.56 | 28.3 tokens/s | −2.9% |

## Loading time

One session, context capacity 262,144, DSpark. Cold model files (page cache
dropped) to HTTP readiness.

<!-- bench:loading -->
| DS4.1 Flash UD-IQ2_XXS<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS | 23.45 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 262,144, AR. Peak device memory in use, as HIP
reports it. The expert cache fills the memory the sessions leave, so both rows
show the cache's size rather than a requirement; `--expert-cache-bytes`
caps it.

<!-- bench:memory -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 123.09 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 123.09 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
