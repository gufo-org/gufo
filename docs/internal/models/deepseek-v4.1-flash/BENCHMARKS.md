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

The single-user, multi-user, loading and memory rows were re-measured
December 19, 2026 on `f87cc9d2` (`tools/bench/bench-model.py`, Nix build,
GCC 16.2, Linux 7.3.7), one run each, from 4,096 tokens up to 1,000,000; the
262,144, 524,288 and 1,000,000-token rows and the multi-user DSpark table's
AR rows are new. Depth 0 is no longer measured and keeps its December 4 row.
The December 4 rows came from another Strix Halo host (GCC 15.3, Linux
7.3.6), and this host's GPU reached 102–103 °C with a median clock of
2,574 MHz, so the changes below include the host as well as Gufo's code:

- single-user AR from 12,288 to 131,072 tokens: prefill within -1.4% to
  +2.4%, decode 1.2–3.2% slower. The first rows after the server starts are
  slower: at 4,096 and 8,192 tokens prefill is 13.3% and 8.3% lower and
  decode 10.8% and 3.5% lower;
- single-user DSpark: decode within -18.7% to +14.3%;
- multi-user AR: 11.6% lower with one user, unchanged with two, 4.7–10.1%
  higher with four to eight;
- multi-user DSpark: 6.6–38.7% lower, most with one user, where it barely
  exceeds AR (15.27 against 14.93 tok/s on mixed text). The single-user
  table gains more at the same depth, so drafting likely paused here while
  routed experts streamed from disk;
- loading takes 29.45 s (25.6% longer); peak memory is unchanged.

The mixed-text DSpark rows for one user from 4,096 to 131,072 tokens and for
eight users, and the one-user AR row beside them, were measured again December
24, 2026 on `c8e9575c` (Nix release build), one run each. Against December 19:

- one user: prefill 2.6-7.0% higher; decode 5.5% lower at 8,192 tokens, 1.6%
  lower at 4,096 and 3.4-13.5% higher at the other depths;
- eight users: 80.28 tok/s, 3.6% higher, with 10,451 experts in memory
  instead of 10,633.

The other rows keep their December 19 values.

A Gorgon Halo host's results are in
[their own section](#gorgon-halo-gfx1151-radeon-8065s).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1071.83 ± 37.86 | N/A | N/A | 18.48 ± 0.79 | N/A | N/A |
| 4,096 | 942.19 | N/A | N/A | 17.16 | N/A | N/A |
| 8,192 | 1008.99 | N/A | N/A | 18.60 | N/A | N/A |
| 12,288 | 1026.30 | N/A | N/A | 18.90 | N/A | N/A |
| 16,384 | 1019.46 | N/A | N/A | 19.12 | N/A | N/A |
| 32,768 | 999.13 | N/A | N/A | 18.77 | N/A | N/A |
| 65,536 | 942.91 | N/A | N/A | 17.74 | N/A | N/A |
| 131,072 | 904.56 | N/A | N/A | 18.41 | N/A | N/A |
| 262,144 | 820.27 | N/A | N/A | 17.95 | N/A | N/A |
| 524,288 | 697.79 | N/A | N/A | 16.61 | N/A | N/A |
| 1,000,000 | 555.94 | N/A | N/A | 14.67 | N/A | N/A |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DSpark

pp2048 / tg128 as above. Mixed text asks for a summary and a story; at
65,536 tokens it asks for a story only, which the drafter predicts less well.
Repetitive text asks the model to repeat the passage; prompt lookup proposes
most of its tokens. These runs do not compare the DSpark and AR texts: the tool
calibrates its prompts on each server, so the cached prefixes differ in length
or in where they resume.

<!-- bench:single-drafter -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1079.36 ± 30.66 | N/A | N/A | 26.04 ± 1.21 | N/A | N/A | 64.57 ± 7.07 | N/A | N/A |
| 4,096 | 1098.88 | N/A | N/A | 23.08 | N/A | N/A | 61.82 | N/A | N/A |
| 8,192 | 1085.05 | N/A | N/A | 28.99 | N/A | N/A | 65.82 | N/A | N/A |
| 12,288 | 1107.28 | N/A | N/A | 31.89 | N/A | N/A | 67.72 | N/A | N/A |
| 16,384 | 1093.79 | N/A | N/A | 32.51 | N/A | N/A | 66.58 | N/A | N/A |
| 32,768 | 1066.07 | N/A | N/A | 31.63 | N/A | N/A | 66.23 | N/A | N/A |
| 65,536 | 1002.49 | N/A | N/A | 19.50 | N/A | N/A | 56.79 | N/A | N/A |
| 131,072 | 967.65 | N/A | N/A | 27.90 | N/A | N/A | 55.48 | N/A | N/A |
| 262,144 | 912.78 | N/A | N/A | 19.87 | N/A | N/A | 55.04 | N/A | N/A |
| 524,288 | 740.13 | N/A | N/A | 21.11 | N/A | N/A | 47.61 | N/A | N/A |
| 1,000,000 | 594.19 | N/A | N/A | 16.15 | N/A | N/A | 36.56 | N/A | N/A |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-drafter.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.

<!-- bench:multi-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 14.87 | N/A | N/A |
| 2 | 31.35 | N/A | N/A |
| 4 | 58.36 | N/A | N/A |
| 6 | 73.50 | N/A | N/A |
| 8 | 85.58 | N/A | N/A |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark

Same prompts as single-user d0, tg128, context 4096 per user. All sessions
prefill before timed decoding; rates sum the requests' decode rates. Every
completion equals its isolated single-user AR run.

<!-- bench:multi-drafter -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.27 | N/A | N/A | 45.37 | N/A | N/A |
| 2 | 30.18 | N/A | N/A | 64.79 | N/A | N/A |
| 4 | 51.06 | N/A | N/A | 83.32 | N/A | N/A |
| 6 | 62.11 | N/A | N/A | 97.99 | N/A | N/A |
| 8 | 80.28 | N/A | N/A | 96.55 | N/A | N/A |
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

The tables below are from December 30, 2026, measured with the model-bench
harness of this page's main tables: Gufo `e419a8c5` (release build, without
#2660), two Strix Halo hosts with the same `UD-Q2_K_XL` weights, the DSpark
drafter, thinking off, pp2048/tg128 after a cached prefix at each depth, one
discarded warm-up and one timed request per cell. Rank 0 serves HTTP and rank 1
runs the same command on the second host. Both ranks cap their RAM cache with
`--cache-ram-bytes 3221225472`; on December 19 it was 6442450944. Rank 1 must
back as much cache as rank 0 commits, and at the 1M context it now had room for
4.9 GB: other services on that host used 1.5 GiB more memory, and a pair keeps
0.5 GiB more free. Every timed request still found its whole prefix in the
cache. Both ranks load the USB4 RDMA `libibverbs` provider from
`LD_LIBRARY_PATH`, because the package carries only the stock `rdma-core`.
Rank 0 peaked at 104 °C during the single-user tables (median 2,621-2,627 MHz).

Against the December 19 tables (`f87cc9d2`), no row is slower:

- one user, AR: prefill 22-44% and decode 22-69% higher, most at 1,000,000
  tokens;
- one user, DSpark: prefill 10-45% higher; decode 0-66% higher on mixed text
  (unchanged at 12,288 tokens) and 6-116% higher on repetitive text;
- two to eight users: 16-26% higher with AR, and with DSpark 26-30% higher on
  mixed and 17-22% higher on repetitive text.

The one-host columns read TODO: one host streaming the `UD-Q2_K_XL` experts was
not measured with this harness, and the December 16 one-host rows above used a
different workload. Single-user depths reach 1,000,000 tokens; at that depth the
pair prefills 963 tok/s and decodes 30.8 tok/s (AR), against 556 / 14.7 tok/s
for one host with `UD-IQ2_XXS` in
[Single user, autoregressive](#single-user-autoregressive).

### Single user, autoregressive, to 1M

<!-- bench:single-ar-tp2 -->
| DS4.1 Flash UD-Q2_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain | Gufo tg (tok/s) | Gufo RDMA tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | TODO | 1846.42 | TODO | TODO | 31.63 | TODO |
| 8,192 | TODO | 1825.38 | TODO | TODO | 32.90 | TODO |
| 12,288 | TODO | 1775.66 | TODO | TODO | 32.40 | TODO |
| 16,384 | TODO | 1842.64 | TODO | TODO | 33.04 | TODO |
| 32,768 | TODO | 1788.30 | TODO | TODO | 32.23 | TODO |
| 65,536 | TODO | 1697.09 | TODO | TODO | 32.93 | TODO |
| 131,072 | TODO | 1631.82 | TODO | TODO | 31.55 | TODO |
| 262,144 | TODO | 1442.16 | TODO | TODO | 31.42 | TODO |
| 524,288 | TODO | 1207.58 | TODO | TODO | 30.87 | TODO |
| 1,000,000 | TODO | 962.57 | TODO | TODO | 30.77 | TODO |
<!-- /bench -->

![Single user, autoregressive, one host and RDMA](artifacts/charts/single-ar-tp2.svg)

### Single user, DSpark, to 1M

<!-- bench:single-drafter-tp2 -->
| DS4.1 Flash UD-Q2_K_XL DSpark<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | Gufo RDMA tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | Gufo RDMA tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | TODO | 1895.14 | TODO | TODO | 42.57 | TODO | TODO | 104.83 | TODO |
| 8,192 | TODO | 1973.43 | TODO | TODO | 35.61 | TODO | TODO | 108.54 | TODO |
| 12,288 | TODO | 1899.71 | TODO | TODO | 38.93 | TODO | TODO | 113.05 | TODO |
| 16,384 | TODO | 1886.14 | TODO | TODO | 46.04 | TODO | TODO | 114.08 | TODO |
| 32,768 | TODO | 1876.02 | TODO | TODO | 45.30 | TODO | TODO | 112.76 | TODO |
| 65,536 | TODO | 1768.25 | TODO | TODO | 37.72 | TODO | TODO | 107.15 | TODO |
| 131,072 | TODO | 1671.38 | TODO | TODO | 40.01 | TODO | TODO | 110.84 | TODO |
| 262,144 | TODO | 1523.55 | TODO | TODO | 37.66 | TODO | TODO | 102.20 | TODO |
| 524,288 | TODO | 1261.79 | TODO | TODO | 37.06 | TODO | TODO | 98.64 | TODO |
| 1,000,000 | TODO | 1005.44 | TODO | TODO | 37.73 | TODO | TODO | 92.33 | TODO |
<!-- /bench -->

![Single user, DSpark, one host and RDMA](artifacts/charts/single-drafter-tp2.svg)

### Multiple users, autoregressive

<!-- bench:multi-ar-tp2 -->
| DS4.1 Flash UD-Q2_K_XL AR<br>Users | Gufo AR (tok/s) | Gufo RDMA AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | 32.75 | TODO |
| 2 | TODO | 65.85 | TODO |
| 4 | TODO | 131.93 | TODO |
| 6 | TODO | 197.90 | TODO |
| 8 | TODO | 246.24 | TODO |
<!-- /bench -->

![Multiple users, autoregressive, one host and RDMA](artifacts/charts/multi-ar-tp2.svg)

### Multiple users, DSpark

<!-- bench:multi-drafter-tp2 -->
| DS4.1 Flash UD-Q2_K_XL DSpark<br>Users | Gufo mixed (tok/s) | Gufo RDMA mixed (tok/s) | Gain | Gufo repetitive (tok/s) | Gufo RDMA repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | 42.89 | TODO | TODO | 115.97 | TODO |
| 2 | TODO | 85.55 | TODO | TODO | 235.07 | TODO |
| 4 | TODO | 173.12 | TODO | TODO | 470.70 | TODO |
| 6 | TODO | 260.78 | TODO | TODO | 700.62 | TODO |
| 8 | TODO | 345.42 | TODO | TODO | 927.76 | TODO |
<!-- /bench -->

![Multiple users, DSpark, one host and RDMA](artifacts/charts/multi-drafter-tp2.svg)

### Unequal pair

Measured December 26-27, 2026 on a 128 GiB Strix Halo and a 192 GiB Gorgon Halo
joined by two USB4 cables, against the 192 GiB host alone. Unsloth
`UD-Q4_K_XL`, Lucebox's DSpark drafter, HTTP, greedy, `--context 65536
--sessions 1`, everything else at its default. Both of the pair's hosts hold
their share of the experts in memory, and the drafter loads on the 192 GiB one.
The one-host replies also carried log probabilities. Each prompt ran once, in
this order after a short warm-up request; one host with AR ran three times,
because its drive's speed varied. Values are prefill / decode in tok/s, over 384
(code, story, rename), 192 and 128 (longest) generated tokens.

| Prompt | One host, AR | One host, DSpark | Pair, AR | Pair, DSpark |
| --- | ---: | ---: | ---: | ---: |
| Code, 51 tokens | 4-9 / 5.3-9.7 | 3 / 5.3 | 160 / 36.3 | 158 / 51.3 |
| Story, 43 tokens | 3-8 / 5.3-9.8 | 3 / 4.5 | 148 / 36.6 | 146 / 41.0 |
| 3,331 tokens | 61-151 / 5.0-9.7 | 60 / 5.1 | 1,577 / 36.2 | 1,413 / 49.2 |
| 12,152 tokens | 118-302 / 6.0-11.3 | 122 / 6.0 | 1,851 / 36.0 | 1,825 / 42.5 |
| 38,896 tokens (8,192 cached) | 202-222 / 5.9-6.2 | 218 / 5.7 | 1,971 / 35.3 | 1,926 / 46.8 |
| Rename in a given file, 408 tokens | - | - | 646 / 93.4 | 586 / 99.1 |

Every reply of the first five prompts has one host's text and log
probabilities, compared by hash. The 192 GiB host ran as rank 0. The pair is
ready 41-44 s after a start with the files' digests cached. At the default
context of 1,048,576 tokens with DSpark, the 128 GiB host holds 15,110 of its
15,360 experts and streams the rest. The pair is then ready after 108 s and
decodes as fast (code 51-53, story 40-41 tok/s over 400 tokens).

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
| UD-IQ2_XXS | 29.45 | N/A | N/A |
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
| pp2048 + tg128 | 122.68 | N/A | N/A |
| 16K prefix, pp4096 + tg128 | 122.68 | N/A | N/A |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory. They repeat the single-user,
multi-user, loading and memory workloads above with the same weights and Gufo
build (`f87cc9d2`, December 19, 2026), HTTP, greedy, thinking off. The
65,536-token AR row was measured again on its own: the first run read 497.93
tok/s prefill between rows above 1,000. llama.cpp was not run on this
host, so its cells read `TODO`.

With 187 GiB, the expert cache holds most of the 154 GiB backbone, so fewer
routed experts stream from disk. Against the Strix Halo rows above:

- single-user AR prefill is 11.0–19.6% faster and decode 3.0–17.4% faster;
- single-user DSpark prefill is 2.0–22.1% faster, and decode is within
  -16.5% to +32.3%;
- multi-user AR is 37.0% faster with one user and 10.0% with two, and within
  -2.9% to -1.3% with four to eight;
- multi-user DSpark is 13.0–78.7% faster, most with one user;
- loading takes 73.8% longer (51.2 s), and peak memory is 27% higher: the
  larger expert cache fills the extra memory.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1126.98 | TODO | TODO | 20.15 | TODO | TODO |
| 8,192 | 1126.47 | TODO | TODO | 20.06 | TODO | TODO |
| 12,288 | 1144.54 | TODO | TODO | 19.99 | TODO | TODO |
| 16,384 | 1142.83 | TODO | TODO | 19.88 | TODO | TODO |
| 32,768 | 1119.99 | TODO | TODO | 19.93 | TODO | TODO |
| 65,536 | 1096.81 | TODO | TODO | 19.67 | TODO | TODO |
| 131,072 | 1033.32 | TODO | TODO | 19.18 | TODO | TODO |
| 262,144 | 939.27 | TODO | TODO | 18.55 | TODO | TODO |
| 524,288 | 774.50 | TODO | TODO | 17.10 | TODO | TODO |
| 1,000,000 | 616.89 | TODO | TODO | 15.24 | TODO | TODO |
<!-- /bench -->

### Single user, DSpark

<!-- bench:single-drafter@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 1192.16 | TODO | TODO | 29.47 | TODO | TODO | 75.28 | TODO | TODO |
| 8,192 | 1180.92 | TODO | TODO | 34.15 | TODO | TODO | 73.88 | TODO | TODO |
| 12,288 | 1176.98 | TODO | TODO | 31.23 | TODO | TODO | 73.85 | TODO | TODO |
| 16,384 | 1171.72 | TODO | TODO | 25.60 | TODO | TODO | 71.50 | TODO | TODO |
| 32,768 | 1143.04 | TODO | TODO | 27.63 | TODO | TODO | 71.47 | TODO | TODO |
| 65,536 | 1109.68 | TODO | TODO | 22.95 | TODO | TODO | 67.24 | TODO | TODO |
| 131,072 | 1049.21 | TODO | TODO | 28.21 | TODO | TODO | 67.28 | TODO | TODO |
| 262,144 | 931.33 | TODO | TODO | 26.28 | TODO | TODO | 58.28 | TODO | TODO |
| 524,288 | 757.52 | TODO | TODO | 19.90 | TODO | TODO | 50.08 | TODO | TODO |
| 1,000,000 | 629.42 | TODO | TODO | 18.22 | TODO | TODO | 38.55 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 20.37 | TODO | TODO |
| 2 | 34.48 | TODO | TODO |
| 4 | 56.64 | TODO | TODO |
| 6 | 72.53 | TODO | TODO |
| 8 | 83.74 | TODO | TODO |
<!-- /bench -->

### Multiple users, DSpark

<!-- bench:multi-drafter@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27.29 | TODO | TODO | 75.67 | TODO | TODO |
| 2 | 43.41 | TODO | TODO | 90.64 | TODO | TODO |
| 4 | 65.39 | TODO | TODO | 103.61 | TODO | TODO |
| 6 | 74.53 | TODO | TODO | 114.41 | TODO | TODO |
| 8 | 91.19 | TODO | TODO | 109.13 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS | 51.19 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 155.38 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 156.46 | TODO | TODO |
<!-- /bench -->
