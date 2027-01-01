# Qwen4 35B-A3B benchmarks

Strix Halo Gufo columns as of December 30, 2026; llama.cpp as of December 4.

Gufo rows come from `gufo serve` over HTTP (`tools/bench/bench-model.py`,
Nix release build `28444b8d`, whose code is `main` at `76e50187`, weights
`b068eecc`, ROCm 10.1, Linux 7.3.9, Strix Halo 128 GB): pp2048 + tg128 on a
cached prefix of the given depth, greedy, thinking off. Depth 0 is not
measured; the grid starts at 4,096 tokens. The llama.cpp column is
`llama-bench -fa 1` at `59b71652` and was not re-run. At `b068eecc`, the
engram (PLE) table is IQ4_NL in UD-Q4_K_XL and Q8_0 in UD-Q8_K_XL.

<!-- bench:single-ar-q4 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,282 | TODO | TODO | 42.5 | TODO |
| 4,096 | 3,584.93 | TODO | TODO | 74.61 | TODO | TODO |
| 8,192 | 3,547.08 | 1,119 | +217.0% | 74.61 | 40.0 | +86.5% |
| 12,288 | 3,536.56 | TODO | TODO | 74.55 | TODO | TODO |
| 16,384 | 3,509.05 | TODO | TODO | 74.50 | TODO | TODO |
| 32,768 | 3,417.96 | 752 | +354.5% | 74.04 | 35.4 | +109.2% |
| 65,536 | 3,184.18 | TODO | TODO | 73.27 | TODO | TODO |
| 131,072 | 3,019.92 | TODO | TODO | 71.38 | TODO | TODO |
| 262,144 | 2,763.09 | TODO | TODO | 68.54 | TODO | TODO |
| 524,288 | 2,504.48 | TODO | TODO | 64.54 | TODO | TODO |
| 1,000,000 | 1,958.76 | TODO | TODO | 56.35 | TODO | TODO |
<!-- /bench -->

Against the December 24 rows they replace (`33cb475f`, weights `400b9113`), AR
decode for one user is 4.8–18.2% faster with UD-Q4_K_XL and 2.9–12.1% with
UD-Q8_K_XL, the most at 4,096 tokens. AR prefill is within -1.7% to +6.3%. AR
decode for two to eight users is within -1.5% to +6.9%. Cold loading takes 4.6 s
instead of 6.5 s (Q4) and 9.7 s instead of 11.0 s (Q8), and peak memory is 6–7%
(Q4) and 3% (Q8) lower. The weights changed too, so this is not a speedup of the
code alone.

MTP over the same bench text (`-p 2048 -n 128 -r 3`): the model file's own
Q5_K MTP block (re-encoded as Q8_0 at upload) 82.1 tok/s with 56 of 100
drafts accepted; the separate Q8_0 sidecar 75.9 tok/s, 47 of 93.

On December 7, 2026, PR #1712 against main `9dd5a068` (two alternating
pairs): tg128 59.16 → 60.34 (depth 0), 56.63 → 57.76 (8,192), 56.40 → 57.48
(32,768); pp2048 3615 → 3638, flat at depth. Flash-Next Q4: identical greedy
output (AR and MTP), tg 31.99 → 32.04, pp2048 1954 → 1954, MTP 69.9 → 70.1.

On December 6, 2026 (release build of this round against main 616aafff9 on
the same host): AR tg128 59.05 → 60.01 (depth 0), 56.53 → 57.39 (8,192),
56.25 → 57.15 (32,768); pp2048 3617 → 3633. The built-in MTP block on the
bench text: 82.9 → 86.7 tok/s (56 of 100 → 60 of 103 drafts accepted; the
Q6_K experts change the text). Served greedy MTP over the 11 prompts of
`docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json`
(256 tokens, one session): geometric mean 93.7 → 94.5 tok/s.

## Single user, DFlash2

pp2048 + tg128, context capacity 1,048,576 tokens. pp is the higher rate of the
two texts at each depth. llama.cpp was not run with a drafter, so its cells read
`TODO`, here and in the tables below.

<!-- bench:single-drafter-q4 -->
| Qwen4 35B-A3B UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 3705.25 | TODO | TODO | 135.20 | TODO | TODO | 320.26 | TODO | TODO |
| 8,192 | 3618.93 | TODO | TODO | 134.48 | TODO | TODO | 332.97 | TODO | TODO |
| 12,288 | 3626.42 | TODO | TODO | 107.75 | TODO | TODO | 288.55 | TODO | TODO |
| 16,384 | 3564.48 | TODO | TODO | 120.89 | TODO | TODO | 349.52 | TODO | TODO |
| 32,768 | 3442.85 | TODO | TODO | 145.57 | TODO | TODO | 360.01 | TODO | TODO |
| 65,536 | 3238.39 | TODO | TODO | 116.05 | TODO | TODO | 264.72 | TODO | TODO |
| 131,072 | 3038.56 | TODO | TODO | 98.93 | TODO | TODO | 315.42 | TODO | TODO |
| 262,144 | 2779.36 | TODO | TODO | 107.91 | TODO | TODO | 299.02 | TODO | TODO |
| 524,288 | 2440.91 | TODO | TODO | 101.32 | TODO | TODO | 305.59 | TODO | TODO |
| 1,000,000 | 1949.34 | TODO | TODO | 107.11 | TODO | TODO | 93.41 | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q4.svg)

---

<!-- bench:single-drafter-q8 -->
| Qwen4 35B-A3B UD-Q8_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 3529.58 | TODO | TODO | 80.79 | TODO | TODO | 217.80 | TODO | TODO |
| 8,192 | 3546.23 | TODO | TODO | 94.76 | TODO | TODO | 102.16 | TODO | TODO |
| 12,288 | 3485.35 | TODO | TODO | 84.77 | TODO | TODO | 230.75 | TODO | TODO |
| 16,384 | 3418.08 | TODO | TODO | 89.68 | TODO | TODO | 224.92 | TODO | TODO |
| 32,768 | 3315.29 | TODO | TODO | 81.18 | TODO | TODO | 230.96 | TODO | TODO |
| 65,536 | 3137.95 | TODO | TODO | 84.86 | TODO | TODO | 196.58 | TODO | TODO |
| 131,072 | 2950.54 | TODO | TODO | 78.14 | TODO | TODO | 216.17 | TODO | TODO |
| 262,144 | 2721.52 | TODO | TODO | 74.55 | TODO | TODO | 190.77 | TODO | TODO |
| 524,288 | 2394.52 | TODO | TODO | 70.66 | TODO | TODO | 171.69 | TODO | TODO |
| 1,000,000 | 1915.12 | TODO | TODO | 77.20 | TODO | TODO | 194.77 | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q8.svg)

The repetitive Q8 row at 8,192 tokens (102 tok/s) has another text than its
neighbors: the model ended the usual one after 80 tokens, and it doesn't repeat
itself in the replacement (1.8 accepted drafts per step instead of 13). The
repetitive Q4 row at 1,000,000 tokens (93 tok/s) is similar, with 1.2 accepted
drafts per step instead of 12 at 524,288. It was 92 tok/s on December 24. The
repetitive Q8 row at 1,000,000 tokens is a repeat. The sweep measured 1,175
tok/s prefill there, the repeat 1,915, like the mixed text (1,877 to 1,885).

## Multiple users, autoregressive

A 2,048-token prompt and 128 output tokens per user, context 4,096 per user. All
sessions are prefilled before the timed decode; the rates of all users are added.

<!-- bench:multi-ar-q4 -->
| Qwen4 35B-A3B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 74.68 | TODO | TODO |
| 2 | 117.67 | TODO | TODO |
| 4 | 194.28 | TODO | TODO |
| 6 | 261.79 | TODO | TODO |
| 8 | 311.30 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q4.svg)

---

<!-- bench:multi-ar-q8 -->
| Qwen4 35B-A3B UD-Q8_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 54.98 | TODO | TODO |
| 2 | 93.50 | TODO | TODO |
| 4 | 164.66 | TODO | TODO |
| 6 | 225.22 | TODO | TODO |
| 8 | 273.58 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q8.svg)

## Multiple users, DFlash2

The same setup with the mixed and the repetitive prompt.

<!-- bench:multi-drafter-q4 -->
| Qwen4 35B-A3B UD-Q4_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.88 | TODO | TODO | 349.73 | TODO | TODO |
| 2 | 156.97 | TODO | TODO | 397.49 | TODO | TODO |
| 4 | 247.26 | TODO | TODO | 546.95 | TODO | TODO |
| 6 | 283.50 | TODO | TODO | 585.42 | TODO | TODO |
| 8 | 327.69 | TODO | TODO | 619.69 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q4.svg)

---

<!-- bench:multi-drafter-q8 -->
| Qwen4 35B-A3B UD-Q8_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 80.01 | TODO | TODO | 227.73 | TODO | TODO |
| 2 | 132.46 | TODO | TODO | 254.52 | TODO | TODO |
| 4 | 204.71 | TODO | TODO | 280.20 | TODO | TODO |
| 6 | 203.18 | TODO | TODO | 291.96 | TODO | TODO |
| 8 | 236.21 | TODO | TODO | 297.25 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q8.svg)

Several DFlash2 rows are slower than on December 24. The new weights cause that,
not the code. The same requests on both builds, tok/s for all users together
(1, 2, 4, 6 and 8 users, December 30, 2026):

| File and text | December 24 build | This build |
| --- | --- | --- |
| New Q4 file, new text | 89, 151, 242, 278, 322 | 97, 157, 247, 283, 328 |
| New Q4 file, copied text | 354, 396, 547, 582, 618 | 350, 397, 547, 585, 620 |
| Old Q8 file, new text | 66, 114, 185, 207, 245 | 71, 124, 197, 216, 254 |
| Old Q8 file, copied text | 245, 293, 330, 344, 350 | 249, 292, 326, 338, 346 |
| New Q8 file, new text | can't load it with DFlash2 | 80, 132, 205, 203, 236 |
| New Q8 file, copied text | can't load it with DFlash2 | 228, 255, 280, 292, 297 |

On one file, this build is 2–9% faster on new text and within -1.7% to +1.7% on
copied text. The files make the difference. On the new Q4 file, the December 24
build reaches 89 tok/s for one user and new text, against 108 in its rows with
the old file. With this build, the new Q8 file is 9–14% slower than the old one
on copied text and 6–7% slower on new text for six and eight users, and 4–13%
faster on new text for one to four users. The likely reason for the slower rows
is that it stores 114 more tensors in BF16, among them the output head and the
HC mixers, which passes over many tokens read in full.

## Loading time

One session, context capacity 262,144 tokens, with DFlash2. Cold model files to
HTTP readiness.

<!-- bench:loading -->
| Qwen4 35B-A3B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 4.58 | TODO | TODO |
| UD-Q8_K_XL | 9.65 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 133,121 tokens, without a drafter. Peak device
memory reported by HIP.

<!-- bench:memory-q4 -->
| Qwen4 35B-A3B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 33.32 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 37.51 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4.svg)

---

<!-- bench:memory-q8 -->
| Qwen4 35B-A3B UD-Q8_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 49.70 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 53.86 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q8.svg)

## Unsloth Dynamic 3.5 files, December 29, 2026

Revision `b068eecc` on this build against `400b9113` for UD-Q8_K_XL, and the
same `b068eecc` file for UD-Q4_K_XL, on `main` `d3456fe8d`. `gufo bench`, three
repeats:

| Checkpoint | pp2048, before | After | tg128, before | After |
| --- | ---: | ---: | ---: | ---: |
| UD-Q8_K_XL | 4,252 | 4,289 to 4,291 | 58.47 | 58.95 to 58.97 (+0.8 %) |
| UD-Q4_K_XL | 4,428 | 4,447 | 74.73 | 74.84 |

Served, one user, greedy, geometric mean of six prompts, tok/s:

| Checkpoint | MTP, before | After | DFlash2, before | After |
| --- | ---: | ---: | ---: | ---: |
| UD-Q8_K_XL | 119.60 | 117.99 (-1.3 %) | 117.77 | 116.48 (-1.1 %) |
| UD-Q4_K_XL | 150.71 | 152.99 | 145.27 | 145.98 |

The new UD-Q8_K_XL stores its HC mixers in BF16, and Gufo no longer rounds them,
so a mixer reads 2 MB more. One launch that reads each step's weights ahead makes
up for it. The two Q8 files also write different texts, so their drafts are
accepted at different rates.

The [December 29 changes](EXPERIMENTS.md) alone, that launch and the experts'
nontemporal loads, with the new UD-Q8_K_XL on both sides and the same texts,
tok/s:

| Decode | Without | With | Change |
| --- | ---: | ---: | ---: |
| tg128 | 55.81 | 58.96 | +5.6 % |
| tg128 after 8,192 tokens | 54.76 | 57.00 | +4.1 % |
| tg128 after 32,768 tokens | 54.57 | 56.72 | +3.9 % |
| tg128 after 131,072 tokens | 53.73 | 55.14 | +2.6 % |
| Twelve served prompts, no drafter | 55.73 | 58.93 | +5.7 % |
| Twelve served prompts, MTP | 107.59 | 113.55 | +5.5 % |
| Twelve served prompts, DFlash2 | 107.71 | 113.99 | +5.8 % |

## Decode with and without drafters, December 28, 2026

`main` at `86d565c98` against the [decode changes of December
28](EXPERIMENTS.md), ROCm 10.1, gfx1151, `gufo serve` at its default settings,
one user. The same ten requests for every row, of 32 to 60,556 prompt tokens and
100 to 400 output tokens, nine greedy and one sampled with a seed. Decode speed
is their geometric mean; the ranges are over single requests. All texts are
identical, and the time to the first token doesn't change.

| Model | Drafter | main (tok/s) | tok/s | Change | Range |
| --- | --- | ---: | ---: | ---: | ---: |
| UD-Q8_K_XL | None | 50.60 | 55.76 | +10.2% | +9.9% to +10.4% |
| UD-Q8_K_XL | MTP | 97.09 | 102.51 | +5.6% | +5.0% to +6.1% |
| UD-Q8_K_XL | DFlash2 | 91.69 | 96.08 | +4.8% | +4.4% to +5.2% |
| UD-Q4_K_XL | None | 67.18 | 69.03 | +2.8% | +2.6% to +2.9% |
| UD-Q4_K_XL | MTP | 128.83 | 131.60 | +2.2% | +1.8% to +2.3% |
| UD-Q4_K_XL | DFlash2 | 124.30 | 126.19 | +1.5% | +1.0% to +2.4% |
| Flash-Next UD-Q4_K_XL | None | 35.30 | 35.65 | +1.0% | +0.8% to +1.2% |
| Flash-Next UD-Q4_K_XL | MTP | 61.55 | 62.29 | +1.2% | +1.0% to +1.4% |
| Flash-Next UD-Q4_K_XL | DFlash2 | 58.32 | 58.99 | +1.1% | +0.9% to +1.3% |

Drafted decoding gains less because a verification pass reads the same weights
as a one-token pass and then the experts of every further token.

By kind of request, UD-Q8_K_XL, 300 to 500 output tokens, tok/s. All texts are
identical here, too:

| Request | None | MTP | DFlash2 |
| --- | ---: | ---: | ---: |
| Greedy, code | 51.5 → 56.9 | 100.8 → 106.6 | 105.7 → 110.6 |
| Greedy, prose | 51.5 → 56.9 | 91.2 → 96.6 | 89.8 → 94.3 |
| Greedy, after 8K tokens | 50.6 → 55.8 | 98.9 → 104.4 | 92.8 → 97.3 |
| Sampled, code | 51.4 → 56.8 | 87.0 → 92.1 | 92.0 → 96.4 |
| Sampled, prose | 51.4 → 56.7 | 85.2 → 90.1 | 80.4 → 84.7 |
| Sampled, Italian | 51.3 → 56.6 | 74.0 → 79.1 | 77.5 → 81.5 |
| JSON schema, greedy | 62.4 → 68.4 | 85.7 → 91.1 | 73.7 → 77.3 |
| JSON schema, sampled | 63.0 → 69.1 | 81.7 → 86.9 | 73.3 → 77.4 |
| Tool call, greedy | 52.8 → 58.3 | 104.2 → 109.7 | 101.5 → 106.2 |
| Tool call, sampled | 52.8 → 58.2 | 111.5 → 116.9 | 133.7 → 138.9 |
| Geometric mean | +10.2% | +5.9% | +4.9% |

`gufo bench -p 2048 -n 128 -r 1 --speculative off`, means of two
alternating runs:

| File | Depth | main tg128 | tg128 | Change |
| --- | ---: | ---: | ---: | ---: |
| UD-Q8_K_XL | 0 | 51.55 | 56.86 | +10.3% |
| UD-Q8_K_XL | 8,192 | 50.72 | 55.84 | +10.1% |
| UD-Q8_K_XL | 32,768 | 50.44 | 55.53 | +10.1% |
| UD-Q8_K_XL | 131,072 | 49.69 | 54.63 | +10.0% |
| UD-Q4_K_XL | 0 | 68.50 | 70.39 | +2.8% |
| UD-Q4_K_XL | 8,192 | 66.98 | 68.66 | +2.5% |
| UD-Q4_K_XL | 32,768 | 66.56 | 68.19 | +2.4% |

Prefill is level. Three alternating runs of six repeats each with UD-Q8_K_XL,
once the machine is warm: 3,923–3,926 → 3,915–3,918 tok/s for 2,048 tokens after
8,192, and 3,612–3,619 → 3,613–3,614 after 32,768.

Several users with UD-Q8_K_XL, total tok/s of greedy requests, the same texts.
Best of three rounds against `761e35580`; eight users with MTP, whose rounds vary
by 6%, are medians of twelve against `86d565c98`:

| Users | None | MTP | DFlash2 |
| ---: | ---: | ---: | ---: |
| 2 | 77.8 → 82.8 | 103.5 → 107.9 | 107.3 → 110.9 |
| 4 | 117.3 → 121.3 | 142.1 → 147.7 | 148.4 → 150.1 |
| 8 | 162.4 → 166.6 | 160.4 → 160.9 | 178.8 → 180.5 |

Sixteen users with MTP who write in 14 languages, against `86d565c98`: greedy
179.7 → 181.1 tok/s, sampled 175.2 → 175.1. Each text is the same as for the
request alone.

GPU memory of UD-Q8_K_XL falls by 1.3 GB (without a drafter 54.1 → 52.7 GB after
the first request). With MTP, UD-Q4_K_XL takes 61 MB more, for the sketch of the
[draft vocabulary extension](README.md#mtp-draft-vocabulary-extension).

## Decode with a screened head, December 22, 2026

`main` `e355a35d8` against the [screened head, read-ahead and draft
changes](EXPERIMENTS.md), release builds, gfx1151, one user, `gufo serve` at
its default settings. Greedy decode tok/s is the geometric mean of seven
requests, with the same text in both builds:

| File | Drafter | main | Change set | Change |
| --- | --- | ---: | ---: | ---: |
| UD-Q4_K_XL | None | 60.12 | 64.26 | +6.9% |
| UD-Q4_K_XL | MTP | 141.89 | 145.82 | +2.8% |
| UD-Q4_K_XL | DFlash2 | 134.84 | 141.05 | +4.6% |
| UD-Q8_K_XL | None | 45.94 | 49.31 | +7.3% |
| UD-Q8_K_XL | MTP | 109.41 | 109.96 | +0.5% |

Default sampling without a seed, UD-Q4_K_XL with MTP (ten kinds of request ×
14, `29f0ddc4c` against the revision before the DFlash2 width change): 128.25 →
144.43 tok/s pooled, +11.7% averaged over the kinds. With DFlash2 (× 12,
`e355a35d8` against the change set): 134.11 → 140.98, +5.9%.

`gufo bench -p 2048 -n 96 -r 2 --speculative off`, means of two alternating
runs:

| File | Depth | main pp2048 | pp2048 | main tg96 | tg96 | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 0 | 3,686 | 3,678 | 60.60 | 64.67 | +6.7% |
| UD-Q4_K_XL | 8,192 | 3,500 | 3,499 | 58.61 | 62.73 | +7.0% |
| UD-Q4_K_XL | 32,768 | 3,327 | 3,332 | 58.27 | 62.33 | +7.0% |
| UD-Q8_K_XL | 0 | 3,454 | 3,447 | 46.28 | 49.64 | +7.3% |
| UD-Q8_K_XL | 8,192 | 3,409 | 3,404 | 45.09 | 48.59 | +7.8% |
| UD-Q8_K_XL | 32,768 | 3,236 | 3,237 | 44.91 | 48.31 | +7.6% |

GPU memory after a long prompt: UD-Q4_K_XL with MTP 39.53 → 39.56 GiB,
UD-Q8_K_XL 53.29 → 53.28.

## Decode at depth with the two-bit head sketch, December 23, 2026

`main` `e355a35d8` against the [head sketch and sampled copies](EXPERIMENTS.md)
on top of the changes above, UD-Q4_K_XL, measured like [Flash-Next's
table](../qwen3.8-flash-next/BENCHMARKS.md#decode-at-depth-with-the-two-bit-head-sketch-december-23-2026).
Every greedy text is the same in both builds.

| Prompt tokens | AR, main | AR | DFlash2, main | DFlash2 | MTP, main | MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,528 | 57.76 | 64.40 (+11.5%) | 93.36 | 99.74 (+6.8%) | 103.40 | 106.27 (+2.8%) |
| 35,578 | 58.47 | 64.95 (+11.1%) | 110.40 | 119.83 (+8.5%) | 111.79 | 119.22 (+6.6%) |
| 111,059 | 57.58 | 63.88 (+10.9%) | 105.32 | 114.39 (+8.6%) | 103.46 | 109.62 (+6.0%) |
| 297,251 | 55.48 | 61.28 (+10.5%) | 88.09 | 99.15 (+12.6%) | | |

`gufo bench -p 64 -n 128 --speculative off` at depths 0, 2,048, 4,096 and 8,192:
67.54, 65.56, 65.54 and 65.30 tok/s with UD-Q4_K_XL; 51.27, 50.32, 50.31 and
50.18 with UD-Q8_K_XL.

Four users share a queue of 72 requests (total tok/s). DFlash2, average of two
alternating rounds: 205.7 → 211.0 at the default sampling (+2.6%) and 215.7 → 220.6
greedy (+2.3%). MTP, one round with `--context 65536`: 177.1 → 191.4 (+8.1%) and
201.7 → 203.3 (+0.8%).

UD-Q8_K_XL, one user, `gufo serve` at its default settings, against `main`.
Greedy is the geometric mean of the requests of at least 100 tokens (10, same
text in both builds); default sampling covers ten kinds of request, eight times
each, pooled, with the average change over kinds.

| Drafter | Greedy, main | Greedy | Default sampling, main | Default sampling |
| --- | ---: | ---: | ---: | ---: |
| DFlash2 | 99.95 | 103.92 (+4.0%) | 99.34 | 108.93 (+9.5% ± 1.3) |
| MTP | 102.51 | 105.35 (+2.8%) | 99.82 | 112.52 (+11.9% ± 1.3) |

## Batched decode series, December 13, 2026

UD-Q4_K_XL with the built-in MTP head and the Q8_0 MTP file (`--sessions 8 --context 262144`), gfx1151 at
the 120 W limit, main `3a21d3c3` against main with this series (the batched-decode PRs through the WMMA
head). Greedy, 512 tokens per user over 3K-token prompts, legs main, series, series, main, main, series;
aggregate decode tok/s, median and range of the legs that held at least 117 W (main's third leg drew
116.5 W and 114.9 W on its rerun, so main has two):

| Users | main | series | Change (median) | Change (range) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 136.6 (131.2–141.9) | 146.9 (145.7–148.5) | +7.6 % | +2.7 to +13.2 % |
| 4 | 120.5 (120.4–120.7) | 129.9 (129.7–132.0) | +7.8 % | +7.5 to +9.6 % |
| 8 | 137.8 (136.8–138.7) | 152.1 (152.0–153.4) | +10.4 % | +9.6 to +12.1 % |

A 43K-token prompt prefills at 2,908 tok/s on main and 2,912 with the series. The series runs at a lower
shader clock under the same power (2,339–2,362 against 2,445–2,467 MHz at 118 W). One-rep legs of a single
PR move within about ±3 % of each other. Flash-Next UD-Q4_K_XL with the shared Q8_0 MTP head at 2 sessions
× 40960, greedy, three legs each: one user 50.0 → 55.5 tok/s, two users 55.2 → 57.7 (+4.6 %); identical
output.

## UD-Q8_K_XL

Gufo AR rows as of December 30, 2026, measured the same way and with the same
build as UD-Q4_K_XL above; llama.cpp is `llama-bench -fa 1` at `59b71652` on the
UD-Q8_K_XL file of December 6. The MTP table below is from December 6 (`gufo bench`, the model file's own head).

<!-- bench:single-ar-q8 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,135 | TODO | TODO | 27.4 | TODO |
| 4,096 | 3,339.88 | TODO | TODO | 54.95 | TODO | TODO |
| 8,192 | 3,315.21 | 1,013 | +227.3% | 54.84 | 26.4 | +107.7% |
| 12,288 | 3,328.99 | TODO | TODO | 54.77 | TODO | TODO |
| 16,384 | 3,297.72 | TODO | TODO | 54.74 | TODO | TODO |
| 32,768 | 3,293.79 | 705 | +367.2% | 51.49 | 24.3 | +111.9% |
| 65,536 | 3,053.21 | TODO | TODO | 51.15 | TODO | TODO |
| 131,072 | 2,891.91 | TODO | TODO | 53.22 | TODO | TODO |
| 262,144 | 2,702.71 | TODO | TODO | 51.71 | TODO | TODO |
| 524,288 | 2,434.75 | TODO | TODO | 49.28 | TODO | TODO |
| 1,000,000 | 1,890.90 | TODO | TODO | 45.26 | TODO | TODO |
<!-- /bench -->

Gufo with the built-in MTP head:

<!-- bench:single-drafter-mtp-q8 -->
| Depth (tokens) | Decode (tok/s) |
| ---: | ---: |
| 0 | 42.7 |
| 8,192 | 120.1 |
| 32,768 | 125.9 |
<!-- /bench -->

`main` at `b06368af` on the same file: pp 1543 / 1554 / 1514, tg 29.6 /
29.1 / 29.1; it cannot load the BF16 MTP block. With MTP the prompt runs
the draft block too (pp 2508 / 2494 / 2385). An AR step reads about 4.3 GB
of weights; the BF16 projections are 2.4 GB of it.

Qwen4 Q4 and Flash-Next Q4 (`-p 2048 -n 128 -r 2`, two alternating runs,
main `b06368af` against this change): identical greedy output hashes for Q4
AR, Q4 MTP and Flash-Next; Q4 pp 3582/3584 → 3577/3569, tg 58.0/59.2 →
59.2/59.2; Flash-Next pp 1529 (stalled arm)/1909 → 1917/1908, tg 31.9/31.9
→ 31.9/31.9.

## Gorgon Halo (`gfx1151`, Radeon 8065S)

**These rows are the Strix Halo values above, copied, not measured on Gorgon
Halo.** The next Gorgon Halo run replaces them. In the last run on a Gorgon Halo
host (Ryzen AI Max+ PRO 495, Radeon 8065S; `f87cc9d2`, December 18, 2026), AR
decode at 4,096 tokens was 55.4 tok/s with UD-Q4_K_XL. llama.cpp was not run on
this platform; its cells and the gain cells read `TODO`.

### UD-Q4_K_XL, single user, autoregressive

<!-- bench:single-ar-q4@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,584.93 | TODO | TODO | 74.61 | TODO | TODO |
| 8,192 | 3,547.08 | TODO | TODO | 74.61 | TODO | TODO |
| 12,288 | 3,536.56 | TODO | TODO | 74.55 | TODO | TODO |
| 16,384 | 3,509.05 | TODO | TODO | 74.50 | TODO | TODO |
| 32,768 | 3,417.96 | TODO | TODO | 74.04 | TODO | TODO |
| 65,536 | 3,184.18 | TODO | TODO | 73.27 | TODO | TODO |
| 131,072 | 3,019.92 | TODO | TODO | 71.38 | TODO | TODO |
| 262,144 | 2,763.09 | TODO | TODO | 68.54 | TODO | TODO |
| 524,288 | 2,504.48 | TODO | TODO | 64.54 | TODO | TODO |
| 1,000,000 | 1,958.76 | TODO | TODO | 56.35 | TODO | TODO |
<!-- /bench -->

### UD-Q8_K_XL, single user, autoregressive

<!-- bench:single-ar-q8@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,339.88 | TODO | TODO | 54.95 | TODO | TODO |
| 8,192 | 3,315.21 | TODO | TODO | 54.84 | TODO | TODO |
| 12,288 | 3,328.99 | TODO | TODO | 54.77 | TODO | TODO |
| 16,384 | 3,297.72 | TODO | TODO | 54.74 | TODO | TODO |
| 32,768 | 3,293.79 | TODO | TODO | 51.49 | TODO | TODO |
| 65,536 | 3,053.21 | TODO | TODO | 51.15 | TODO | TODO |
| 131,072 | 2,891.91 | TODO | TODO | 53.22 | TODO | TODO |
| 262,144 | 2,702.71 | TODO | TODO | 51.71 | TODO | TODO |
| 524,288 | 2,434.75 | TODO | TODO | 49.28 | TODO | TODO |
| 1,000,000 | 1,890.90 | TODO | TODO | 45.26 | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter-q4@gorgon-halo -->
| Qwen4 35B-A3B UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 3705.25 | TODO | TODO | 135.20 | TODO | TODO | 320.26 | TODO | TODO |
| 8,192 | 3618.93 | TODO | TODO | 134.48 | TODO | TODO | 332.97 | TODO | TODO |
| 12,288 | 3626.42 | TODO | TODO | 107.75 | TODO | TODO | 288.55 | TODO | TODO |
| 16,384 | 3564.48 | TODO | TODO | 120.89 | TODO | TODO | 349.52 | TODO | TODO |
| 32,768 | 3442.85 | TODO | TODO | 145.57 | TODO | TODO | 360.01 | TODO | TODO |
| 65,536 | 3238.39 | TODO | TODO | 116.05 | TODO | TODO | 264.72 | TODO | TODO |
| 131,072 | 3038.56 | TODO | TODO | 98.93 | TODO | TODO | 315.42 | TODO | TODO |
| 262,144 | 2779.36 | TODO | TODO | 107.91 | TODO | TODO | 299.02 | TODO | TODO |
| 524,288 | 2440.91 | TODO | TODO | 101.32 | TODO | TODO | 305.59 | TODO | TODO |
| 1,000,000 | 1949.34 | TODO | TODO | 107.11 | TODO | TODO | 93.41 | TODO | TODO |
<!-- /bench -->

---

<!-- bench:single-drafter-q8@gorgon-halo -->
| Qwen4 35B-A3B UD-Q8_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 3529.58 | TODO | TODO | 80.79 | TODO | TODO | 217.80 | TODO | TODO |
| 8,192 | 3546.23 | TODO | TODO | 94.76 | TODO | TODO | 102.16 | TODO | TODO |
| 12,288 | 3485.35 | TODO | TODO | 84.77 | TODO | TODO | 230.75 | TODO | TODO |
| 16,384 | 3418.08 | TODO | TODO | 89.68 | TODO | TODO | 224.92 | TODO | TODO |
| 32,768 | 3315.29 | TODO | TODO | 81.18 | TODO | TODO | 230.96 | TODO | TODO |
| 65,536 | 3137.95 | TODO | TODO | 84.86 | TODO | TODO | 196.58 | TODO | TODO |
| 131,072 | 2950.54 | TODO | TODO | 78.14 | TODO | TODO | 216.17 | TODO | TODO |
| 262,144 | 2721.52 | TODO | TODO | 74.55 | TODO | TODO | 190.77 | TODO | TODO |
| 524,288 | 2394.52 | TODO | TODO | 70.66 | TODO | TODO | 171.69 | TODO | TODO |
| 1,000,000 | 1915.12 | TODO | TODO | 77.20 | TODO | TODO | 194.77 | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar-q4@gorgon-halo -->
| Qwen4 35B-A3B UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 74.68 | TODO | TODO |
| 2 | 117.67 | TODO | TODO |
| 4 | 194.28 | TODO | TODO |
| 6 | 261.79 | TODO | TODO |
| 8 | 311.30 | TODO | TODO |
<!-- /bench -->

---

<!-- bench:multi-ar-q8@gorgon-halo -->
| Qwen4 35B-A3B UD-Q8_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 54.98 | TODO | TODO |
| 2 | 93.50 | TODO | TODO |
| 4 | 164.66 | TODO | TODO |
| 6 | 225.22 | TODO | TODO |
| 8 | 273.58 | TODO | TODO |
<!-- /bench -->

### Multiple users, DFlash2

<!-- bench:multi-drafter-q4@gorgon-halo -->
| Qwen4 35B-A3B UD-Q4_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.88 | TODO | TODO | 349.73 | TODO | TODO |
| 2 | 156.97 | TODO | TODO | 397.49 | TODO | TODO |
| 4 | 247.26 | TODO | TODO | 546.95 | TODO | TODO |
| 6 | 283.50 | TODO | TODO | 585.42 | TODO | TODO |
| 8 | 327.69 | TODO | TODO | 619.69 | TODO | TODO |
<!-- /bench -->

---

<!-- bench:multi-drafter-q8@gorgon-halo -->
| Qwen4 35B-A3B UD-Q8_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 80.01 | TODO | TODO | 227.73 | TODO | TODO |
| 2 | 132.46 | TODO | TODO | 254.52 | TODO | TODO |
| 4 | 204.71 | TODO | TODO | 280.20 | TODO | TODO |
| 6 | 203.18 | TODO | TODO | 291.96 | TODO | TODO |
| 8 | 236.21 | TODO | TODO | 297.25 | TODO | TODO |
<!-- /bench -->

### Loading time

<!-- bench:loading@gorgon-halo -->
| Qwen4 35B-A3B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 4.58 | TODO | TODO |
| UD-Q8_K_XL | 9.65 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory-q4@gorgon-halo -->
| Qwen4 35B-A3B UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 33.32 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 37.51 | TODO | TODO |
<!-- /bench -->

---

<!-- bench:memory-q8@gorgon-halo -->
| Qwen4 35B-A3B UD-Q8_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 49.70 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 53.86 | TODO | TODO |
<!-- /bench -->

## Updated MTP head and DFlash2 GGUF

As of December 7, 2026: release build of the change that installs the
DFlash2 GGUF from `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (`66d7eb47`) and
Unsloth revision `400b9113` (Qwen's December 7 MTP update; shard 1 of each
quant and the separate MTP files changed). UD-Q4_K_XL, the harness of the
next section (21 prompts of 384 tokens at 1-8 users, then one user at
depth, then four users at 32K; `--sessions 8 --context 73728`, greedy,
thinking off). Servers alternated old built-in MTP (`85a51187`), new
built-in MTP, new separate `mtp-Qwen4-35B-A3B-Q8_0.gguf`, DFlash2, then the
reverse; the two rounds of each mode agree within 1.5 %. All 31 outputs are
the same text in all four modes.

| Users | MTP, old head | MTP, new built-in | MTP, new Q8_0 file | DFlash2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 103.4 | 124.6 | 124.0 | 134.6 |
| 2 | 135.5 | 156.8 | 156.0 | 171.3 |
| 4 | 167.1 | 188.9 | 187.3 | 206.8 |
| 8 | 203.5 | 219.6 | 217.5 | 241.9 |

Tokens per step at one user: old MTP 2.70, new built-in 4.04, new file
4.12, DFlash2 4.46.

| Depth (prompt tokens) | Question | MTP, old | MTP, new built-in | MTP, new file | DFlash2 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7,957 | code | 101.5 | 134.1 | 133.1 | 141.0 |
| 7,952 | summary | 99.3 | 120.0 | 122.9 | 114.6 |
| 30,133 | code | 103.7 | 135.5 | 139.0 | 144.3 |
| 30,128 | summary | 102.6 | 122.7 | 121.3 | 107.9 |
| 56,033 | code | 103.3 | 146.0 | 143.1 | 149.2 |
| 56,028 | summary | 100.8 | 123.0 | 122.1 | 104.6 |

Four users at 32K, aggregate: old MTP 145.7, new built-in 159.7, new file
160.1, DFlash2 154.9. The new head gains 8-21 % over the old at 1-8 users
and 21-41 % at depth; DFlash2 stays
ahead on short prompts (+8-10 %) and code at depth (+2-7 %), and the new MTP
now leads summaries at depth (+5-18 %) and four users at 32K (+3 %). The
GGUF drafter is byte-identical to what the removed startup quantization
produced from RadixArk's checkpoint, so DFlash2 matches the previous
section's numbers (C1 134.6 both).

## DFlash2 against MTP: users and depth

As of December 7, 2026: release build of the DFlash2 branch, UD-Q4_K_XL,
RadixArk's checkpoint loaded with `--dflash-model` (quantized at startup),
MTP from the built-in head; `--sessions 8 --context 73728`, HTTP, greedy
(temperature 0, presence penalty 0), thinking off. Servers alternated MTP,
DFlash2, DFlash2, MTP; the two rounds of a mode agree within 1.5 %. Every
output is the same text in both modes, every round and every user count.

21 prompts (two each of code, JSON, repetitive output, math and SQL, and
the 27B speculative corpus), 384 tokens, sent by 1-8 clients; aggregate
tokens/s over wall time:

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 98.7 | 129.1 | +31 % |
| 2 | 130.7 | 163.3 | +25 % |
| 4 | 158.5 | 191.9 | +21 % |
| 8 | 184.9 | 219.9 | +19 % |

Context depth (the repository's documentation as the prompt, a question
after it, 256 tokens; decode tokens/s):

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 100.1 | 144.3 | +44 % |
| 7,952 | Summary | 97.8 | 134.2 | +37 % |
| 30,133 | Python script | 97.9 | 140.8 | +44 % |
| 30,128 | Summary | 96.0 | 105.5 | +10 % |
| 56,033 | Python script | 101.5 | 144.3 | +42 % |
| 56,028 | Summary | 93.0 | 102.7 | +10 % |

Four users at 30K tokens (four questions, one document): 141.2 against 155.8
tokens/s aggregate (+10 %).

UD-Q8_K_XL, same runs (branch merged with the UD-Q8_K_XL support):

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 59.0 | 77.0 | +31 % |
| 2 | 79.7 | 91.8 | +15 % |
| 4 | 89.5 | 101.8 | +14 % |
| 8 | 99.4 | 114.1 | +15 % |

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 60.9 | 90.8 | +49 % |
| 7,952 | Summary | 58.4 | 68.5 | +17 % |
| 30,133 | Python script | 59.6 | 88.0 | +48 % |
| 30,128 | Summary | 60.4 | 70.4 | +17 % |
| 56,033 | Python script | 62.8 | 89.7 | +43 % |
| 56,028 | Summary | 58.0 | 61.1 | +5 % |

Four users at 30K tokens: 84.3 against 88.9 tokens/s aggregate (+5 %).

## Text LoRA overhead (December 7, 2026)

UD-Q4_K_XL on gfx1151 in the balanced power profile, engine API, each adapter
at scale 1e-20 against no selection on fresh sessions: a 2,048-token prefill
followed by 32 greedy tokens in AR and with the built-in MTP head. Seven
alternating pairs, the first dropped; IDs and MTP acceptance (25/25) matched
in every pair. Median paired changes (adapted targets run without decode
graphs):

| Adapter | Sites | Prefill | AR decode | MTP decode |
| --- | --- | ---: | ---: | ---: |
| UnderTides, rank 3 | 80 dense | +2.8% | +2.4% | +0.7% |
| nchapman, rank 1 | 44 dense, 22 routed | +5.9% | +2.5% | +0.8% |
| SC117 P3, rank 2 | 52 dense, 26 routed | +7.8% | +2.7% | +1.2% |
| rockerBOO trial-217, rank 50 | 80 dense | +18.6% | +13.1% | +5.3% |

Routed stacks cost mostly in prefill, where each one updates eight rows per
token. At scale 1, measured for SC117 and trial-217 only, prefill and AR
decode stayed within 0.2 points. MTP decode rose to +1.8% for SC117 (25/25
drafts accepted) and +14.9% for trial-217, whose 24/24 against stock's 25/25
costs one more verification cycle.

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 128 greedy tokens with top-5 logprobs. rockerBOO trial-217 ran at scale 1. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 8 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| trial-217, rank 50 | 602.76 → 542.62 (-9.97%) | 674.29 → 610.87 (-9.41%) | -0.08% / -0.08% |

With two simultaneous streams, one stock and one trial-217 at scale 1, the client measured 35.96 → 34.51 ms/token for stock and 34.95 → 33.47 for trial-217. Each stream generated 96 tokens on a two-session server. The interval from the first to the last text chunk divided by 95 includes waiting for the other selection. All 8 measured requests recorded 0 ms of desktop GPU time.

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change, both with the revised F16 storage cutoff, served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. trial-217 ran at scale 1. All 160 trial-217 tensors now fit F16, so all 80 rank-50 dense pairs take the tile. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. In the refreshed run the maximum desktop GPU time per request was 0 ms (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| trial-217, rank 50 | 604.19 → 557.02 (−7.80%) | 678.51 → 626.43 (−7.68%) | −0.05% / +0.08% |

With trial-217 at scale 1, all six pairs returned the same greedy tokens and text, with different logprobs. See [quality](QUALITY.md#tiled-text-lora-prefill-december-12-2026).

## Indexed text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds of the dense and indexed tile builds served the same two prompts as the dense tile above. Each leg started a fresh one-session server with 16,384 tokens of context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. The table gives mean times and mean paired changes for two pairs per adapter in opposite order. The 16 measured requests recorded at most 3.28 ms of desktop GPU time each.

| Adapter at scale 1 | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| Synthetic, rank 16 | 596.78 → 554.50 (−7.09%) | 668.24 → 616.09 (−7.80%) | +0.01% / +0.06% |
| SC117 P3, rank 2 | 563.94 → 562.39 (−0.28%) | 634.39 → 636.72 (+0.37%) | −0.12% / +0.02% |

SC117 P3 has 26 expert down stacks and 52 dense targets. All four adapted replies matched byte for byte in the choices field, including logprobs. Trial-217 has no routed stacks. The synthetic adapter targets only SC117's 26 expert stacks, with F16 factors and alpha 16. In file order, draw FP32 standard normals from NumPy `default_rng(64)`, scale A by `1/sqrt(512)` and B by `0.02/sqrt(16)`, then round to F16. All four synthetic pairs matched in greedy text and tokens and differed in logprobs. See [quality](QUALITY.md#indexed-text-lora-prefill-december-12-2026).

At the 512 → 2,048 expert down projection (256 experts), `low_rank_bench --indexed` on those trees measured mean hot times in ms for 16,384 slots of 1.981 → 1.986 at rank 4, 2.352 → 2.031 at rank 5, 3.580 → 1.925 at rank 16 and 20.700 → 2.263 at rank 64. Two pairs in opposite order used random expert IDs, F16 factors, FP32 input and output and a padded slot map built before timing. The model uses F16 input and output.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 518.6 | 582.1 | 17.49 / 17.92 |
| OS-Software Uncensored Heretic, rank 200 at 40 dense sites | 540.2 (+4.2%) | 603.1 (+3.6%) | +0.73 / +0.88 |
| OS-Software Heretic v2 Japanese fix, ranks 200–265, rank-2 routed down, `output.weight` removed | 560.1 (+8.0%) | 629.4 (+8.1%) | +0.80 / +0.97 |

Both files are F32. Under the [factor storage rule](../../../cli/text.md), 386 values in 65 Heretic tensors and 484 values in 65 Japanese fix tensors round to zero. All 80 and 98 tensors respectively are stored as F16, using 69,632,000 and 117,596,160 bytes. All 40 and 35 dense pairs take the tile. The Japanese fix’s 14 routed pairs keep the original kernel at rank 2.

## Attention and GDN input adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders. Each had one session, context 16,384 and four adapters registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was off, with zero reused tokens and snapshot capture enabled.

The three prompt-length columns give AR prefill time at the indicated prompt lengths, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens. The rank-1, 32 and 96 files are synthetic F16 pairs on every new input site with alpha equal to rank. Zero B forces the adapted routes at rank 1, so it includes the low-rank launches and eager decode. The two nonzero synthetic files and the stripped adapter can change the continuation and the acceptance rate.

On Qwen4 the runs used built-in MTP and the gufo-org Q4_K_M DFlash2 drafter. The stripped file omits 80 shared-expert gate and up pairs from `Andrew-Cocchi/Elia-Qwen4-35B-A3B-GGUF`'s Decision LoRA. The remaining 140 pairs cover 60 inputs and 80 outputs. The 30 fused `attn_qkv_gate` pairs are rank 192 and the rest are rank 96. The synthetic rank-96 file uses rank 96 even for the fused pairs.

### Qwen4 35B-A3B UD-Q4_K_XL

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 211.9 | 605.8 | 1175.4 | 17.28 | 9.77 | 82/96 (85.4%) | 6.97 | 100/104 (96.2%) |
| Zero B, rank 1 | 222.4 (+4.9%) | 666.2 (+10.0%) | 1293.6 (+10.1%) | 17.92 (+0.64) | 9.97 (+0.20) | 82/96 (85.4%) | 7.10 (+0.14) | 100/102 (98.0%) |
| Rank 32 | 217.9 (+2.8%) | 680.8 (+12.4%) | 1317.9 (+12.1%) | 18.06 (+0.78) | 10.29 (+0.52) | 80/98 (81.6%) | 6.92 (−0.05) | 102/104 (98.1%) |
| Rank 96 | 221.0 (+4.3%) | 689.3 (+13.8%) | 1337.6 (+13.8%) | 18.40 (+1.12) | 10.71 (+0.94) | 78/94 (83.0%) | 6.98 (+0.02) | 104/114 (91.2%) |
| Elia Decision stripped | 234.1 (+10.5%) | 727.2 (+20.1%) | 1419.5 (+20.8%) | 19.49 (+2.21) | 10.70 (+0.93) | 82/94 (87.2%) | 6.96 (−0.01) | 106/108 (98.1%) |

### Qwen4 35B-A3B UD-Q8_K_XL

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 327.6 | 731.4 | 1380.8 | 25.79 | 14.41 | 80/94 (85.1%) | 9.16 | 102/104 (98.1%) |
| Zero B, rank 1 | 427.8 (+30.6%) | 777.8 (+6.4%) | 1447.6 (+4.8%) | 26.07 (+0.28) | 14.54 (+0.13) | 80/94 (85.1%) | 9.36 (+0.20) | 102/104 (98.1%) |
| Rank 32 | 422.3 (+28.9%) | 792.1 (+8.3%) | 1470.2 (+6.5%) | 26.22 (+0.43) | 14.90 (+0.50) | 80/102 (78.4%) | 9.36 (+0.20) | 102/102 (100.0%) |
| Rank 96 | 427.9 (+30.6%) | 801.7 (+9.6%) | 1489.1 (+7.8%) | 26.53 (+0.74) | 14.92 (+0.52) | 80/96 (83.3%) | 9.24 (+0.08) | 104/106 (98.1%) |
| Elia Decision stripped | 432.6 (+32.0%) | 840.9 (+15.0%) | 1575.5 (+14.1%) | 27.77 (+1.98) | 15.81 (+1.41) | 78/88 (88.6%) | 9.91 (+0.76) | 102/104 (98.1%) |

On Q4, stripped Elia added 20.8% at 4,096 tokens and 2.21 ms/token in AR. DFlash2 accepted 106 of 108 proposals, with paired time changes of −0.05 and +0.03 ms/token. On Q8, the largest prefill cost was at 512 tokens, where zero B already added 30.6% and Elia added 32.0%. At 4,096 tokens these fell to 4.8% and 14.1%. Two legs on a single continuation give little information about acceptance on other prompts.

On both bases stock and zero B returned byte-identical choices including top-5 logprobs at every length. At 512 tokens AR, MTP and DFlash2 also agreed byte for byte for each selection. On Q8 all three nonzero files changed the top-5 logprobs while preserving the greedy tokens on that prompt.

## Shared-expert gate and up adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders, with the AR prompt lengths reversed as well. Each had one session, context 16,384 and every file of the table registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was disabled with `cache_prompt: false` and snapshot capture stayed enabled; every response reported zero reused tokens.

The three prompt-length columns give AR prefill time, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens over both legs. A stripped file is the original without its shared-expert gate and up pairs; its other tensors and alpha are byte-identical to the original. The stripped Elia file is the one measured for the [input sites](#attention-and-gdn-input-adapters-december-12-2026). The stripped AntiSlop file is new here. A layer with a gate or up update runs its shared projections, updates and SwiGLU separately in decode and verification. These figures are paired adapter costs on one prompt; they do not qualify stock speed or speculative acceptance for output-only adapters.

The runs used built-in MTP and the gufo-org Q4_K_M DFlash2 drafter on UD-Q4_K_XL. `Andrew-Cocchi/Elia-Qwen4-35B-A3B-GGUF`'s Decision LoRA has 220 F16 pairs; the whole file adds 80 rank-96 shared gate and up pairs on all 40 layers to the 140 of the stripped one. `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA` (v2 file) has 84 rank-32 F32 pairs with alpha 64 on 28 layers; the stripped file keeps only its 28 shared down pairs.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 208.5 | 588.1 | 1152.0 | 17.30 | 9.76 | 82/96 (85.4%) | 6.98 | 100/104 (96.2%) |
| Elia Decision stripped | 230.6 (+10.6%) | 711.1 (+20.9%) | 1388.2 (+20.5%) | 19.39 (+2.09) | 10.69 (+0.93) | 82/94 (87.2%) | 6.95 (−0.04) | 106/108 (98.1%) |
| Elia Decision whole | 231.8 (+11.2%) | 729.6 (+24.1%) | 1432.8 (+24.4%) | 20.25 (+2.95) | 10.92 (+1.16) | 82/92 (89.1%) | 7.15 (+0.16) | 106/108 (98.1%) |
| AntiSlop stripped | 206.4 (−1.0%) | 590.6 (+0.4%) | 1158.8 (+0.6%) | 17.49 (+0.19) | 9.81 (+0.05) | 82/96 (85.4%) | 7.02 (+0.04) | 100/102 (98.0%) |
| AntiSlop whole | 208.4 (−0.1%) | 598.3 (+1.7%) | 1180.9 (+2.5%) | 17.93 (+0.62) | 9.74 (−0.02) | 82/90 (91.1%) | 7.09 (+0.11) | 100/102 (98.0%) |

Paired in each leg, whole minus stripped Elia was +3.3% and +3.1% of prefill at 4,096 tokens, +0.84 and +0.87 ms/token in AR, +0.23 in MTP in both legs and +0.23 and +0.17 in DFlash2. For AntiSlop it was +2.1% and +1.7%, +0.38 and +0.49, −0.10 and −0.03, and +0.05 and +0.09. Each selection returned the same choices, top-5 logprobs included, in both legs and all three modes. AntiSlop kept stock's greedy tokens on this prompt and changed the top-5 logprobs.

## Deep prompt-row selection, December 20, 2026

`gufo bench -m UD-Q8_K_XL -p 2048 -n 32 -d <depth> -r 1` (tg8 at 128K and
256K), release builds of main `c36468e50` and the candidate, mixer (Strix Halo
128 GB), one model process, candidate then main in the same session. Greedy
output hashes are identical to main at 256K, 512K and 1M (128K was compared
at different generation lengths).

| Depth | main pp2048 | deep selection pp2048 | Change | main tg32 | deep tg32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 2,975 | 2,994 | +0.6% | 43.43 | 43.39 |
| 256K | 2,700 | 2,749 | +1.8% | n/a | n/a |
| 512K | 2,210 | 2,496 | +12.9% | 41.60 | 41.12 |
| 1M (1,044,480) | 1,557 | 2,061 | +32.4% | 38.94 | 38.81 |

Decode is unchanged by this path (it only runs for prompt passes wider than
eight rows). Single runs; the 512K and 1M gains are well above the run-to-run
spread seen on main (128K 2,975–3,100).

## Image encoding, December 26, 2026

The encoder is shared: see the [27B page](../qwen3.8-27b/BENCHMARKS.md#image-encoding-december-26-2026)
for its times and for the time to the first token with UD-Q4_K_XL and UD-Q8_K_XL.
