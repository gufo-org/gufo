# Qwen4 35B-A3B benchmarks

Strix Halo Gufo columns as of December 24, 2026; llama.cpp as of December 4.

Gufo rows come from `gufo serve` over HTTP (`tools/bench/bench-model.py`,
release build `33cb475f`, ROCm 10.1, Strix Halo 128 GB): pp2048 + tg128 on a
cached prefix of the given depth, greedy, thinking off. Depth 0 is not
measured; the grid starts at 4,096 tokens. The llama.cpp column is
`llama-bench -fa 1` at `59b71652` and was not re-run.

<!-- bench:single-ar-q4 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,282 | TODO | TODO | 42.5 | TODO |
| 4,096 | 3,471.40 | TODO | TODO | 63.11 | TODO | TODO |
| 8,192 | 3,537.14 | 1,119 | +216.1% | 63.58 | 40.0 | +58.9% |
| 12,288 | 3,524.71 | TODO | TODO | 63.99 | TODO | TODO |
| 16,384 | 3,490.82 | TODO | TODO | 64.64 | TODO | TODO |
| 32,768 | 3,475.47 | 752 | +362.2% | 64.01 | 35.4 | +80.8% |
| 65,536 | 3,145.22 | TODO | TODO | 63.69 | TODO | TODO |
| 131,072 | 2,949.40 | TODO | TODO | 63.07 | TODO | TODO |
| 262,144 | 2,731.13 | TODO | TODO | 60.64 | TODO | TODO |
| 524,288 | 2,369.01 | TODO | TODO | 58.48 | TODO | TODO |
| 1,000,000 | 1,987.70 | TODO | TODO | 53.78 | TODO | TODO |
<!-- /bench -->

An AR decode step reads about 3.14 GB of weights, 198 GB/s at 63.1 tok/s
(depth 4,096).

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

Gufo AR rows as of December 24, 2026, measured the same way and with the same
build as UD-Q4_K_XL above; llama.cpp is `llama-bench -fa 1` at `59b71652` on the same file. The
MTP table below is from December 6 (`gufo bench`, the model file's own head).

<!-- bench:single-ar-q8 -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 1,135 | TODO | TODO | 27.4 | TODO |
| 4,096 | 3,291.55 | TODO | TODO | 49.04 | TODO | TODO |
| 8,192 | 3,262.11 | 1,013 | +222.0% | 49.96 | 26.4 | +89.2% |
| 12,288 | 3,283.60 | TODO | TODO | 49.10 | TODO | TODO |
| 16,384 | 3,206.68 | TODO | TODO | 49.88 | TODO | TODO |
| 32,768 | 3,278.43 | 705 | +365.0% | 49.51 | 24.3 | +103.7% |
| 65,536 | 2,873.58 | TODO | TODO | 49.70 | TODO | TODO |
| 131,072 | 2,831.44 | TODO | TODO | 48.42 | TODO | TODO |
| 262,144 | 2,611.35 | TODO | TODO | 47.86 | TODO | TODO |
| 524,288 | 2,315.19 | TODO | TODO | 46.45 | TODO | TODO |
| 1,000,000 | 1,847.63 | TODO | TODO | 43.34 | TODO | TODO |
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

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory, with the same workload as the
Strix Halo rows above on an earlier Gufo build (`f87cc9d2`, December 18, 2026). llama.cpp was
not run on this platform; its cells and the gain cells read `TODO`.

### UD-Q4_K_XL, single user, autoregressive

<!-- bench:single-ar-q4@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,475.42 | TODO | TODO | 55.39 | TODO | TODO |
| 8,192 | 3,432.42 | TODO | TODO | 57.38 | TODO | TODO |
| 12,288 | 3,413.99 | TODO | TODO | 59.21 | TODO | TODO |
| 16,384 | 3,368.27 | TODO | TODO | 57.14 | TODO | TODO |
| 32,768 | 3,340.84 | TODO | TODO | 58.84 | TODO | TODO |
| 65,536 | 3,115.59 | TODO | TODO | 56.24 | TODO | TODO |
| 131,072 | 2,936.10 | TODO | TODO | 57.83 | TODO | TODO |
| 262,144 | 2,616.49 | TODO | TODO | 55.81 | TODO | TODO |
| 524,288 | 2,090.83 | TODO | TODO | 53.85 | TODO | TODO |
| 1,000,000 | 1,473.24 | TODO | TODO | 50.01 | TODO | TODO |
<!-- /bench -->

### UD-Q8_K_XL, single user, autoregressive

<!-- bench:single-ar-q8@gorgon-halo -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2,722.26 | TODO | TODO | 46.54 | TODO | TODO |
| 8,192 | 2,773.00 | TODO | TODO | 46.49 | TODO | TODO |
| 12,288 | 2,798.30 | TODO | TODO | 46.31 | TODO | TODO |
| 16,384 | 2,792.81 | TODO | TODO | 46.71 | TODO | TODO |
| 32,768 | 2,831.51 | TODO | TODO | 46.52 | TODO | TODO |
| 65,536 | 2,555.92 | TODO | TODO | 46.07 | TODO | TODO |
| 131,072 | 2,651.76 | TODO | TODO | 45.70 | TODO | TODO |
| 262,144 | 2,440.80 | TODO | TODO | 44.86 | TODO | TODO |
| 524,288 | 1,992.15 | TODO | TODO | 43.47 | TODO | TODO |
| 1,000,000 | 1,441.87 | TODO | TODO | 40.85 | TODO | TODO |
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

## UD-IQ2_XXS on Strix Point, December 17, 2026

Ryzen AI 9 HX 375 (Radeon 890M, gfx1150), 32 GB, on AC. Gufo branch build
`102081b` with Unsloth's two UD-IQ2_XXS files and
`--speculative mtp --mtp-model MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (load RSS
15.5 GB). llama.cpp 1.1.1-dev (build 1, commit 88405c1) Vulkan, same first file,
`-fa on --spec-type draft-mtp --spec-draft-n-max 2`, run back to back.
Single requests through each server's chat API, thinking off, greedy. Energy
is the APU's package power (amdgpu `power1_input`, sampled every 0.5 s) minus
its idle power measured for 30 s before each mode, times the request time.

| Mode | Engine | Decode tok/s (400 out) | Net J/token | tok/s after 2K / 8K prompt | Prefill tok/s 2K / 8K | Net J, 8K request |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| power-saver | Gufo | 39.5 | 0.40 | 31.8 / 44.6 | 653 / 640 | 241 |
| power-saver | llama.cpp | 36.3 | 0.42 | 33.9 / 32.5 | 316 / 310 | 363 |
| performance | Gufo | 45.6 | 0.81 | 41.1 / 37.6 | 839 / 778 | 546 |
| performance | llama.cpp | 39.6 | 1.19 | 35.8 / 38.8 | 349 / 398 | 921 |

Draft acceptance on the 400-token answer: Gufo 269 of 452, llama.cpp 237 of
323. Decode is memory-bound and moves little between modes; prefill doubles
llama.cpp's in both, so an 8K request costs Gufo about a third less energy.
Short answers after a prompt vary with draft acceptance, request by request.

### Swift Q2_K_XL

The same day, ukisai's Swift-Qwen4-35B-A3B Q2_K_XL (a fine-tune with
UD-Q2_K_XL's layout: IQ3_XXS gate and up, IQ3_S and IQ4_XS down experts;
16.2 GB first file), power-saver. Gufo needs `--cache-ram-bytes off` on this
32 GB machine (RSS 17.6 GB). llama.cpp cannot hold the file in the 15.7 GB GPU
window: with every layer on the GPU it fails to load (`ErrorDeviceLost`),
and with layers 36 to 39's experts on the CPU the 8K request fails the same
way, so it runs with layers 32 to 39's routed experts on the CPU.

| Engine | Decode tok/s (400 out) | tok/s after 2K / 8K prompt | Prefill tok/s 2K / 8K |
| --- | ---: | ---: | ---: |
| Gufo | 40.3 | 43.1 / 47.9 | 769 / 749 |
| llama.cpp, experts of layers 32 to 39 on the CPU | 17 | 17.2 / 15.9 | 293 / 302 |

### Swift IQ2_XXS

ukisai's Swift-Qwen4-35B-A3B IQ2_XXS (UD-IQ2_XXS's layout; its second file is
the same engram file as Unsloth's), same session, power-saver. Gufo loads it at
RSS 14.9 GB with `--served-model-name Qwen4-35B-A3B`, because the file names
its model "Src". llama.cpp holds it on the GPU. Idle APU power was 4.7 W.

| Engine | Decode tok/s (400 out) | Net J/token | tok/s after 2K / 8K prompt | Prefill tok/s 2K / 8K | Net J, 8K request |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gufo | 37.7 | 0.96 | 39.2 / 50.6 | 835 / 791 | 570 |
| llama.cpp | 42.4 | 0.84 | 34.0 / 38.7 | 394 / 411 | 951 |

Draft acceptance on the 400-token answer: Gufo 220 of 420, llama.cpp 242 of
313, which is why llama.cpp decodes this short answer faster. On AC with a
full battery, the APU drew 40 to 51 W under load even in power-saver, so
these energy numbers do not compare with the table above.

## Long prompts and a coding session on Strix Point, December 18, 2026

Same machine, with the GPU memory window (TTM `pages_limit`) raised from
15.3 to 26 GiB. Same server settings as above, MTP on both engines, thinking
off, greedy.

A 152,735-token prompt (160K context), power-saver, mostly on battery
(about 17 W):

| File | Engine | Prefill tok/s | Prefill time | tok/s after | Net kJ |
| --- | --- | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS | Gufo | 592 | 4.3 min | 34.8 | 5.7 |
| UD-IQ2_XXS | llama.cpp | 181 | 14.1 min | 27.0 | 11.2 |
| Swift IQ2_XXS | Gufo | 491 | 5.2 min | 34.8 | 4.1 |
| Swift IQ2_XXS | llama.cpp | 169 | 15.1 min | 21.5 | 11.7 |
| Swift Q2_K_XL | Gufo | 489 | 5.3 min | 31.8 | 4.1 |
| Swift Q2_K_XL | llama.cpp | 160 | 15.9 min | 26.5 | 12.0 |

The Gufo UD-IQ2_XXS run was on AC. Under the performance profile Gufo
prefills the same prompt at 646 to 665 tok/s, llama.cpp at 231 to 236 tok/s.

A coding session at 64K context, with the machine otherwise idle, on AC in
power-saver, where the firmware held the APU at 17 to 20 W (idle 4.5 to 5.0 W): write an LRU cache with tests (108-token prompt, 800
tokens out), review 51.5K tokens of this repository's C++ (512 out), then two
follow-up turns that resend the conversation (512 out each). Gufo runs with
`--cache-ram-bytes off`, llama.cpp with `-np 1`.

| File | Engine | Write tok/s | Review prefill | Review tok/s | Follow-up TTFT | Session | Peak GTT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS | Gufo | 47.0 | 601 tok/s, 86 s | 47.3 | 0.3 s | 138 s | 18.1 GiB |
| UD-IQ2_XXS | llama.cpp | 43.9 | 252 tok/s, 204 s | 33.0 | 0.6 to 0.8 s | 270 s | 14.7 GiB |
| Swift IQ2_XXS | Gufo | 44.9 | 569 tok/s, 91 s | 37.6 | 0.3 s | 145 s | 18.4 GiB |
| Swift IQ2_XXS | llama.cpp | 39.9 | 240 tok/s, 215 s | 32.2 | 0.6 to 0.7 s | 282 s | 14.7 GiB |
| Swift Q2_K_XL | Gufo | 45.7 | 597 tok/s, 86 s | 36.7 | 0.3 s | 143 s | 22.1 GiB |
| Swift Q2_K_XL | llama.cpp | 37.4 | 234 tok/s, 220 s | 28.1 | 0.6 to 0.7 s | 293 s | 18.6 GiB |

Peak GTT includes about 1.2 GiB used by the desktop. Gufo's resident set is
about 1.0 GiB, llama.cpp's 2.8 GiB. Draft acceptance on the code turns is 67
to 74% for Gufo (up to 7 drafts) and 80 to 88% for llama.cpp (2 drafts).

## Stored K-quant decode rows on Strix Point, December 18, 2026

Same machine, performance profile, on AC. Paired runs of the branch at
`4c7d17a` and of the same tree with decode reading the trunk's K-quant
projections [as stored](EXPERIMENTS.md). MTP uses the Q8_0 sidecar; thinking
off, greedy. The tables above predate the change.

Decode without drafts, `gufo bench -p 2048 -n 256` (prefill is 826 to 910
tok/s in both):

| File | Before, tok/s | After, tok/s |
| --- | ---: | ---: |
| UD-IQ2_XXS | 25.8 | 31.3 |
| Swift IQ2_XXS | 25.8 | 31.3 |
| Swift Q2_K_XL | 26.1 | 28.1 |

Served chat requests at 64K context. The bench's MTP figure follows the text
its synthetic prompt continues with, which any numeric change moves, so MTP is
compared on served prompts:

| File and load | Before, tok/s | After, tok/s | Drafts kept, before and after |
| --- | ---: | ---: | --- |
| UD-IQ2_XXS, MTP, 8 prompts × 384 tokens | 49.6, 50.8 | 56.5 | 1,895 of 2,741; 1,913 of 2,842 |
| Swift IQ2_XXS, MTP, 4 prompts × 256 tokens | 49.0 | 57.6 | 703 of 1,111; 710 of 1,037 |
| UD-IQ2_XXS, two sessions at once, no drafts | 42.2 | 49.7 | |
| UD-IQ2_XXS, two sessions at once, MTP | 54.0 | 65.9 | 278 of 353; 306 of 386 |

The two-session rows are the total over both requests (256 tokens each). The
device holds 1,234 MiB more: 18,225 → 19,459 MiB of GTT with two sessions,
19,844 → 21,079 with the MTP sidecar, the desktop's 1,185 MiB included.

One launch on rotating cold weights (`qwen4exp_dense_gemm_bench 1 8 kdec`),
µs. Q8_0 is the vector kernel at 1 and 8 rows; the stored rows are the int8
WMMA GEMV at 1, 8 and 16 rows:

| Projection | Q8_0 | Q4_K | Q5_K | Q6_K |
| --- | ---: | ---: | ---: | ---: |
| 12,288 × 2,048 | 287 / 321 | 189 / 192 / 211 | 212 / 222 / 260 | 250 / 257 / 274 |
| 9,216 × 2,048 | 224 / 243 | 144 / 147 / 134 | 143 / 168 / 193 | 194 / 206 / 211 |
| 2,048 × 4,096 | 110 / 117 | 80 / 83 / 79 | 85 / 89 / 111 | 102 / 103 / 104 |
| 248,320 × 2,048 (head) | 5,500 / 5,849 | 3,037 / 3,159 / 3,346 | 4,247 / 3,960 / 4,103 | 4,377 / 4,596 / 4,791 |

## IQ experts on the F16 matrix cores on Strix Point, December 18, 2026

Same machine, idle, on AC: the branch at `57214ea` (before) against the tree
with prefill taking the IQ routed experts on the
[F16 matrix cores](EXPERIMENTS.md) (after). The two builds alternate (before,
after, after, before) after one warm-up run. The tables above predate the
change.

Prefill, `gufo bench -p 2048 -n 256` without drafts, tok/s of each run:

| File | Profile | Before | After |
| --- | --- | ---: | ---: |
| UD-IQ2_XXS | performance | 914, 906 | 1,310, 1,304 |
| Swift IQ2_XXS | performance | 908, 908 | 1,314, 1,314 |
| Swift Q2_K_XL | performance | 915, 912 | 1,246, 1,244 |
| UD-IQ2_XXS | power-saver | 713, 653 | 1,012, 972 |
| Swift IQ2_XXS | power-saver | 620, 618 | 881, 884 |
| Swift Q2_K_XL | power-saver | 632, 634 | 854, 853 |

Decode in the same runs is the same in both builds: 31.5 to 31.8 tok/s under
performance (28.5 to 28.6 for Swift Q2_K_XL) and 26.6 to 30.1 under
power-saver. The power-saver UD-IQ2_XXS runs came first, while the firmware's
power boost was still decaying.

Other prompt sizes on UD-IQ2_XXS, `gufo bench -p <tokens> -n 8`, tok/s of two
runs each:

| Prompt tokens | Profile | Before | After |
| ---: | --- | ---: | ---: |
| 16 | performance | 141, 142 | 169, 170 |
| 64 | performance | 341, 343 | 453, 452 |
| 256 | performance | 655, 654 | 1,006, 1,005 |
| 512 | performance | 714, 707 | 1,183, 1,181 |
| 8,192 | performance | 903, 892 | 1,212, 1,208 |
| 512 | power-saver | 491, 490 | 772, 774 |
| 8,192 | power-saver | 641, 640 | 853, 852 |

Served requests, measured as the
[December 17 tables](#ud-iq2_xxs-on-strix-point-december-17-2026): chat API,
MTP drafts, thinking off, greedy, one request each: 400 tokens out after a
45-token prompt, then 200 tokens out after a 2,133-token and an 8,664-token
prompt. Idle APU power was 4.9 to 5.1 W under power-saver and 5.6 to 8.1 W
under performance.

| File | Profile | Build | Decode tok/s (400 out) | Net J/token | tok/s after 2K / 8K prompt | Prefill tok/s 2K / 8K | Net J, 8K request |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS | performance | before | 42.5 | 0.94 | 54.6 / 58.3 | 718 / 758 | 654 |
| UD-IQ2_XXS | performance | after | 47.4 | 0.70 | 61.0 / 60.7 | 1,173 / 1,030 | 542 |
| Swift IQ2_XXS | performance | after | 43.7 | 0.91 | 55.7 / 58.6 | 1,085 / 1,029 | 522 |
| Swift Q2_K_XL | performance | after | 40.3 | 0.99 | 56.1 / 56.6 | 1,025 / 991 | 544 |
| UD-IQ2_XXS | power-saver | before | 46.3 | 0.61 | 58.2 / 61.8 | 732 / 759 | 403 |
| UD-IQ2_XXS | power-saver | after | 49.7 | 0.58 | 64.0 / 65.7 | 1,130 / 1,061 | 335 |
| Swift IQ2_XXS | power-saver | after | 45.5 | 0.52 | 56.9 / 59.9 | 1,079 / 980 | 288 |
| Swift Q2_K_XL | power-saver | after | 40.2 | 0.51 | 54.7 / 57.1 | 999 / 922 | 269 |

The change does not touch decode: those columns move with the APU's
temperature and with draft acceptance on the 400-token answer (UD-IQ2_XXS 231
of 406 before and 248 of 408 after, Swift IQ2_XXS 238 of 428, Swift Q2_K_XL
270 of 503). In requests this short the firmware gives power-saver 25 to 35 W,
so its rows are close to performance's (37 to 52 W, 89 to 94 °C at the end of
the 8K request); the sustained `gufo bench` runs above settle lower.

One layer's routed experts at 2,048 tokens, hot, under performance
(`qwen4exp_routed_gemm_bench 10 2048 <gate> <down> qwen4`: 256 experts, top
8, synthetic skewed routing), ms:

| Rows | Gate and up pair | Down |
| --- | ---: | ---: |
| Q4_K and Q5_1, the Q4 file's route | 7.5 to 7.6 | 4.8 to 5.3 |
| IQ2_XXS | 5.8 to 6.0 | 3.8 to 4.3 |
| IQ2_XS | 6.4 | 4.0 to 4.5 |
| IQ2_S | 6.4 | 4.4 to 4.9 |
| IQ3_XXS | 7.1 to 7.2 | 5.2 to 5.8 |
| IQ3_S | | 5.9 to 6.5 |
| IQ4_XS | | 6.1 to 6.5 |

The IQ down column is with the packed stores of the
[experiment log](EXPERIMENTS.md)'s first row, which came after the tables
above. Against their "after" build, `gufo bench -p 2048 -n 64` under
performance, tok/s of two runs each:

| File | Row-by-row stores | Packed stores |
| --- | ---: | ---: |
| UD-IQ2_XXS | 1,285, 1,286 | 1,298, 1,330 |
| Swift IQ2_XXS | 1,275, 1,294 | 1,309, 1,327 |
| Swift Q2_K_XL | 1,242, 1,241 | 1,257, 1,260 |

Long prompts, served with MTP drafts, thinking off, greedy: `dc3c2c8` (the
packed stores included) against `57214ea`, performance profile, on AC, idle
APU power 5.0 to 5.8 W, one request per cell, the two builds alternating per
file. The 51,535-token prompt is a review of this repository's C++ at a
65,536-token context (512 tokens out). The 152,735-token prompt is filler
lines with a one-sentence summary request at a 163,840-token context (up to
128 out). Prefill tok/s, with the time to the first token:

| File | 51,535 tokens, before | After | 152,735 tokens, before | After |
| --- | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS | 763 (67.5 s) | 1,039 (49.6 s) | 714 (214 s) | 943 (162 s) |
| Swift IQ2_XXS | 757 (68.1 s) | 1,025 (50.3 s) | 700 (218 s) | 924 (165 s) |
| Swift Q2_K_XL | 734 (70.2 s) | 979 (52.6 s) | 662 (231 s) | 853 (179 s) |

The 152,735-token request costs 6.5, 5.9 and 6.2 kJ of APU energy above idle
against 8.8, 8.0 and 8.0 kJ (39 to 46 W in both builds, 89 to 100 °C at the
hottest sample). Device memory is the same in both builds: 21.1 to 21.3 GB of
GTT at the 163,840-token context (24.3 GB for Swift Q2_K_XL) and 19.1 to
19.5 GB at 65,536 (22.3 GB).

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
