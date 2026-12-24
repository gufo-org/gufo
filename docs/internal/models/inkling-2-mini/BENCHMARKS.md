# Inkling 2 Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 10.1. Unsloth
`UD-Q4_K_XL` (revision `8078d149`) with the Q4_K_M DFlash2 drafter; the retired
DSpark tables used its Q8_0 DSpark drafter. HTTP, greedy, thinking off (Inkling
may still think briefly). Gufo `b6f963cf` (December 24, 2026,
`tools/bench/bench-model.py`, Nix release build), one warmed sample per point;
llama.cpp `4c92c5bfb` ROCm (November 24, 2026). Positive gain favors Gufo.
**TODO** means unmeasured.
[Quality and measurement details](QUALITY.md#benchmark-method)

Every Strix Halo Gufo row outside the retired DSpark tables was re-measured on
December 24, 2026, with GCC 16.2, ROCm 10.1, Linux 7.3.7 and the `performance`
power profile. Against the December 18 and 19 rows they replace:

- Single-user AR decode is within -0.3% to +0.3% and AR prefill 1.5–5.2%
  slower.
- DFlash2 decode is within -2.2% to +6.0% and DFlash2 prefill 0.9–6.1% slower.
- Multi-user AR is within 0.3%.

The sweep measured 34.27 tok/s AR decode at 32,768 tokens. Two repeats on their
own servers gave 39.69 and 39.77, so the row holds the first repeat. The
llama.cpp and DSpark rows are unchanged; they ran with GCC 15.3 and Linux 7.3.3,
so the gains over llama.cpp include the compiler and Linux change as well as
Gufo's code. Depth 0 is no longer measured. The 1,000,000-token rows stay
`TODO`: the server keeps at most 749,568 cached prefix tokens, so the prefix
never reaches that depth. A Gorgon Halo host's results are in
[their own section](#gorgon-halo-gfx1151-radeon-8065s).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | 346.56 | TODO | TODO | 21.95 | TODO |
| 4,096 | 2663.55 | 275.54 | +866.7% | 48.21 | 21.11 | +128.4% |
| 8,192 | 2550.24 | 236.43 | +978.6% | 46.76 | 20.26 | +130.8% |
| 12,288 | 2453.34 | 207.41 | +1082.8% | 45.45 | 19.61 | +131.8% |
| 16,384 | 2378.14 | 185.51 | +1181.9% | 44.10 | 18.76 | +135.1% |
| 32,768 | 2070.27 | 129.53 | +1498.3% | 39.69 | 15.88 | +149.9% |
| 65,536 | 1719.86 | 78.20 | +2099.3% | 33.41 | 12.11 | +175.9% |
| 131,072 | 1236.88 | 42.46 | +2813.0% | 25.22 | 7.74 | +225.8% |
| 262,144 | 795.63 | TODO | TODO | 16.99 | TODO | TODO |
| 524,288 | 474.77 | TODO | TODO | 10.28 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DFlash2

DFlash2 is the drafter `gufo model install` fetches
(`Inkling-2-Mini-DFlash2-Q4_K_M.gguf`). Measured from 4,096 to 524,288 tokens.
Decode is 1.42–2.49x the AR rows at the same depth (more at depth), and prefill
is 0.7–4.4% slower than AR.
bench.json names no llama.cpp DFlash2 setup for Inkling, so its column is AR.

<!-- bench:single-drafter -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | 21.95 | TODO | TODO | 21.95 | TODO |
| 4,096 | 2592.86 | 69.09 | 21.11 | +227.3% | 75.30 | 21.11 | +256.7% |
| 8,192 | 2439.00 | 71.28 | 20.26 | +251.8% | 66.60 | 20.26 | +228.7% |
| 12,288 | 2353.65 | 76.67 | 19.61 | +291.0% | 79.64 | 19.61 | +306.1% |
| 16,384 | 2281.57 | 68.91 | 18.76 | +267.3% | 66.43 | 18.76 | +254.1% |
| 32,768 | 2049.78 | 63.34 | 15.88 | +298.9% | 64.48 | 15.88 | +306.0% |
| 65,536 | 1674.94 | 60.63 | 12.11 | +400.7% | 60.53 | 12.11 | +399.8% |
| 131,072 | 1207.98 | 54.94 | 7.74 | +609.8% | 51.93 | 7.74 | +570.9% |
| 262,144 | 789.72 | 35.96 | TODO | TODO | 38.15 | TODO | TODO |
| 524,288 | 466.44 | 22.29 | TODO | TODO | 25.64 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter.svg)

## Multiple users, DFlash2

Same pp2048 mixed/repetitive prompts as single-user d0, tg128, context 4096 per
user. Prefill every session before timed decoding; output equals the isolated
AR reference at every concurrency. llama.cpp was not run with a drafter.

<!-- bench:multi-drafter -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 73.84 | TODO | TODO | 78.28 | TODO | TODO |
| 2 | 102.10 | TODO | TODO | 112.12 | TODO | TODO |
| 4 | 146.45 | TODO | TODO | 158.55 | TODO | TODO |
| 6 | 180.85 | TODO | TODO | 193.78 | TODO | TODO |
| 8 | 198.43 | TODO | TODO | 201.00 | TODO | TODO |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter.svg)

## Single user, DSpark (retired)

Retired: Gufo removed the DSpark drafter for Inkling on December 2, 2026
(#1573), so these November 26 rows are history, outside the comparison.
Shared pp, separate mixed/repetitive tg and gains. pp is the highest measured
rate per engine and depth across both text types. With thinking off Inkling
still thinks first, so the 128 timed tokens are its thought and the repetitive
task does not reach the copy. Output equals AR at every depth (reasoning
included). llama.cpp cannot load the DSpark drafter: N/A.

<!-- bench:single-dspark -->
_Retired: Gufo removed the DSpark drafter for Inkling 2 Mini on 2026-12-02 (#1573); DFlash2 is its only drafter. Kept as history, outside the comparison._

| Depth (tokens) | Workload | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | mixed | 2,297.69 | N/A | N/A | 59.35 | N/A | N/A |
| 0 | repetitive | 2,298.49 | N/A | N/A | 63.63 | N/A | N/A |
| 4,096 | mixed | 2,144.82 | N/A | N/A | 57.55 | N/A | N/A |
| 4,096 | repetitive | 2,158.32 | N/A | N/A | 56.05 | N/A | N/A |
| 8,192 | mixed | 2,092.95 | N/A | N/A | 59.46 | N/A | N/A |
| 8,192 | repetitive | 2,101.51 | N/A | N/A | 59.03 | N/A | N/A |
| 12,288 | mixed | 2,039.25 | N/A | N/A | 63.26 | N/A | N/A |
| 12,288 | repetitive | 2,045.97 | N/A | N/A | 57.14 | N/A | N/A |
| 16,384 | mixed | 1,985.45 | N/A | N/A | 52.87 | N/A | N/A |
| 16,384 | repetitive | 1,975.67 | N/A | N/A | 57.94 | N/A | N/A |
| 32,768 | mixed | 1,812.56 | N/A | N/A | 54.10 | N/A | N/A |
| 32,768 | repetitive | 1,747.51 | N/A | N/A | 50.10 | N/A | N/A |
| 65,536 | mixed | 1,541.95 | N/A | N/A | 44.71 | N/A | N/A |
| 65,536 | repetitive | 1,478.01 | N/A | N/A | 40.98 | N/A | N/A |
| 131,072 | mixed | 1,181.88 | N/A | N/A | 35.96 | N/A | N/A |
| 131,072 | repetitive | 1,128.95 | N/A | N/A | 31.51 | N/A | N/A |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-dspark.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 49.67 | 22.89 | +117.0% |
| 2 | 86.00 | 34.78 | +147.3% |
| 4 | 119.63 | 51.70 | +131.4% |
| 6 | 133.73 | 62.26 | +114.8% |
| 8 | 190.78 | 68.33 | +179.2% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark (retired)

Retired with the single-user DSpark table. Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding. Output
equals the isolated AR reference at every concurrency. llama.cpp: N/A, as
above.

<!-- bench:multi-dspark -->
_Retired: Gufo removed the DSpark drafter for Inkling 2 Mini on 2026-12-02 (#1573); DFlash2 is its only drafter. Kept as history, outside the comparison._

| Concurrent requests | Workload | Decoding mode | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | mixed | ar | 47.43 | TODO | TODO |
| 1 | mixed | dspark | 57.80 | N/A | N/A |
| 1 | repetitive | ar | 47.45 | TODO | TODO |
| 1 | repetitive | dspark | 63.13 | N/A | N/A |
| 2 | mixed | dspark | 103.04 | N/A | N/A |
| 2 | repetitive | dspark | 100.40 | N/A | N/A |
| 4 | mixed | dspark | 144.92 | N/A | N/A |
| 4 | repetitive | dspark | 154.28 | N/A | N/A |
| 6 | mixed | dspark | 157.05 | N/A | N/A |
| 6 | repetitive | dspark | 167.81 | N/A | N/A |
| 8 | mixed | dspark | 196.54 | N/A | N/A |
| 8 | repetitive | dspark | 194.71 | N/A | N/A |
<!-- /bench -->

![Multiple users, DSpark](artifacts/charts/multi-dspark.svg)

## DFlash2

November 30, 2026, Gufo `b4742544` (AR, DSpark and DFlash2 from the same
build), HTTP streaming chat prompts: eight short prompts (code, prose,
Italian, JSON, C++, math, rewrite, reasoning) of up to 400 tokens, or four
after 8,000 / 32,000 tokens of source code (300 tokens), or the eight in
concurrent waves of 4 or 8 with `--sessions 8` (300 tokens). tok/s is the
geometric mean of the requests' decode rates (first to last streamed token);
"total" is a wave's completion tokens over its decode span. Drafter:
`Inkling-2-Mini-DFlash2-Q4_K_M.gguf` (incoai's recipe). Greedy and seeded
sampled outputs are byte-identical to AR in every row.

| Workload | AR | DSpark | DFlash2 | DFlash2 vs DSpark |
| --- | ---: | ---: | ---: | ---: |
| One user, greedy | 52.3 | 78.7 | 93.7 | +19% |
| One user, default sampling (two runs) | 52.2 / 52.2 | 69.7 / 69.4 | 87.7 / 83.8 | +21 to +26% |
| One user, seeded sampling | 52.2 | 73.2 | 87.6 | +20% |
| One user, greedy, 8,000-token context | 46.9 | 71.4 | 84.9 | +19% |
| One user, greedy, 32,000-token context | 38.3 | 60.4 | 70.8 | +17% |
| 4 users, greedy, total (two waves) | 94.1 / 93.5 | 103.1 / 128.1 | 126.8 / 152.4 | +19 to +23% |
| 8 users, greedy, total | 124.2 | 147.3 | 174.6 | +19% |
| 8 users, default sampling, total | 121.5 | 141.3 | 160.4 | +14% |

Unseeded sampled runs of the same build differ by up to 5% (different text
each run). A proposal costs about 2.3 ms for one user, and verification is
about 92% of a cycle. At 30,000 tokens of context the eight global-attention
visits add about 5 ms per verification step (K/V read at about 215 GB/s) and
the window visits 0.7–2.4 ms (latency-bound). Rejected variants
are in [experiments](EXPERIMENTS.md#dflash2).

Long context, 8 users (November 30, 2026, later build): one request first
stores the shared context (32,000 or 64,000 tokens of source code), then the
eight prompts run as one wave with `--sessions 8` (300 tokens, greedy).
"Before" is `988bc603`, where a verification step of several sessions read
each session's K/V once per row on the eight global-attention visits;
`attn_decode_segs` now reads it once per session, as one session's
verification already did. Outputs equal AR's in every cell.

| Context | AR | DSpark (before) | DSpark | DFlash2 (before) | DFlash2 | DFlash2 vs DSpark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 tokens, total | 55.0 | 63.9 | 77.4 | 69.8 | 101.7 | +31% |
| 64,000 tokens, total | 34.9 | 35.6 | 44.4 | 37.9 | 52.2 | +18% |

At 64,000 tokens one run of the wave measured 7.3 tok/s: six requests missed
the cache (`no_compatible_boundary`) and each prefilled the whole context.
The request that prefilled the shared prefix could not store its checkpoint
(`capture_refused reason=byte_capacity`: eight sessions' live state fills the
34 GB RAM cache budget) after the older checkpoints were evicted. AR's run
refused captures too; this is the cache layer's, not the drafter's.

Short prompts with 8 users (three interleaved rounds, `--sessions 8`, 300
tokens): DSpark 139.2 on the merge base `97b2f728`, 140.0 at `988bc603`, 138.7
now (DSpark keeps the base's 16-row batched policy); DFlash2 162.3 at
`988bc603`, 160.8 now. Some runs of every build settle at about two thirds of
the drafts from the first requests on (one wave ~144 tok/s).

Single user at 131,072 tokens of context (`tools/bench/model-bench.py`,
256 tokens, mean of three; raw-copy two): DSpark 39.8 mixed / 35.0
repetitive, DFlash2 50.4 / 43.6 (+27% / +25%). Inkling spends the
`repetition` task's 256 tokens reasoning whether it may repeat the text (even
with `--think off`), so that row measures prose, not a copy. The `raw-copy`
workload (a text completion ending in "The passage above, repeated word for
word:") copies from its first token:

| raw-copy (tok/s) | DSpark | DFlash2 before | DFlash2 |
| ---: | ---: | ---: | ---: |
| 0 | 261.8 | 231.9 | 232.0 |
| 8,192 | 246.0 | 201.3 | 252.7 |
| 65,536 | 161.9 | 157.1 | 191.5 |
| 131,072 | 109.1 | N/A | 113.9 |

Prompt lookup copies once 12 generated tokens match the source; until then
the drafter proposes. The source of such a copy lies about 2,050 tokens back,
beyond DFlash2's window but within DSpark's global layer, so DFlash2 kept
about one token a cycle for 11–16 cycles where DSpark kept 1–5 for 6. With a
DFlash2 drafter a source farther back than its window now needs 6 matching
tokens (copied before drafting); nearer sources keep the 12-token rule.
Every output is unchanged, and so are the chat and code rows (code questions
62.4 / 86.5 / 72.8 against 62.4 / 85.0 / 70.2, 8K chat 84.5 against 83.7,
short chat 94.5 against 94.6).

Several users copying (raw-copy as above, each user a distinct passage after
a shared prefix, every user's context stored before the timed wave, total
tok/s): batched steps proposed copies only for sampled requests, so greedy
users drafted every copied token. Greedy users now copy first as a lone
request would (the 12-token match, or a source beyond DFlash2's window after
6), with up to every row the step has left:

| Users, context | DSpark before | DSpark | DFlash2 before | DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| 8, 0 | 161.2 | 170.5 | 144.0 | 242.6 |
| 8, 8,192 | 147.5 | 181.4 | 131.7 | 243.7 |
| 4, 65,536 | 52.1 | 140.1 | 55.6 | 181.6 |

(Eight users at 64K missed the cache: eight 66K contexts exceed the RAM cache
beside the live state.) Outputs are unchanged, and so is chat with 8 users
(short prompts 161.6 / 161.7 against 163.8 and one wave at 143.9 that drafted
a quarter less from its first requests, as some waves of every build do;
32K 100.5 against 101.7 for DFlash2, 76.6 against 77.4 for DSpark).

Repeated tokens: a 67,584-token raw completion from a coding-agent trace
ends in 584 spaces of a pytest progress line, and every mode continues with
256 tokens of eight spaces (greedy, 65,537 tokens cached). The newest
longest match of a repeated token is one token back, and copies stopped at
the end of the history: DFlash2 copied one token a cycle while the run
lasted (the drafter waits during a copy run), 116 cycles at 65.6 / 65.2
tok/s against DSpark's reported 166. A copy now continues past the history
from its own proposals (the repetition's period), sampled copies still
within the prompt: 12 cycles, 222.6 / 234.2 tok/s, the same output. Code
questions (62.5 / 86.5 / 72.8), 8K chat (84.6), short chat (94.6) and
raw-copy (231.7 / 252.8 / 191.7) are unchanged, with identical outputs.

On ~10,000-token questions about a pasted `engine.cpp` (greedy, 300 tokens)
DFlash2 is 5 to 12% behind DSpark: 62.4 / 86.2 / 70.6 against 66.2 / 96.5 /
79.9 tok/s. Both keep the same drafts per cycle there; DFlash2 verifies more
rows and its proposal costs more. Neither a narrower width, shorter prompt
lookup matches nor a longer drafter window recovers it (see
[experiments](EXPERIMENTS.md#dflash2)).

Prefill with the drafter attached, against AR from the same build (November
30, 2026, a later build than the table): fresh prompts of about 600, 2,200,
9,300 and 40,500 tokens, `max_tokens` 1, the server's `prompt_per_second`,
median of three.

| Prompt | AR | DFlash2 | vs AR (two pairs) | Before |
| --- | ---: | ---: | ---: | ---: |
| ~600 tokens | 1,614 | 1,602 | −0.7 / −0.9% | −1.5% |
| ~2,200 tokens | 2,310 | 2,267 | −1.9 / −0.2% | −2.4% |
| ~9,300 tokens | 2,244 | 2,214 | −1.3 / −1.4% | −1.3% |
| ~40,500 tokens | 2,021 | 2,015 | −0.3 / −0.6% | −1.4% |

"vs AR" gives two adjacent AR/DFlash2 pairs, the one in the tok/s columns
first; "Before" is the same comparison at `0a344103`. Runs a few minutes apart
differ by up to 2% (later runs in a sequence run slower in both modes). What
remains is the drafter's context injection: per 2,048 injected rows about
7.5 ms (`fc` and the five layers' K and V at about 31 TFLOPS, the rate of the
target's own dense prefill GEMMs) and 0.8 ms for the output norm of those
rows.

## Text adapters

As of December 11, 2026: Gufo `8f03acbf` against main `09ab80f1`, release
builds, HTTP, greedy, `--sessions 4 --context 8192 --cache-ram-bytes
2147483648`. Five prompts, three alternating rounds of three requests each,
every request with a fresh prompt prefix; medians. Stock requests were sent with both adapters
registered (`--lora-init-without-apply`). Adapters as in
[QUALITY.md](QUALITY.md#text-adapters): Pi is a rank-48 `attn_output`
adapter, the synthetic one has rank-8 `token_embd` and `ffn_down_exps` factors.

| Mode | Phase | Main | Stock | Pi | Synthetic |
| --- | --- | ---: | ---: | ---: | ---: |
| AR | Prefill, 2,028 tokens (ms) | 833.6 | 807.6 | 896.0 | 949.3 |
| AR | Prefill, 32 tokens (ms) | 103.4 | 104.5 | 106.7 | 106.8 |
| AR | Decode (ms/token) | 21.33 | 21.19 | 23.61 | 21.87 |
| DFlash2 | Decode, code (ms/token) | 9.39 | 9.74 | 11.91 | 9.87 |
| DFlash2 | Decode, counting (ms/token) | 9.95 | 9.97 | 11.76 | 12.05 |

Stock output was byte-identical to main in all 90 paired requests (both modes). Adapted
requests decode without HIP graphs. Pi's rank-48 attention update costs 11%
per AR token and the rank-8 synthetic adapter 3%. The
stock DFlash2 drafter accepts fewer tokens from an adapted target: 673 of 779
against 727 of 748 on the code prompt with Pi.

## Loading time

C1, capacity 262,144, DFlash2. Cold model files (`POSIX_FADV_DONTNEED`) to HTTP
readiness. The November 26 row it replaces (3.88 s) loaded the DSpark drafter.
llama.cpp: N/A (it could not load the DSpark drafter, and has no DFlash2 setup
here).

<!-- bench:loading -->
| Inkling 2 Mini UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 4.34 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, capacity 133,121, AR, no projector. llama-server preallocates its KV
cache, so its footprint does not grow with the prefix. The peak is the
device-global HIP counter, so it includes what was in use before the server
started: 2.38 GiB, as for the llama.cpp rows. The December 18 Gufo rows started
from 3.97 GiB, which explains the drop from 32.36 and 34.01 GiB: without it,
peaks are unchanged (pp2048 + tg128) or 0.25 GiB lower (16K prefix).

<!-- bench:memory -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 30.78 | 36.97 | +20.1% |
| 16K prefix, pp4096 + tg128 | 32.17 | 37.49 | +16.5% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

## Gorgon Halo (`gfx1151`, Radeon 8065S)

These tables come from a Gorgon Halo host: Ryzen AI Max+ PRO 495, Radeon
8065S, about 187 GiB of unified memory. They repeat the single-user AR,
multi-user AR and memory workloads above with the same Gufo build
(`04e41f8a`, December 18, 2026), Performance power profile, HTTP, greedy,
thinking off. DSpark and loading are not measured. llama.cpp was not run
on this platform, and no run is planned until its pinned reference build is
updated. Its cells and the gain cells read `TODO` because a reference result
can only be recorded from a run on this platform. The Strix Halo llama.cpp
numbers do not apply to this host.

Against the December 24 Strix Halo rows, multi-user AR is 1.4–3.0% faster. Peak
memory is 7–8% lower, but this host's counter read 0.00 GiB before the server
started against 2.38 GiB on the Strix Halo host; without that, the peaks agree
within 0.2 GiB.

The single-user AR rows from 4,096 tokens and the single-user DFlash2 rows
were measured on December 19, 2026 on `f87cc9d2`, as on the Strix Halo host.
AR rows up to 131,072 tokens are within -0.6% to +2.7% of the December 18
rows. Against the December 24 Strix Halo rows (`b6f963cf`), AR decode is
2.8–4.1% faster and AR prefill 3.3–10.2% faster; DFlash2 decode is within -1.7%
to +6.3% and DFlash2 prefill 5.1–12.9% faster.

### Single user, autoregressive

<!-- bench:single-ar@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2911.07 | TODO | TODO | 51.15 | TODO | TODO |
| 4,096 | 2751.74 | TODO | TODO | 49.55 | TODO | TODO |
| 8,192 | 2654.62 | TODO | TODO | 48.09 | TODO | TODO |
| 12,288 | 2582.72 | TODO | TODO | 46.75 | TODO | TODO |
| 16,384 | 2504.32 | TODO | TODO | 45.37 | TODO | TODO |
| 32,768 | 2239.47 | TODO | TODO | 41.02 | TODO | TODO |
| 65,536 | 1810.36 | TODO | TODO | 34.46 | TODO | TODO |
| 131,072 | 1335.31 | TODO | TODO | 26.12 | TODO | TODO |
| 262,144 | 876.84 | TODO | TODO | 17.60 | TODO | TODO |
| 524,288 | 517.96 | TODO | TODO | 10.70 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Single user, DFlash2

<!-- bench:single-drafter@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | 2725.36 | 73.41 | TODO | TODO | 77.01 | TODO | TODO |
| 8,192 | 2606.69 | 72.63 | TODO | TODO | 67.74 | TODO | TODO |
| 12,288 | 2525.70 | 78.14 | TODO | TODO | 78.32 | TODO | TODO |
| 16,384 | 2411.58 | 69.86 | TODO | TODO | 66.04 | TODO | TODO |
| 32,768 | 2186.75 | 66.82 | TODO | TODO | 65.31 | TODO | TODO |
| 65,536 | 1814.09 | 61.50 | TODO | TODO | 61.38 | TODO | TODO |
| 131,072 | 1341.81 | 56.50 | TODO | TODO | 52.90 | TODO | TODO |
| 262,144 | 875.33 | 37.63 | TODO | TODO | 39.01 | TODO | TODO |
| 524,288 | 526.83 | 22.85 | TODO | TODO | 25.81 | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

### Multiple users, autoregressive

<!-- bench:multi-ar@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 51.18 | TODO | TODO |
| 2 | 87.33 | TODO | TODO |
| 4 | 121.36 | TODO | TODO |
| 6 | 136.30 | TODO | TODO |
| 8 | 193.74 | TODO | TODO |
<!-- /bench -->

### Memory occupation

<!-- bench:memory@gorgon-halo -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 28.34 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 29.98 | TODO | TODO |
<!-- /bench -->

## DSpark after a cache restore

Greedy, 400 tokens, WikiText-2 prose plus "Summarize the text above in five
bullet points", `--context 32768`; the second and third requests restore the
whole prompt from the RAM cache. Decode tok/s, Gufo `82645e0a` (checkpoints
hold the drafter's context) against `94ef8903` (a restore dropped it).

| Inkling Q4 DSpark<br>Prompt (tokens) | Fresh (tok/s) | Restored, before (tok/s) | Restored (tok/s) |
| ---: | ---: | ---: | ---: |
| 3,875 | 76.0 | 52.7 / 53.5 | 78.1 / 76.8 |
| 15,694 | 75.8 | 50.7 / 50.8 | 76.0 / 76.3 |
| 30,177 | 57.7 | 44.2 / 44.8 | 59.4 / 60.1 |

## Split text LoRA decode (December 12, 2026)

At the 3,072 → 2,304 attention output site, the rank-48 update fell from 20.72 to 6.20 µs hot and from 27.77 to 8.99 µs after a 64 MiB cache eviction. This measures a single site with synthetic F16 factors and one FP32 input row. Both launches are included. The standalone `low_rank_bench` compared the split decode change with its parent (`--decode`) on gfx1151 in the balanced power profile. The measurements predate slot-owned scratch and the revised F16 storage cutoff. Whole-model timings above predate this change.

## Tiled text LoRA prefill (December 12, 2026)

At the 3,072 → 2,304 attention output site, a 2,048-row update at rank 64 fell from 1,475 to 155 µs with F16 input and from 1,554 to 376 µs with FP32 input (hot). At rank 16 the times were 337 → 80 and 412 → 329 µs. This measures a single site with synthetic F16 factors. The standalone `low_rank_bench` compared the split and tiled prefill builds on gfx1151 in the balanced power profile. A second dense tile build stayed within 0.4% (median per rank) of these per-site times. Whole-model timings above predate this change.

## Indexed text LoRA prefill (December 12, 2026)

At the 1,152 → 2,304 expert down projection (128 experts), the mean hot time in ms for 16,384 slots was 2.417 → 2.412 at rank 4, 2.809 → 2.061 at rank 5, 3.972 → 2.063 at rank 16 and 20.898 → 2.305 at rank 64. Two pairs in opposite order compared the dense and indexed tile builds on gfx1151 in the balanced power profile. The standalone `low_rank_bench --indexed` uses random expert IDs, F16 factors, FP32 input and output and a padded slot map built before timing. Inkling prefill uses compact F16 input and F16 output. No whole-model timing was taken for this change.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 2,309 tokens (ms) | Prefill, 2,553 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 821.2 | 888.4 | 21.34 / 21.24 |
| electroglyph uncensored (PEFT F32, rank 100, 24 attention outputs) | 832.6 (+1.4%) | 902.1 (+1.5%) | +0.56 / +0.74 |
| Synthetic rank 512 at token embedding and the first two routed down stacks | 1005.2 (+22.4%) | 1106.3 (+24.5%) | +1.18 / +1.35 |

The uncensored adapter was converted from PEFT to GGUF. Under the [storage cutoff](../../../cli/text.md), 20 values in 14 tensors round to zero. All 48 tensors are stored as F16 and all 24 pairs take the tile. Resident factors take 25,804,800 bytes.
