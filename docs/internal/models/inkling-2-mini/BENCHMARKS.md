# Inkling 2 Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 10.1. Unsloth
`UD-Q4_K_XL` (revision `8078d149`) with its Q8_0 DSpark drafter. HTTP, greedy,
thinking off (Inkling may still think briefly). Gufo `1d61903a` (November 26, 2026); llama.cpp
`4c92c5bfb` ROCm (November 24, 2026). Positive gain favors Gufo. **TODO**
means unmeasured.
[Quality and measurement details](QUALITY.md#benchmark-method)

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2295.93 | 346.56 | +562.5% | 47.42 | 21.95 | +116.0% |
| 4,096 | 2170.23 | 275.54 | +687.6% | 45.95 | 21.11 | +117.7% |
| 8,192 | 2104.73 | 236.43 | +790.2% | 44.49 | 20.26 | +119.6% |
| 12,288 | 2053.84 | 207.41 | +890.2% | 43.17 | 19.61 | +120.1% |
| 16,384 | 1996.69 | 185.51 | +976.3% | 42.00 | 18.76 | +123.9% |
| 32,768 | 1818.12 | 129.53 | +1303.6% | 37.95 | 15.88 | +139.0% |
| 65,536 | 1550.29 | 78.20 | +1882.5% | 31.91 | 12.11 | +163.5% |
| 131,072 | 1189.05 | 42.46 | +2700.4% | 24.32 | 7.74 | +214.2% |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DSpark

Shared pp, separate mixed/repetitive tg and gains. pp is the highest measured
rate per engine and depth across both text types. With thinking off Inkling
still thinks first, so the 128 timed tokens are its thought and the repetitive
task does not reach the copy. Output equals AR at every depth (reasoning
included). llama.cpp cannot load the DSpark drafter: N/A.

<!-- bench:single-dspark -->
| Inkling 2 Mini UD-Q4_K_XL DSpark<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2298.49 | N/A | N/A | 59.35 | N/A | N/A | 63.63 | N/A | N/A |
| 4,096 | 2158.32 | N/A | N/A | 57.55 | N/A | N/A | 56.05 | N/A | N/A |
| 8,192 | 2101.51 | N/A | N/A | 59.46 | N/A | N/A | 59.03 | N/A | N/A |
| 12,288 | 2045.97 | N/A | N/A | 63.26 | N/A | N/A | 57.14 | N/A | N/A |
| 16,384 | 1985.45 | N/A | N/A | 52.87 | N/A | N/A | 57.94 | N/A | N/A |
| 32,768 | 1812.56 | N/A | N/A | 54.10 | N/A | N/A | 50.10 | N/A | N/A |
| 65,536 | 1541.95 | N/A | N/A | 44.71 | N/A | N/A | 40.98 | N/A | N/A |
| 131,072 | 1181.88 | N/A | N/A | 35.96 | N/A | N/A | 31.51 | N/A | N/A |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-dspark.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 47.52 | 22.89 | +107.6% |
| 2 | 83.32 | 34.78 | +139.6% |
| 4 | 117.68 | 51.70 | +127.6% |
| 6 | 134.26 | 62.26 | +115.6% |
| 8 | 189.74 | 68.33 | +177.7% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark

Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding. Output
equals the isolated AR reference at every concurrency. llama.cpp: N/A, as
above.

<!-- bench:multi-dspark -->
| Inkling 2 Mini UD-Q4_K_XL DSpark<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 57.80 | N/A | N/A | 63.13 | N/A | N/A |
| 2 | 103.04 | N/A | N/A | 100.40 | N/A | N/A |
| 4 | 144.92 | N/A | N/A | 154.28 | N/A | N/A |
| 6 | 157.05 | N/A | N/A | 167.81 | N/A | N/A |
| 8 | 196.54 | N/A | N/A | 194.71 | N/A | N/A |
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

## Loading time

C1, capacity 262,144, DSpark. Cold model files (`POSIX_FADV_DONTNEED`) to HTTP
readiness. llama.cpp: N/A (it cannot load the drafter).

<!-- bench:loading -->
| Inkling 2 Mini UD-Q4_K_XL<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 3.88 | N/A | N/A |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, capacity 133,121, AR, no projector. llama-server preallocates its KV
cache, so its footprint does not grow with the prefix.

<!-- bench:memory -->
| Inkling 2 Mini UD-Q4_K_XL AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 28.57 | 36.97 | +29.4% |
| 16K prefix, pp4096 + tg128 | 30.35 | 37.49 | +23.5% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)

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

## Q8_0 K/V cache (December 2026)

Q8_0 K/V storage is the model's default since December 2026 and `--kv-dtype
f16` selects the fp16 rows measured here as the control
([quality](../inkling-2-mini/QUALITY.md#q8_0-kv-cache)). It stores the
persistent K/V rows in Q8_0 blocks. Measured December 5, 2026 on
AMD Ryzen AI MAX+ 392 w/ Radeon 8060S (`gfx1151`), 64 GB unified LPDDR5X at
8533 MT/s (61 GiB visible to the system, 56 GB GTT), platform power profile
`performance` (the same runs on `balanced` are about 10% slower); measured DRAM
ceiling 240.55 GB/s read and 220.96 GB/s write
(`tools/bench/gfx1151_peak.hip`)
— not the 128 GB variant the earlier rows in this file were recorded on. Main
`1f7792ba` and the change, both the `gpu-test` CMake preset (RelWithDebInfo,
`-DNDEBUG` engine libraries), `inkling2_bench`, UD-Q4_K_XL, one process per
run, greedy, 32 decode tokens after the prefill.
The fp16 rows of the change run main's code path unchanged (every Q8_0
addition is a compile-time `if constexpr (Q8)`/`template<bool Q8>` branch,
`false` here), and its logits hashes at this base are
`c65e3543c90fead9` at 2,048, `1cf2c6de77287883` at 32,768,
`b41e68d50b84e361` at 131,072 and `427fea1003e7084a` at 200,000 — identical
across runs; the Q8_0 rows hash differently, as different state must.

| Depth (tokens) | pp f16 | pp q8_0 | tg f16 (tok/s) | tg q8_0 (tok/s) | tg gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2,582 | 2,509 | 47.6 | 48.2 | +1.1% |
| 32,768 | 2,423 | 2,343 | 37.7 | 40.3 | +6.9% |
| 131,072 | 1,801 | 1,711 | 24.4 | 30.7 | +25.9% |
| 200,000 | 1,524 | 1,434 | 19.7 | 26.1 | +32.9% |

Medians of two runs per cell, alternating the dtype order between passes. This
machine's own spread was 2 to 5% on prefill and 1 to 4% on decode between the
passes (its clocks drift over the 40 minutes a sweep takes), so differences
under a few percent are not resolved.

A second gfx1151 machine (Ryzen AI Max+ 395, 128 GB, `balanced`, reported in
#1603) reproduced the memory side: 2.3 GiB less GPU memory at load, cached
prompts 46 to 47% smaller (125K prose 2.59 against 4.84 GB), prefill 2.2 to
3.7% lower (125K prose 1,846 against 1,917 tok/s), and plain decode 17.6%
faster at 63,000 tokens against 6.9% here at 65,536. That gap is the argument
below in miniature: the same bytes are a larger fraction of a machine with
more bandwidth headroom.

What transfers to other hardware: the decode gain is **bytes moved**, not
instructions. Halving the K/V rows cuts the attention's DRAM traffic in half,
so the speedup follows wherever decode is bandwidth-bound (here from about
100,000 tokens: 6.55 GB of K/V per token). A GPU with faster memory lowers the
absolute milliseconds but keeps the ratio while the same bytes per token rule,
and a machine with less RAM than this 64 GB one gains more than the speed
(17 KiB per token instead of 32 KiB decides what fits at all; below, fp16 fits
only four of six full-context sessions). A discrete GPU with fast dedicated
VRAM flips the trade: its bandwidth makes the decode gain smaller in proportion
while the state still has to fit beside the weights, so there the capacity claim
matters more than the bandwidth one.

Decode is what the storage buys: at 200,000 tokens the eight global-attention
visits read 6.55 GB of fp16 K/V per token and 3.49 GB quantized, and the
measured token time falls from 50.9 to 38.3 ms. Prefill pays for it: 3 to 6%
slower with Q8_0 (medians -2.8% at 2,048, -3.3% at 32,768, -5.0% at 131,072,
-5.9% at 200,000), the dequantize in the tile load.

Memory the engine claims (`Engine::session_bytes`, what the runner multiplies
by `--sessions`), one session:

| Context | f16 per session | q8_0 per session | Saved |
| ---: | ---: | ---: | ---: |
| 200,704 | 7.223 GiB | 3.867 GiB | 3.36 GiB |
| 1,048,576 (native) | 33.098 GiB | 17.585 GiB | 15.51 GiB |

(`inkling2_kv_dtype_test --model GGUF --ids IDS --bytes-only --n <context - 100>
--decode 40` prints these; the ring grew with #1589's 6,144-token ubatch, so
rows recorded before that base are 0.3 GiB smaller.)

Server startup, `--context 200704 --sessions 6 --cache-ram-bytes off` on this
64 GB machine (56 GB GTT): fp16 logs `event=sessions_share_state sessions=6
context=200704 full_context_sessions=4
shared_state_bytes=23948593200` (only four sessions fit at full context, so
long prompts contend); q8_0 needs no sharing
(`state_outstanding_mib=18482`, 18.0 GiB). A RAM-cache checkpoint at
`inkling2_cache_test`'s 12,888-token restore point is 580.9 MiB as fp16 and
310.7 MiB as q8_0: the checkpoint holds most of the K/V.

At the model's native 1,048,576-token context one session declares 33.1 GiB of
fp16 rows (17.6 GiB as q8_0), and the runner refuses the fp16 load: its
admission cannot fit that beside the 16.4 GiB of weights on a 64 GB machine
with a 56 GB GTT and a 4 GiB host reserve. Q8_0 leaves 15.5 GiB of the
per-session state out of the ledger.

### With the DFlash2 drafter

`inkling2_bench --draft Inkling-2-Mini-DFlash2-Q4_K_M.gguf`, same build,
`--kv-dtype` on both sides, depth 3 proposals, docs text. "identical" means the
drafted output equals plain decoding's tokens on the shared prefix.

| Depth | dtype | AR (tok/s) | DFlash2 (tok/s) | accepted | tokens/cycle | identical |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | f16 | 47.72 | 52.15 | 33/90 (36.7%) | 2.10 | 64/64 |
| 2,048 | q8_0 | 48.56 | 55.22 | 35/87 (40.2%) | 2.21 | 65/65 |
| 32,768 | f16 | 38.28 | 34.19 | 28/105 (26.7%) | 1.80 | 64/64 |
| 32,768 | q8_0 | 39.59 | 35.97 | 28/105 (26.7%) | 1.80 | 64/64 |

The target's storage does not change acceptance on this text (the drafter's
own context rows stay fp16), and the two storages draft different text, so a
drafted cell's rate partly measures what got drafted: read these rows as parity
within a couple of percent. The second machine's 13-prompt geometric mean was
88.65 against 89.88 tok/s with DFlash2 (-1.4%) and 51.63 against 51.75 plain
(-0.2%), with the same text from both runs in 29 of 29 requests when the
drafter was toggled. DFlash2 is slower than AR here because the acceptance is
low on documentation prose; the previous DSpark rows were measured on chat
prompts.
