# Inkling 2 Mini quality

Strix Halo (gfx1151, ROCm 10.1), Unsloth `UD-Q4_K_XL` revision `8078d149`,
Gufo `94ef8903` and later (November 24, 2026) unless noted.

## Logits against llama.cpp

Teacher forcing over the first 9,300 WikiText-2 test tokens against llama.cpp
`94f3af3d0` on the CPU backend, same GGUF (llama.cpp's `inkling2_loop`
layout). KL over the reference's top 64 plus a tail bucket; lower is better.

| Engine | mean KL | max KL | top-1 |
| --- | --- | --- | --- |
| Gufo prefill path | 1.593e-3 | 0.179 | 97.96% |
| Gufo decode path (one token per call) | 1.609e-3 | | 98.11% |
| llama.cpp HIP backend, same file | 1.832e-3 | | 97.87% |

| Positions | Gufo prefill | Gufo decode | llama.cpp HIP |
| --- | --- | --- | --- |
| 0–1,023 | 1.134e-3 | 1.049e-3 | 1.469e-3 |
| 1,024–4,095 | 1.526e-3 | 1.585e-3 | 1.602e-3 |
| 4,096–8,191 | 1.676e-3 | 1.635e-3 | 2.001e-3 |
| 8,192–9,299 | 1.893e-3 | 2.095e-3 | 2.181e-3 |

The chunk-invariant prefill (below) changed the prefill path from 1.554e-3
(max 0.254, top-1 98.02%); the ranges move both ways, so it reads as rounding
noise. The router and loop-controller decode copies are exact BF16; the
imported extension's F16 copies scored the same within noise.

```sh
inkling2_oracle --model GGUF --text wiki.test.raw --n 9300 --tokenize-only --ids-out ids.bin
llama_dump GGUF ids.bin ref.bin 16 512            # tests/oracle/llama_dump.cpp, CPU, ~20 min
inkling2_oracle --model GGUF --ids ids.bin --ref ref.bin --n 9300 --out ours.bin [--single]
python3 src/models/inkling2/tests/oracle/compare_dumps.py ref.bin ours.bin 1024 4096 8192
```

## Tokenizer and template

The whole WikiText-2 test set tokenizes to the same 312,991 ids as
`llama-tokenize`. `inkling2_text_test` passes 8,354 tokenizer goldens (HF
tokenizer) and chat-template goldens (`transformers`). The GGUF's template is
byte-identical to the official `chat_template.jinja`.

## Exactness guarantees

Each holds bit for bit and is checked by a test:

| Guarantee | Check |
| --- | --- |
| A prompt split into any chunks, or a restored prefix plus a tail, equals one prefill | `inkling2_cache_test`: 22 chunkings of 1,853 tokens and 26 of 5,000 (1- to 1,025-token tails, splits at 2,047 to 3,000, thirds, 37-token chunks) and restores, logits and 4 decode steps; `inkling2_oracle` dumps of 9,300 tokens equal for 2,048-, 3,000-, 4,096- and 8,192-token passes |
| A restore continues as the uninterrupted session, also into a used slot | `inkling2_cache_test`, 48 tokens after 8,792 |
| Layered prefill, with decodes or prefills in its yields, equals an unsplit run | `inkling2_cache_test`, `inkling2_spec_test` (7 sessions decoding in an 8th's yields) |
| Batched decode of 2–8 sessions equals each session alone | `inkling2_spec_test`, `inkling2_bench --verify` |
| Verification rows (2–64) equal one-token decodes; greedy and seeded sampled drafted output equals AR | `inkling2_spec_test --draft`, `inkling2_bench --spec`; HTTP hashes |
| The drafter's proposals after a restore equal those of a session that prefilled | `inkling2_cache_test --draft` |

Chunk invariance needs two kernel rules on gfx1151. First, prefill attention's
16-key softmax steps start at absolute multiples of 16. Second,
`v_wmma_f32_16x16x16_f16` is not exact for zero products: the A entries that
meet a zero B entry change the result (37% of outputs in a standalone test),
while a whole zero column leaves C exact. So each row's own causal step and
its window's first step are summed on the VALU with masked V zeroed. A
one-token prompt chunk takes the prompt path; decoding uses `Engine::Decode`.

## Q8_0 K/V cache

Q8_0 is the model's default storage since December 2026; `--kv-dtype f16`
selects the fp16 cache it shipped with until then. It stores the persistent K/V
rows as Q8_0 blocks: 32 values per fp16 scale, 1,088 B per row instead of
2,048 B (`kv_layout.hpp`). December 5, 2026, `1f7792ba` plus the change,
UD-Q4_K_XL, on
AMD Ryzen AI MAX+ 392 w/ Radeon 8060S (`gfx1151`), 64 GB unified LPDDR5X at
8533 MT/s (56 GB GTT); measured DRAM ceiling 240.55 GB/s read and 220.96
GB/s write (`tools/bench/gfx1151_peak.hip`)
(the earlier rows in this file were recorded on the 128 GB variant).

Every guarantee in the table above holds **bit for bit in either storage**:
`inkling2_cache_test --kv-dtype q8_0` passes the 22 chunkings, both restores,
the layered prefills and the six in-pass checkpoints with `max |dlogit|
0.000e+00`, and `inkling2_bench --spec 2,3,4,5 --kv-dtype q8_0` reports
`mismatched 0` (verification rows equal one-token decodes, greedy and sampled).
Quantization happens on write and every reader dequantizes into the fp16
registers the fp16 path loads, so no attention, softmax or reduction order
changes; only the stored values are rounded. `inkling2_kv_contract_test` proves
that on the kernels: both decode paths (the 4-value V load, and the half-wave K
load the prefill staging calls with the same arguments) produce bit-identical
outputs and split bookkeeping to the fp16 kernel run on the cache the Q8_0 rows
dequantize to, over ring wraps, split boundaries and 1-4 row batches. Changing
either scale index by one (`lane >> 3`, `chunk >> 2`) makes it fail, which is how
its sensitivity was checked by hand.

The storage itself is checked by `inkling2_kv_dtype_test`: it reads the rows
back and requires every 32-value block whose values are not all zero to
quantize its largest value to +-127 (`d = amax/127`), which no wrong scale,
group or stride offset satisfies. 8,192 blocks checked, 8,192 saturated, 0
all-zero, over the first 16 rows of all 8 global visits (both planes); the
first three rows a decode writes pass the same check, so the decode writer's
packing is covered too. (A scale stored at a neighbouring block of the same head stays within the
invariant *and* within a few percent of the right value — a head's block scales
are close — so only the reader contract above can catch that class.)

What the rounding costs, same prompt (512-token WikiText-2 test text), fp16
run against Q8_0 run:

| Measure | Value |
| --- | --- |
| Prompt positions (256) with the same top-1 token | 253 (98.83%) |
| KL over the fp16 run's top-64 plus a tail bucket, 8 positions | mean 3.065e-3, max 1.248e-2 |
| Largest logit difference within the top 64 | 0.963 |
| Greedy decode steps (32) with the same token | 32 |

For scale: Gufo's fp16 path is 1.593e-3 mean KL from the llama.cpp teacher
(below), so the K/V rounding adds a distance of the same order as the engine
difference itself.

The same comparison over a 2,048-token prefix of the same text, 64 greedy
steps:

| Measure | 256 positions | 2,048 positions |
| --- | --- | --- |
| Positions with the same top-1 token | 98.83% | 97.51% |
| KL over the fp16 run's top-64 plus a tail bucket | 3.065e-3 | 3.207e-3 |
| Greedy steps with the same token | 32/32 | 40/64 (equal up to step 39, then one divergence) |

So the rounding is a real, measurable change, not a free win: near two
thousand tokens greedy output splits once, and there is no reason to expect
bit-equal text from the two storages.

### Second machine (Ryzen AI Max+ 395, 128 GB)

An independent run on a second gfx1151 box (platform profile `balanced`,
reported in #1603) compared four `inkling2_oracle` dumps with
`compare_dumps.py`: WikiText-2 prose (9,300 tokens) and C++ (4,096 tokens),
each through the prefill and the one-token path. With `--kv-dtype f16` the PR's
dumps are **byte-identical** to the merge base's at all four; against a
llama.cpp CPU reference, Q8_0 differs as follows (mean KL over the reference's
top-64 plus a tail bucket, top-1 agreement):

| Dump | base f16 | Q8_0 |
| --- | --- | --- |
| prose 9,300, prefill | 1.539e-3, 98.39% | 1.795e-3, 98.15% |
| prose 9,300, decode | 1.544e-3, 98.35% | 1.813e-3, 98.22% |
| code 4,096, prefill | 4.368e-3, 98.51% | 5.114e-3, 98.27% |
| code 4,096, decode | 4.192e-3, 98.51% | 4.791e-3, 98.41% |

KL is 14 to 17% higher than fp16's, i.e. 2.3 times the spread that machine's
fp16 oracle gate tolerates on prose (1.1e-4). That gate measures whether the
*same* storage still reproduces itself: run it at `--kv-dtype f16`, which is the
oracle's default, and qualify Q8_0 separately. Depth-resolved against the base
(teacher-forced, KL at the base's top-64), prose stays flat to 125,000 tokens
(1.42e-3 at 0-2,048; 1.82e-3 and 2.29e-3 at 63,000-125,000) while code grows to
about 1.7 times its first-2K value past 10,000 (4.00e-3 to 6.86e-3); top-1
stays 97.96 to 98.83% in every range. So the cost is content-dependent, not
depth-dependent.

### DFlash2 and the functional suites

`inkling2_spec_test --draft Inkling-2-Mini-DFlash2-Q4_K_M.gguf` passes with
`--kv-dtype q8_0` exactly as with fp16: 57 and 71 verification rows
(2 and 64 rows per step) with 0 mismatches, a 48-row batched decode and a
31-step/198-row batched verify with 0 mismatches, 50 of 50 drafted tokens equal
to plain decoding, 40 of 63 proposals accepted in both (63.5%), and 3
sessions' proposals equal to their lone proposals.

`inkling2_cache_test --draft ... --kv-dtype q8_0` passes every guarantee,
including "drafter context restored: 7 proposals identical"; the drafter's own
context rows stay fp16, about 120 MiB a session.

Functional suites (`tests/functional/run.py`, server
`serve llm --context 40000 --sessions 2 --cache-ram-bytes 2000000000
--speculative dflash2 --dflash-model ...`, suites `discovery`, `conversation`,
`cache`, `cache-edits`, `cache-depth`, `cache-bridge`, `state-edges`,
`prefill-scheduling`, `long-context` plus the `cache` suite's own disk,
cancellation and persistence cases): run at `f81a286a` with the fp16 baseline
recorded first, replayed with fp16 to prove it replays, then with
`--kv-dtype q8_0`. 17 of 18 suites have the same status in both; all cache,
disk, cancellation, `cache-bridge` (RAM-cache pressure and eviction) and
`cache-depth` cases pass with q8_0, so the checkpoints and restores behave as
they do with fp16. A 256-row cache chunk is 278,528 B as Q8_0 against a 2 MiB
page, so 16 of 128 chunk offsets straddle a page and are copied instead of
shared (fp16's 524,288 B tiles the page exactly); the sharing itself stays
correct, it just applies to 87.5% of the chunks instead of all of them. The one difference there was
`long-context`: its resumed case asserts a JSON reply inside a 32-token
budget, and with q8_0 the model's reasoning ran to the budget
(`finish=length`, empty text) where fp16 stopped at 187 tokens; the nearby
cached case needed 333 tokens against 155.

`#1589` then rewrote the prefill path this change shares, so the two suites it
touches were re-run at `1f7792ba` with
`--thinking-off-reasons --sampling-preset provider`:
`prefill-scheduling` and `long-context` pass with q8_0, and the fp16 replay
qualifies against its recorded baseline (both suites, timing comparison
included). `long-context` no longer differs: its resumed case answers inside
the 32-token budget with q8_0 too.

### Pi agent replay

`tests/functional/pi_agent.py` (Pi 0.87.0 from npm, Node v22.23.2) against
`serve llm --context 40000 --sessions 2 --cache-ram-bytes 2000000000
--speculative dflash2` at `f81a286a`, cases `simple`, `tools` and `edit`, five
passes each, thinking off:

| Storage | Cases passed | Wall | Tool calls | HTTP requests | Prompt tokens reused |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8_0 | 15/15 | 81.1 s | 38 | 52 | 94,980 of 99,992 (95.0%) |
| f16 | 14/15 | 85.2 s | 46 | 61 | — |

With q8_0 every task passed and no tool result was an error; the harness also
requires every follow-up request to hit the cache (`cached_tokens > 0`,
`prefill_tokens < prompt`), which holds for all 52. 37 of the 52 requests
continued the live frontier and 13 restored a RAM checkpoint. The DFlash2
drafter stayed useful in the real loop (76% of its proposals accepted on the
`simple` case, 48/63 and 55/78 on others), unlike the documentation-text
benchmark above. The f16 failure was `14-edit`, a Pi loop that made 16 tool
calls and ended on a request whose SSE carried no `usage` event; it is a
harness/model-loop artifact, not a cache result, and it did not reproduce with
q8_0.

Bottom line: the storage is qualified mechanically (bit-exact where the engine
promises exactness, self-consistent restores, all cache suites), and its
quality cost is a few 1e-3 nats of KL that surfaces as longer reasoning and a
greedy split around 2,000 tokens of history. That is the trade against 47%
less state and 26-33% faster decode at depth, which is why `q8_0` is the
default and `--kv-dtype f16` the opt-out.

## Functional suites

`tests/functional/run.py --sampling-preset provider --thinking-off-reasons`,
with DSpark, vision and a 32,768-token context: all 23 suites in
`functional/devlab.json` pass (`cache-bridge` with `--cache-ram-bytes
2147483648`). Responses are identical with and without DSpark, and across the
round's builds (85 of 85 matched requests).

Model behaviour, not Gufo: the template has no thinking-off switch, so
`enable_thinking: false` selects level 0, where the model still writes a 29- to
345-token thought (as with llama.cpp). Suites outside the Devlab list that
assert no reasoning, or exact text with thinking off, fail on that. Pi's edit
task loops on `bash` in about 1 of 12 sampled runs, as often as the
distributions predict (llama.cpp's match within 0.5 nats).

## Benchmark method

[Benchmarks](BENCHMARKS.md) come from `tools/bench/model-bench.py` with
[`artifacts/bench.json`](artifacts/bench.json): HTTP on both sides, greedy,
seed 1, thinking off. For Gufo that means `--think off`, where the model may
still think briefly; llama.cpp gets `--reasoning off`.

| | Gufo | llama.cpp |
| --- | --- | --- |
| Build | `result/bin/gufo` (`nix build`) at `1d61903a` (`.gufo-wrapped` SHA-256 `49f10edb…`), November 26, 2026 | `4c92c5bfb` (master with #32694, #32704, #32799, #32833), ROCm 10.1 build, SHA-256 `be1e917f…`, November 24, 2026 |
| Server | `serve llm --think off --max-pending-per-client 8`, DSpark `--speculative dspark --dspark-model` | `-ngl 999 -fa on --cache-reuse 0 --cache-ram 0 --jinja --reasoning off` |

Model files: `Inkling-2-Mini-UD-Q4_K_XL.gguf` (SHA-256 `e6427665…`) and
`dspark-Inkling-2-Mini-Q8_0.gguf` (`3da00cf7…`), revision `8078d149`. Platform
profile `performance`. Completion hashes cover the streamed reasoning, because
Inkling spends the timed tokens thinking. Greedy DSpark output equals AR at all
eight depths and five concurrencies.

The pinned `.#llama-cpp-reference` (b11069) predates Inkling. No llama.cpp
build loads the DSpark drafter (`joint_proj.weight` is 5,120 × 768 in the
file, 2,816 × 768 in llama.cpp's DSpark loader; the Inkling drafter's support,
llama.cpp #32218, is not merged). Its DSpark and loading cells are N/A
([`artifacts/unavailable.json`](artifacts/unavailable.json)).

```sh
FILES="--gguf Inkling-2-Mini-UD-Q4_K_XL.gguf --dspark dspark-Inkling-2-Mini-Q8_0.gguf"
python3 tools/bench/model-bench.py --model inkling-2-mini --gufo result/bin/gufo $FILES \
  run --target gufo --fresh --drop-caches "<POSIX_FADV_DONTNEED on both files>"
python3 tools/bench/model-bench.py --model inkling-2-mini $FILES run --target reference \
  --reference-binary llama.cpp/build-rocm/bin/llama-server --table single-ar,multi-ar,memory --fresh
python3 tools/bench/model-bench.py --model inkling-2-mini render
```
