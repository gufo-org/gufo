# Prefill across requests

As of December 8, 2026. Status: implemented for autoregressive and MTP
sessions. DFlash2 capture, in-pass checkpoints per share and yielding
a shared pass between layer groups remain open.

## Why

Measured on `9594b1cc` with the plain Q8_0 file (`gufo bench -n 0 -r 3`):

| prompt | tok/s | pass ms | ms/token |
| ---: | ---: | ---: | ---: |
| 128 | 1,083.5 | 118.1 | 0.923 |
| 256 | 1,700.8 | 150.5 | 0.588 |
| 512 | 2,394.6 | 213.8 | 0.418 |
| 1,024 | 2,950.9 | 347.0 | 0.339 |
| 2,048 | 3,326.4 | 615.7 | 0.301 |
| 4,096 | 3,325.8 | 1,231.6 | 0.301 |

Per-pass kernel time in one 40-layer pass (`tools/prof/prof.py`):

| stage | 128 rows | 512 rows | 2,048 rows |
| --- | ---: | ---: | ---: |
| routed experts (gate, up, down) | 75.7 | 102.1 | 192.0 |
| dense F16 GEMM | 27.3 | 74.4 | 251.3 |
| W8A8 blocked GEMM | 18.8 | 28.7 | 84.1 |
| hyper-connection combine | 4.2 | 20.4 | 95.6 |
| SSM GDN prefill | 3.4 | 12.3 | 50.9 |
| attention | 0.5 | 2.6 | 21.9 |

The expert stage fits `a + b n` with `a = 72 ms` and `b = 0.0586 ms/row`
over 512 and 2,048 rows, and predicts the 128-row measurement within 5%.
Every pass below about 2,000 rows therefore pays roughly 72 ms to stream
the experts it touches: 62% of a 128-row pass, 12% of a 2,048-row pass.
Row-parallel work is charged per row; the expert stream is charged per
pass.

Sharing a pass across requests turns that fee into a per-row cost. Serial
against one pass of `k * n` rows, from the curve:

| k | n | serial ms | one pass | gain |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 128 | 236 | 151 | 1.57x |
| 4 | 128 | 472 | 214 | 2.21x |
| 2 | 256 | 301 | 214 | 1.41x |
| 4 | 256 | 602 | 347 | 1.73x |
| 2 | 512 | 428 | 347 | 1.23x |
| 4 | 512 | 855 | 616 | 1.39x |
| 4 | 1,024 | 1,388 | 1,232 | 1.13x |

The stateful per-request work that cannot be shared (attention, indexer,
SSM, PLE, KV writes) is 1 to 8% of a short pass.

Measured on the probe (ROCm 10.0 container, gfx1151, median of 3, same
chunks prefilled serially with session creation and prefix outside both
timings):

| k | n | serial tok/s | batched tok/s | gain |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 64 | 834 | 1,619 | 1.94x |
| 8 | 128 | 1,564 | 2,591 | 1.66x |
| 4 | 128 | 1,495 | 2,308 | 1.54x |
| 2 | 128 | 1,395 | 1,815 | 1.30x |
| 4 | 256 | 2,225 | 2,855 | 1.28x |
| 4 | 512 | 2,923 | 3,264 | 1.12x |
| 2 | 512 | 2,818 | 2,996 | 1.06x |
| 2 | 1,024 | 3,254 | 3,361 | 1.03x |

Every prediction above is optimistic for the wide rows: the table assumes
the whole pass is shared, while the per-chunk stateful stages and the
shortened passes are not. 4 x 128 is 1.54x, not 2.21x, and 4 x 512 is 1.12x,
not 1.39x. The prediction is close at 2 x 128 (1.57x against 1.30x
measured) and exact in shape at the short end: 4 x 64 is the best case.

## What exists

- `Executor::Forward` and `Executor::ForwardBody`
  (`rocm/executor_passes.cpp:108` and `:567`) drive one session's pass over
  one token span. `ForwardBody` holds the layer loop, the per-session
  control word, `Ple`, `LinearAttention`/`Attention`, the MoE and the head.
  Its scratch (`s_`) holds one contiguous row buffer.
- `Executor::ForwardBatchImpl` (`rocm/batch.cpp:985`) already concatenates
  up to eight sessions into shared row buffers with per-item offsets,
  per-session control words, `EnsureKv`, and batched n-gram owners. It is
  decode arithmetic only: at most `kDecodeRows` (8) rows per item, the
  batched MoE takes the `mmq` vector route rather than the wide F16 route,
  and the head writes `rows * vocab` rows into `batch_logits_`.
- The scheduler picks exactly one prefilling request per work unit
  (`sched::PrefillWork`, `runtime/sched/policy.hpp:69`) and splits a pass by
  layer groups so decoders wait about 250 ms per group.

So the row buffers, offset arithmetic, per-session controls and PLE owners
already exist for decode batches. What is missing is a prefill pass that
takes that shape and runs the wide-prefill building blocks over the
concatenated rows, with each session's stateful stages on its own segment.

## Design

Add `Executor::ForwardPrefillBatch`, modelled on `ForwardBatchImpl`
rather than on `ForwardBody`. `Forward` keeps its single-session path
untouched, and with it the graph capture, GDN chain and rollback machinery;
prefill is eager and uses none of that. The two existing layer loops
(`ForwardBody` for one session, `ForwardBatchImpl` for decode batches)
already accept that duplication.

```
struct PrefillItem {
  Session* session;
  std::span<const std::int32_t> tokens;
};
bool Executor::ForwardPrefillBatch(std::span<const PrefillItem> items,
                                   std::string* error_msg) const;
```

The new function reuses the existing prefill building blocks (`HcMix`,
`Combine`, `Dense`, `Moe`, `Attention`, `LinearAttention`, `Ple`) over
concatenated rows, and the existing per-item plumbing from
`ForwardBatchImpl`: row offsets, control words, `EnsureKv`, n-gram owners.
It validates each item (owner, context room, KV) and runs `rows` equal to
the sum over items. It does not check cancellation: the caller clears each
share's cancellation check for the pass and completes a cancelled request
after it, so one cancellation does not fail its peers.

| stage | rows | notes |
| --- | --- | --- |
| token upload, `EmbedTokens` | whole batch | one buffer, one launch |
| `HcMix` (attention and FFN) | whole batch | row-parallel |
| dense projections (`DenseF16Gemm`, W8A8) | whole batch | row-parallel |
| MoE router, shared expert, routed experts | whole batch | routing is per row |
| `Combine`, norms, activations | whole batch | row-parallel |
| `Ple` | per segment | n-gram table and conv history are per session |
| `LinearAttention` (SSM) | per segment | recurrent state and conv are per session |
| `Attention` | per segment | own KV, `start_pos`, indexer blocks |
| head (`hc_head`, `output`) | gathered rows | only each segment's `n_logits` rows |
| logits | per segment | copy each segment's last rows to its buffer |

The head is the only stage that cannot run over every row: a 2,048-row
output projection at 248,320 columns is 2 TB of logits. Batched prefill
gathers each segment's last `n_logits` rows into a small buffer and runs
the head on those, as `ForwardBody` already does with its `skipped` tail.

First version constraints: no DFlash2 capture, no in-pass checkpoints, at
most eight segments, total rows within the wide scratch. Each constraint can
be lifted later; none of them blocks the short-prompt case, which is where
the fee is.

## Slices

| slice | change | acceptance |
| --- | --- | --- |
| 1 | `ForwardPrefillBatch` with one item, AR only | logits and greedy tokens identical to `Forward`, `bench` unchanged |
| 2 | N items, AR only, probe path | bit-exact against serial prefill (`rmse=0.000000`, matching argmax) at 1 x 96, 1 x 192, 2 x 48, 3 x 33/33/34, 4 x 32, 4 x 64, 5 x 20 and 8 x 32; 4 x 64 at least 1.9x, 4 x 128 at least 1.5x, 2 x 128 at least 1.25x; no gain claimed above 512 rows per chunk, where a pass is already near the single-request plateau |
| 3 | scheduler coalescing of the prefilling queue | decoder wait stays at its 250 ms target (252 ms measured, see below), C1 unchanged, 4 x 64 and 4 x 128 measured through HTTP; the coalescer must prefer short chunks, since a 512-row pass has nothing left to share (done: see below) |
| 4 | in-pass checkpoints, DFlash2 per segment | functional suite, greedy parity with serial prefill on DFlash2 |

Slice 1 adds the entry point without touching any existing path. Slice 2 is
the feature.
Slice 3 decides when it fires. Slice 4 removes the v1 constraints.

`Session::PrefillBatch` (`engine.hpp`) is slice 3's entry point: it sizes each
share from its own frontier to one pass, runs `ForwardPrefillBatch`, and
advances every frontier. It matches `Sync` bit for bit
(`qwen4_35b_a3b_prefill_batch_probe`: 2 x 96, 4 x 128, 4 x 140/141 with
prefixes in place).

MTP sessions join the pass. The draft block trails the trunk by one token,
so a share catches up its draft before the pass (`DraftCatchUp` on the
share's first token) and, after the trunk pass, runs its draft rows over its
own successors from its own row range (`MtpForward(..., kv_only)` with the
shared residual as the hidden source) and keeps its last trunk rows in the
draft window. Two pieces of cross-item state had to be retired per item: the
narrowed-input caches (`half_src_`, `q8t_src_`), which equal-sized shares
would otherwise reuse from the previous share, and each share's logits,
which now go through the session's own buffer as `Sync` leaves them, so the
following `DecodeStep` samples its anchor from the right row.

`qwen4_35b_a3b_prefill_batch_probe --mtp` checks this: one `Sync`, the same
chunk fed as a `Sync` extension after its prefix, and the shared pass all
decode the same greedy steps. The extension and the shared pass must match
exactly, since they share the prefix and the pass boundaries; the one-shot
pass may differ by a draft or two because its draft rows ran at another
width. All of 1 x 32, 2 x 32, 2 x 40, 2 x 96, 3/4/8 x 32, 4 x 64 and one-shot
cases match, logits bit for bit and draft cycles exactly.

## Scheduler coalescing

`TextModelRunner::PrefillBatch` (next to `DecodeBatch`) takes several
`experimental::TextRunnerPrefill` shares: each state at its own frontier, the whole
prompt, and how many tokens this pass may feed. `TextRunnerPool::PrefillBatch`
plans each share's chunk, prepares its lease, runs the pass, and advances
every frontier; a share that ends the prompt is decode-ready. The scheduler
groups the front of the prefilling queue when the runner implements
`experimental::TextPrefillBatch` and reports a shared pass width
(`BatchPrefillRows()`), the policy chose an unsplit unit, and the
chunks fit the width. A lone prompt with free sessions waits 1 ms for
simultaneous arrivals first.

A share cannot capture a checkpoint in place, so a request with an
intermediate checkpoint in its chunk runs its own chunk. The prompt's own
snapshot targets, the fallback and the stable boundary, end a shared chunk,
and the target is captured after the pass, as on a runner without in-pass
capture. A client that rewrites the assistant turn, as one that drops
reasoning does, reuses only the stable boundary on its next turn. The tail
after the boundary costs one more pass of weight reads. A tail narrower than
`BatchPrefillMinRows()` would run through the vector route, unlike the one
pass a serial prefill captures in place, so such a request keeps its own pass.
Chat templates usually leave such a tail, so short single-chunk chat prompts
mostly prefill serially.

A shared pass runs unsplit, so the scheduler only forms one when the policy
chose `layer_groups == 1`. Prefills that must yield to decoders keep their
groups. Each shared pass writes one `prefill_plan` line with its request and
row counts, so a log shows when the pass ran instead of several serial chunks.

Two kinds of request keep their own pass. One carries an adapter selection, a
LoRA or a steering vector: a shared pass runs the stock weights, so the request
prefills alone until the interface says how a pass applies a selection to each
share. The other has an intermediate cache checkpoint ahead of its chunk, which
a shared pass cannot capture in place. A prompt's own snapshot targets end a
shared chunk and are captured after the pass; the end of a long system message
(#1672) is one of those checkpoints, so the first chunk of a chat that repeats
a long system message runs alone and later chunks can still share.

### HTTP measurement

ROCm 10.0 container, gfx1151, Qwen4-35B-A3B Q8_0 with MTP speculative
decoding, 4 sessions, 8192 context, greedy, one new token per request, six
waves per level. Prompts are ~91 and ~150 tokens of distinct text. The
baseline is the same binary with the shared pass width forced to zero.

| level | ttft | prefill tokens/s | baseline ttft | baseline tokens/s | speedup |
| --- | --- | --- | --- | --- | --- |
| 1 x 91 | 119.3 ms | 768 | 118.2 ms | 782 | 0.99x |
| 2 x 91 | 147.9 ms | 1239 | 242.7 ms | 754 | 1.64x |
| 4 x 91 | 221.7 ms | 1659 | 537.4 ms | 683 | 2.42x |
| 1 x 150 | 141.5 ms | 1067 | 138.6 ms | 1088 | 0.98x |
| 2 x 150 | 195.5 ms | 1552 | 275.0 ms | 1094 | 1.41x |
| 4 x 150 | 305.9 ms | 2025 | 602.6 ms | 1009 | 1.97x |

The 1 ms window costs a lone prompt about a millisecond. All four prompts of
a wave finish together, so their median first token moves later while the
last one moves much earlier; throughput is the metric that improves.

### Decoder wait

Same box and model, MTP speculative, eight sessions, 8192 context. Four
requests decode a 320-token counting task while four waves of four ~91-token
prompts arrive on the free sessions, one wave every 0.8 s. A decoder's wait
is the gap between its streamed tokens; a wave's is its wall time. The
baseline is the same binary with the shared pass width forced to zero.

| | coalesced | baseline |
| --- | ---: | ---: |
| wave wall time | 291-321 ms | 757-918 ms |
| longest decoder gap during a wave | 252 ms | 213-224 ms |

A shared pass of 4 x 91 rows is about 220 ms and runs unsplit, so a decoder
that is due when the pass starts waits for the pass and the decode round it
interrupted: 252 ms, 2 ms over the 250 ms target. The serial baseline keeps
each gap lower by running four shorter passes, and takes 2.7x longer to
finish the same wave. The pass stays one scheduling unit, so the wait does
not grow with the number of prompts in the wave.

## Risks

- Sparse attention segments advance `blocks` inside a pass. A batched pass
  must compute each segment's `sparse` and `complete` from its own end, not
  the batch's, exactly as `ForwardBatchImpl` does per item.
- The wide scratch is 4.6 GiB and the row ring is 16,384 rows, so batches
  stay within `max_batch`; coalescing must cap the sum, not just each chunk.
- `EnsureKv`, `UnshareKv` and snapshot capture are per session and currently
  happen once per pass; a batched pass has to run them for every segment.
- PLE n-gram reads are per session; `ForwardBatchImpl` already passes one
  owner per item, which is the shape to reuse.
- Coalescing can delay a lone prompt behind peers. The scheduler should
  batch only when at least two requests are waiting and their chunks fit.

## Verification

The `qwen4_35b_a3b_gpu_probe` target can compare batched against serial
prefill: same prompts, one pass versus one pass per session, logits and
greedy tokens. The existing `--validate-prefill` thresholds are the bar.
Bench numbers come from `gufo bench` and from concurrent HTTP requests
against `gufo serve`.
