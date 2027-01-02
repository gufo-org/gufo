# DeepSeek V4.1 Flash on ROCm

How the `gfx1151` engine runs the streamed `UD-IQ2_XXS` build: what stays
resident, how routed experts reach the kernels, and how decode, DSpark and
prefill are organized. The expert cache, reads and prefetch are Gufo's
expert store ([RFC](../../design/expert-stream/RFC.md)); this page covers the
DeepSeek side. The measured history behind each choice is in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Model and memory

The model has 40 layers, each with 384 routed experts (top 6 plus one shared
expert); layers 0-19 are the encoder and 20-39 the decoder, and layers 1 and 14
read the Engram table. Unsloth's `UD-IQ2_XXS` quantizes routed
gate/up to IQ1_S (layers 0-9), IQ2_XXS (10-24) and IQ2_S (25-39), and routed
down to Q2_K, IQ2_XS, IQ2_XXS, IQ2_S and IQ3_XXS. `UD-Q2_K_XL` quantizes routed
gate/up to IQ2_XS (0-1), IQ2_XXS (2-14), IQ2_S (15-24) and IQ3_XXS (25-39), and
routed down to MXFP4 (0-1, 15-19), IQ2_XXS (2-4), IQ3_XXS (5-14, 30-39) and
IQ3_S (20-29). Its experts take 178.0 GiB, against 146.1 GiB, in seven slot
size classes each, so a given expert cache holds a smaller share of them.

`gufo model install deepseek41-q2` fetches the 1214 `UD-Q2_K_XL`, and
`deepseek41` the 1214 `UD-IQ2_XXS`. The shards `-0000{1..6}-of-00007.gguf`
hold 185.8 GiB, and the last is the same 125.9 GiB `Q5_K` Engram table.

`UD-Q4_K_XL` (`gufo model install deepseek41-q4`) quantizes every routed
projection to MXFP4: 268.9 GiB of experts, 17.9 MiB each, in one slot size
class. Its indexer projections are `Q8_0`, and its Engram table is a 194.6 GiB
`Q8_0` one in shard 8 of 9, before a last shard of dense tensors. The loader
finds the Engram shard as the one holding a single tensor.

| Part | Size | Where |
| --- | ---: | --- |
| Dense weights (attention, shared experts, head, router, mix) | 7.0 GiB | Device heap |
| Routed experts, 15,360 of 7.3-11.5 MiB | 146.1 GiB | SSD, cached in free memory |
| Engram table (`Q5_K` 126 GiB, `MXFP8` 189 GiB) | | SSD, rows read per token |

A decode token reads six experts in each of 40 layers, so streamed decode
depends on the route-hit rate: about 90% of resident speed needs about 99% of
routes to hit. The cache fills the memory the sessions and the prompt cache
leave, about 95-100 GiB on a 128 GiB system.

## Expert store policy

`runtime/expert_store.{h,cpp}` describes the expert tensors to Gufo's store and
sets its policy:

- **Slots by size class.** Each distinct per-layer expert size is a class; an
  expert takes a slot of its class, or the smallest larger free slot once its
  class can no longer grow.
- **Admission and eviction.** Uses decay with a half-life of 2,048 tokens of
  the layer's clock. Once the cache is full, a large prefill admits only its
  final 16 rows and its unusually frequent experts, so a scan doesn't displace
  the decode working set. The victim has the largest age / 2^class.
- **Ranking.** The cache starts filled from the built-in ranking of all
  15,360 experts (`runtime/expert_rank.inc`), or from
  `MODEL.gguf.expert-histogram` when it exists
  (`tools/models/deepseek41flash/expert_histogram.py` builds one from oracle
  routes).
- **Fit after the sessions.** The runner claims the store's memory after
  `gufo serve` has created its sessions and committed the prompt cache's
  backing, keeping 2 GiB of headroom. Below a 1 GiB host floor the idle server
  frees the cache's newest chunks first.
- **Split launches.** Batches up to 16 tokens that both hit and miss launch
  the resident experts while the misses read, then the read rows; every row
  keeps its single-launch arithmetic, so outputs are bit-identical.
- **Prefetch.** During a layer's reads the decoder runs the next layer's router
  on this layer's FFN input and reads its predicted misses in the background.
  Prefill batches of 1,024 tokens or more predict every layer. Single tokens
  and verification batches predict only in a layer that missed, where the GPU
  waits anyway, on that layer's state with the next layer's pre-mix and norm.
  They read at most two experts, after the layer's own reads are taken, with
  as many 512 KiB reads in flight as the drives finish in 1.5 ms at the rate
  measured while filling the cache (14 on one drive, 23 on two). The next layer
  keeps what it routes, even reads in flight, and drops the rest without
  waiting. The prediction's pre-mix runs on the router's stream and may overlap
  the null stream's mixes, so side-stream mixes have their own scratch.

`MODEL.gguf.expert-tails`, written by
`tools/models/deepseek41flash/pack_expert_tails.py` on a second NVMe, splits
every expert read across both drives (a cold miss takes 0.87 ms instead of
1.3-1.5 ms). Results don't change; the engine falls back to the GGUF when the
file doesn't match.

`DS41_EXPERT_TRACE=PATH` writes a routing trace for Gufo's
`tools/expert_stream/` simulators.

## Engram

The Engram layers read 24 rows per token from the table at hashed n-gram
offsets, with positional reads on up to 32 threads that start with the
evaluation and overlap the layers before them. A 2,048-token batch issues
about 98,000 reads: under 10% of its bytes but nearly all of its read
operations. The wait stays around 0.1 ms per batch when warm. On Linux the
table is opened with `POSIX_FADV_RANDOM`.

Unsloth's `engram/` folder also has the checkpoint's `MXFP8` table (189 GiB).
To use it with `UD-IQ2_XXS`, link it in place of the last shard:

```sh
ln -sf ../engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file \
  UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf
```

A table records its shard position, which must match the build's: Gufo
refuses a split model whose shards disagree. Copy the table and run
`tools/models/deepseek41flash/engram_split.py` to rewrite the position.

## Decode

Every decode goes through the speculative step (`runtime/v41_session.cpp`),
with or without a drafter:

1. **Prepare.** Look for a prompt-lookup copy (up to 15 tokens of the
   context; with DSpark, a new copy from the current answer needs 24 matching
   tokens instead of 12), otherwise choose the draft width. Greedy with DSpark drafts at
   full width while the learned saving of a draft exceeds the drafter pass,
   then verifies as many drafts as their confidence and margin support.
   Requests sampled by temperature alone do the same; other sampled requests
   draft at full width.
2. **Draft** (`runtime/v41_dspark.cpp`). Three drafter stages over a block of
   three to five rows, a one-bit sketch of the LM head
   (`kernels/rocm/ds41_draft_head.hip.cpp`), a sequential Markov selection per
   row, and a confidence head. A selection screens the vocabulary with the
   sketch's scores and a 4-bit copy of the Markov table, then scores 256
   candidates with the exact rows of both. The tokens are its only host round
   trip. On a pair, one session's block has five rows only while its last
   blocks were accepted that far; one host's, and several sessions in one pass,
   always take five.
3. **Evaluate** (`runtime/v41_decode.cpp`). One row, several speculative rows
   with single-token arithmetic per row, or several sessions jointly. Per
   layer: HC mix and collapse, attention (split into 10 partials and
   combined), compressor and indexer, BF16 router, shared
   expert, then the expert store's prepare and the routed projections.
4. **Finish.** Select each row's token and commit the accepted prefix on the
   device. Greedy requests, and those sampled by temperature alone, take the
   largest score from a two-bit sketch of the head and the few rows it cannot
   rule out (`kernels/rocm/ds41_head_screen.hip.cpp`); the rest compute the
   whole head and use the request's sampler.

Drafts never change the output: the target draws every row with the
request's sampler, and the first rejected draw becomes the next token.

**Read-ahead.** While a step for one session runs, a kernel on a low-priority
stream reads the weights of the coming matvecs into the last level cache
(`ds41_v41_read_on`), up to 24 MiB ahead, so the memory stays busy while small
kernels run. A pair does so for up to eight rows, one host for up to two: with
more, its matvecs leave the memory no time for it. A prompt pass of more than
six rows does not, since its experts run on kernels that the counter below does
not see. Every matvec adds the bytes it starts to read to a counter, and
the kernel paces itself by it. `ReadOn` in `v41_decode.cpp` lists those
matvecs in launch order: a counted matvec that is missing from the list, or out
of place, puts the kernel off its position for the rest of the layer. The list
goes on with the experts that the layer's input suggests, before the router
has chosen (`ds41_v41_guess_routes`, which a pair runs while that input crosses
the link). The drafter keeps a list of its own, and
the end of each pass reads ahead for the next one: a verification for the
drafter's first stage, the drafter for the verification's first layer.
The read-ahead's launch can share the matvecs' hardware queue, ahead of them.
It looks every 11 us whether other work is queued behind it, and then ends.

**Router screen.** For up to eight rows the router, the routes and the experts'
plan are one launch (`kernels/rocm/ds41_router_screen.hip.cpp`). It reads a
four-bit sketch of the BF16 router first, which bounds every expert's score, and
then the BF16 rows of only those experts that can still be among the routed
ones. Routes and weights are the whole router's, bit for bit. A trace takes every
logit and reads the whole router.

**Packed `Q8_0`.** The loader packs a `Q8_0` matrix whose values came from FP8
weights into 28 bytes per 32 values (`DS41_V41_Q8_LEVELS`,
`kernels/rocm/ds41_q8_levels.hpp`), after it has checked that every value stays
the same. The matvecs (`ds41_v41_gemv`) and the matrix-core kernel
(`ds41_v41_dense_f16`) take it wherever they take `Q8_0`. The Q8_1 kernels,
which compute `Q8_0` in prompt passes of seven and eight rows, do not: packed
matrices stay on the matvecs there.

**Packed `MXFP4`.** A resident `MXFP4` expert is packed while it loads
(`DS41_V41_MXFP4_ROWS`, `kernels/rocm/ds41_mxfp4_rows.hpp`): a row keeps its
codes and stores its blocks' exponents in three bits each instead of a byte,
3.5% less memory. The loader checks every row; a matrix with one that does not
fit stays `MXFP4`. An expert store keeps the file's format.

A decoded token reads about 10 GB (6.3 GB dense projections, 2.5 GB routed
experts, 1.2 GB head and the rest), about 42 ms at the 240 GB/s read ceiling.
Resident `UD-IQ2_XXS` runs at 44.7 ms per token (December 2026).

## Prefill

Prompts run the encoder layers (0-19) over every token in batches of up to
4,096 tokens when the experts are streamed and 8,192 when they are resident
(less where the wider batch's scratch would not fit beside the weights, or in a
GPU heap smaller than host memory), and the
decoder layers (20-39) only over the last 140 positions, as DeepInfer
does with its V4.1 defaults (the 128-row window plus 12 rows of backtracking).
Layer 20 still compresses every position, so the global KV and index keys are
complete. A batch keeps the prompt cache's checkpoints it covers, and a
restored prefix continues exactly as the cold request did.
[QUALITY.md](QUALITY.md#bounded-replay) measures the replay against the full
evaluation.

A batch decodes the weights of nearly every expert, about 0.25 s whatever its
rows, so a prompt takes as few as it can. The exception is its first batch,
which waits for its own Engram rows while the later ones' are read ahead: it
takes 2,048 tokens unless a wider one saves a whole batch and a timed sample
of its rows shows that the wait is short (`ds41_decoder_first_batch`). Beside
other sessions every batch takes 2,048 tokens, so that a new request waits for
one of those.

A streamed prompt that reads many uncached experts runs in batches of up to
16,384 tokens: the server releases the expert cache memory the wider rows need
and restores it when the prompt ends. One prompt at a time holds the wide rows.

A layer's batch reads and writes the mHC state once. The attention's close
computes the FFN input from the expanded state without storing that state, and
the FFN's close expands it again in registers before adding its own update.

On a fresh 20K-token document, routed FP16 kernels take about half of the
time, dense FP16 projections a fifth, and expert read stalls, attention and
the HC state passes the rest. The FP16 kernels sum in weight-row order, so
batched logits don't depend on the batch size, from 16 rows on.

**Where a pass ends.** A pass of fewer than 16 rows runs some layers on a decode
step's kernels, which round otherwise. Where a pass ends depends on the other
requests and on read times, so `ds41_prefill_pass_end` keeps the reply from
depending on it: a pass that stops short of a checkpoint or of the prompt's end
leaves at least 16 rows before it, and never divides the 140 rows that the
decoder layers replay. It moves a pass's end by up to 140 tokens and takes no
more passes. The cache plans its checkpoints from the same ends
(`ContinuationAdapter::PlanPrefill`), so none of its own choice falls among
those rows either. A stretch that is itself shorter, such as the last three tokens
after the server's checkpoint, is the same pass whatever runs beside it.

## TP2 pair

Two 128 GiB hosts can hold `UD-Q2_K_XL` whole: each rank keeps its rows of
every split tensor, routed experts included, resident. A rank whose half does
not fit streams it from its SSD. The serving options and the
pair's lifecycle are in the [server reference](../../server.md#tp2-across-two-hosts);
this section covers the DeepSeek side and the link it was measured on.

**Link.** Two USB4 cables join the hosts; the USB4 RDMA driver
([gufo-org/donnerkeule](https://github.com/gufo-org/donnerkeule)) exposes them as
RoCE v2 devices (`gufo diagnose --section rdma` lists them), and the pair uses
one device with GID index 1. The driver stripes its rails over both cables, so
a second device adds no bandwidth ([EXPERIMENTS.md](EXPERIMENTS.md#tp2-pair)).
The driver keeps a queue pair's receive credit only while its sends keep one
length, so every message up to 32 KiB is sent at 32 KiB, and within one model
call every message up to 1 MiB at the longest such length the call has sent
(`ScopeLengths` in `src/runtime/distributed/tp_exchange_protocol.hpp`).
The ranks pair over TCP on another network, then send their control and
cache-notice frames over an RDMA queue pair on the same device
(`--tp-transport rdma`, the default when the ranks find an RDMA device pair
while they pair). Measured
with `distributed_tp_exchange_bench`: a 10 KiB exchange takes 21 µs at p50,
and bulk copies reach 6.8-8.0 GB/s per direction device to device. The
driver's tuning parameters stay at their defaults (`dmabuf_poll_us` 0,
`dmabuf_status_retry_us` 100, `dmabuf_busy_retry_us` 1000); no other value
changed decode by more than 1%. When the communicator opens its device it
moves the rank's process off the CPUs that take the verbs devices'
interrupts and their SMT siblings (`platform::rdma::InterruptCpus`), so no
Gufo thread delays the driver's completion work.

**Rank roles.** Rank 0 serves HTTP, runs the scheduler and the prompt cache,
and sends each model call to rank 1, which runs it on its own rows. Both ranks
take every token in every call, so their exchanges pair one for one.

**Split.** Each rank computes 32 of the 64 query heads; half of `o_a`'s rows
(4,096); `o_b`, the shared and routed down projections 2,560 of 5,120; routed
and shared gate and up 1,152 of 2,304 rows; the head 64,768 and 64,512 of the
vocabulary. Both ranks hold the rest whole (embeddings, `q_a`, KV, router, HC
mix, Engram). In decode they divide the rows of `q_a`, KV and the HC mix and
both compute the others; in prefill they divide the token rows
of most of it instead (below). After each split product the ranks
exchange their column blocks (`GatherColumns`), so both hold the full result
with the same arithmetic as one host; in a prefill pass that divides the mHC
state, attention outputs and routed sums go only to the rank that keeps the row.
A decode layer has five exchanges (`q_a` and KV, oa with the attention's mix
rows, attention output, shared and routed mid with the experts' mix rows, sd):
201 per token. The [read-ahead](#decode) runs while they cross the
link, and the launch behind one waits for its rows on the device. Each rank
picks its best token from its half of the head, and the ranks exchange those
picks instead of the logits.

A small exchange is read as it lands. The driver reports a message about 20 us
after its data is in memory, so each 16 bytes of it carry three floats and a
mark of the exchange's number, and the kernel that joins the rows
(`ExchangeColumns`) takes every vector as soon as it holds the mark. The report
only releases what never comes, after a failure.

The driver gives each of the link's lanes (`rdma_lanes=` in the log) one
contiguous share of a message's 4 KiB frames, and all messages of a pass have
the length of its longest. So the frames of the payload go to the lanes in turn
(`SplitLanes`): in message order, a short payload would cross on one lane.

In a pass of two rows or more, the rank that computes all shared gate and up
rows also runs the whole shared down projection, before the mid exchange
(`ds41_tp::shared_down_rank`). The other rank gets its half of those output rows
in place of the shared SwiGLU rows. Holding the matrices whole takes 0.25 GB
of `Q8_0` more on that rank; without room for them each rank keeps its half.

**Several sessions.** A pair verifies up to eight sessions, 16 rows, in one pass
like one host (`ds41_decoder_eval_joint`), with and without a drafter: rank 0
sends one instruction for the batch, and each exchange carries all its rows.
Each rank caps a session's copied rows by what both know of the others, not by
how many drafts the rank with the drafter kept (`Cycle::most`). A request's last
token may still take a step of its own.

Prefill runs 8,192-row passes (the RAM cache's grid
checkpoints keep to their ends and halves) and overlaps each gather with the
other half of its rows; the routed mid gather goes in parts of the
expert-sorted rows, each part's gate/up and down running beside the other
parts' transfers.

In a prefill pass of 512 rows or more each rank computes the attention inputs
(`q_a`, KV, compressor, indexer) of about half the token rows and sends the
results to the other. From 1,024 rows on it also keeps the mHC state of its own rows alone
through the encoder layers, with their router and Engram projection; the rows
that the decoder layers replay are shared at the replay boundary. The division
follows from the pass length only, and each kernel computes a row as it does in
the undivided pass. Where a kernel depends on the number of rows, as for the
index scores, the undivided pass's row groups choose it, not the rank's share.
So the results are one host's. Checkpoints inside a pass are kept
as on one host: the prefill instruction carries their positions, and each rank
keeps the window rows it needs for them (42 MB per session on each rank, allocated at the first one).

**Loading.** A rank reads only its own rows. Ranks that both hold all their
experts read them together (`runtime/tp_load.h`): each has the whole file, so
the rank that would need longer asks its peer for batches of its rows and gets
them over the link, each with a checksum. The ranks compare what is left
at the rate their SSDs read just then, so both finish at about the same time
even when a hot SSD slows down. A drafter loads meanwhile.

**Memory per rank.** With `UD-Q2_K_XL` each rank holds about 93 GiB of weights
and has about 106-108 GiB of device memory in use after loading.
With the 8,192-row passes, rank 1 keeps about 10 GiB of host memory free and
rank 0 about 19 GiB; the Engram table stays on disk on both. Rank 1 holds
half of each of rank 0's checkpoints, so it sends rank 0 its cache ceiling
once its sessions exist, and rank 0's automatic prompt cache stays within it:
on December 19, 2026 rank 0's own automatic size of 10.85 GB became rank 1's
4.98 GB.

**Uneven split.** The ranks trade their free memory and their drives' random
read rate once while loading (`plan_tp_ranks`), so both compute the same plan
(`tp_plan.h`) and log it as `tp_rank_weights`:

- *Experts.* While a rank lacks room for its half, routed gate and up rows move
  to the other in blocks of 128 (10 GiB of `UD-Q4_K_XL` each), at most 384.
  Rows of both down projections, 2.2 GiB a block, then cover what is left, also
  at most 384 (half a pass's outputs must fit one exchange). Shared gate and up
  rows move back so that both ranks read about the same bytes per decoded token.
  For a 128 and a 192 GiB host with `UD-Q4_K_XL` that gives 768 + 1,536 routed,
  2,304 + 0 shared and 2,560 + 2,560 down rows.
- *Room.* A rank that holds all its experts keeps its counted pass buffers and
  sessions (`ds41_decoder_count`), a 1 GiB prompt cache, 1 GiB for the process
  and the host's reserve (`--cache-ram-reserve-bytes`, 4 GiB): below that reserve
  the server gives the prompt cache back. A streaming rank gives experts back
  instead and needs only its floor of 1 GiB.
- *Engram.* Both hosts hold the table, and each reads only some of a token's 24
  columns, in proportion to its drive's rate; the pair gathers them like any
  other split. The rows come from the SSD as on one host.

**Streamed experts.** Each rank decides from its own memory
(`DecideResidency`), so one can stream while the other is resident. A
streaming rank's store reads its own rows only: each expert's gate, up and
down rows are one contiguous range each, a whole expert apart in the file
(`Source::stride`), so an expert costs only the rank's part of its bytes to read and to keep, and
such a cache has no tails file. The exchanges don't depend on residency: both ranks
issue the same gathers in the same order, and the shared-row gather leaves
before the rank waits for its missing experts.

**Drafter.** With `--speculative dspark` the ranks exchange the memory their
half leaves free at load (negative on a rank that streams), and the drafter
(4.72 GiB resident, plus a copy of the full head for
its rerank) loads on the rank with more, logging `tp_drafter_placement`; a
streaming rank would pay for it in cached experts. That
rank drafts each block and sends it over the link; both verify the same rows.
A sampled block is accepted on the drafting rank alone, which sends the other
rank the outcome (32 bytes, one more transfer per sampled cycle that drafts),
so the pair gives one host's tokens ([exactness](QUALITY.md#tp2-exactness)).
The drafter pass, 3.4-4.1 ms per cycle on an unequal pair, is the only work the
other rank waits for. Verification takes the rest: 37 ms with one draft and
71 ms with five, against 28 ms for a plain step. With the drafter on rank 0 (the
rank with more free memory on this pair), rank 0's automatic 8.05 GB became
rank 1's 5.46-5.71 GB. When rank 1 holds the drafter it keeps about 4 GiB of
host memory free and backs at most 3 GB of prompt cache, which rank 0 then
takes as its limit.

**Sampled DSpark speed.** December 16, 2026, drafter on rank 0, the request
set of the [exactness](QUALITY.md#tp2-exactness) runs, tokens over decode
time per group. "Greedy blocks" is `main` with the runner's position fix only
(unfixed `main` fails every sampled DSpark request); exact is this branch.

| Group | Greedy blocks | Exact | Accepted drafts per round |
| --- | ---: | ---: | --- |
| 9 sampled, 300 tokens | 39.17 / 35.58 tok/s | 39.83 / 39.11 / 40.11 tok/s | 1.76-1.86 → 2.14 |
| 2 long sampled, 200 tokens | 30.34 / 30.87 tok/s | 30.19 / 30.00 / 30.55 tok/s | 1.11 → 1.44 |
| 4 greedy, 300 tokens | 39.64 / 39.76 tok/s | 39.62 / 40.17 / 40.12 tok/s | 1.78-1.79 → 1.80-1.83 |

Exact sampled blocks are wider (3.47 drafts per round against 2.53-2.69),
since sampled cycles keep one host's confidence cut instead of the learned
width policy, so more accepted drafts buy 1.7-12.7% in tok/s. One more
greedy-blocks run was dropped: after a transient slowdown in its second
request (12.6 tok/s), the learned policy stopped drafting for the rest of the
run, a separate issue of that policy.

**Known failure.** On December 16, 2026 the link failed mid-prefill with
`Work Request Flushed Error (status 5)`; both ranks exited. Afterwards every
queue pair failed with `Transport endpoint is not connected` while the ports
still reported `ACTIVE`. Reloading the driver left the data path dead (retry
counter exceeded); rebooting both hosts restored it. After a driver reload the
same cable can appear under different device names on the two hosts (match
them by node GUID), so check the pair with `distributed_tp_exchange_bench`
before serving.

## Kernels

`kernels/rocm/ds41_v41.h` lists every kernel. Batches run on the model's FP16
matrix-core kernels; the quantized matrix-vector kernels in `kernels/rocm/mmq/`,
used for single tokens and small batches, are vendored from llama.cpp
([VENDOR.md](../../../../src/models/deepseek41flash/kernels/rocm/mmq/VENDOR.md)).
Kernel changes that keep their arithmetic are checked bit for bit by
`deepseek41flash.hc_state_pass`, `deepseek41flash.mmq_typed` and
`deepseek41flash.attention`; changes that move outputs are scored against the
oracle ([QUALITY.md](QUALITY.md)).

## Tools

| Tool | Use |
| --- | --- |
| `tools/models/deepseek41flash/reference.py` | Oracle: the official `model.py` and `engram.py` over the GGUF weights |
| `compare_logits.py` | Perplexity, NLL, KL and argmax agreement between logits dumps |
| `dspark_reference.py`, `vision_reference.py` | Oracles for one DSpark draft and the vision encoder |
| `engram_split.py` | Sets the shard position an Engram table records |
| `pack_expert_tails.py`, `expert_histogram.py` | The two expert-store sidecars above |
| `ds41_load_probe` | Memory plan; teacher-forced logits (`--decode IDS [--batch] --out DIR`); `--spec-check`, `--joint-check`, `--replay-check`, `--split-check`, `--dspark-dump` |
| `ds41_f16_bench`, `ds41_gemv_bench`, `ds41_vision_probe` | Batched (FP16) and single-token kernel benchmarks; vision encoder dumps |

The oracle needs PyTorch; Gufo's development shell has it, built for an older
ROCm, so clear the shell's ROCm variables first:

```sh
nix develop -c bash -c '
  export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr : "\n" | grep -v rocm-runtime | paste -sd:)
  for v in $(env | grep -o "^\(HIP\|HSA\|ROCM\)[A-Z_]*"); do unset "$v"; done
  python3 tools/models/deepseek41flash/reference.py run --model SHARD1.gguf \
    --tokens "$(cat IDS)" --score --output DIR'
```
