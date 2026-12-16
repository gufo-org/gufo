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
  Single tokens and verification batches predict only after a read stall;
  prefill batches of 1,024 tokens or more predict every layer.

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
   context), otherwise choose the draft width. Greedy with DSpark drafts at
   full width while the learned saving of a draft exceeds the drafter pass;
   sampled requests draft at full width.
2. **Draft** (`runtime/v41_dspark.cpp`). Three drafter stages, a draft-only
   `Q2_S64` LM head, five sequential `Q4_M256` Markov selections reranked
   against the target head's top 128, and a confidence head. The tokens are
   its only host round trip.
3. **Evaluate** (`runtime/v41_decode.cpp`). One row, several speculative rows
   with single-token arithmetic per row, or several sessions jointly. Per
   layer: HC mix and collapse, attention (split into 10 partials and
   combined), compressor and indexer, BF16 router, shared
   expert, then the expert store's prepare and the routed projections.
4. **Finish.** Verify each row (device argmax when greedy, the request's
   sampler otherwise) and commit the accepted prefix on the device.

Drafts never change the output: the target draws every row with the
request's sampler, and the first rejected draw becomes the next token.

A decoded token reads about 10 GB (6.3 GB dense projections, 2.5 GB routed
experts, 1.2 GB head and the rest), about 42 ms at the 240 GB/s read ceiling.
Steady AR runs 53-58 ms per token; expert read stalls, kernel bandwidth and
launch gaps make up the difference, in that order.

## Prefill

Prompts run the encoder layers (0-19) over every token in 2,048-token batches
and the decoder layers (20-39) only over the last 140 positions, as DeepInfer
does with its V4.1 defaults (the 128-row window plus 12 rows of backtracking).
Layer 20 still compresses every position, so the global KV and index keys are
complete. In `gufo serve` each segment between cache stops is one such prompt,
so a checkpoint is only taken where its windows are complete, and a restored
prefix continues exactly as the cold request did.
[QUALITY.md](QUALITY.md#bounded-replay) measures the replay against the full
evaluation.

A prompt with at least 8,192 uncached tokens runs in 4,096-token batches: the
server releases the expert cache memory the wider rows need and restores it
when the prompt ends. One prompt at a time holds the wide rows.

On a fresh 20K-token document, routed FP16 kernels take about half of the
time, dense FP16 projections a fifth, and expert read stalls, attention and
the HC state passes the rest. The FP16 kernels sum in weight-row order, so
batched logits don't depend on the batch size.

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
| `ds41_load_probe` | Memory plan; teacher-forced logits (`--decode IDS [--batch] --out DIR`); `--spec-check`, `--joint-check`, `--replay-check`, `--dspark-dump` |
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
