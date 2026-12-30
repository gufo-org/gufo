# NemoChonk-Nano-95B-A7B implementation

The `nemochonk_nano` extension (`src/models/nemochonk_nano/`) runs Unsloth's
UD-Q4_K_XL GGUF of NemoChonk-Nano-95B-A7B-Preview, its MTP Q8_0 sidecar and
its BF16 vision projector (`mmproj-BF16.gguf`) on gfx1151. It uses only core modules: nothing from `src/families/` or other
models.

## Model

- Three hyper-connection (HC) streams of 3,072 floats per token; each block
  reads them through `HcRead` and writes its update back.
- Mixers: GDP blocks (a delta-product recurrence with three Householder
  sub-steps per token, 24 heads of 128 keys × 64 values, a short conv) and
  MQA blocks (16 heads of 256 sharing one K/V head, with a sparse indexer
  that keeps the top 2,048 keys per query).
- FFNs: dense, or MoE with a 768-wide latent, MXFP4 routed experts and a
  shared expert.
- MXFP4 experts are repacked chunk-major at load (`hipk::Mxfp4Index`):
  each 128-value chunk of an expert's rows is one contiguous plane, which
  prompt-pass GEMMs stream.
- One MTP layer predicts the next tokens for speculative decoding.

## Files

| File | Role |
| --- | --- |
| `nemochonk_weights.*`, `nemochonk_config.*` | Strict GGUF binding; the probe accepts only what the loader loads |
| `nemochonk_engine.*` | Device weights, sessions, scratch, prompt passes, decode, verify |
| `hip/nemochonk_prefill.*` | WMMA GEMMs: dense Q8_0 (128/192-token tiles), MoE MXFP4, fused GDP projection and conv, prefill attention |
| `hip/nemochonk_kernels.*` | HC, norms, GDP recurrence, indexer, TopK, router, decode GEMVs |
| `nemochonk_runner.cpp`, `nemochonk_cache_adapter.*` | Text runner, sampling defaults, prompt snapshots and in-pass checkpoints |
| `text/` | Tokenizer, chat template, tool dialect |
| `vision/` | Image decode and preprocessing, Pixtral encoder, image caches |

## Prompt passes

Prompts run in passes of up to 32,768 rows (`Engine::kPassRows`). Every pass,
including one-token chunks, runs the same kernels in the same order per
output value, so the result never depends on how a prompt is split. The GEMMs
take F16 activations, rounded once from F32; HC streams and the recurrence
stay F32. Checkpoints inside a pass are captured in place.

## Decoding

- Speculative decoding runs through the core `SpeculativeVerifier`
  (`nemochonk_speculative.*`): the engine is its target executor
  (`Engine::Verify` / `Accept`, and `Engine::VerifyBatch` for several
  sessions in one pass) and the MTP head its draft backend. A greedy, coupled or
  guided session decoding alone verifies 1 to 8 rows a step
  (`VerifyPlanner`): it drafts while a further draft is expected to repay
  its time, then takes the chain or 4-row tree with the most expected tokens
  for its cost. The acceptance chances and pass costs are constants fitted
  on gfx1151 at Q4 (`nemochonk_nano_spec_check --trace` records the data);
  they change speed, never tokens. A step can copy its context instead
  (`FindCopy`): after 16 matching tokens or more, the 15 that followed them,
  verified in one pass of 16 rows without a draft; after 4 to 15 (guided: 8 to
  15), the 7 that followed them if the head's first draft is the first of
  them. A copy ends before a stop token and before a token the grammar
  refuses. Drafting shortlists the head's rows by their signs; the Q8 head
  verifies.
  Coupled sampling (`nemochonk_coupled.*`, `hip/nemochonk_coupled.*`):
  with temperature alone or with min-p, every token is the argmax over the
  min-p set of (logit - max) / T plus a Gumbel variate hashed from (the
  sampler's RNG state, position, token id), an exact sample of the tempered
  softmax over that set. One-token decoding, MTP chains and trees
  all pick that way (drafts too, from the head's top 8), so speculative
  output equals plain decoding for a seed; the verifier runs these steps
  greedy, comparing drafts with each row's coupled pick.
  Guided selection (the same files): requests with a grammar (tool calls,
  JSON output) or a reasoning budget, greedy or with coupled sampling and
  min-p. The token is chosen among those the sampler's state allows: greedy,
  the best allowed logit; coupled, min-p relative to the best allowed logit
  and the perturbed argmax over that set. The device lists each row's logits
  near its maximum, and the host asks the grammar only about the few it
  needs, with a sampler copy that follows the accepted drafts. A list that
  does not reach the rule's threshold proves nothing: the step ends at that
  row and its token is chosen from the whole row, by the same rule, so the
  screen never changes a result. Drafts skip refused tokens, and the literal
  bytes a grammar forces are drafted without the MTP head
  (`GuidedForced`).
  Other sampled requests draft from the head's tempered top-32 and verify by
  rejection sampling.
- Several sessions decode in one pass (`AdvanceBatch`, `DecodeBatch`; up to
  16). With MTP a pass has 16 verify rows: one for each session, the others
  for the drafts most likely to be accepted (`BatchVerifyPlanner`). A session
  in it copies 3 tokens after 8 matching ones and 7 after 16, without asking
  the head.
- Picks that need only the largest logits read a screened head
  (`hip/nemochonk_head_screen.*`): one bit for two thirds of each row's
  values, then for all of them, then a second bit rule out rows, and the Q8
  head computes the rest. A row that reaches the maximum is missed with a
  probability of at most 2^-50.
- Top-p without top-k needs the total mass of the row as well. There the screen
  (up to 4 rows a pass) computes the logits within 15 temperatures of the
  maximum and leaves an upper bound in place of every other one. The nucleus
  is the sampler's if the exact mass and the bounded mass give the same one
  (`FilteredDistribution`); otherwise the head computes the whole rows. All
  262,144 bounds of a row hold at once except with a probability of 2^-32.
  Top-k needs no bounds: the screen computes the logits within 11.5
  temperatures of the maximum (or down to the min-p threshold), and the whole
  head runs if they do not prove the choice.
- Up to 4 rows, idle DRAM time reads the next launch's weights into the
  last-level cache (`hip/nemochonk_prefetch.*`). This needs a hardware queue
  of its own for the side stream. The engine checks that once at load, logs
  `event=side_stream concurrent=true` or `false`, and with `false` decodes
  without the read-ahead (`nemochonk_nano.stream_queues_*`).
- Decode reads each weight once a pass, so its launches load them past the
  last-level cache (`LoadOnce`): there the pass keeps its activations, row
  logs and the weights read ahead. Launches whose blocks share weights (more
  rows than a block takes) load them plainly.
- Every per-session kernel sees the rows of its own session only, so batched
  results equal serial ones byte for byte (`nemochonk_nano_batch_check`).
- A verification leaves the recurrent state as before its rows and logs each
  row; the session's next pass applies the accepted ones
  (`nemochonk_nano_rollback_check` compares every accept length and tree
  outcome with one-token decoding, across positions 256 and 2,048 too).
- A row's bits depend on its own keys only, never on the rows it runs with:
  no decode kernel may be chosen by the pass's row count or last position.

## Images

The reference is Mistral's vLLM fork (`pixtral.py`, `VisionTransformer` with
`PatchMerger` and a tanh-GELU `VisionLanguageAdapter`) and the
mistral-common 2.0.0rc1 it pins; Unsloth's mmproj holds the same BF16 values
as the official checkpoint (its patch conv and merger widened to F32, which
the loader narrows back exactly).

- Preprocessing (`vision/nemochonk_vision_image.*`) follows ImageEncoder:
  scale to fit 1,540 (Python rounding), a grid of 28-pixel cells,
  `cv2.resize` INTER_AREA on F32 transcribed (built with
  `-ffp-contract=off`), CLIP mean and std. Pixels are bit-exact with
  mistral-common for PNG. JPEG decodes through Gufo's shared decoder, not
  libjpeg-turbo, so pixels differ by a few levels. Transparent PNGs are
  composited over white with Pillow's arithmetic. A request's images are
  decoded four at a time, and the host threads write an image's pixels where
  the GPU reads them.
- The encoder (`vision/nemochonk_vision_encoder.hip`) runs vLLM's graph with
  the kernels of `vision/nemochonk_vision_kernels.hip`. The residual and the
  sums of products are FP32; activations are FP16, and so are the weights,
  exactly for BF16 values of 2^-17 and more. Each kernel ends in what the next
  one needs: the projection of queries, keys and values turns them by the 2D
  RoPE (rows on the first 32 pairs, columns on the rest), the gated layer
  applies SiLU and the product, and attention with its softmax is one pass over
  the keys.
- The last layer's gated activations reach 67,912, above FP16's 65,504, so
  they are stored times 2^-6 and `ffn_down`'s weights times 2^6
  (`kGatedScale`).
- The bits of a row do not depend on the images encoded with it, on yields or
  on earlier cancelled encodes (`nemochonk_nano_vision_check --together`).
  This is why a kernel has one tile shape for every number of rows.
- Images of a pass are encoded together up to 8,192 patches. The work goes to
  the GPU in batches of about 0.1 s, two in flight. A cancelled request stops
  after the current batches. While other requests decode, the encoder waits
  for each batch and lets their decode round run.
- Prompts: `([IMG] * cols + [IMG_BREAK]) * rows` with the last token
  `[IMG_END]`; a user turn's single trailing image after text moves first
  (`_maybe_put_image_first`). Embeddings replace the `[IMG]` rows only,
  in the three HC streams and in the MTP head's embedding
  (`Session::SetInputRows`), so prompt passes may split an image.
- The cache identity covers each image's position, grid and bytes' SHA-256
  after the mmproj's GGUF identity. Its version (`nemochonk-vision-v2`)
  changes with the encoder's rows. Encoder rows are cached by digest
  (256 MiB) and encoded outside the engine lock on their own stream.

## Memory

- Session state is a `mem::StateDeclaration`: K/V and indexer rows are
  demand-mapped as they are written; GDP and conv states and logits are
  fixed.
- Prompt passes up to 4,096 rows use a resident scratch. Wider passes (up to
  32,768 rows) use a `mem::ScratchArena` set that is mapped while they run
  and released when the runner goes idle. When the device or host cannot
  hold the set, the prompt runs in 4,096-row passes, with the same result.
  Without demand mapping (Windows) the set is one device allocation, made by
  the first wide pass that fits and then kept.

## Streamed experts

- With `--stream-experts`, `--expert-cache-bytes`, or, without either, when
  the resident model would leave less than 4 GiB of the memory its weights
  come from (`expert_stream::DecideResidency`), or, where that is host memory
  and the RAM prompt cache is on, less than the engine's scratch, the host
  reserve and 256 MiB of cache (6.75 GiB), `Engine::Load` uploads
  everything but the trunk's routed experts (28 MoE blocks, 512 experts of
  3.2 MiB each, 48 GB) and creates a `gufo::expert_stream::Store` over the
  GGUF's `ffn_up_exps` / `ffn_down_exps` tensors (two pieces per expert).
  Serving sizes the cache with the prompt cache (`TextRunnerExpertCacheClaim`:
  2 GiB headroom, a 1 GiB automatic prompt-cache share per session). The MTP
  block's experts stay resident.
- Shortcut MoE (`shortcut_moe_pos1` in the checkpoint's `params.json`): the
  router reads the same hyper-connection streams as the mixer (`HcRead` writes
  `xa` and `xs` together), not the mixer's output. A streamed block runs its
  router before the mixer (`RouteEarly`, into route buffers outside the
  mixer's shared scratch), records an event, queues the mixer, then calls
  `Store::Prepare` with that event: the misses are read from the drive while
  the GPU runs the mixer.
- The kernels read streamed experts in their GGUF layout through the store's
  per-expert tables (`Mxfp4Experts::table`, `hip/nemochonk_mxfp4_raw.hpp`):
  `MoeRowDot`/`MoeRowDotGroup` for decode up and down, and the kF16 Reg-W
  GEMM for prompt passes (down unpaired). Their results equal the resident
  kernels' bit for bit (`nemochonk_nano.stream_kernels`); the scale fold and
  the 2-bit exponent packing are off for streamed blocks.
- Decode prefetch (`Engine::OverlapExperts`): while a decode pass's misses are
  read, the GPU runs the experts that are cached (the kernels skip slots whose
  id is -1), adds their update and the shared expert's to a copy of the streams
  (`HcPeek2Read`) and routes the next MoE block on it. That block's router
  reads this block's output, not its own mixer's, so the prediction only lacks
  the experts still being read and, one time in four, a block without experts
  between the two. It names 90% of the next block's misses. The store reads
  them behind this block's reads (`Policy::decode_prefetch_experts`). The
  missed experts then run in a second launch; the combine is the same one, so
  the results are too.
- The cache starts with the experts of `expert_rank.inc`, ranked by their uses
  on 19,700 tokens of chat (11 languages, code and mathematics)
  and 17,500 of documentation. To regenerate it, record traces with
  `NEMOCHONK_EXPERT_TRACE=PATH` and a cache that holds every expert, then run
  `tools/expert_stream/rank_experts.py`.
- A prompt pass reads nearly every uncached expert whatever its width, so
  prompts over 4,096 tokens run in wider passes (`kStreamedWideRows`). The
  expert cache gives back the memory their rows lack until the prompt ends
  (`MapStreamedWide`). `PlanStreamedWidth` picks the width that reads the
  fewest bytes, evicted experts included, or stays at 4,096 rows. Shared passes
  have up to 8,192 rows. Without demand mapping passes stay at 4,096 rows.
- Passes of 2,048 rows or more also read the next MoE block's uncached experts,
  as many as half the prefetch stage holds (48), while the GPU runs this one.
- Measurements: [BENCHMARKS.md](BENCHMARKS.md#streamed-experts) (speed) and
  [QUALITY.md](QUALITY.md#streamed-experts) (logits).

## Measurement

See [BENCHMARKS.md](BENCHMARKS.md), [QUALITY.md](QUALITY.md) and
[EXPERIMENTS.md](EXPERIMENTS.md).
