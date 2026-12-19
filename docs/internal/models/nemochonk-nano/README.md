# NemoChonk-Nano-95B-A7B implementation

The `nemochonk_nano` extension (`src/models/nemochonk_nano/`) runs Unsloth's
UD-Q4_K_XL GGUF of NemoChonk-Nano-95B-A7B-Preview and its MTP Q8_0 sidecar
on gfx1151. It uses only core modules: nothing from `src/families/` or other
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
  sessions in one pass) and the MTP head its draft backend. Up to three
  drafts a step, a further one only after one the head gives at least 0.7.
  Drafting reads a 4-bit copy of the first 131,072 output rows; the Q8 head
  verifies.
  Sampled requests draft from the head's tempered top-32 and verify by
  rejection sampling.
- Several sessions decode in one pass (`AdvanceBatch`, `DecodeBatch`; up to
  8). With MTP, a step of at most two sessions drafts, sharing 16 verify
  rows; wider steps verify each session's token alone, which is faster.
- Every per-session kernel sees the rows of its own session only, so batched
  results equal serial ones byte for byte (`nemochonk_nano_batch_check`).

## Memory

- Session state is a `mem::StateDeclaration`: K/V and indexer rows are
  demand-mapped as they are written; GDP and conv states and logits are
  fixed.
- Prompt passes up to 4,096 rows use a resident scratch. Wider passes (up to
  32,768 rows) use a `mem::ScratchArena` set that is mapped while they run
  and released when the runner goes idle. When the device or host cannot
  hold the set, the prompt runs in 4,096-row passes, with the same result.

## Measurement

See [BENCHMARKS.md](BENCHMARKS.md), [QUALITY.md](QUALITY.md) and
[EXPERIMENTS.md](EXPERIMENTS.md).
