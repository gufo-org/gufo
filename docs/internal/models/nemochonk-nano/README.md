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

## Measurement

See [BENCHMARKS.md](BENCHMARKS.md), [QUALITY.md](QUALITY.md) and
[EXPERIMENTS.md](EXPERIMENTS.md).
