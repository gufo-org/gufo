# Shared DFlash2 drafter

Additive: `gufo/ext/experimental/dflash2_drafter.hpp` provides
`speculative::Dflash2Drafter` (`src/runtime/speculative/dflash2/`), the
block-diffusion DFlash2 drafter that was Inkling 2 Mini's own, so other
models can draft with llama.cpp `dflash` GGUFs that carry the selector
tensors. The header is experimental and carries no compatibility
promise.

- `Open(path, target, error)` loads a five-layer drafter of a known shape:
  2304 wide with 8-row blocks and four target features (Inkling 2 Mini), or
  2048 wide with 16-row blocks and five features (LFM3). The target supplies
  its Q8_0 token embedding, optional embedding norm (applied with the
  drafter's RMS epsilon), Q8_0 LM head, text vocabulary and final logit
  softcap. The sliding window, RoPE base and mask token come from the GGUF,
  and so does the logit softcap when the GGUF sets one (otherwise the
  target's); no window means every position. Causal, M-RoPE and mixed-feature (`hc_mixed`) drafters, partial
  sliding-window patterns and other shapes are refused.
- Accessors report the shape the engine sizes for: `feature_floats()`,
  `target_layers()` (llama.cpp's layer-input indices), `block()`,
  `max_draft()`, `max_sessions()`, `kv_width()` and `window()`.
- `Inject`/`InjectRows` add context rows from F32 features;
  `InjectPrefill16` adds F16 prefill rows through a model-supplied
  `PrefillGemm` set with `SetPrefillScratch`.
- `Propose` and `ProposeBatch` draft up to `block() - 1` tokens per session,
  greedy or coupled to the target sampler (`Coupled`), with an optional
  confidence callback (`More`).

Migration: none. Inkling 2 Mini uses the shared drafter unchanged.
