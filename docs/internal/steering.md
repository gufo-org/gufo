# Steering vectors

How run-time steering vectors are loaded, selected and applied in the text
runners. The user-facing flags are in [the CLI page](../cli.md); the
selection API is in [the server reference](server.md#text-adapters).

## Format and registration

A steering file is a llama.cpp control-vector GGUF: `general.architecture`
`controlvector`, one F32 tensor `direction.N` of the model's hidden width per
steered layer N. `src/runtime/lora/steering.cpp` reads it:

- Rejects another architecture, a type other than F32, a wrong width, a layer
  at or past the model's trunk layer count, a non-canonical name, nonfinite
  values and (for addition) a norm beyond float32.
- Warns, and keeps loading, on a `controlvector.model_hint` other than the
  model's `general.architecture` and on an all-zero direction, which it skips.
- Accepts `direction.0`: llama.cpp's loader starts at 1, but an abliteration
  direction also covers layer 0.
- Ablation normalizes each direction (in double, so subnormal files stay
  finite); addition keeps the file's vector, as llama.cpp adds it.

The registration fingerprint is SHA-256 of the kind tag and the file's
`GgufIdentityHex`, so the same file registered for ablation and for
addition owns two cache identities.

## Selection, batching and cache identity

Steering is another request adapter kind of the text LoRA capability
(`TextAdapterKind`, `TextLoraCapability::RegisterSteering`). Everything above
the engine is the LoRA path unchanged:

- `--steering-ablation` and `--steering-addition` files take IDs in the same
  sequence as `--lora` files; a request selects them in its `lora` list, and
  `/lora-adapters` lists and replaces their defaults.
- A steering term has no multipliers; its scale is the coefficient `s`.
  The selection identity (fingerprint and scale of every term) names the
  request's prompt-cache partition and the engines' snapshot identities.
- The scheduler batches only compatible selections, and each engine refuses a
  mixed batch, so a steered row never shares a pass with a stock row or with
  another selection.
- An engine builds one `DeviceLoraPlan` from the selection: LoRA updates per
  LoRA site and steering terms per steering site.

## Placement

Each engine applies the plan's steering terms in place to the F32 (or FP16
row) buffers that hold a layer's writes to the residual, right after any LoRA
update of the same write and before the write joins the residual:

| Engine | Ablated writes | Addition write |
| --- | --- | --- |
| `qwen4exp` (Flash-Next, Qwen4-35B-A3B) | `block_out` after the mixer and after the MoE epilogue, before the hyper-connection combine | MoE `block_out` |
| Qwen3.8-27B | attention/GDN output projection and FFN down projection | FFN down projection |
| Inkling 2 | attention output; expert pair rows (FP16 in the fast prefill route, weighted F32 partials in decode), the combined `moe` rows in the generic route | attention output |

Each projection runs on a write's raw output before anything else reads it:
the shared-expert gate, the routing weights, the MoE and hyper-connection
combines, and Inkling's post-convolution and its conv state. Projecting each
write therefore equals replacing the layer's output projections with
`(I - s v v^T) W`. At `s = 1` this is the weight-orthogonalized (abliterated)
model. Inkling's depthwise post-convolution has per-channel weights and does
not commute with the projection, so there, as in the weight-orthogonalized
model, the residual keeps a component along `v`.

Addition matches llama.cpp `--control-vector` only on Qwen3.8-27B: adding
`s v` to the FFN down write before the residual add equals llama.cpp's add to
the layer output after it. Elsewhere it is engine-specific:

- `qwen4exp` adds to the MoE `block_out` before the hyper-connection combine,
  so each residual stream receives `s v` times that stream's per-token
  post-combine weight.
- Inkling 2 adds to the attention write, the one F32 write every route keeps,
  before its post-convolution. The depthwise convolution reshapes the vector
  per channel (and differently over the first tokens, while its history
  fills), the same layer's MoE reads it, and a looped layer adds it once per
  pass.

Layers come only from the file: there is no layer-range option.

Neither the embedding, Qwen4's per-layer embedding injection, the MTP draft
block nor the DFlash2 drafter is steered. Drafters read target features
(hidden states and final residuals), which carry the target's steering.

The kernel (`src/runtime/lora/steering.hip`) runs one 256-thread block per
row with a fixed strided dot product and tree reduction, so a row's bits do
not depend on the batch. With a steering plan installed, `qwen4exp` keeps
every trunk output materialized (`Executor::KeepsOutputs`): the deferred MoE
epilogues and the fused wide combine are off, as for an output stage hook.
No existing kernel changed. A stock request keeps main's kernels, routes and
captured graphs; a steered request runs the eager adapted pass, as a LoRA
request does.

## Parity tool

`tests/runtime/lora/orthogonal_lora.cpp` writes the rank-1 LoRA that
orthogonalizes a model's write projections against a control-vector file:
`B = v`, `A = -v^T W` per layer, site and expert (with Inkling's NVFP4 expert
stacks and their per-expert scales). Served with `--lora`, it is the merged
abliterated checkpoint in the adapter's F32 arithmetic, except that factors
that fit F16 are stored rounded to F16, so the reference carries that storage
rounding. Compare it with
`--steering-ablation` of the same file in one server, with both entries in
every selection (one at scale 1e-6), so both requests take identical routes.
