# Steering vectors

How run-time steering vectors are loaded, selected and applied in the text
runners. The user-facing flags are in [the CLI page](../cli/README.md); the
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
- The scheduler batches compatible selections. On single-device `qwen4exp`
  (without output hooks), a sole steering registration sets `mixed_decode`,
  letting ready text-only requests at different scales—including stock at
  scale zero—share decode passes with per-row steering coefficients in the
  fused hyper-connection combines (#2458). Cache identity, prompt-cache
  partitions, prefill waits, snapshots and requests with images remain exact
  per selection. Other engines and multi-adapter configurations still refuse
  mixed batches.
- An engine builds one `DeviceLoraPlan` from the selection: LoRA updates per
  LoRA site and steering terms per steering site.

## Placement

Each engine applies the plan's steering terms to a layer's writes to the
residual, right after any LoRA update of the same write and before the write
joins the residual. The eager pass steers the F32 (or FP16 row) buffer in
place; a fused pass (below) steers the write as its consumer reads it:

| Engine | Ablated writes | Addition write |
| --- | --- | --- |
| `qwen4exp` (Flash-Next, Qwen4-35B-A3B) | `block_out` after the mixer and after the MoE epilogue, before the hyper-connection combine | MoE `block_out` |
| Qwen3.8-27B | attention/GDN output projection and FFN down projection | FFN down projection |
| Inkling 2 | attention output; expert pair rows (FP16 in the eager fast prefill route, their weighted F32 sum in the fused one, weighted F32 partials in decode), the combined `moe` rows in the generic route | attention output |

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

The standalone kernel (`src/runtime/lora/steering.hip`) runs one 256-thread
block per row with a fixed strided dot product and tree reduction, so a row's
bits do not depend on the batch.

A plan that only steers is fused: the kernel that consumes each steered
write applies the term as it reads the write, with the direction pointer and
coefficient as kernel arguments (`hip::SteeringTerm`, device helpers in
`src/runtime/lora/steering_device.hpp`). `qwen4exp` and Inkling 2 fuse only
plans with one term per site; Qwen3.8-27B fuses a site's last term and applies
the earlier ones standalone. Each consumer has a steered template
instantiation beside the stock one, so stock requests keep main's kernels,
registers and captured graphs. The fused decode step keeps the stock route
and is captured as its own graph, keyed by the plan's `SteeringGraphIdentity`
(directions, widths, coefficients and modes):

| Engine | Fused consumers |
| --- | --- |
| `qwen4exp` | hyper-connection combine (all variants, including the fused HC mix and the deferred MoE epilogue); `KeepsOutputs` stays off |
| Qwen3.8-27B | single-session decode (captured): residual add with the RMS norm that reads it; batched decode, verification and prefill (eager adapted pass): the residual adds, and the FP16 projection route in prefill. Prefill's other attention/GDN routes keep the standalone kernel |
| Inkling 2 | decode `ConvResid`/mix; prefill post-convolution, conv state, `ConvAdd` and the MoE tail over expert pair rows |

Every consumer that owns a row reduces the dot product itself in the
standalone kernel's order (`SteerRowScale`: 256 strided partial sums and a
fixed pairwise tree, its last levels in one wave), whatever its own layout, so on `qwen4exp` and
Qwen3.8-27B a fused row has the bits of the eager pass. Inkling 2 has one
order of its own for a decode row (`conv_resid_steer_scale` in
`src/models/inkling2/hip/fast.hip`: 576 lanes of four channels, a wave
shuffle tree, the wave sums in order): the mix that absorbs a post-convolution
reduces its row in place, as a standalone decode `ConvResid` does with one
block per row; a verification step, whose rows read the steered inputs of the
rows before them, takes the scales from a pre-pass in the same order. Inkling prefill splits rows over
blocks and takes per-token scales from `LaunchSteerRowScales` and
`LaunchSteerPairScales`. Steered rows stay batch invariant.

On `qwen4exp` a plan that also holds LoRA terms fuses its steering the same
way and runs eagerly, so a zero LoRA update leaves steered bits unchanged.
Other LoRA plans, several terms at one site (`qwen4exp`, Inkling;
Qwen3.8-27B applies all but the last standalone), tensor-parallel `qwen4exp`
and an output stage hook keep the eager adapted pass: `qwen4exp` then keeps
every trunk output materialized (`Executor::KeepsOutputs`), as for a hook. An
`ops` override of the HC mix must honor `HcFusedMix::steer` (and
`steer_scales` when non-null) or decline.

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
