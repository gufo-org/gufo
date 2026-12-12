# Request-scoped text steering vectors

Additive: steering vectors join the text LoRA capability as another
request adapter kind (`gufo/ext/text.hpp`, `src/ext/text.hpp`). A runner that
does not override the new virtual keeps its previous behavior, and the host
rejects steering options for it.

- New enum `TextAdapterKind` (`kLora`, `kSteeringAblation`,
  `kSteeringAddition`).
- `TextLoraFile::kind` selects the kind of a registered file; it defaults to
  `kLora`.
- `TextLoraRegistration::kind` reports it, and
  `TextLoraRegistration::warnings` carries nonfatal findings the host logs.
  A steering registration has no ranks.
- `TextLoraCapability::RegisterSteering(path, kind)` is a new virtual whose
  default throws `std::invalid_argument`, which means unsupported.
- A steering `TextLoraTerm` has no multipliers; its `scale` is the
  coefficient.

Semantics. A steering file is a llama.cpp control-vector GGUF
(`general.architecture` `controlvector`, F32 `direction.N` tensors of the
hidden width); direction N steers layer N. Ablation removes the component
along each layer's unit direction from that layer's residual writes,
`w <- w - s*(w.v)*v`; addition adds `s*v` to the layer's output write.
Registration rejects a wrong type or width and nonfinite values, and warns on a
`controlvector.model_hint` other than the model's architecture. Steering
terms share the LoRA selection, its install and invalidation rules, its
batch compatibility and its prompt-cache namespace; the registration's
fingerprint covers the file and the kind.

The experimental header `experimental/device_lora.hpp` gains the steering
plan fields and `RegisterDeviceSteering`; it carries no compatibility promise.

Migration: none. Every new field is appended after the existing members of
its struct, so positional and designated initialization keep compiling after
rebuilding.
