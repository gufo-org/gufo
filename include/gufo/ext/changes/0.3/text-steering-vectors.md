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
Registration rejects a file whose `general.architecture` is not
`controlvector`; a tensor that is not a canonical `direction.N` name; a layer
at or past the model's trunk layer count; a duplicated direction; a type other
than F32; a shape other than one hidden-width row or an invalid byte extent;
a nonfinite value; for addition, a norm beyond float32 range; a file with no
nonzero direction; and a file or its F32 copies beyond the registration
staging memory. It warns, and keeps loading, on a `controlvector.model_hint`
other than the model's architecture and on an all-zero direction, which it
skips. `direction.0` is accepted. Several ablation terms on one site apply in
registration order without orthonormalization. Steering
terms share the LoRA selection, its install and invalidation rules, its
batch compatibility and its prompt-cache namespace; the registration's
fingerprint covers the file and the kind.

No-promise experimental surface, listed for completeness:
`experimental/device_lora.hpp` (through `src/runtime/lora/device_lora.hpp`)
gains `DeviceSteer`, `SteeringLayerSites`, `DeviceLoraAdapter::steers`,
`RegisterDeviceSteering`, `DeviceLoraPlan::SteerUpdate`,
`DeviceLoraPlan::steers`, `Steering()`, `Steers(site)`, `Steer` and
`SteerFp16`, and includes the new `src/runtime/lora/steering_kernels.hpp`
header (`SteeringRows`, `LaunchSteer`, `LaunchSteerFp16`).

Migration: none. Every new field is appended after the existing members of
its struct, so positional and designated initialization keep compiling after
rebuilding.
