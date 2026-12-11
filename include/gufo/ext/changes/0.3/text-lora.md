# Request-scoped text LoRA adapters

Additive: an optional text-runner capability for GGUF LoRA adapters
(`gufo/ext/text.hpp`, `src/ext/text.hpp`). A runner that does not declare it
keeps its previous behavior, and the host rejects adapter options for it.

- New types `TextLoraScale`, `TextLoraFile`, `TextLoraOptions`,
  `TextLoraHandle`, `TextLoraRegistration`, `TextLoraTerm`,
  `TextLoraSelection` and the interface `TextLoraCapability`
  (`Register`, `Install`, `FinalizeRegistration`).
- `TextModelRunner::TextLora()` is a new virtual returning `nullptr` by
  default, which means unsupported.
- `ChatRequest::lora` holds a request's adapter scales, and
  `TextRunnerOptions::lora`, `TextBenchOptions::lora` and
  `TextPromptOptions::lora` carry the adapter files of `--lora`,
  `--lora-scaled` and `--lora-init-without-apply` in the order given.

Semantics. Registration validates, allocates and accounts for the factors
before sessions are fitted; `FinalizeRegistration` then fits session
resources with the actual pool size, after the default scales validate. The
host freezes each request's selection at admission and installs it, or null
for stock, on the leased state. Installing a changed selection invalidates a
populated continuation, so the host replays the prompt; an equivalent ordered
selection keeps the frontier, including a restored one. Each selection owns
its own prompt-cache namespace.

Speculative verification (`src/runtime/speculative/speculative_verifier.hpp`):
`TargetVerificationItem::failure` and `SpeculativeVerifier::StepRequest::failure`
are new optional `std::exception_ptr*` outputs. When set, nonfinite target
logits fail only the affected request through them; device errors still fail
the batch. `sampling::NonfiniteLogits` (`src/runtime/sampling/sampling.hpp`)
is the new exception type for that case.

The experimental headers `experimental/device_lora.hpp` (device factor
storage, selection plans and leases) and `experimental/low_rank.hpp` (the
low-rank update kernels) carry no compatibility promise.

Migration: none. Every new field is appended after the existing members of
its struct, so positional and designated initialization keep compiling after
rebuilding.
