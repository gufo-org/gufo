# Phase-aware temperature sampling (`thinking_temperature`)

Additive: `gufo/ext/sampling.hpp` (forwarding `src/runtime/sampling/sampling.hpp`)
and `src/runtime/sampling/text_sampling_defaults.hpp` add optional phase-aware
temperature controls for reasoning blocks:

- `sampling::ReasoningBudget::kUnlimitedTokens` allows tracking the reasoning
  phase (opening and closing delimiters and grammar reasoning state) without
  enforcing a token cap or forcing an end sequence.
- `sampling::SamplingConfig::thinking_temperature` (`std::optional<float>`,
  default `std::nullopt`) specifies the sampling temperature used while the
  sampler is inside a reasoning phase; `temperature` continues to govern the
  answer phase (and the whole response when `thinking_temperature` is unset).
- `sampling::SamplerState::InReasoningPhase()`, `EffectiveTemperature()`,
  `UsesRandomSampling()`, and `HasPendingTemperatureChange()` expose the
  phase-resolved sampling temperature to model executors and speculative
  verifiers.
- `sampling::SamplingOverrides::thinking_temperature` and
  `sampling::TextSamplingValues::thinking_temperature` allow CLI flags and
  provider defaults to participate in sampling resolution.

Migration: none. All new members default to disabled (`std::nullopt` / `false`),
preserving existing single-temperature behavior. Extensions keep compiling and
must be rebuilt against the updated headers.
