# Mid-turn forced reasoning close on SamplerState

`SamplerState::ForceReasoningEnd(std::shared_ptr<const ReasoningBudget> budget)`
(`src/runtime/sampling/sampling.hpp`) transitions an active reasoning request
into the existing `ReasoningBudget` forcing phase without altering sampling
parameters, repetition history, or RNG state. If the last accepted token ended
inside a multi-byte UTF-8 character, forcing waits until the character
completes, matching `ReasoningBudget`. It is a no-op if `budget` has no forced
sequence, if reasoning is not open or is already closing, or if a configured
budget or constraint grammar has already left reasoning.

The change is additive. Existing callers and extension providers behave as
before unless the host calls `ForceReasoningEnd`.
