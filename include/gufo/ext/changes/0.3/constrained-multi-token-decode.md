# Constrained multi-token decode capability

Additive: `ext::TextRunnerCapabilities` (`src/ext/text.hpp`) adds
`constrained_multi_token_decode`. A runner without `multi_token_decode` that
sets it is decoded through `TextModelRunner::DecodeStep` for a request whose
sampler has a constraint and draws no random numbers, when no other request
decodes beside it; the runner may return several tokens from that step. Its
other requests keep one-token `SelectNext`/`Advance` steps.

Migration: none. The field defaults to `false`, which keeps the previous
scheduling for every runner.
