# Constrained multi-token decode for sampled requests

`ext::TextRunnerCapabilities::constrained_multi_token_decode`
(`src/ext/text.hpp`) now also covers sampled requests: a host decodes every
request whose sampler has a constraint through `TextModelRunner::DecodeStep`
when no other request decodes beside it. A seeded request can switch between
`DecodeStep` and one-token steps, so both must return the same tokens for it.

Migration: none for a runner whose `DecodeStep` accepts every request, as the
field already required. A runner that returns other tokens for a seeded request
there than from `SelectNext`/`Advance` should return one token per step for
sampled requests.
