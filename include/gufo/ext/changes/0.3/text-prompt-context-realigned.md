# Realigned prompt contexts

Additive: `TextPromptContext::Realigned(tokens, common, seam, aligned_seam)`
(`gufo/ext/text.hpp`) is a new virtual returning null by default, with the
helper `FindPlaceholderRun`. When a replayed answer tokenizes differently from
the tokens a live frontier sampled (#1154), the host rewrites the prompt to the
frontier's tokens. A context with image positions previously blocked that
rewrite, so the first image turn after such a split re-prefilled the whole
conversation (#1539).

A context that returns a copy for the rewritten tokens now keeps the live
frontier. Inputs at or after `seam` start `aligned_seam - seam` later, inputs
inside `[common, seam)` move in order to their placeholder runs in the
rewritten tokens, and cache identities are recomputed for the moved
positions. The host keeps the rewrite only when the identity up to the
frontier's end equals the frontier's own. Return null when an input straddles
`common` or `seam`. Inkling 2, Qwen 3.8 27B, Flash-Next and Qwen4 35B-A3B
implement it.

Migration: none. Contexts that keep the default behave as before.
