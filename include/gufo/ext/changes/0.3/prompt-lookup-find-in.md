# Prompt lookup in another source

Additive: `gufo/ext/prompt_lookup.hpp`'s `PromptLookup` gains `FindIn(source,
committed, tail, minimum, accept_source, require_resume)`. It is `Find` with
the indexed tokens in `source` instead of the context's committed history,
for a lookup indexed over a view of the context (Qwen4exp greedy copies of
numbered tool output without its line numbers). `Find` now calls it with
`source = committed`, with unchanged results.

Migration: none.
