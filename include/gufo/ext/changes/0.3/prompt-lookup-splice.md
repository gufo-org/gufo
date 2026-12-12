# Prompt lookup structured copies

Additive: `speculative::PromptLookup` (`src/runtime/speculative/prompt_lookup.hpp`)
adds `Splice`, which turns a copy of an answer's previous line into one that
takes the next entry of a list in the prompt, and the constants
`kSpliceMinField`, `kSpliceCandidates` and `kSpliceMaxField`. No existing
declaration changes.

Migration: none.
