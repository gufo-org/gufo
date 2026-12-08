# Grammar forced-prefix speculative drafting

Additive: `sampling::JsonConstraint` (`src/runtime/constraint/json_constraint.hpp`)
adds `JsonConstraint::WhitespaceStyle` and `JsonConstraint::ForcedPrefix`,
`sampling::ConstraintVocabulary` adds `TokenizeForcedPrefix` and `PieceText`,
and `sampling::SamplerState` (`src/runtime/sampling/sampling.hpp`) adds
`DraftGrammarTokens` to produce lossless grammar-implied speculative draft
tokens for deterministic literal spans, schema keys, enum/boolean suffixes, and
native tool tags. `models::qwen4exp::Session`
(`src/families/qwen/qwen4exp_engine/engine.hpp`) adds private helper
`AppendGrammarDraft` to repair and extend speculative chains using these drafts.

Migration: none required. Existing callers and constraint vocabularies continue
to work unchanged.
