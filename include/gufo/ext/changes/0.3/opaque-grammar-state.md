# Opaque JSON grammar state

`sampling::JsonConstraint::State` (`src/runtime/constraint/json_constraint.hpp`)
is an opaque, immutable value that shares its contents between copies. It was
an alias of `std::vector<JsonConstraint::Stack>`.

Kept: default construction (an empty state), copy, move, `empty()`, `clear()`,
`==` and `!=`, and every `JsonConstraint`, `ConstraintVocabulary` and
`TokenConstraint` function that takes or returns a state.

Removed: `JsonConstraint::Stack` with its fields, and the vector operations of
a state: iteration, indexing, `size()`, insertion and ordering with `<`.

Migration: an extension that only passes states between these functions
compiles unchanged. One that read or built stacks has no replacement; use
`Allowed`, `Complete`, `InReasoning` and `ForcedPrefix` to ask about a state.
