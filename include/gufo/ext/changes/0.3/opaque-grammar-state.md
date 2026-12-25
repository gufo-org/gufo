# Opaque JSON grammar and state

`sampling::JsonConstraint::State` (`src/runtime/constraint/json_constraint.hpp`)
is an opaque, immutable value that shares its contents between copies. It was
an alias of `std::vector<JsonConstraint::Stack>`.

Kept: default construction (an empty state), copy, move, `empty()`, `clear()`,
`==` and `!=`, and every `JsonConstraint`, `ConstraintVocabulary` and
`TokenConstraint` function that takes or returns a state.

Removed:

- `JsonConstraint::Stack` with its fields, and the vector operations of a
  state: iteration, indexing, `size()`, insertion and ordering with `<`.
- The aliases `JsonConstraint::Rule` and `JsonConstraint::Sequence`, which no
  public function used.
- `sampling::JsonSchemaLexeme` with its header `json_schema_lexeme.hpp`, which
  `json_constraint.hpp` included. `sampling::JsonSchemaEmpty` moves to
  `constraint_error.hpp`.
- The `JsonConstraint::ResolveReference` overload with a budget and the `steps`
  argument of `JsonConstraint::Start`. Only the compiler could use them: the
  budget's type was never defined in a public header.

Migration: an extension that only passes states between these functions
compiles unchanged. One that read or built stacks has no replacement; use
`Allowed`, `Complete` and `ForcedPrefix` to ask about a state. One that catches
`JsonSchemaEmpty` includes `src/runtime/constraint/constraint_error.hpp`. The
header no longer includes `<bitset>`, `<list>`, `<map>` and `<span>`.
