# Work budget of JSON constraints

Additive: compiling JSON schemas now has a fixed work budget.

- `JsonConstraint::RequestWork`: the work left for the schemas of one request.
  `JsonConstraint::Compile` and `JsonConstraint::ToolParameters` take it as an
  optional last argument. Pass the same object for all schemas of a request, in
  their order. Without it each schema has a budget of its own.
- Beyond the budget a strict schema throws `std::invalid_argument`, and a
  non-strict tool gets open arguments. A cached grammar costs what its compile
  did, so the outcome depends on the request alone.
- `JsonConstraint::ResolveReference` has an overload that takes the budget.
