# JSON tool arguments in any order

`sampling::JsonConstraint::ValueSyntax` gains `any_order_root` (default
`false`). When a `ToolSyntax` sets it, the root object of a closed parameter
schema admits its members in any order, each at most once and every required
member present, instead of schema order. Nested objects, open objects and
keyword-argument roots keep their existing grammar. Syntaxes that leave it
unset are unchanged.
