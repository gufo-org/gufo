# Tool choice none bans the call marker

Add `JsonConstraint::WithoutTools(ToolFormat)` and
`JsonConstraint::WithoutTools(const ToolSyntax&)`: free text that never
completes the call marker (`ToolSyntax::open`, or `<tool_call>` for the JSON
envelope), also across tokens. A `ToolSyntax` without an `open` literal is
`std::invalid_argument`.

For a request that allows no calls (no tools, or `tool_choice: "none"`) and
whose history already holds one, the host now constrains the answer with this
grammar for the runner's selected dialect (`ToolGrammarSyntax()` first, as for
calls) instead of leaving it unconstrained. The prompt is unchanged, and
requests without earlier calls stay unconstrained. A runner that already omits
tools under `tool_choice: "none"` needs no change; rebuild against the new
headers.

`JsonConstraint::WithReasoning` takes two optional arguments: `strict`, a
length of `close` after which the reasoning phase must write the rest of it,
and `open_required`, which drops the direct answer before the opener. Under the
ban, a runner whose grammar close extends the parser's
(`ReasoningGrammarMarkers` vs `ReasoningDelimiters`, as Inkling's text block
framing does) gets both: the model thinks, then answers in a text block, and a
call block cannot pass as reasoning. The defaults keep the previous grammar.
