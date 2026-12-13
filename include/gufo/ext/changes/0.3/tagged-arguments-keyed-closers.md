# Tagged arguments whose closer repeats the key

`JsonConstraint::TaggedArguments` gains `value_close_prefix` and
`value_close_suffix`. With both set and `value_close` empty, each value ends
with `value_close_prefix KEY value_close_suffix`, as in MiniMax-M3.1's
`<city>Recife</city>`: a declared parameter's raw text ends at its own closer,
and a closer naming another parameter is refused. Undeclared parameters end at
the first `value_close_prefix` and admit any closing name. `Close(key)` returns
a parameter's closer for either form, for a provider's `scan_tool_calls`.

The new fields default to empty; existing grammars are unchanged.
