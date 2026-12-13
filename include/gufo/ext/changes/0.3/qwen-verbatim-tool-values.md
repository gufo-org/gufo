# Qwen values without framing newlines

`TextModelRunner::ToolGrammarSyntax(const ChatRequest&)` now also informs
parsing of Qwen calls. When it returns a spelling whose `tagged` arguments use
`parameter_open` `<parameter=`, `value_close` `</parameter>` and a
`raw_value_open` without a final newline (as MiMo's
`<parameter=KEY>VALUE</parameter>`), the response parsers keep every byte of a
value up to its `</parameter>`, including leading and trailing newlines.
Otherwise one newline on each side of a value stays Qwen framing, as before.
Runners that return `std::nullopt` or Qwen's built-in spelling are unchanged.
