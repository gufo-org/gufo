# Qwen compact call header ends reasoning

`TextModelRunner::ToolGrammarSyntax(const ChatRequest&)` now also sets where
the response parsers end reasoning for Qwen calls. When it returns a spelling
with `reasoning_header` whose `open` + `name_prefix` is `<tool_call><function=`
(as MiMo's `<tool_call><function=NAME>`), a call written inside the reasoning
ends it at that header, where the grammar already ends it, instead of at
`<tool_call>\n<function=`. Runners that return `std::nullopt` or Qwen's
built-in spelling are unchanged.
