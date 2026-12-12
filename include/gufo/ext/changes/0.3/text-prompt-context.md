# Text prompt and bench context size

Additive: `TextPromptOptions::max_context` and `TextBenchOptions::max_context`
(`gufo/ext/text.hpp`) are new `std::uint32_t` fields, default `0`, holding the
context tokens per session used when the text backend is loaded. `gufo
prompt` and `gufo chat` set the prompt field from `-c/--context`; `0` keeps
the model's native context, as before.

Migration: none. Code that sets these structs' fields by name keeps compiling
after rebuilding; positional aggregate initialization must account for the
new field after `model_path`.
