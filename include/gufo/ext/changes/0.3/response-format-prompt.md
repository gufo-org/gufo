# Opt out of response_format prompt injection

Add `ChatRequest::response_format_prompt` (default `true`) in
`include/gufo/ext/text.hpp` (`src/ext/text.hpp`).

When `false`, `ConstrainChatRequest` still binds the grammar for
`response_format` (`json_object` or `json_schema`, including tool and reasoning
wrappers) without injecting the schema, object instruction, or
`response_format_description` into the prompt framing. Leaving it `true`
preserves existing behavior. Rebuild extensions against the updated header.
