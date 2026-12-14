# Chat response format source text

`ext::ChatRequest` (`src/ext/text.hpp`) gains `response_format_json` and
`response_format_responses`, appended at the end of the struct, after `lora`.
When the host parses a request's response format, it stores the JSON text
`response_format` was parsed from: OpenAI's `response_format` object, or, with
`response_format_responses` set, the Responses API's `text.format` object. Both
stay empty and false for a `response_format` built any other way, and for a
request without one.

Additive: existing code keeps compiling after rebuilding. A `ChatRequest` an
extension builds with a `response_format` and no text keeps the previous
behavior; a TP=2 pair then decodes it one token at a time.

Migration: none. Code that sets `ChatRequest` fields by name, or positionally
up to `lora`, keeps compiling after rebuilding.
