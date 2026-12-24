# Tools and structured output

Let a text model call your functions, or constrain its answer to JSON that
matches a schema. Gufo shapes decoding so the output is well formed; it never
runs a tool itself.

## Function tools

Chat Completions takes `tools` in its nested shape or the flat Responses shape
`{"type": "function", "name", "parameters", "strict"}`; Responses takes the
flat shape and Messages its custom tools with `input_schema`. A missing
`parameters` means `{}`.

```json
{"model": "qwen", "messages": [{"role": "user", "content": "Weather in Rome?"}],
 "tools": [{"type": "function", "function": {"name": "get_weather",
   "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                  "required": ["city"]}}}]}
```

A function name has 1 to 64 printable ASCII characters other than space, `<`,
`>`, `"` and `\`, so dotted names such as `github.create_issue` work. OpenAI
allows only `[A-Za-z0-9_-]`; stay within that set if the client also talks to
other services.

| `tool_choice` | Behavior |
| --- | --- |
| `auto` (default) | The model answers or calls; once a call starts, its name and arguments are constrained. |
| `required` | Decoding is constrained to a call of a declared function. |
| A named function | Decoding is constrained to a call of that function. |
| `none` | No calls. Text that looks like a call is an ordinary answer. |

`parallel_tool_calls: false` allows at most one call. Calls come back to your
client in the API's shape (`tool_calls`, `function_call` items or `tool_use`
blocks); send the results back as tool messages in the next request.

Models answer in their own call syntax, the one their chat template defines,
whatever the schema or tool choice. Gufo adds no instructions to the prompt.

- Without `strict`, the schema is guidance: optional arguments stay optional,
  and keywords Gufo can't enforce don't fail the request.
- `strict: true` constrains the arguments to the schema. To require every
  field, list them in `required` and close the object.
- A string argument whose `pattern` can't be enforced is raw text.
- Without grammar support, as with most [Loom packages](../models/loom.md),
  arguments may not match the declared type, so your client must check them.

After a tool loop ends (a request with no tools, as Open WebUI sends, or
`tool_choice: "none"`), Gufo stops the model from writing call markup into its
answer, so you get text instead of a half-call.

Execute only complete calls. A streamed Responses call cut by a limit keeps
`status: "incomplete"`. Where a backend can't constrain decoding, an unmet
`required` choice returns 502 `tool_choice_unsatisfied`.

## JSON answers

| API | Field |
| --- | --- |
| Chat Completions | `response_format: {"type": "json_schema", "json_schema": {"name": "Reply", "strict": true, "schema": {...}}}`, or `{"type": "json_object"}` |
| Responses | `text: {"format": {"type": "json_schema", "name": "Reply", "strict": true, "schema": {...}}}` |

The constraint works in every decoding mode, with streaming, images and
concurrent requests. Reasoning stays separate and counts toward the output
budget. The OpenAI SDK's typed helpers work:

```python
reply = client.chat.completions.parse(model="qwen", messages=msgs, response_format=Reply)
print(reply.choices[0].message.parsed)
```

Always parse the result. A token limit (`finish_reason: "length"`, or
`incomplete` in Responses) or a stop sequence can cut the JSON short.

With tools and a response schema together, `auto` lets the model call or
answer, and the schema constrains the answer; use `none` for JSON only.
Changing the schema changes the prompt, so the cache reuses less.

## Supported schemas

The root must be an object, or an `anyOf` (or discriminated `oneOf`) of
objects, as agent frameworks send one branch per tool. Supported:

- objects, arrays, type unions including nullable types, `enum` and `const`;
- `anyOf`, and `oneOf` when each branch has a property whose `const` values
  no other branch shares, as Pydantic writes unions;
- local `$ref` and `$defs`, including recursion;
- numeric bounds and `multipleOf`, string lengths, `pattern` and `format`
  (date and time, duration, email, hostname, IP address, UUID), array length;
- annotations such as `title`, `description`, `default` and `examples`, which
  are ignored.

An object with `properties` admits no other keys unless
`additionalProperties` allows them. Strict schemas require every property:
use a null type for optional values. Keys come out in schema order.

Other keywords, external references and unusable cycles return 400. A schema
is limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters of names and strings. Patterns use ECMA-262 Unicode syntax, without
lookbehind, backreferences or inline flags.
