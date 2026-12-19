# XML spelling of nested tagged values

`JsonConstraint::TaggedArguments` gains `xml_item` (default empty). When set,
with equal `raw_value_open` and `typed_value_open` and per-key closers
(`value_close_prefix`/`value_close_suffix`), the tool grammar spells each typed
parameter value as MiniMax-M3.1's `to_xml` writes it, as llama.cpp's MiniMax-M3
grammar admits it:

- a schema that may be a string is raw text up to its closer;
- an object declaring properties is its members, `parameter_open KEY
  raw_value_open VALUE Close(KEY)`: the required ones in schema order, then the
  optional ones in any order;
- an array is any number of `parameter_open xml_item raw_value_open VALUE
  Close(xml_item)`;
- a union is one of its alternatives, and any other value is JSON of its schema.

llama.cpp's `SPACE_RULE` separates elements and may end a container.
`ToolParameters` and `OpenToolParameters` throw `std::invalid_argument` for an
`xml_item` without equal openers and per-key closers. Values are still parsed by
the dialect's `scan_tool_calls`, which reads nested elements back as JSON.
Existing syntaxes leave `xml_item` empty and keep their grammars.
