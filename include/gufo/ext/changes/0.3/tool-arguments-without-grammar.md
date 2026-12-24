# Tool arguments without a grammar

Additive: `TextModelRunner::EnforcesToolArguments(request)`
(`src/ext/text.hpp`) says whether the grammar the host binds to a request holds
the model to the declared types of its tools' arguments. The default is true:
the response parsers reject a call with a value that fits none of its declared
types, as before. A runner that releases the grammar, such as one whose model
returns no logits, returns false. The parsers then keep such a value as the
model wrote it, buffered and streamed alike: a JSON value stays JSON with its
digits, and other text becomes a string. In a dialect whose tags carry no type,
`null` for a nullable string is then null rather than text. Of Gufo's own
runners only the one for Loom packages overrides it, so servers with other
models answer as before.

Migration: none.
