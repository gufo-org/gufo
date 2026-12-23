# Refusing requests a model cannot honor

Additive: `TextModelRunner::UnsupportedReason(request, sampling)`
(`src/ext/text.hpp`) returns why the model cannot honor a request, such as a
JSON schema on a model without logits, or an empty string. The server asks
before generating, counting a chat's tokens or rendering its prompt, and
answers 400 with the text. `sampling` holds only what the request set itself:
controls left at the server's defaults are neutral, and counting and rendering
pass neutral controls. The default accepts every request, as before.
Of Gufo's own runners only the one for Loom packages overrides it, so servers
with other models answer as before.

Migration: none.
