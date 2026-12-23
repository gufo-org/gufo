# Refusing requests a model cannot honor

Additive: `TextModelRunner::UnsupportedReason(request, sampling)`
(`src/ext/text.hpp`) returns why the model cannot honor a request, such as a
JSON schema on a model without logits, or an empty string. The server asks
before preparing the request and answers 400 with the text. `sampling` holds
only what the request set itself: controls left at the server's defaults are
neutral. The default accepts every request, as before.

Migration: none.
