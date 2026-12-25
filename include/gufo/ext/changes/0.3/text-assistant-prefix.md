# Continued assistant messages

Text (`src/ext/text.hpp`):
- `ChatMessage::prefix` marks the request's last message as an assistant
  message the model continues (`"prefix": true` on a Chat Completions
  message). The runner's template leaves that turn open instead of ending it.
- `TextRunnerCapabilities::assistant_prefix` declares that a runner's template
  renders such a message. Without it, `POST /v1/chat/completions` answers
  `400 unsupported_prefix`, so a runner never receives a `prefix` message it
  would render as a finished turn.

Both members default to false, so existing runners keep compiling and keep
their behavior. Runners must be rebuilt against the new header.
