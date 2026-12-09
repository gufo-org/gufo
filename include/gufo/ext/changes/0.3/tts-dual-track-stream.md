# Live text input for TTS

Additive (`src/ext/tts.hpp`):
- `SynthesisRequest::next_text` supplies text while synthesis runs, so a
  runner can start audio before the whole text has arrived. Each call waits
  until text, the end or a cancellation arrives, or for the given time, and
  returns a `TtsTextInput`: `kText` with the next
  UTF-8 chunk, `kWaiting` when none arrived, `kEnd` once the text is
  complete, or `kCancelled` to stop generation. `SynthesisRequest::text`
  holds the text known at the start. Only the thread running `Synthesize`
  calls it, never after `Synthesize` returns.
- `TtsRunner::SupportsTextStreaming()` reports whether a runner honors
  `next_text` (default `false`). The service sets `next_text` only for such
  runners that are also `Concurrent()`, since a serialized runner would hold
  every other request while it waits for text.
- `TtsTextInput` is a new enum.

Both new `SynthesisRequest` and `TtsRunner` members are appended after the
existing ones, so designated and positional initializers keep compiling.
Existing runners keep their behavior. They must be rebuilt against the new
header.
