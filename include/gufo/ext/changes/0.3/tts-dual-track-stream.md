# Dual-track live text streaming for TTS

Additive (`src/ext/tts.hpp`):
- `SynthesisRequest::next_text` supplies incremental UTF-8 text chunks while
  synthesis runs, enabling native dual-track text-to-audio streaming without
  waiting for sentence boundaries. Returning true with an empty chunk signals
  end-of-text; returning false cancels generation.
- `TtsRunner::SupportsTextStreaming()` reports whether a runner honors
  `SynthesisRequest::next_text` (default `false`).

Existing runners ignore `next_text` and continue unchanged; rebuild against the
new header.
