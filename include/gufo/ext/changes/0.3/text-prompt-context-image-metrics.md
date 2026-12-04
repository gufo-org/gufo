# Text prompt context image metrics

Additive (`gufo/ext/text.hpp`):
- `TextImageMetrics` describes one request's image inputs: image count, image
  tokens, encoded bytes, pixels after resize, pixel-cache hits and misses,
  vision encoder runs and their wall time, and image tokens inside the reused
  prompt prefix.
- `TextPromptContext::Images(reused_tokens)` is a new virtual returning
  `std::optional<TextImageMetrics>`, empty by default. The text scheduler calls
  it once when the request completes, with the prompt tokens the request
  reused, and adds the result to the request's `event=completed` log line.

Migration: none. A context without images keeps the default.
