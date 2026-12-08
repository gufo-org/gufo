# Read-only prefix cache reuse (`cache_capture`)

Add `ChatRequest::cache_capture` (default `true`) in
`include/gufo/ext/text.hpp` (`src/ext/text.hpp`).

When `false`, a request still reuses matching RAM, disk, and live prefixes
controlled by `cache_prompt`, but captures no new checkpoints into RAM or disk,
does not split prefill for intermediate or shared checkpoints, and releases its
session state on completion or cancellation without retaining a live frontier.
Leaving it `true` preserves existing behavior. Rebuild extensions against the
updated header.
