# Read-only prefix cache reuse (`cache_capture`)

Additive: `gufo/ext/text.hpp` adds `ChatRequest::cache_capture` (default
`true`).

When `false`, a request still reuses matching RAM and disk checkpoints
controlled by `cache_prompt`, but captures no new checkpoints into RAM or disk,
does not split prefill for intermediate or shared checkpoints, and releases its
session state on completion or cancellation without retaining a live frontier.
It continues another session's idle live frontier in place only when it would
otherwise evict that frontier: when the frontier's slot is the coldest, or when
shared session state cannot reclaim other state without dropping a disk write.
Leaving it `true` preserves existing behavior.

Migration: none. `ChatRequest` declares constructors, so it was never
aggregate-initialized and the member's position changes no source. Extensions
keep compiling and must be rebuilt against the new header.
