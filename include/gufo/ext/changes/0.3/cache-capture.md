# Read-only prefix cache reuse (`cache_capture`)

Additive: `gufo/ext/text.hpp` adds `ChatRequest::cache_capture` (default
`true`) between `cache_persist` and `return_progress`.

When `false`, a request still reuses matching RAM and disk checkpoints
controlled by `cache_prompt`, but captures no new checkpoints into RAM or disk,
does not split prefill for intermediate or shared checkpoints, and releases its
session state on completion or cancellation without retaining a live frontier.
It continues another session's idle live frontier in place only when it would
otherwise evict that frontier: when the frontier's slot is the coldest, or when
shared session state has nothing else to reclaim. Leaving it `true` preserves
existing behavior.

Migration: none for designated initializers. Positional (aggregate)
initialization of `ChatRequest` past `cache_persist` shifts by one member;
name the members instead.
