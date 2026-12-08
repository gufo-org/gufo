# Shared text prefill passes

Add an optional shared prefill pass to the text runner contract
(`include/gufo/ext/text.hpp`):

- `TextRunnerCapabilities::batched_prefill` advertises the capability. It is
  appended after `max_in_pass_checkpoints`, so positional initializers of the
  existing members are unchanged.
- `TextRunnerCapabilities::batched_prefill_min_rows` names the narrowest share
  the runner will take in a shared pass. A caller keeps requests whose next
  chunk is under it out of the pass; zero, the default, takes any width. A
  runner that feeds narrow shares through fused routes of a different width
  than a serial pass would sets it so the rows keep matching serial output.
- `TextRunnerPrefill` names one request's share of a pass: its state, its whole
  prompt, the state's frontier and the tokens this pass may feed.
- `TextRunner::BatchPrefillRows()` reports the rows one shared pass may take in
  total, or zero when the runner does not batch prefill.
- `TextRunner::PrefillBatch()` prefills several requests in one pass and
  returns one step per request in order. Each step feeds 1 to `limit` tokens,
  is never interrupted, and is decode-ready exactly when it reaches the end of
  its prompt. Its default rejects the call.

A runner that batches throws `std::invalid_argument` when a pass fed nothing,
so the caller can retry the same requests one at a time. Any other exception
means the pass may have changed the requests' states, and the caller fails
them. The caller clears each request's cancellation check for the pass, so
one cancellation cannot fail its peers. The pass captures no checkpoints, so
the caller keeps a request whose chunk reaches a checkpoint out of it.

The change is additive. Existing runners keep compiling and behave as before;
they must be rebuilt against the new header.
