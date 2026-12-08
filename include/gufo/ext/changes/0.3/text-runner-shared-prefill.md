# Shared text prefill passes

Add an optional shared prefill pass to the text runner contract
(`include/gufo/ext/text.hpp`):

- `TextRunnerCapabilities::batched_prefill` advertises the capability.
- `TextRunnerPrefill` names one request's share of a pass: its state, its whole
  prompt, the state's frontier and the tokens this pass may feed.
- `TextRunner::BatchPrefillRows()` reports the rows one shared pass may take in
  total, or zero when the runner does not batch prefill.
- `TextRunner::PrefillBatch()` prefills several requests in one pass and
  returns one step per request in order. Its default rejects the call, so a
  runner that does not batch prefill keeps its previous behavior.

A runner that batches must report a failed pass that fed nothing, so the
caller can retry the same requests one at a time.
