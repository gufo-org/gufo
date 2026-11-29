# Cache cost estimates bound disk-write waits

Contract change, source compatible: `cache::Adapter::Cost()` and
`cache::CostEstimate` (`src/cache/adapter.hpp`, `src/cache/cost.hpp`) are no
longer diagnostic only. A cold acquire of the serving component cache that
would retire pending disk writes reading its slot in place waits for each
write whose prefill saving exceeds restoring it from disk, using the
adapter's estimate. The wait lasts at most that saving and at most 5 s, polls
for cancellation and backs off after it times out (#1470). Retention and
capture thresholds still do not use the estimate.

An adapter that returns no estimate, the default, keeps the previous
behavior: the acquire does not wait.

Migration: none required. An adapter whose estimate overstates prefill or
understates disk restores makes such acquires wait longer than it saves.
