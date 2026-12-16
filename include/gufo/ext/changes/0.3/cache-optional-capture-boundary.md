# Optional capture boundary

Additive: `cache::Adapter` (`src/runtime/cache/adapter.hpp`) gains the
optional pure host query `OptionalCaptureBoundary(const Slot&, Rows position,
Rows prompt)`, which returns `position` by default. An adapter whose prefill
passes cost about as much split as whole, as for a pass that streams every
uncached weight its rows use, returns the nearest boundary at or before
`position` that its runner captures in place, or 0 for none. Capture planning
asks it for optional grid and learned checkpoints that fall inside a pass;
required boundaries are unchanged.

Migration: none.
