# Costly pass splits

Additive: `cache::Adapter` (`src/runtime/cache/adapter.hpp`) gains the
optional pure host query `CostlyPassSplits(const Slot&)`, false by default.
An adapter returns true when splitting a planned prefill pass costs about as
much as running it, as for a pass that streams every uncached weight its rows
use. Capture planning then moves optional grid checkpoints to the start of
the pass they fall in instead of splitting it; required and learned
boundaries are unchanged.

Migration: none.
