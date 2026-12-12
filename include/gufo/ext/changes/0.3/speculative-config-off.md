# Explicit speculative off

Additive: `TextSpeculativeConfig` (`src/ext/text.hpp`, through
`gufo/ext/text.hpp`) gains `bool off`, true when `--speculative off` was given.
`backend` is `kDisabled` both then and when no option was given; `off` tells
them apart, so a runner whose model drafts without being asked (a Loom package
with its own drafter) can decode without drafting. Runners that draft only when
asked can ignore it.

Migration: none.
