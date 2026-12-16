# Grid captures on prefill pass ends

Cache capabilities (`src/runtime/cache/types.hpp`):
- Additive: `Capabilities::grid_on_pass_ends` (default false). An adapter
  that sets it gets optional grid captures only at its `PlanPrefill` pass
  ends, or at the 2048-aligned half of a pass with at least 4096 rows on
  both sides. Required and branch captures are placed as before.

Existing extensions keep compiling and behave as before. They must be rebuilt
against the new headers.
