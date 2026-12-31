# Component cache surrender headroom, retired backing, and batched free-block inspection

`ComponentCacheResources` (`src/runtime/cache/component_resources.hpp`) appends
two optional callbacks at the end of the struct so serving can exclude
surrendered and permanently retired backing when checking speculative capture
headroom or staged bytes:
- `can_capture_headroom(requests)`: optional stricter capacity check used for
  speculative frontier headroom. Excludes surrendered backing so optional
  frontiers do not undo host-pressure surrender; when unset, serving falls back
  to `can_capture`.
- `retired_backing_bytes()`: optional byte count of committed backing
  permanently retired after a failed decommit unmap.

`ResourceCharge` (`src/runtime/cache/ledger.hpp`) adds:
- `ResourceCharge::InspectFreeBacking(blocks, free_out)`: checks which original
  pool backing handles in a span are currently `kBackingFree` under a single
  ledger lock.

These additions are source-compatible; existing providers and callers keep
compiling after rebuilding against the updated headers.
