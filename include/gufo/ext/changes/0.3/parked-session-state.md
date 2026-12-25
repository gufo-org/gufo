# Parked session state

Additive: when running requests fill the shared session state, the newest one
moves its rows to the RAM cache's backing and continues from them later,
instead of stopping with `memory_pressure`.

- `mem::RegionCopy` (`src/runtime/mem/account.hpp`) describes how a region's
  rows are copied out and back. `StateAccount::AddRegion` takes one as an
  optional last argument; `mem::Region::Create` passes its own.
- `StateAccount::PlanSave`, `Save` and `Load` move an idle session's rows.
  `DisallowSave` opts out a session that another process mirrors. An account
  with a region added without a `RegionCopy` plans nothing, and its requests
  stop as before.
- `cache::SlotLease::Preserve` (`src/runtime/cache/slot.hpp`) copies the rows
  that checkpoints still borrow from a slot, so its pages can go.
- `mem::FitAutomaticSessions` picks how many sessions to open when no number
  was asked for, and `mem::CapacityBeside` what they share when the RAM cache
  needs room beside them.
- `platform::DevicePagesUseHostMemory` (`src/platform/os/pages.hpp`) no longer
  decides whether regions are demand-mapped: on Windows they are too, and
  `HostMemorySample::outstanding` (`src/ext/host_budget.hpp`) there counts only
  the state that dedicated GPU memory does not hold.
- `platform::CanMapPagesBesideLaunches` is false on Windows, where
  `mem::Region::MapAhead` does nothing and `Ensure` maps the pages.
  `hip::LoadSnapshotCopy` (`src/runtime/hip/snapshot_copy.hpp`) loads the
  snapshot copies' kernel; the host calls it before serving.

Migration: none for the runners in this repository. State a runner keeps outside
the regions of its `StateAccount` stays in place while a request is parked. On
Windows, a runner that launches kernels from another thread than the one calling
`Ensure` must load them first, for example with `hipFuncGetAttributes`.
