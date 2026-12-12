# Cache write batching and pending-write dependencies

Platform (`src/core/platform/fs.hpp`, forwarded via
`include/gufo/ext/platform/fs.hpp`):
- `gufo::platform::SyncFilesystem(const Directory&, std::error_code&) noexcept`
  flushes the filesystem that holds the directory with one `syncfs(2)` barrier
  on Linux ext2/3/4, XFS, Btrfs, F2FS and tmpfs, retrying on `EINTR`.
  Elsewhere it returns `false` with `std::errc::function_not_supported` (or
  the `fstatfs` error), so callers fall back to per-file synchronization.

Disk store (`src/cache/disk.hpp`):
- `DiskStore::PublishStream` may fill two staging pieces at once, reading one
  while it checksums and writes the other, and holds the staging access across
  both, so a foreground restore can wait up to two pieces for it. Verifying
  an inherited chunk reads the whole staging span per lease, which
  `StreamedStore` now sizes at two pieces.
- A streamed publication may leave the checksum of a chunk another
  checkpoint already published at 0, with or without new sources: the store
  takes the published checksum and verifies the file against it.
- A publication that fails before its manifest rename is attempted removes
  the payload files and temporary manifest it created instead of keeping
  them as orphans until reclamation.
- `DiskStore::ReclaimOrphans` and `WaitForReclamation` are safe to call
  concurrently. A failed reclamation is reported to every
  `WaitForReclamation` call until the next `ReclaimOrphans`, which clears it,
  and reports it instead of scheduling another run when no wait has.

Persistence queue (`src/cache/streaming.hpp`):
- `PersistenceDependency` names a shared chunk file that an earlier queued job
  still has to write. It reports the file, whether the write happened or was
  lost, and the checkpoint that wrote it.
- `PersistenceSource::Dependency()` returns the dependency on a source's shared
  file, and an empty one for a private file. A source destroyed unwritten marks
  its dependency lost.
- `PersistenceJob` takes an optional list of dependencies. The queue writes the
  job only once each is written, and fails it once one is lost. `TrySubmit`
  refuses a dependency that is lost or that no queued job holds. A coalesced,
  displaced or discarded job's source moves to the earliest queued job that
  requires it.
- `PersistenceQueue::DiscardPending` takes an optional `keep_heirs`: it then
  keeps a job holding sources moved in from another job.
- `PersistenceQueue::WritesAhead(CheckpointId)` reports how many writes the
  worker runs before a queued one. The worker now picks the oldest job whose
  sources are preserved and dependencies written, not strictly the oldest.

Existing callers keep compiling; the behaviour changes are listed above. They
must be rebuilt against the new headers.
