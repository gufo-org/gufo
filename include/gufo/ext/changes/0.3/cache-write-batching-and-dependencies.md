# Cache write batching and pending-write dependencies

Platform (`src/core/platform/fs.hpp`, forwarded via
`include/gufo/ext/platform/fs.hpp`):
- `gufo::platform::SyncFilesystem(const Directory&, std::error_code&) noexcept`
  flushes the filesystem that holds the directory with one `syncfs(2)` barrier
  on Linux, retrying on `EINTR`. Elsewhere it returns `false` with
  `std::errc::function_not_supported`, so callers fall back to per-file
  synchronization.

Disk store (`src/cache/disk.hpp`):
- `DiskStore::PublishStream` may fill two staging pieces at once, reading one
  while it checksums and writes the other, and holds the staging access across
  both.

Persistence queue (`src/cache/streaming.hpp`):
- `PersistenceDependency` names a shared chunk file that an earlier queued job
  still has to write. It reports the file, whether the write happened or was
  lost, and the checkpoint that wrote it.
- `PersistenceSource::Dependency()` returns the dependency on a source's shared
  file, and an empty one for a private file. A source destroyed unwritten marks
  its dependency lost.
- `PersistenceJob` takes an optional list of dependencies. The queue writes the
  job only once each is written, refuses or fails it once one is lost, and moves
  a coalesced or displaced job's source to the earliest job that requires it.
- `PersistenceQueue::WritesAhead(CheckpointId)` reports how many writes the
  worker runs before a queued one. The worker now picks the oldest job whose
  sources are preserved and dependencies written, not strictly the oldest.

Existing callers keep compiling and behave as before. They must be rebuilt
against the new headers.
