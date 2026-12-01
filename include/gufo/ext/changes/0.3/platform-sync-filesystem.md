# `platform::SyncFilesystem`

Adds `gufo::platform::SyncFilesystem(const Directory&, std::error_code&) noexcept`
to `src/core/platform/fs.hpp` (forwarded via `include/gufo/ext/platform/fs.hpp`).

On Linux, `SyncFilesystem` flushes the filesystem containing the directory in a
single `syncfs(2)` barrier (retrying on `EINTR`), allowing disk checkpoint
publications to batch durability per checkpoint instead of calling `fsync(2)`
per chunk file. On platforms without `syncfs`, it returns `false` with
`std::errc::function_not_supported` so callers can fall back to per-file
synchronization.
