# Disk cache age limit

Core reserves `--cache-disk-max-age` (`include/gufo/ext/core_options.def`).
A provider can no longer declare an option of that name.

Text runner disk cache options (`src/ext/text.hpp`):
- `TextRunnerDiskCacheOptions::max_age` and `TextDiskCacheConfig::max_age`
  (`std::chrono::seconds`, default zero) retire a disk checkpoint whose last
  store or restore is older than the limit, at startup and while the server is
  idle. Zero keeps checkpoints until their space is needed, as before.

Disk use history (`src/runtime/cache/disk.hpp`):
- `DiskUseHistory::used_at_seconds` holds the wall-clock time of the last
  store or restore, in seconds since the Unix epoch, or zero when unknown.
  `DiskStore::UseHistory` fills it from the manifest's modification time when
  the stored history has none.

Existing extensions keep compiling and behave as before. They must be rebuilt
against the new headers.
