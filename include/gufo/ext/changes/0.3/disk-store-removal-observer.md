# DiskStore removal observer

Additive: `DiskStore::SetRemovalObserver` (`src/runtime/cache/disk.hpp`) notifies an
optional callback after each chunk or private payload file is unlinked by
retirement or orphan reclamation. Exceptions thrown by the callback are caught
and ignored.

Also raises the disk manifest component and reference limits
(`GUFO_CACHE_MAX_COMPONENTS` 256 -> 1024, `GUFO_CACHE_MAX_REFERENCES` 65536 ->
262144).

Migration: none.
