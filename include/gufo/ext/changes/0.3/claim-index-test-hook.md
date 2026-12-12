# Disk store claim-index test hook

Disk store (`src/runtime/cache/disk.hpp`):
- `DiskStore::CheckClaimsForTesting` (declared under `GUFO_CACHE_TESTING`)
  throws if the claim index of per-file owners drifted from a full walk
  of the store's tier; cache tests call it after publication, retirement
  and recovery.

The declaration joins the header's existing `GUFO_CACHE_TESTING` block,
which standard extension builds do not see. No existing declaration
changes, and existing callers keep compiling after rebuilding.
