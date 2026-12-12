# Disk file id keys, ordering and hash

Disk store (`src/cache/disk.hpp`):
- `DiskFileIdKey` holds a `DiskFileId` as two 64-bit words, each read
  big-endian, with defaulted equality and three-way comparison. Comparing two
  keys orders them exactly as the ids' sixteen bytes do.
- `DiskFileWord(const DiskFileId&, std::size_t offset)` reads the big-endian
  64-bit word at byte `offset` of an id, and `DiskFileKey(const DiskFileId&)`
  builds the key from the words at offsets 0 and 8.
- `DiskFileLess` is a comparison function object for `DiskFileId`s, ordering
  them as their bytes do, through their keys.
- `DiskFileHash(const DiskFileId&)` returns a 64-bit hash of an id, for
  unordered containers keyed by ids.
- The header now includes `<bit>`, `<compare>` and `<cstring>`.

All additions are inline and `noexcept`. `DiskFileId` stays a sixteen-byte
array, and neither the manifest encoding nor any existing declaration changes.
Existing callers keep compiling after rebuilding against the new headers.
