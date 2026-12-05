// Persistent K/V row layouts of the Qwen family's full-attention layers.
//
// One row holds `num_key_value_heads * head_dim` values for one (layer, token,
// plane). Qwen 3.8 27B has 4 KV heads of 256 dimensions, so a row is 1024
// values: 2 KiB token-major as fp16, 1088 B as Q8_0. The fp32 validation
// reference plane is head-major and keeps its own geometry (head_dim floats
// per row, one segment per head).
//
// A Q8_0 row is a ggml-style 32-value block per fp16 scale, stored as two
// arrays inside the row instead of 34-byte interleaved blocks:
//
//   [ width / 32 x fp16 scale, width/16 B ][ width x int8 q, width B ]
//
// value = q[i] * scale[i / 32]. A row is 16 B aligned (1088 = 68 x 16), a
// head's eight scales sit at 16 B (head_dim 256) and its 256 quants at
// 64 + 256 h, so every kernel access stays vectorizable; interleaved blocks
// would leave them at 2 B alignment. Blocks never straddle a row, so a row is
// encoded and decoded on its own and a rewrite cannot disturb its neighbour
// (rollback, cancellation and verifier rewrites rely on this).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace gufo::hip {

/// Storage of the full-attention layers' persistent K/V rows. `kFp32` is the
/// head-major validation reference; `kFp16` is the production storage.
enum class QwenKvCacheStorage : std::uint8_t {
  kFp32 = 0,
  kFp16 = 1,
  kQ8_0 = 2,
};

/// Q8_0's values per scale (ggml's QK8_0).
inline constexpr std::size_t kKvQ8Block = 32;

/// Bytes of one token-major row (`width` values) in `storage`. `kFp32` has no
/// token-major row; pass `head_dim` as `width` for its head-major plane.
[[nodiscard]] constexpr std::size_t KvRowBytes(QwenKvCacheStorage storage,
                                               std::size_t width) noexcept {
  if (storage == QwenKvCacheStorage::kQ8_0)
    return width / kKvQ8Block * 2 + width;
  if (storage == QwenKvCacheStorage::kFp32)
    return width * 4;
  return width * 2;
}

/// True when the plane stores whole rows per token (fp16 and Q8_0) rather
/// than one row per (token, head).
[[nodiscard]] constexpr bool KvIsTokenMajor(
    QwenKvCacheStorage storage) noexcept {
  return storage != QwenKvCacheStorage::kFp32;
}

/// Byte of the first quant of a Q8_0 row (after its scale array).
[[nodiscard]] constexpr std::size_t KvQ8QuantOffset(
    std::size_t width) noexcept {
  return width / kKvQ8Block * 2;
}
/// Byte of head `head`'s first fp16 scale inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8ScaleOffset(
    std::size_t head, std::size_t head_dim) noexcept {
  return head * (head_dim / kKvQ8Block) * 2;
}
/// Byte of head `head`'s first int8 quant inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadQuantOffset(
    std::size_t width, std::size_t head, std::size_t head_dim) noexcept {
  return KvQ8QuantOffset(width) + head * head_dim;
}

[[nodiscard]] constexpr std::string_view KvDtypeName(
    QwenKvCacheStorage storage) noexcept {
  switch (storage) {
    case QwenKvCacheStorage::kQ8_0:
      return "q8_0";
    case QwenKvCacheStorage::kFp32:
      return "f32";
    case QwenKvCacheStorage::kFp16:
      break;
  }
  return "f16";
}

/// `--kv-dtype` value: f16 or q8_0 (f32 stays a test-only reference).
[[nodiscard]] inline QwenKvCacheStorage ParseKvDtypeOption(
    std::string_view value) {
  if (value.empty() || value == "f16")
    return QwenKvCacheStorage::kFp16;
  if (value == "q8_0")
    return QwenKvCacheStorage::kQ8_0;
  throw std::invalid_argument("KV dtype must be f16 or q8_0");
}

}  // namespace gufo::hip
