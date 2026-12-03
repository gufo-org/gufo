// Persistent K/V row layout of an Inkling 2 Mini session.
//
// One row holds the 1,024 values of one (token, plane) — 8 KV heads of 128
// dimensions each — for one layer visit. The target visits store it either as
// fp16 (`KvDtype::kF16`, 2,048 B) or Q8_0 (`KvDtype::kQ8_0`, 1,088 B); the
// DFlash2 drafter's own context rows always stay fp16.
//
// A Q8_0 row is a ggml-style 32-value block per 32 scale, but stored as two
// arrays inside the row instead of 34-byte interleaved blocks:
//
//   [ 32 x fp16 scale, 64 B ][ 1,024 x int8 q, 1,024 B ]   1,088 B
//
// value = q[d] * scale[d / 32]. That keeps every access in a kernel aligned:
// a row is 16 B aligned (68 x 16), head h's four scales sit at byte 8 h (8 B
// aligned) and its 128 quants at byte 64 + 128 h (128 B aligned), where the
// interleaved block layout would leave both at 2 B alignment. The block
// boundaries never straddle a row, so a row is encoded and decoded on its own:
// rewriting row p cannot disturb row p - 1 (rollback, cancellation, verifier
// rewrites and dirty tile tails all rely on this).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace gufo::models::inkling2 {

/// Storage of the target visits' persistent K/V rows.
enum class KvDtype : std::uint8_t {
  kF16 = 0,
  kQ8_0 = 1,
};

/// KV heads x head dimension of one row (the engine's kKV).
inline constexpr std::size_t kKvWidth = 1024;
/// Values per quantized block, ggml Q8_0's QK8_0.
inline constexpr std::size_t kKvQ8Block = 32;
inline constexpr std::size_t kKvQ8Blocks = kKvWidth / kKvQ8Block;  // 32
inline constexpr std::size_t kKvHeads = 8;
inline constexpr std::size_t kKvDim = 128;
inline constexpr std::size_t kKvBlocksPerHead = kKvDim / kKvQ8Block;  // 4

inline constexpr std::size_t kKvF16RowBytes = kKvWidth * sizeof(std::uint16_t);
/// Byte of the first quant inside a Q8_0 row (after the 32 fp16 scales).
inline constexpr std::size_t kKvQ8QuantOffset = kKvQ8Blocks * 2;
inline constexpr std::size_t kKvQ8RowBytes = kKvQ8QuantOffset + kKvWidth;

static_assert(kKvQ8RowBytes == 1088);
static_assert(kKvF16RowBytes == 2048);
static_assert(kKvQ8RowBytes % 16 == 0);
static_assert(kKvQ8QuantOffset + kKvHeads * kKvDim == kKvQ8RowBytes);

/// Bytes of one target K/V row in `dtype`.
[[nodiscard]] constexpr std::size_t KvRowBytes(KvDtype dtype) noexcept {
  return dtype == KvDtype::kQ8_0 ? kKvQ8RowBytes : kKvF16RowBytes;
}

/// The DFlash2 drafter's own context rows always stay f16.
inline constexpr std::size_t kDraftKvRowBytes = kKvF16RowBytes;

/// Byte of head `head`'s first fp16 scale inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadScaleOffset(
    std::size_t head) noexcept {
  return head * kKvBlocksPerHead * 2;
}
/// Byte of head `head`'s first int8 quant inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadQuantOffset(
    std::size_t head) noexcept {
  return kKvQ8QuantOffset + head * kKvDim;
}

[[nodiscard]] constexpr std::string_view KvDtypeName(KvDtype dtype) noexcept {
  return dtype == KvDtype::kQ8_0 ? "q8_0" : "f16";
}

[[nodiscard]] inline KvDtype ParseKvDtype(std::string_view value) {
  if (value.empty() || value == "f16")
    return KvDtype::kF16;
  if (value == "q8_0")
    return KvDtype::kQ8_0;
  throw std::invalid_argument("KV dtype must be f16 or q8_0");
}

}  // namespace gufo::models::inkling2
