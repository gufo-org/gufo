#ifndef GUFO_FAMILIES_QWEN_EAGER_PACKED_ROWS_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_PACKED_ROWS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>

namespace gufo::hip {
class BufferSink;
}

namespace gufo::qwen::eager {

// One-token decode reads every weight once per token and is bound by memory
// bandwidth, so the decode copy of the weights stores each BF16 value in 12
// bits without losing any of them. A row keeps its largest exponent; a weight
// is its sign, a 4-bit exponent code relative to the row and its 7 mantissa
// bits. The few weights more than 14 binades below the row's largest (0.015%
// of the speech models', 0.04% of YuE2's) take code 0 and their bits from the
// row's escape list.

/// Weights per packed unit: eight 12-bit fields in three 32-bit words, field
/// `k` at bits `[12 k, 12 k + 12)` of the little-endian 96-bit unit. A field
/// is `sign << 11 | code << 7 | mantissa`.
inline constexpr std::size_t kPackedUnitWeights = 8;
inline constexpr std::size_t kPackedUnitWords = 3;

struct PackedRow {
  /// `(largest exponent - 15) << 23`: added to `code << 23` it gives the FP32
  /// exponent field of a weight.
  std::uint32_t exponent_base{0};
  /// The row's escapes in the escape list, in no particular order.
  std::uint32_t escape_begin{0};
  std::uint32_t escape_count{0};
  std::uint32_t reserved{0};
};

struct PackedEscape {
  std::uint32_t column{0};
  /// The weight as FP32 bits (`bf16 << 16`).
  std::uint32_t bits{0};
};

/// Words of one packed row of `columns` weights.
[[nodiscard]] constexpr std::size_t PackedRowWords(std::size_t columns) {
  return columns / kPackedUnitWeights * kPackedUnitWords;
}

/// A packed matrix on the device: `PackedRowWords(columns)` words and one
/// `PackedRow` per row, and the escape list the rows index.
struct PackedMatrix {
  const std::uint32_t* units{nullptr};
  const PackedRow* rows{nullptr};
  const PackedEscape* escapes{nullptr};

  /// The matrix from row `row` on, for rows of `columns` weights.
  [[nodiscard]] PackedMatrix FromRow(std::size_t row,
                                     std::size_t columns) const {
    return {units + row * PackedRowWords(columns), rows + row, escapes};
  }
};

/// A BF16 matrix on the device.
struct PackedSource {
  const void* weights_bfloat16{nullptr};
  std::size_t rows{0};
  std::size_t columns{0};
};

/// Owns the packed copies of a model's decode matrices, found by the device
/// address of the BF16 matrix they were made from.
class PackedWeights {
public:
  PackedWeights() = default;
  ~PackedWeights();
  PackedWeights(const PackedWeights&) = delete;
  PackedWeights& operator=(const PackedWeights&) = delete;

  /// Packs `sources` on `stream`, decodes every copy once and waits. Returns
  /// false and holds nothing when the device memory for the copies is not
  /// available or a row is not 1,024, 2,048, 3,072 or a multiple of 2,048
  /// weights; throws when a copy does not decode to its BF16 matrix. With
  /// `counting` it only adds up the memory of the copies, without their few
  /// escapes: Find() then knows the matrices, but nothing may read them.
  [[nodiscard]] bool Pack(std::span<const PackedSource> sources,
                          hipStream_t stream,
                          gufo::hip::BufferSink* counting = nullptr);

  /// True when `matrix`, one of the copies, holds the weights of `source`.
  /// Waits for `stream`.
  [[nodiscard]] bool Matches(const PackedMatrix& matrix,
                             const PackedSource& source,
                             hipStream_t stream) const;

  /// The copy of the matrix at `weights_bfloat16`, or nullptr.
  [[nodiscard]] const PackedMatrix* Find(const void* weights_bfloat16) const;

private:
  void Free();

  void* allocation_{nullptr};
  void* escapes_{nullptr};
  std::unordered_map<const void*, PackedMatrix> matrices_;
};

/// `rows` rows of a packed matrix and where their FP32 products go, vector
/// `v` at `output + v * rows`.
struct PackedGemvGroup {
  PackedMatrix matrix;
  float* output{nullptr};
  std::size_t rows{0};
};

inline constexpr std::size_t kPackedGemvMaxGroups = 3;
inline constexpr std::size_t kPackedGemvMaxBatch = 8;

/// How the products of a row are summed. BF16 products are exact in FP32, so
/// the order alone decides the result.
enum class PackedOrder {
  /// Eight waves of 32 lanes, as `LaunchBfloat16Gemv`.
  kEightWaves,
  /// One wave of 32 lanes, as Qwen3-ASR's decode GEMV.
  kOneWave,
};

/// GEMV of `batch` input vectors over up to `kPackedGemvMaxGroups` packed
/// matrices of `columns` weights per row, all from one `PackedWeights`. Every
/// weight decodes to its BF16 value and each row is summed in `order`, so the
/// results equal the BF16 kernel's of that order bit for bit while reading
/// three quarters of the bytes. Returns false for a shape it does not cover or
/// inputs that are not 16-byte aligned.
[[nodiscard]] bool LaunchPackedGemv(std::span<const PackedGemvGroup> groups,
                                    const void* inputs_bfloat16,
                                    std::size_t batch, std::size_t columns,
                                    PackedOrder order, hipStream_t stream);

/// `LaunchBfloat16GemvSwiGlu` over packed gate and up matrices, bit for bit.
[[nodiscard]] bool LaunchPackedGemvSwiGlu(
    const PackedMatrix& gate, const PackedMatrix& up,
    const void* inputs_bfloat16, void* output_bfloat16, std::size_t batch,
    std::size_t rows, std::size_t columns, hipStream_t stream);

/// Writes the `count` rows `row_ids` of a packed matrix to `output` as FP32.
void LaunchPackedRowLookup(const PackedMatrix& matrix,
                           const std::uint32_t* row_ids, float* output,
                           std::size_t count, std::size_t columns,
                           hipStream_t stream);

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_PACKED_ROWS_HPP_
