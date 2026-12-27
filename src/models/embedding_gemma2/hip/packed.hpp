#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_PACKED_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_PACKED_HPP_

#include <cstddef>
#include <cstdint>

#if defined(__HIP__)
#define GUFO_EMBEDDING_GEMMA2_HOST_DEVICE __host__ __device__
#else
#define GUFO_EMBEDDING_GEMMA2_HOST_DEVICE
#endif

namespace gufo::models::embedding_gemma2::hip {

// The projections read packed BF16 matrices. One is [column / 16][row / 16]
// fragments of 16 rows by 16 columns, and a fragment is the first eight numbers
// of its rows, then their last eight, so that both loads of a wave read whole
// cache lines. Weights are packed with a row for each output channel.
constexpr int kFragmentBytes = 512;

/// Rows that a packed matrix of activations has memory for: a projection reads
/// whole tiles of 64.
GUFO_EMBEDDING_GEMMA2_HOST_DEVICE constexpr std::uint32_t PaddedRows(
    std::size_t rows) {
  return static_cast<std::uint32_t>((rows + 63) / 64 * 64);
}

/// Where a number of a packed matrix of `rows` rows, a multiple of 16, is.
GUFO_EMBEDDING_GEMMA2_HOST_DEVICE constexpr std::size_t PackedIndex(
    std::uint32_t rows, std::uint32_t row, std::uint32_t column) {
  return (std::size_t{column / 16} * rows + row / 16 * 16) * 16 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}

/// The same in a head of an attention operand, which is [row / 16][column / 16]
/// fragments: of [row % 16][column % 16] for queries and keys, and transposed
/// for values.
GUFO_EMBEDDING_GEMMA2_HOST_DEVICE constexpr std::size_t PackedHeadIndex(
    std::uint32_t head_dim, std::uint32_t row, std::uint32_t column) {
  return std::size_t{row / 16 * 16} * head_dim + column / 16 * 256 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}
GUFO_EMBEDDING_GEMMA2_HOST_DEVICE constexpr std::size_t PackedValueIndex(
    std::uint32_t head_dim, std::uint32_t row, std::uint32_t column) {
  return std::size_t{row / 16 * 16} * head_dim + column / 16 * 256 +
         row % 16 / 8 * 128 + column % 16 * 8 + row % 8;
}

}  // namespace gufo::models::embedding_gemma2::hip
#endif
