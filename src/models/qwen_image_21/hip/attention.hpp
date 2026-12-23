#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_ATTENTION_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_ATTENTION_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen_image_21::hip {

// Attention reads head rows as [head][row / 16] blocks of 16 rows, whose
// channels are padded to a multiple of 16. A query or key block is
// [channel / 8][row % 16][8] in BF16. A value block follows its key block and
// is [channel / 16][row % 2][channel % 16][row % 16 / 2] in FP16.
constexpr int HeadBlock(int channels) {
  return (channels + 15) / 16 * 256;
}

/// Packed matrices hold whole fragments of 16 rows.
constexpr std::size_t PaddedRows(int rows) {
  return (static_cast<std::size_t>(rows) + 15) / 16 * 16;
}

/// Up to three consecutive key/value spans. `stride` is the number of 16-row
/// blocks per head; unused spans have no rows. Value rows past a span in its
/// last block need finite numbers, and the kernel reads up to 2.5 KiB past it.
struct KeySpans {
  const std::uint16_t* data[3]{};
  int stride[3]{};
  int rows[3]{};
  // Consecutive query heads that share a key head.
  int repeat{1};
};

/// Attention of 128-wide heads; writes the PackDense16 layout. Query i sees
/// the first limits[i] keys, at least one, or every key without `limits`.
/// Limits never decrease. Other keys do not change a bit of its result.
void Attention128(const std::uint16_t* queries, int query_stride,
                  const KeySpans& keys, std::uint16_t* output, int heads,
                  int rows, hipStream_t stream, const int* limits = nullptr);

/// Attention of 72-wide heads; writes plain rows of heads x 72 channels.
void Attention72(const std::uint16_t* queries, int query_stride,
                 const KeySpans& keys, std::uint16_t* output, int heads,
                 int rows, hipStream_t stream);

}  // namespace gufo::models::qwen_image_21::hip

#endif  // GUFO_MODELS_QWEN_IMAGE_21_HIP_ATTENTION_HPP_
