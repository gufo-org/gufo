// The head's kernels. All arithmetic is F32; the matrices stay the Q8_0 blocks
// of the GGUF, split into their integers and their scales.
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace gufo::models::clef_2::hip {

inline constexpr int kHidden = 2048;
inline constexpr int kWidth = 1024;
inline constexpr int kFeedForward = 4096;
inline constexpr int kHeads = 16;
inline constexpr int kHeadWidth = kWidth / kHeads;
inline constexpr int kQ8Block = 32;
inline constexpr float kNormEps = 1e-5F;

/// `rows` rows of `columns` values: multiples of 256 and of 128.
struct Matrix {
  const std::int8_t* values;
  /// One per 32 values of a row.
  const float* scales;
  /// One per row, or null.
  const float* bias;
  int rows;
  int columns;
};

/// Rows [begin, end) of a pass to add to the sum in `slot`.
struct SumRange {
  std::int32_t begin;
  std::int32_t end;
  std::int32_t slot;
};

/// out[i] = LayerNorm(in[i]) for `rows` rows of `width` values, a multiple of
/// 256. In place is allowed.
[[nodiscard]] hipError_t LayerNorm(const float* in, const float* weight,
                                   const float* bias, float* out, int rows,
                                   int width, hipStream_t stream);

/// What Multiply does with matrix * in + bias.
enum class Output : std::uint8_t { kStore, kGelu, kAdd };

/// `in` holds rows of matrix.columns values, `out` rows of matrix.rows values.
[[nodiscard]] hipError_t Multiply(const Matrix& matrix, const float* in,
                                  float* out, int rows, Output output,
                                  hipStream_t stream);

/// Multi-head attention of `queries` query rows over `keys` key rows, before
/// the output projection. All rows are kWidth wide.
[[nodiscard]] hipError_t Attend(const float* query, const float* key,
                                const float* value, float* out, int queries,
                                int keys, hipStream_t stream);

/// Adds rows of `in` to the kHidden-wide sums.
[[nodiscard]] hipError_t AddRows(const float* in, const SumRange* ranges,
                                 float* sums, int count, hipStream_t stream);

}  // namespace gufo::models::clef_2::hip
