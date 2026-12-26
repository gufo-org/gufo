#ifndef GUFO_MODELS_QWEN_VISION_KERNELS_HIP_HPP_
#define GUFO_MODELS_QWEN_VISION_KERNELS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// The kernels of the vision encoder. They work on whole tiles of 64 rows and
// also compute the rows that pad an image, whose values nothing depends on:
// these must only be finite.
namespace gufo::models::qwen::vision::ops {

constexpr std::uint32_t kHidden = 1152;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = 72;
constexpr std::uint32_t kFfn = 4304;
constexpr std::uint32_t kMergeHidden = kHidden * 4;
constexpr std::uint32_t kPatchPixels = 16 * 16 * 3;
constexpr std::uint32_t kPositionGrid = 48;

constexpr __host__ __device__ std::uint32_t PaddedRows(std::uint32_t rows) {
  return (rows + 63U) / 64U * 64U;
}
constexpr __host__ __device__ std::uint32_t PaddedChannels(
    std::uint32_t channels) {
  return (channels + 63U) / 64U * 64U;
}

// Rows [first, first + count) of packed activations, which are FP16 fragments
// of 16 rows and 16 columns: [column/16][row/16][column%16/8][row%16][8].
// `total` is a multiple of 64 and `first` one of 16.
struct Rows {
  std::uint32_t first, count, total;
};
// Queries, keys and values of a head are fragments of 80 columns for its 72
// channels.
constexpr std::uint32_t kHeadColumns = 80;
constexpr std::size_t HeadBytes(std::uint32_t total_rows) {
  return std::size_t{total_rows} * kHeadColumns * 2;
}
// Index in the residual, which is FP32: [row/16][column/4][row%16][4].
constexpr __host__ __device__ std::size_t HiddenIndex(std::size_t row,
                                                      std::size_t column) {
  return row / 16 * 16 * kHidden + column / 4 * 64 + row % 16 * 4 + column % 4;
}

enum class Weights { kPlain, kQkv };
// Packs a [channels][inner] projection to FP16 fragments of
// PaddedChannels(channels) rows, and its bias. Rows and biases of queries and
// keys move so that the two halves of a rotary pair end up in one lane.
void LaunchPackWeights(const std::uint16_t* bf16, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       Weights kind, hipStream_t stream);
void LaunchPackWeights(const float* weight, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       hipStream_t stream);
void LaunchPackBias(const float* bias, float* packed, std::uint32_t channels,
                    Weights kind, hipStream_t stream);

// Where a patch is in its image, in patches.
struct PatchPosition {
  std::uint16_t y, x;
};
// Rotary factors of the rows and columns below `positions`. Those of keys
// include the scale of the scores.
constexpr __host__ __device__ std::size_t RotaryFloats(
    std::uint32_t positions) {
  return std::size_t{2} * positions * kHeadDim / 2;
}
void LaunchRotary(float* rotary, std::uint32_t positions, hipStream_t stream);

// Projects the patches of an RGB8 image of height x width patches and adds the
// learned positions, `grid`.
void LaunchPatches(const std::uint8_t* pixels, const std::uint16_t* weight,
                   const float* bias, const float* grid,
                   const PatchPosition* patches, float* hidden,
                   std::uint32_t height, std::uint32_t width,
                   hipStream_t stream);

// A LayerNorm of kHidden columns. With `merge`, every four rows make one row of
// kMergeHidden columns, of PaddedRows(total / 4).
struct Norm {
  const float* weight;
  const float* bias;
  bool merge{false};
};
// Normalizes rows of the residual into packed activations.
void LaunchNorm(const float* hidden, Norm norm, std::uint16_t* output,
                Rows rows, hipStream_t stream);

// Queries, keys and values of all heads, after the rotary embedding.
void LaunchQkv(const std::uint16_t* weight, const float* bias,
               const std::uint16_t* input, const PatchPosition* patches,
               const float* rotary, std::uint32_t positions, void* qkv,
               std::uint32_t rows, hipStream_t stream);
// Attention among the rows of an image, for its queries [first, first + count),
// into packed activations. `first` is a multiple of 256.
void LaunchAttention(const void* qkv, std::uint16_t* output, Rows image,
                     std::uint32_t first, std::uint32_t count,
                     hipStream_t stream);

enum class Gelu { kTanh, kErf };
// A projection of `rows` and its activation, packed as PaddedRows(rows.count)
// rows of their own.
void LaunchActivated(const std::uint16_t* weight, const float* bias,
                     const std::uint16_t* input, Rows rows,
                     std::uint16_t* output, std::uint32_t channels,
                     std::uint32_t inner, Gelu gelu, hipStream_t stream);
// Adds a projection of `rows` to the rows of the residual from `first` on.
void LaunchResidual(const std::uint16_t* weight, const float* bias,
                    const std::uint16_t* input, Rows rows, float* hidden,
                    std::uint32_t first, std::uint32_t inner,
                    hipStream_t stream);
// A projection of `rows` in row-major FP32.
void LaunchProjection(const std::uint16_t* weight, const float* bias,
                      const std::uint16_t* input, Rows rows, float* output,
                      std::uint32_t channels, std::uint32_t inner,
                      hipStream_t stream);

}  // namespace gufo::models::qwen::vision::ops

#endif  // GUFO_MODELS_QWEN_VISION_KERNELS_HIP_HPP_
