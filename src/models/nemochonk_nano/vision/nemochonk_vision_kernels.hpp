// The kernels of the vision encoder, on FP16 matrix instructions with FP32
// sums. They work on whole tiles of 64 rows and also compute the rows that pad
// an image, whose values nothing depends on: these must only be finite.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk::vision::ops {

inline constexpr std::uint32_t kHidden = 2048;
inline constexpr std::uint32_t kHeads = 16;
inline constexpr std::uint32_t kHeadDim = kHidden / kHeads;  // 128
inline constexpr std::uint32_t kFfn = 6144;
inline constexpr std::uint32_t kMergeDim =
    kHidden * kSpatialMerge * kSpatialMerge;
/// A patch's 588 samples, padded to whole fragments.
inline constexpr std::uint32_t kPatchDim = 3 * kPatchSize * kPatchSize;
inline constexpr std::uint32_t kPatchInner = (kPatchDim + 15) / 16 * 16;
/// Patches per side of the largest image (1540 / 14).
inline constexpr std::uint32_t kMaxPatchSide = kMaxImageSize / kPatchSize;

constexpr __host__ __device__ std::uint32_t PaddedRows(std::uint32_t rows) {
  return (rows + 63U) / 64U * 64U;
}

/// Rows [first, first + count) of packed activations, which are FP16 fragments
/// of 16 rows and 16 columns: [column/16][row/16][column%16/8][row%16][8].
/// `total` is a multiple of 64 and `first` one of 16.
struct Rows {
  std::uint32_t first, count, total;
};
/// Bytes of a head's queries, keys or values.
constexpr std::size_t HeadBytes(std::uint32_t total_rows) {
  return std::size_t{total_rows} * kHeadDim * 2;
}
/// Index in the residual, which is FP32: [row/16][column/4][row%16][4].
constexpr __host__ __device__ std::size_t HiddenIndex(std::size_t row,
                                                      std::size_t column) {
  return row / 16 * 16 * kHidden + column / 4 * 64 + row % 16 * 4 + column % 4;
}

/// Gated activations pass FP16's 65504 in the last layer (67912 for a photo),
/// so they are stored scaled.
inline constexpr float kGatedScale = 1.0F / 64;

/// How a projection's weights [channels][inner] move when they are packed.
enum class Weights : std::uint8_t {
  kPlain,
  /// wq, wk and wv: the halves of a rotary pair end up in one lane.
  kQkv,
  /// w1 and w3: 32 gate channels alternate with the 32 they gate.
  kGated,
  /// w2: undoes kGatedScale.
  kDown,
  /// The merger: its input holds one patch of a cell after the other.
  kMerger,
};
/// Packs a projection to FP16 fragments; `channels` is a multiple of 64. Inner
/// columns past the source's `source_inner` are zero.
void LaunchPackWeights(const std::uint16_t* bf16, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       Weights kind, hipStream_t stream);
void LaunchPackWeights(const float* weight, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       std::uint32_t source_inner, Weights kind,
                       hipStream_t stream);

/// Where a patch is in its image, in patches.
struct PatchPosition {
  std::uint16_t y, x;
};
/// Rotary factors: [query, key][row, column][position][8][cosines of four
/// pairs, their sines]. Those of keys include the scale of the scores.
inline constexpr std::size_t kRotaryFloats =
    std::size_t{2} * kMaxPatchSide * kHeadDim;
void FillRotary(float* rotary);

/// Packs the patches of a normalized planar [3][height][width] image.
void LaunchPatches(const float* pixels, const PatchPosition* patches,
                   std::uint16_t* output, Rows rows, std::uint32_t height,
                   std::uint32_t width, hipStream_t stream);

/// RMSNorm of rows of the residual into packed activations. With `merge`, every
/// four rows make one row of kMergeDim columns, of PaddedRows(total / 4).
void LaunchNorm(const float* hidden, const float* weight, std::uint16_t* output,
                Rows rows, bool merge, hipStream_t stream);
/// RMSNorm of rows of the residual in place.
void LaunchNorm(float* hidden, const float* weight, Rows rows,
                hipStream_t stream);

/// Queries, keys and values of all heads, after the rotary embedding.
void LaunchQkv(const std::uint16_t* weight, const std::uint16_t* input,
               const PatchPosition* patches, const float* rotary, void* qkv,
               std::uint32_t rows, hipStream_t stream);
/// Attention among the rows of an image into packed activations.
void LaunchAttention(const void* qkv, std::uint16_t* output, Rows image,
                     hipStream_t stream);

/// kGatedScale * silu(w1 x) * (w3 x) of `rows`, packed as
/// PaddedRows(rows.count) rows of their own.
void LaunchGated(const std::uint16_t* weight, const std::uint16_t* input,
                 Rows rows, std::uint16_t* output, hipStream_t stream);
enum class Activation : std::uint8_t { kNone, kGeluTanh };
/// A projection of `rows` and its activation, packed the same way.
void LaunchActivated(const std::uint16_t* weight, const std::uint16_t* input,
                     Rows rows, std::uint16_t* output, std::uint32_t channels,
                     std::uint32_t inner, Activation activation,
                     hipStream_t stream);
/// Sets the rows of the residual from `first` on to a projection of `rows`, or
/// adds it to them.
void LaunchResidual(const std::uint16_t* weight, const std::uint16_t* input,
                    Rows rows, float* hidden, std::uint32_t first,
                    std::uint32_t inner, bool add, hipStream_t stream);
/// A projection of `rows` in row-major FP32.
void LaunchProjection(const std::uint16_t* weight, const std::uint16_t* input,
                      Rows rows, float* output, std::uint32_t channels,
                      std::uint32_t inner, hipStream_t stream);

}  // namespace gufo::models::nemochonk::vision::ops
