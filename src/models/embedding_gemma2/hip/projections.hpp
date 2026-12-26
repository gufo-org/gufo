#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_HIP_PROJECTIONS_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_HIP_PROJECTIONS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "packed.hpp"

namespace gufo::models::embedding_gemma2::hip {

// Matrix-core kernels for BF16 operands and float32 sums. `inner` is a multiple
// of 64 and so are the channels. The sums of a row depend on nothing but that
// row, so an input gives the same bits alone and in any batch.
//
// Weights and activations are packed (see packed.hpp), the latter with
// PaddedRows(rows) rows. Float32 matrices are row-major.

/// Packs row-major weights, one row for each of `channels`. `gated` ones are
/// the gate's rows and then those it gates, which alternate in groups of 32
/// after.
void PackWeights(const std::uint16_t* weight, std::uint32_t channels,
                 std::uint32_t inner, bool gated, std::uint16_t* packed);

/// output[rows, channels] = input[rows, inner] * weight[channels, inner]^T.
void LaunchProjection(const void* weight, const void* input, std::size_t rows,
                      float* output, std::uint32_t channels,
                      std::uint32_t inner, hipStream_t stream);

/// output = gelu_tanh(input * gate^T) * (input * up^T), rounded to BF16, for
/// `width` channels, with `gated` weights.
void LaunchGatedProjection(const void* gate_up, const void* input,
                           std::size_t rows, void* output, std::uint32_t width,
                           std::uint32_t inner, hipStream_t stream);

/// output = RMS norm of `state` times `weight`, rounded to BF16.
void LaunchPackedNorm(const float* state, const void* weight, void* output,
                      std::size_t rows, std::uint32_t width, float epsilon,
                      hipStream_t stream);

/// Bounds that a number is clamped to.
struct Range {
  float low{-std::numeric_limits<float>::infinity()};
  float high{std::numeric_limits<float>::infinity()};
};

/// output = input * weight^T for a float32 `input` of [rows][inner], without
/// rounding it: `parts` gets three BF16 matrices that add up to it exactly. It
/// needs 3 * PaddedRows(rows) * inner numbers.
/// A single row is added up in float64 instead and leaves `parts` alone.
void LaunchExactProjection(const void* weight, const float* input, void* parts,
                           std::size_t rows, float* output,
                           std::uint32_t channels, std::uint32_t inner,
                           Range input_range, Range output_range,
                           hipStream_t stream);

/// state = (state + RMS norm of `update` times `weight`) * scalar. Then, unless
/// `output` is null, it gets the RMS norm of `state` times `next_weight`, or
/// just `state` if that is null, rounded to BF16.
void LaunchResidualNorm(const float* update, const void* weight, float* state,
                        const void* next_weight, void* output, std::size_t rows,
                        std::uint32_t width, float epsilon, hipStream_t stream,
                        float scalar = 1.0F);

}  // namespace gufo::models::embedding_gemma2::hip
#endif
