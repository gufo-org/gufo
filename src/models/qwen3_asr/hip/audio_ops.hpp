#ifndef GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_OPS_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_OPS_HPP_

#include <array>
#include <cstddef>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::qwen3_asr::hip {

void LaunchChunkLogMel(const float* input, void* output_bfloat16,
                       std::size_t frames, std::size_t chunks,
                       hipStream_t stream);

void LaunchPackConvolutionWeights(const void* input, void* output,
                                  hipStream_t stream);

/// A 3x3 convolution of stride two, its bias and the GELU after it.
void LaunchConvolution3x3(const void* input, const void* weight,
                          const void* bias, void* output, std::size_t chunks,
                          std::size_t input_channels, std::size_t height,
                          std::size_t width, hipStream_t stream);

void LaunchConvOutputLayout(const void* input_bfloat16, void* output_bfloat16,
                            std::size_t chunks, hipStream_t stream);

void LaunchAddPosition(const float* projected, float* output,
                       std::size_t tokens, hipStream_t stream);

void LaunchLayerNormToBfloat16(const float* input, const void* weight_bfloat16,
                               const void* bias_bfloat16, void* output_bfloat16,
                               std::size_t rows, std::size_t columns,
                               float epsilon, hipStream_t stream);

void LaunchBiasRoundBfloat16(float* values, const void* bias_bfloat16,
                             std::size_t rows, std::size_t columns,
                             hipStream_t stream);

/// `residual += update + bias`, rounding both sums to BF16.
void LaunchBiasedResidualAddBfloat16(float* residual, const float* update,
                                     const void* bias_bfloat16,
                                     std::size_t tokens, hipStream_t stream);

void LaunchBiasGeluToBfloat16(const float* input, const void* bias_bfloat16,
                              void* output_bfloat16, std::size_t rows,
                              std::size_t columns, hipStream_t stream);

/// BF16 values that hold the split heads of `tokens`.
[[nodiscard]] constexpr std::size_t AttentionHeadsSize(std::size_t tokens) {
  return 3U * 1024U * ((tokens + 7U) / 8U * 8U);
}

/// Adds their biases to the query, key and value projections, rounds them to
/// BF16 and stores them head by head for `LaunchSelfAttention`: queries and
/// keys as [head, token, 64], values as [head, token / 8, 64, token % 8] with
/// zeros after the last token.
void LaunchSplitAttentionHeads(
    const std::array<const float*, 3>& projections,
    const std::array<const void*, 3>& biases_bfloat16, void* heads_bfloat16,
    std::size_t tokens, hipStream_t stream);

/// Attention from every token to every token, over 16 heads of 64.
void LaunchSelfAttention(const void* heads_bfloat16, void* output_bfloat16,
                         std::size_t tokens, hipStream_t stream);

void LaunchAllFinite(const float* values, std::size_t count,
                     std::uint32_t* finite, hipStream_t stream);

}  // namespace gufo::models::qwen3_asr::hip
#endif

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_AUDIO_OPS_HPP_
