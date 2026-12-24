#ifndef GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_OPS_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_OPS_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::qwen3_tts::hip {

void LaunchAdd(const float* left, const float* right, float* output,
               std::size_t elements, hipStream_t stream);

void LaunchAddBias(float* values, const float* bias, std::size_t rows,
                   std::size_t columns, hipStream_t stream);

void LaunchAddScaledChannels(float* residual, const float* update,
                             const float* scale, std::size_t rows,
                             std::size_t columns, hipStream_t stream);

void LaunchLayerNorm(const float* input, const float* weight, const float* bias,
                     float* output, std::size_t rows, std::size_t columns,
                     float epsilon, hipStream_t stream);

void LaunchRope(float* query, float* key, std::size_t frames, std::size_t heads,
                std::size_t head_dimension, float rope_theta,
                hipStream_t stream, std::size_t start_position = 0);

void LaunchSlidingCausalAttention(
    const float* query, const float* key, const float* value, float* output,
    std::size_t frames, std::size_t heads, std::size_t head_dimension,
    std::size_t sliding_window, hipStream_t stream,
    std::size_t query_offset = 0, std::size_t key_frames = 0);

void LaunchGelu(float* values, std::size_t elements, hipStream_t stream);

}  // namespace gufo::models::qwen3_tts::hip
#endif

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_OPS_HPP_
