#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/minimax_h3/video_vae_dense.hip.hpp"

namespace gufo::minimax_h3::video_vae_ops {

// output[row][column] = input * weight + bias for narrow inputs.
static __global__ void NarrowLinearKernel(
    const float* input, const float* weight, const float* bias, float* output,
    std::uint32_t rows, std::uint32_t input_width, std::uint32_t output_width) {
  const std::uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t row = blockIdx.y;
  if (row >= rows || column >= output_width) {
    return;
  }
  const float* source = input + static_cast<std::size_t>(row) * input_width;
  const float* factor = weight + static_cast<std::size_t>(column) * input_width;
  float sum = 0.0F;
  for (std::uint32_t index = 0; index < input_width; ++index) {
    sum = fmaf(source[index], factor[index], sum);
  }
  output[static_cast<std::size_t>(row) * output_width + column] =
      sum + bias[column];
}

inline void LaunchNarrowLinear(const float* input, const float* weight,
                               const float* bias, float* output,
                               std::uint32_t rows, std::uint32_t input_width,
                               std::uint32_t output_width, hipStream_t stream) {
  constexpr std::uint32_t kThreads = 256;
  hipLaunchKernelGGL(NarrowLinearKernel,
                     dim3((output_width + kThreads - 1U) / kThreads, rows),
                     dim3(kThreads), 0, stream, input, weight, bias, output,
                     rows, input_width, output_width);
}

static __global__ void PrepareTileKernel(
    const float* normalized, const float* mean, const float* deviation,
    float* rows, std::uint32_t latent_time, std::uint32_t latent_height,
    std::uint32_t latent_width, std::uint32_t start_time, std::uint32_t start_y,
    std::uint32_t start_x, std::uint32_t tile_time, std::uint32_t tile_height,
    std::uint32_t tile_width, std::uint32_t channels) {
  const std::size_t elements =
      static_cast<std::size_t>(tile_time) * tile_height * tile_width * channels;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::uint32_t channel = index % channels;
  std::size_t remaining = index / channels;
  const std::uint32_t x = remaining % tile_width;
  remaining /= tile_width;
  const std::uint32_t y = remaining % tile_height;
  const std::uint32_t time = remaining / tile_height;
  const std::size_t source =
      (((static_cast<std::size_t>(channel) * latent_time +
         (start_time + time)) *
            latent_height +
        (start_y + y)) *
           latent_width +
       (start_x + x));
  rows[index] = fmaf(normalized[source], deviation[channel], mean[channel]);
}

inline void LaunchPrepareTile(
    const float* normalized, const float* mean, const float* deviation,
    float* rows, std::uint32_t latent_time, std::uint32_t latent_height,
    std::uint32_t latent_width, std::uint32_t start_time, std::uint32_t start_y,
    std::uint32_t start_x, std::uint32_t tile_time, std::uint32_t tile_height,
    std::uint32_t tile_width, std::uint32_t channels, hipStream_t stream) {
  const std::size_t elements =
      static_cast<std::size_t>(tile_time) * tile_height * tile_width * channels;
  constexpr std::size_t kThreads = 256;
  hipLaunchKernelGGL(
      PrepareTileKernel, dim3((elements + kThreads - 1U) / kThreads),
      dim3(kThreads), 0, stream, normalized, mean, deviation, rows, latent_time,
      latent_height, latent_width, start_time, start_y, start_x, tile_time,
      tile_height, tile_width, channels);
}

static __global__ void RopeKernel(float* cosine, float* sine,
                                  std::uint32_t patches, std::uint32_t sequence,
                                  std::uint32_t tile_time,
                                  std::uint32_t tile_height,
                                  std::uint32_t tile_width) {
  const std::uint32_t frequency = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t row = blockIdx.y;
  if (row >= sequence || frequency >= 24) {
    return;
  }
  const std::size_t output = static_cast<std::size_t>(row) * 24 + frequency;
  if (row >= patches) {
    cosine[output] = 1.0F;
    sine[output] = 0.0F;
    return;
  }
  std::uint32_t remaining = row;
  const std::uint32_t x = remaining % tile_width;
  remaining /= tile_width;
  const std::uint32_t y = remaining % tile_height;
  const std::uint32_t time = remaining / tile_height;
  const std::uint32_t axis = frequency / 8U;
  const std::uint32_t frequency_in_axis = frequency % 8U;
  float coordinate = 0.0F;
  if (axis == 0) {
    coordinate = 2.0F * ((static_cast<float>(time) + 0.5F) /
                         static_cast<float>(tile_time)) -
                 1.0F;
  } else if (axis == 1) {
    coordinate = 2.0F * ((static_cast<float>(y) + 0.5F) /
                         static_cast<float>(tile_height)) -
                 1.0F;
  } else {
    coordinate = 2.0F * ((static_cast<float>(x) + 0.5F) /
                         static_cast<float>(tile_width)) -
                 1.0F;
  }
  constexpr float kTwoPi = 6.28318530717958647692F;
  const float inverse =
      1.0F / powf(100.0F, static_cast<float>(frequency_in_axis) * 0.125F);
  const float angle = kTwoPi * coordinate * inverse;
  cosine[output] = cosf(angle);
  sine[output] = sinf(angle);
}

inline void LaunchRope(float* cosine, float* sine, std::uint32_t patches,
                       std::uint32_t sequence, std::uint32_t tile_time,
                       std::uint32_t tile_height, std::uint32_t tile_width,
                       hipStream_t stream) {
  hipLaunchKernelGGL(RopeKernel, dim3(1, sequence), dim3(32), 0, stream, cosine,
                     sine, patches, sequence, tile_time, tile_height,
                     tile_width);
}

// Both norms read rows of `width` values and write the packed row groups of
// the native projections; padding rows are zero.
__device__ __forceinline__ std::size_t PackedIndex(std::uint32_t row,
                                                   std::uint32_t column,
                                                   std::uint32_t width) {
  return (static_cast<std::size_t>(row / kRowGroup) * width + column) *
             kRowGroup +
         row % kRowGroup;
}

static __global__ void RmsNormKernel(const float* input, const float* weight,
                                     float* output, std::uint32_t rows,
                                     std::uint32_t width, float epsilon) {
  constexpr std::uint32_t kRowsPerBlock = 8;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wave = threadIdx.x >> 5U;
  const std::uint32_t row = blockIdx.x * kRowsPerBlock + wave;
  if (row >= rows) {
    for (std::uint32_t column = lane; column < width; column += 32U) {
      output[PackedIndex(row, column, width)] = 0.0F;
    }
    return;
  }
  const std::size_t base = static_cast<std::size_t>(row) * width;
  float local = 0.0F;
  for (std::uint32_t column = lane; column < width; column += 32U) {
    local = fmaf(input[base + column], input[base + column], local);
  }
#pragma unroll
  for (std::uint32_t stride = 16U; stride != 0U; stride >>= 1U) {
    local += __shfl_down(local, stride, 32);
  }
  const float inverse =
      rsqrtf(__shfl(local, 0, 32) / static_cast<float>(width) + epsilon);
  for (std::uint32_t column = lane; column < width; column += 32U) {
    output[PackedIndex(row, column, width)] =
        input[base + column] * inverse * weight[column];
  }
}

inline void LaunchRmsNorm(const float* input, const float* weight,
                          float* output, std::uint32_t rows,
                          std::uint32_t width, float epsilon,
                          hipStream_t stream) {
  constexpr std::uint32_t kRowsPerBlock = 8;
  hipLaunchKernelGGL(RmsNormKernel, dim3(PackedRows(rows) / kRowsPerBlock),
                     dim3(kRowsPerBlock * 32U), 0, stream, input, weight,
                     output, rows, width, epsilon);
}

static __global__ void LayerNormKernel(const float* input, const float* weight,
                                       const float* bias, float* output,
                                       std::uint32_t rows, std::uint32_t width,
                                       float epsilon) {
  constexpr std::uint32_t kRowsPerBlock = 8;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wave = threadIdx.x >> 5U;
  const std::uint32_t row = blockIdx.x * kRowsPerBlock + wave;
  const bool active = row < rows;
  const std::size_t base = static_cast<std::size_t>(row) * width;
  float local_sum = 0.0F;
  if (active) {
    for (std::uint32_t column = lane; column < width; column += 32U) {
      local_sum += input[base + column];
    }
  }
  for (std::uint32_t stride = 16U; stride != 0; stride >>= 1U) {
    const float peer = __shfl_down(local_sum, stride, 32);
    if (lane < stride) {
      local_sum += peer;
    }
  }
  const float mean = __shfl(local_sum, 0, 32) / static_cast<float>(width);
  float local_square = 0.0F;
  if (active) {
    for (std::uint32_t column = lane; column < width; column += 32U) {
      const float centered = input[base + column] - mean;
      local_square = fmaf(centered, centered, local_square);
    }
  }
  for (std::uint32_t stride = 16U; stride != 0; stride >>= 1U) {
    const float peer = __shfl_down(local_square, stride, 32);
    if (lane < stride) {
      local_square += peer;
    }
  }
  const float variance =
      __shfl(local_square, 0, 32) / static_cast<float>(width);
  const float inverse = rsqrtf(variance + epsilon);
  if (active) {
    for (std::uint32_t column = lane; column < width; column += 32U) {
      output[PackedIndex(row, column, width)] =
          (input[base + column] - mean) * inverse * weight[column] +
          bias[column];
    }
  } else {
    for (std::uint32_t column = lane; column < width; column += 32U) {
      output[PackedIndex(row, column, width)] = 0.0F;
    }
  }
}

inline void LaunchLayerNorm(const float* input, const float* weight,
                            const float* bias, float* output,
                            std::uint32_t rows, std::uint32_t width,
                            float epsilon, hipStream_t stream) {
  constexpr std::uint32_t kRowsPerBlock = 8;
  hipLaunchKernelGGL(LayerNormKernel, dim3(PackedRows(rows) / kRowsPerBlock),
                     dim3(kRowsPerBlock * 32U), 0, stream, input, weight, bias,
                     output, rows, width, epsilon);
}

static __global__ void UnpackRgbKernel(const float* projected,
                                       const std::int32_t* frames, float* rgb,
                                       std::uint32_t frame_count,
                                       std::uint32_t tile_height,
                                       std::uint32_t tile_width,
                                       std::uint32_t output_frames) {
  const std::size_t elements = static_cast<std::size_t>(frame_count) *
                               tile_height * 16U * tile_width * 16U * 3U;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::uint32_t channel = index % 3U;
  std::size_t remaining = index / 3U;
  const std::uint32_t x = remaining % (tile_width * 16U);
  remaining /= tile_width * 16U;
  const std::uint32_t y = remaining % (tile_height * 16U);
  const std::uint32_t selected = remaining / (tile_height * 16U);
  const std::uint32_t frame = static_cast<std::uint32_t>(frames[selected]);
  if (frame >= output_frames) {
    return;
  }
  std::uint32_t decoded_time = frame + 3U;
  if (output_frames == 22U && frame >= 17U) {
    decoded_time += 3U;
  }
  const std::uint32_t patch_time = decoded_time / 4U;
  const std::uint32_t within_time = decoded_time % 4U;
  const std::uint32_t patch_y = y / 16U;
  const std::uint32_t within_y = y % 16U;
  const std::uint32_t patch_x = x / 16U;
  const std::uint32_t within_x = x % 16U;
  const std::size_t patch =
      (static_cast<std::size_t>(patch_time) * tile_height + patch_y) *
          tile_width +
      patch_x;
  const std::size_t component =
      (((static_cast<std::size_t>(channel) * 4U + within_time) * 16U +
        within_y) *
           16U +
       within_x);
  constexpr float kMean[3] = {0.485F, 0.456F, 0.406F};
  constexpr float kDeviation[3] = {0.229F, 0.224F, 0.225F};
  const float value = fmaf(projected[patch * 3072U + component],
                           kDeviation[channel], kMean[channel]);
  rgb[index] = fminf(1.0F, fmaxf(0.0F, value));
}

inline void LaunchUnpackRgb(const float* projected, const std::int32_t* frames,
                            float* rgb, std::uint32_t frame_count,
                            std::uint32_t tile_height, std::uint32_t tile_width,
                            std::uint32_t output_frames, hipStream_t stream) {
  const std::size_t elements = static_cast<std::size_t>(frame_count) *
                               tile_height * 16U * tile_width * 16U * 3U;
  constexpr std::size_t kThreads = 256;
  hipLaunchKernelGGL(UnpackRgbKernel,
                     dim3((elements + kThreads - 1U) / kThreads),
                     dim3(kThreads), 0, stream, projected, frames, rgb,
                     frame_count, tile_height, tile_width, output_frames);
}

}  // namespace gufo::minimax_h3::video_vae_ops

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_OPS_HIP_HPP_
