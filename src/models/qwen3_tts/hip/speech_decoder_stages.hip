#include "src/models/qwen3_tts/hip/speech_decoder_stages.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gufo::models::qwen3_tts::hip {
namespace {

// Lambdas in these kernels hold register-resident state: a call would spill it.
#define GUFO_INLINE __attribute__((always_inline))

constexpr int kThreads = 256;
constexpr int kColumns = 32;  // of a block: one per lane
constexpr int kCodebooks = 16;
constexpr int kCodebookSize = 2048;
constexpr int kCodebookWidth = 256;
constexpr int kHeads = 16;
constexpr int kHeadWidth = 64;
constexpr int kKeptPerGroup = 1024;

using ScalarFloat = const __attribute__((address_space(4))) float;
using GlobalFloat = const __attribute__((address_space(1))) float;

// Keeps instructions in source order.
__device__ __forceinline__ void Barrier() {
  __builtin_amdgcn_sched_barrier(0);
}

// Hides a value that is the same in every lane from the optimizer, which would
// otherwise fold 64-bit addresses into vector registers.
template<typename T>
__device__ __forceinline__ void OpaqueScalar([[maybe_unused]] T& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+s"(value));
#endif
}

// Computes a value here instead of where it is used.
__device__ __forceinline__ void Settle([[maybe_unused]] float& value) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(value));
#endif
}

// The arguments of the running kernel, read again. Keeping them in registers
// across the main loop of a kernel would take the ones that it needs.
template<typename Arguments>
__device__ __forceinline__ auto ReloadArguments() {
  using Source = const __attribute__((address_space(4))) Arguments*;
  auto source = (Source)__builtin_amdgcn_kernarg_segment_ptr();
  OpaqueScalar(source);
  return source;
}

// 24-bit divisions, which are much shorter.
__device__ __forceinline__ int Quotient(int value, int divisor) {
  return static_cast<int>((static_cast<unsigned>(value) & 0xFFFFFFU) /
                          (static_cast<unsigned>(divisor) & 0xFFFFFFU));
}

__device__ __forceinline__ int PlaneOffset(int time, int stride, int phase,
                                           int dilation, int offset,
                                           int channel) {
  const int step = Quotient(time, dilation);
  return (channel * stride) + ((time - (step * dilation)) * phase) + step +
         offset;
}

__device__ __forceinline__ float* At(const Plane& plane, int channel,
                                     int time) {
  const PlaneLayout& layout = plane.layout;
  return plane.data + PlaneOffset(time, layout.stride, layout.phase,
                                  layout.dilation, layout.offset, channel);
}

__device__ __forceinline__ float SnakeBeta(float value, float alpha,
                                           float beta) {
  const float sine = sinf(value * alpha);
  return value + sine * sine / beta;
}

// values[i] += values[i + half], for halves of 128, 64, ..., 1.
__device__ __forceinline__ float TreeSum(float* values, int count) {
  __syncthreads();
  for (int half = count / 2; half != 0; half >>= 1) {
    if (static_cast<int>(threadIdx.x) < half) {
      values[threadIdx.x] += values[threadIdx.x + half];
    }
    __syncthreads();
  }
  return values[0];
}

// rocBLAS starts the sum of a column at the weight 64 * (block % ChainStarts)
// and wraps around.
__host__ __device__ int ChainStarts(int length) {
  int starts = 1;
  while (starts < 32 && starts * 128 <= length) {
    starts *= 2;
  }
  return starts;
}

// The tiled weights are groups of input channels. Convolutions take one more,
// since a sum can start within a group.
__host__ __device__ constexpr int ChannelsPerGroup(int taps) {
  return taps == 1 ? 32 : taps == 3 ? 8 : 4;
}
__host__ __device__ constexpr int GroupCount(int taps, int channels) {
  return (channels / ChannelsPerGroup(taps)) + (taps > 1 ? 1 : 0);
}

__global__ void TileWeightsKernel(const float* __restrict__ weights,
                                  float* __restrict__ tiled, int taps,
                                  int channels, int columns,
                                  bool channels_first) {
  const int steps = ChannelsPerGroup(taps) * taps;
  const int length = channels * taps;
  const int groups = GroupCount(taps, channels);
  const int cycle = length / steps;
  const int block = blockIdx.y;
  const int group = blockIdx.x;
  const int start = block % ChainStarts(length) * 64;
  float* const target =
      tiled +
      ((static_cast<std::size_t>(block) * groups + group) * steps * kColumns);
  for (int i = threadIdx.x; i < steps * kColumns; i += kThreads) {
    const int column = (block * kColumns) + (i % kColumns);
    const int from =
        (((start / steps) + group) % cycle * steps) + (i / kColumns);
    const bool outside = column >= columns || (group == 0 && from < start) ||
                         (group == cycle && from >= start);
    target[i] =
        outside ? 0.0F
        : channels_first
            ? weights[(static_cast<std::size_t>(from) * columns) + column]
            : weights[(static_cast<std::size_t>(column) * length) + from];
  }
}

// Two waves, each with a block of columns: one per lane, for kRows outputs of
// the same phase. The inputs are the same for all columns, so they are in
// scalar registers.
template<int kTaps, int kRows>
__launch_bounds__(64) __global__ void ProductKernel(const ProductStage stage) {
  constexpr int kChannels = ChannelsPerGroup(kTaps);
  constexpr int kSteps = kChannels * kTaps;
  constexpr int kWindow = kRows + kTaps - 1;
  static_assert(2 * kSteps * kColumns <= kTiledWeightsMargin);
  __shared__ float shared[2][kColumns * kRows];
  const int lane = threadIdx.x % kColumns;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kColumns);
  // Lanes that read or write a row or a column together use different banks.
  const auto slot = [](int row, int column) GUFO_INLINE {
    return (row * kColumns) +
           ((column + (row * (kColumns / kRows))) % kColumns);
  };

  int block = (blockIdx.y * 2) + wave;
  std::size_t input = reinterpret_cast<std::size_t>(stage.input);
  if (stage.finish == Finish::kAddHalves || stage.finish == Finish::kSwiGlu) {
    block = blockIdx.y;
    if (wave != 0) {
      block += stage.columns / (2 * kColumns);
      input += static_cast<std::size_t>(stage.half_input) * sizeof(float);
    }
  }
  if (block * kColumns < stage.columns) {
    const int dilation = stage.input_dilation;
    const int groups = GroupCount(kTaps, stage.channels);
    const int cycle = stage.channels / kChannels;
    const std::size_t stride = stage.input_stride;
    input +=
        ((static_cast<std::size_t>(blockIdx.x % dilation) * stage.input_phase) +
         (blockIdx.x / dilation * kRows)) *
        sizeof(float);
    auto* const first = (ScalarFloat*)input;
    int turn = block % ChainStarts(stage.channels * kTaps) * 64 / kSteps;
    GlobalFloat* next =
        (GlobalFloat*)stage.weights +
        (static_cast<std::size_t>(block) * groups * kSteps * kColumns);

    // One group is multiplied while the next one loads.
    float weights[2][kSteps];
    const auto load = [&](int half) GUFO_INLINE {
      GlobalFloat* from = next;
      OpaqueScalar(from);
      Barrier();
#pragma unroll
      for (int step = 0; step < kSteps; ++step) {
        weights[half][step] = from[(step * kColumns) + lane];
      }
      Barrier();
      next += kSteps * kColumns;
    };
    load(0);
    load(1);
    float sums[kRows]{};
    float last = 0.0F;
    const auto multiply = [&](int half) GUFO_INLINE {
      auto* const x = first + (turn * kChannels * stride);
      if constexpr (kTaps > 1) {
        constexpr int kBatch = kWindow > 38 ? 1 : 2;
#pragma unroll
        for (int channel = 0; channel < kChannels; channel += kBatch) {
          float values[kBatch][kWindow];
          Barrier();
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
#pragma unroll
            for (int i = 0; i < kWindow; ++i) {
              values[b][i] = x[((channel + b) * stride) + i];
            }
          }
          Barrier();
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
#pragma unroll
            for (int i = 0; i < kWindow; ++i) {
#pragma unroll
              for (int tap = 0; tap < kTaps; ++tap) {
                const int row = i - tap;
                if (row >= 0 && row < kRows) {
                  sums[row] = __builtin_fmaf(
                      values[b][i],
                      weights[half][((channel + b) * kTaps) + tap], sums[row]);
                }
              }
            }
          }
        }
      } else {
        // The second half of the rows is a step behind: two operations issue
        // together only if they read different weights.
        constexpr int kBatch = kRows >= 16 ? 2 : kRows >= 4 ? 4 : 8;
        constexpr int kHalf = kRows / 2;
        const int before = (turn == 0 ? stage.channels : turn * kChannels) - 1;
#pragma unroll
        for (int channel = 0; channel < kChannels; channel += kBatch) {
          float values[kBatch][kRows];
          Barrier();
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            auto* const from = x + ((channel + b) * stride);
            auto* const behind =
                channel + b == 0 ? first + (before * stride) : from - stride;
#pragma unroll
            for (int row = 0; row < kRows; ++row) {
              values[b][row] =
                  row < kHalf || kRows == 1 ? from[row] : behind[row];
            }
          }
          Barrier();
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            const float weight = weights[half][channel + b];
            const float previous =
                channel + b == 0 ? last : weights[half][channel + b - 1];
            if constexpr (kRows == 1) {
              sums[0] = __builtin_fmaf(values[b][0], weight, sums[0]);
            }
#pragma unroll
            for (int row = 0; row < kHalf; ++row) {
              const int other = kHalf + (kHalf == 1 ? 0 : row ^ 1);
              sums[row] = __builtin_fmaf(values[b][row], weight, sums[row]);
              sums[other] =
                  __builtin_fmaf(values[b][other], previous, sums[other]);
            }
          }
        }
        last = weights[half][kSteps - 1];
        Settle(last);
      }
#pragma unroll
      for (int row = 0; row < kRows; ++row) {
        Settle(sums[row]);
      }
      turn = turn + 1 == cycle ? 0 : turn + 1;
    };
    int left = groups;
    for (; left > 1; left -= 2) {
      multiply(0);
      load(0);
      multiply(1);
      load(1);
    }
    if (left != 0) {
      multiply(0);
    }
    if constexpr (kTaps == 1 && kRows > 1) {
      const int before = (turn == 0 ? stage.channels : turn * kChannels) - 1;
#pragma unroll
      for (int row = kRows / 2; row < kRows; ++row) {
        sums[row] =
            __builtin_fmaf(first[(before * stride) + row], last, sums[row]);
      }
    }
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      shared[wave][slot(row, lane)] = sums[row];
    }
  }
  __syncthreads();

  const auto* const late = ReloadArguments<ProductStage>();
  const Finish finish = late->finish;
  const int dilation = late->input_dilation;
  const int phase = blockIdx.x % dilation;
  const int first_row = blockIdx.x / dilation * kRows;
  const int rows = late->rows;
  auto* const bias = (GlobalFloat*)late->bias;
  using Target = __attribute__((address_space(1))) float*;
  auto* const output = (Target)late->output;

  if (finish == Finish::kRotary) {
    // Waves have the halves of a head: 16 for each of the three matrices.
    const int matrix = blockIdx.y / kHeads;
    const Target target = matrix == 0   ? output
                          : matrix == 1 ? (Target)late->keys
                                        : (Target)late->values;
    const int column =
        (blockIdx.y % kHeads * kHeadWidth) + (wave * kColumns) + lane;
    auto* const angles = (GlobalFloat*)late->angles;
    for (int row = 0; row < kRows; ++row) {
      const int time = first_row + row;
      if (time >= rows) {
        break;
      }
      const float left = shared[0][slot(row, lane)];
      const float right = shared[1][slot(row, lane)];
      float value = wave == 0 ? left : right;
      if (matrix < 2) {
        const float cosine = angles[((time * kColumns) + lane) * 2];
        const float sine = angles[(((time * kColumns) + lane) * 2) + 1];
        value = wave == 0 ? left * cosine - right * sine
                          : right * cosine + left * sine;
      }
      target[(static_cast<std::size_t>(time) * kHeads * kHeadWidth) + column] =
          value;
    }
    return;
  }

  // Lanes along the rows, so that a wave writes whole cache lines.
  const bool halves = finish == Finish::kAddHalves || finish == Finish::kSwiGlu;
  const int columns = halves ? late->columns / 2 : late->columns;
  const int first_column = (halves ? blockIdx.y : block) * kColumns;
  const int stride = late->layout.stride;
  const int layout_phase = late->layout.phase;
  const int layout_dilation = late->layout.dilation;
  const int offset = late->layout.offset;
  auto* const factors = (GlobalFloat*)late->factors;
  auto* const residual = (Target)late->residual;
  const int residual_stride = late->residual_stride;
  for (int i = halves ? threadIdx.x : lane; i < kColumns * kRows;
       i += halves ? 2 * kColumns : kColumns) {
    const int column = first_column + (i / kRows);
    const int time = phase + ((first_row + (i % kRows)) * dilation);
    if (time >= rows || column >= columns) {
      continue;
    }
    const int from = slot(i % kRows, i / kRows);
    if (finish == Finish::kUpsample) {
      const int channel = column / 2;
      output[(channel * stride) + (time * 2) + (column % 2) + offset] =
          shared[wave][from] + bias[channel];
      continue;
    }
    float value = shared[halves ? 0 : wave][from];
    if (bias != nullptr) {
      value += bias[column];
    }
    const int residual_at = (column * residual_stride) + time;
    if (finish == Finish::kAddHalves) {
      value += shared[1][from];
    } else if (finish == Finish::kSwiGlu) {
      value = value / (1.0F + expf(-value)) * shared[1][from];
    } else if (finish == Finish::kResidual) {
      value = fmaf(value, factors[column], residual[residual_at]);
    } else if (finish == Finish::kGelu) {
      constexpr float kInverseSqrtTwo = 0.70710678118654752440F;
      value = 0.5F * value * (1.0F + erff(value * kInverseSqrtTwo));
    } else if (finish == Finish::kSnake || finish == Finish::kResidualSnake) {
      if (finish == Finish::kResidualSnake) {
        value += residual[residual_at];
      }
      if (residual != nullptr) {
        residual[residual_at] = value;
      }
      value = SnakeBeta(value, factors[column * 2], factors[(column * 2) + 1]);
    }
    output[PlaneOffset(time, stride, layout_phase, layout_dilation, offset,
                       column)] = value;
  }
}

__global__ void DecodeCodebookKernel(const float* __restrict__ embedding_sum,
                                     const float* __restrict__ cluster_usage,
                                     float* __restrict__ decoded) {
  const int index = (blockIdx.x * kThreads) + threadIdx.x;
  constexpr float kEpsilon = 1.0e-5F;
  decoded[index] = embedding_sum[index] /
                   fmaxf(cluster_usage[index / kCodebookWidth], kEpsilon);
}

__global__ void LookUpCodesKernel(const std::uint32_t* __restrict__ codes,
                                  const float* __restrict__ codebooks,
                                  const Plane output) {
  const int frame = blockIdx.x;
  const int column = threadIdx.x;
  const auto entry = [&](int group) GUFO_INLINE {
    const std::size_t code = codes[(frame * kCodebooks) + group];
    return codebooks[(((static_cast<std::size_t>(group) * kCodebookSize) +
                       code) *
                      kCodebookWidth) +
                     column];
  };
  float acoustic = entry(1);
  for (int group = 2; group < kCodebooks; ++group) {
    acoustic += entry(group);
  }
  *At(output, column, frame) = entry(0);
  *At(output, kCodebookWidth + column, frame) = acoustic;
}

__global__ void SnakeFactorsKernel(const float* __restrict__ alpha,
                                   const float* __restrict__ beta,
                                   float* __restrict__ factors, int channels) {
  const int channel = (blockIdx.x * kThreads) + threadIdx.x;
  if (channel < channels) {
    factors[channel * 2] = expf(alpha[channel]);
    factors[(channel * 2) + 1] = expf(beta[channel]) + 1.0e-9F;
  }
}

__global__ void RotaryAnglesKernel(float* angles, int positions, float theta,
                                   int head_width) {
  const int index = (blockIdx.x * kThreads) + threadIdx.x;
  const int position = index / kColumns;
  if (position >= positions) {
    return;
  }
  const float exponent = -2.0F * static_cast<float>(index % kColumns) /
                         static_cast<float>(head_width);
  sincosf(static_cast<float>(position) * powf(theta, exponent),
          &angles[(index * 2) + 1], &angles[index * 2]);
}

__global__ void PlanarRmsNormKernel(const Plane input,
                                    const float* __restrict__ weight,
                                    const Plane output, int channels,
                                    float epsilon) {
  __shared__ float shared[kThreads];
  const int row = blockIdx.x;
  float values[2];
  float sum = 0.0F;
  for (int i = 0; i < 2; ++i) {
    values[i] = *At(input, (i * kThreads) + threadIdx.x, row);
    sum = fmaf(values[i], values[i], sum);
  }
  shared[threadIdx.x] = sum;
  const float inverse = rsqrtf(
      TreeSum(shared, kThreads) / static_cast<float>(channels) + epsilon);
  for (int i = 0; i < 2; ++i) {
    const int channel = (i * kThreads) + threadIdx.x;
    *At(output, channel, row) = values[i] * inverse * weight[channel];
  }
}

// One thread per key of the window.
__global__ void WindowAttentionKernel(const float* __restrict__ query,
                                      const float* __restrict__ key,
                                      const float* __restrict__ value,
                                      const Plane output, int position,
                                      int window, int head_width) {
  constexpr int kKeys = 128;
  constexpr int kStride = kHeads * kHeadWidth;
  __shared__ float scores[kKeys];
  __shared__ float shared[kKeys];
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int thread = threadIdx.x;
  const int frame = position + row;
  const int first = frame + 1 > window ? frame + 1 - window : 0;
  const int own = first + ((thread - first) & (kKeys - 1));
  float score = -std::numeric_limits<float>::infinity();
  if (own <= frame) {
    auto* const from =
        (ScalarFloat*)query + (((row * kHeads) + head) * kHeadWidth);
    const float* const keys = key + (own * kStride) + (head * kHeadWidth);
    float dot = 0.0F;
#pragma unroll 16
    for (int column = 0; column < kHeadWidth; ++column) {
      dot = fmaf(from[column], keys[column], dot);
    }
    score = dot * rsqrtf(static_cast<float>(head_width));
  }
  shared[thread] = score;
  __syncthreads();
  for (int half = kKeys / 2; half != 0; half >>= 1) {
    if (thread < half) {
      shared[thread] = fmaxf(shared[thread], shared[thread + half]);
    }
    __syncthreads();
  }
  const float maximum = shared[0];
  __syncthreads();
  const float probability = isfinite(score) ? expf(score - maximum) : 0.0F;
  scores[thread] = probability;
  shared[thread] = probability;
  const float inverse_sum = 1.0F / TreeSum(shared, kKeys);
  if (thread < kHeadWidth) {
    const float* const values = value + (head * kHeadWidth) + thread;
    float result = 0.0F;
    for (int time = first; time <= frame; ++time) {
      result = fmaf(scores[time & (kKeys - 1)] * inverse_sum,
                    values[time * kStride], result);
    }
    *At(output, (head * kHeadWidth) + thread, row) = result;
  }
}

__global__ void DepthwiseNormKernel(const Plane input,
                                    const float* __restrict__ weights,
                                    const float* __restrict__ bias,
                                    const float* __restrict__ norm_weight,
                                    const float* __restrict__ norm_bias,
                                    const Plane output, int channels,
                                    float epsilon) {
  constexpr int kTaps = 7;
  constexpr int kParts = 4;
  __shared__ float shared[kThreads];
  const int row = blockIdx.x;
  float values[kParts];
  float sum = 0.0F;
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
    const int channel = (i * kThreads) + threadIdx.x;
    const float* const from =
        input.data + (channel * input.layout.stride) + row;
    float value = bias[channel];
#pragma unroll
    for (int tap = 0; tap < kTaps; ++tap) {
      value = fmaf(from[tap], weights[(channel * kTaps) + tap], value);
    }
    values[i] = value;
    sum += value;
  }
  shared[threadIdx.x] = sum;
  const float mean = TreeSum(shared, kThreads) / static_cast<float>(channels);
  float squared = 0.0F;
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
    const float centered = values[i] - mean;
    squared = fmaf(centered, centered, squared);
  }
  __syncthreads();
  shared[threadIdx.x] = squared;
  const float inverse = rsqrtf(
      TreeSum(shared, kThreads) / static_cast<float>(channels) + epsilon);
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
    const int channel = (i * kThreads) + threadIdx.x;
    *At(output, channel, row) =
        (values[i] - mean) * inverse * norm_weight[channel] +
        norm_bias[channel];
  }
}

__global__ void OverlapSnakeKernel(const Plane products,
                                   const float* __restrict__ bias,
                                   const float* __restrict__ factors,
                                   const Plane residual, const Plane output,
                                   int channels, int length, int rate) {
  const int index = (blockIdx.x * kThreads) + threadIdx.x;
  const int channel = Quotient(index, length * rate);
  if (channel >= channels) {
    return;
  }
  const int time = index - (channel * length * rate);
  const int input = Quotient(time, rate);
  const int column = (channel * 2 * rate) + time - (input * rate);
  const float* const from =
      products.data + (column * products.layout.stride) + input;
  float value = bias[channel] + from[1];
  value += from[rate * products.layout.stride];
  *At(residual, channel, time) = value;
  *At(output, channel, time) =
      SnakeBeta(value, factors[channel * 2], factors[(channel * 2) + 1]);
}

__global__ void MixdownKernel(const float* __restrict__ input, int stride,
                              const float* __restrict__ weights,
                              const float* __restrict__ bias,
                              float* __restrict__ samples, int channels,
                              int rows) {
  constexpr int kTaps = 7;
  constexpr int kRows = 8;
  const int first = ((blockIdx.x * kThreads) + threadIdx.x) * kRows;
  if (first >= rows) {
    return;
  }
  float sums[kRows]{};
  for (int channel = 0; channel < channels; ++channel) {
    const float* const from = input + (channel * stride) + first;
    auto* const weight = (ScalarFloat*)weights + (channel * kTaps);
    float values[kRows + kTaps - 1];
#pragma unroll
    for (int i = 0; i < kRows + kTaps - 1; ++i) {
      values[i] = from[i];
    }
#pragma unroll
    for (int tap = 0; tap < kTaps; ++tap) {
#pragma unroll
      for (int row = 0; row < kRows; ++row) {
        sums[row] = fmaf(values[row + tap], weight[tap], sums[row]);
      }
    }
  }
#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    if (first + row < rows) {
      samples[first + row] = sums[row] + bias[0];
    }
  }
}

struct HistoryArguments {
  float* kept;
  HistoryParts parts;
};

// Each group has 1024 floats of a single part.
template<bool kRestore>
__global__ void HistoryKernel(const HistoryArguments) {
  const auto* const arguments = ReloadArguments<HistoryArguments>();
  const int first = blockIdx.x * kKeptPerGroup;
  int index = 0;
  while (index + 1 < arguments->parts.count &&
         arguments->parts.parts[index + 1].kept <= first) {
    ++index;
  }
  const auto& part = arguments->parts.parts[index];
  const int stride = part.plane.layout.stride;
  const int phase = part.plane.layout.phase;
  const int dilation = part.plane.layout.dilation;
  const int rows = part.plane.layout.offset * dilation;
  const int end = part.channels * rows;
  const int length = part.length;
  float* const plane = part.plane.data;
  float* const kept = arguments->kept;
  for (int i = first - part.kept + threadIdx.x;
       i < min(first - part.kept + kKeptPerGroup, end); i += kThreads) {
    const int channel = Quotient(i, rows);
    const int time = i - (channel * rows);
    if constexpr (kRestore) {
      plane[PlaneOffset(time, stride, phase, dilation, 0, channel)] =
          kept == nullptr ? 0.0F : kept[part.kept + i];
    } else {
      kept[part.kept + i] = plane[PlaneOffset(length + time, stride, phase,
                                              dilation, 0, channel)];
    }
  }
}

unsigned Groups(std::size_t items, std::size_t per_group) {
  return static_cast<unsigned>((items + per_group - 1) / per_group);
}

void Check(const char* operation) {
  if (const hipError_t status = hipGetLastError(); status != hipSuccess) {
    throw std::runtime_error(std::string("Qwen3-TTS speech decoder ") +
                             operation +
                             " launch failed: " + hipGetErrorString(status));
  }
}

template<bool kRestore>
void LaunchHistory(const HistoryParts& parts, float* kept, hipStream_t stream) {
  const HistoryPart& last = parts.parts[parts.count - 1];
  const std::size_t end =
      last.kept + (static_cast<std::size_t>(last.channels) *
                   last.plane.layout.offset * last.plane.layout.dilation);
  HistoryKernel<kRestore><<<Groups(end, kKeptPerGroup), kThreads, 0, stream>>>(
      HistoryArguments{.kept = kept, .parts = parts});
  Check("history");
}

template<int kTaps, int kRows>
void LaunchRows(const ProductStage& stage, hipStream_t stream) {
  const auto phases = static_cast<unsigned>(stage.input_dilation);
  ProductKernel<kTaps, kRows>
      <<<dim3(phases * Groups(stage.rows, phases * kRows),
              Groups(stage.columns, 2 * kColumns)),
         2 * kColumns, 0, stream>>>(stage);
}

}  // namespace

std::size_t TiledWeightsSize(int taps, int channels, int columns) {
  return static_cast<std::size_t>(GroupCount(taps, channels)) *
         ChannelsPerGroup(taps) * taps * Groups(columns, kColumns) * kColumns;
}

void LaunchTileWeights(const float* weights, float* tiled, int taps,
                       int channels, int columns, bool channels_first,
                       hipStream_t stream) {
  TileWeightsKernel<<<dim3(GroupCount(taps, channels),
                           Groups(columns, kColumns)),
                      kThreads, 0, stream>>>(weights, tiled, taps, channels,
                                             columns, channels_first);
  Check("weight tiling");
}

void LaunchProduct(const ProductStage& stage, int taps, hipStream_t stream) {
  // More rows per group share the reads of the weights, fewer keep more groups
  // busy.
  const int rows = static_cast<int>(
      Groups(stage.rows, static_cast<std::size_t>(stage.input_dilation)));
  if (taps == 3) {
    LaunchRows<3, 4>(stage, stream);
  } else if (taps == 7) {
    if (rows <= 4) {
      LaunchRows<7, 4>(stage, stream);
    } else if (rows <= 8) {
      LaunchRows<7, 8>(stage, stream);
    } else {
      LaunchRows<7, 16>(stage, stream);
    }
  } else if (rows == 1) {
    LaunchRows<1, 1>(stage, stream);
  } else if (rows <= 4) {
    LaunchRows<1, 4>(stage, stream);
  } else if (rows <= 32) {
    LaunchRows<1, 8>(stage, stream);
  } else {
    LaunchRows<1, 16>(stage, stream);
  }
  Check("product");
}

void LaunchDecodeCodebook(const float* embedding_sum,
                          const float* cluster_usage, float* decoded,
                          hipStream_t stream) {
  DecodeCodebookKernel<<<kCodebookSize * kCodebookWidth / kThreads, kThreads, 0,
                         stream>>>(embedding_sum, cluster_usage, decoded);
  Check("codebook");
}

void LaunchLookUpCodes(const std::uint32_t* codes, const float* codebooks,
                       const Plane& output, int frames, hipStream_t stream) {
  LookUpCodesKernel<<<frames, kCodebookWidth, 0, stream>>>(codes, codebooks,
                                                           output);
  Check("code lookup");
}

void LaunchSnakeFactors(const float* alpha, const float* beta, float* factors,
                        int channels, hipStream_t stream) {
  SnakeFactorsKernel<<<Groups(channels, kThreads), kThreads, 0, stream>>>(
      alpha, beta, factors, channels);
  Check("activation factors");
}

void LaunchRotaryAngles(float* angles, int positions, float theta,
                        hipStream_t stream) {
  RotaryAnglesKernel<<<Groups(static_cast<std::size_t>(positions) * kColumns,
                              kThreads),
                       kThreads, 0, stream>>>(angles, positions, theta,
                                              kHeadWidth);
  Check("rotary angles");
}

void LaunchPlanarRmsNorm(const Plane& input, const float* weight,
                         const Plane& output, int rows, float epsilon,
                         hipStream_t stream) {
  PlanarRmsNormKernel<<<rows, kThreads, 0, stream>>>(input, weight, output,
                                                     2 * kThreads, epsilon);
  Check("RMSNorm");
}

void LaunchWindowAttention(const float* query, const float* key,
                           const float* value, const Plane& output, int rows,
                           int position, int window, hipStream_t stream) {
  WindowAttentionKernel<<<dim3(rows, kHeads), 128, 0, stream>>>(
      query, key, value, output, position, window, kHeadWidth);
  Check("attention");
}

void LaunchDepthwiseNorm(const Plane& input, const float* weights,
                         const float* bias, const float* norm_weight,
                         const float* norm_bias, const Plane& output, int rows,
                         float epsilon, hipStream_t stream) {
  DepthwiseNormKernel<<<rows, kThreads, 0, stream>>>(
      input, weights, bias, norm_weight, norm_bias, output, 4 * kThreads,
      epsilon);
  Check("depthwise convolution");
}

void LaunchOverlapSnake(const Plane& products, const float* bias,
                        const float* factors, const Plane& residual,
                        const Plane& output, int channels, int length, int rate,
                        hipStream_t stream) {
  OverlapSnakeKernel<<<
      Groups(static_cast<std::size_t>(channels) * length * rate, kThreads),
      kThreads, 0, stream>>>(products, bias, factors, residual, output,
                             channels, length, rate);
  Check("transposed convolution");
}

void LaunchMixdown(const Plane& input, const float* weights, const float* bias,
                   float* samples, int channels, int rows, hipStream_t stream) {
  constexpr int kRowsPerGroup = 8 * kThreads;
  MixdownKernel<<<Groups(rows, kRowsPerGroup), kThreads, 0, stream>>>(
      input.data, input.layout.stride, weights, bias, samples, channels, rows);
  Check("last convolution");
}

void LaunchRestoreHistory(const HistoryParts& parts, const float* kept,
                          hipStream_t stream) {
  LaunchHistory<true>(parts, const_cast<float*>(kept), stream);
}

void LaunchKeepHistory(const HistoryParts& parts, float* kept,
                       hipStream_t stream) {
  LaunchHistory<false>(parts, kept, stream);
}

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)
