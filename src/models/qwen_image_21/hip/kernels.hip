#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <future>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {

using B = hip_bfloat16;

__device__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

template<bool Maximum>
__device__ float Reduce(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  if (tid < 128)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 128])
                          : shared[tid] + shared[tid + 128];
  __syncthreads();
  if (tid < 64)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 64])
                          : shared[tid] + shared[tid + 64];
  __syncthreads();
  value = tid < 32 ? (Maximum ? fmaxf(shared[tid], shared[tid + 32])
                              : shared[tid] + shared[tid + 32])
                   : 0;
  // Finish exactly the same descending tree within the first 32 lanes.
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(value, stride, 32);
    if (tid < stride)
      value = Maximum ? fmaxf(value, peer) : value + peer;
  }
  if (tid == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

__device__ float Sum(float value, float* shared) {
  return Reduce<false>(value, shared);
}

__global__ void FloatToBf16(const float* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(x[i]);
}

__global__ void Bf16ToFloat(const B* x, float* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = float(x[i]);
}

template<bool Convolution>
__global__ void Bias(const float* x, const B* bias, B* y, int cols,
                     std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    // PyTorch/MIOpen adds convolution bias after rounding the BF16 product.
    // Linear/addmm instead includes bias before the output conversion.
    const float product = Convolution ? Round(x[i]) : x[i];
    y[i] = Bf16(product + float(bias[i % cols]));
  }
}

__global__ void PixelsFromBytes(const std::uint8_t* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(static_cast<float>(x[i]) / 255.0F * 2.0F - 1.0F);
}

// Counts nonfinite values in `invalid`.
__global__ void PixelsToBytes(const B* x, std::uint8_t* y, unsigned* invalid,
                              std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float value = float(x[i]);
  if (!isfinite(value))
    atomicAdd(invalid, 1U);
  // Diffusers divides and adds in the VAE dtype before converting to FP32.
  const float v = Round(Round(fminf(fmaxf(value, -1.0F), 1.0F) / 2.0F) + 0.5F);
  y[i] = static_cast<std::uint8_t>(rintf(v * 255.0F));
}

template<bool Silu>
__global__ void NormKernel(const B* x, B* y, const B* w, const B* bias,
                           int cols, int kind, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      value += float(x[offset + c]);
    mean = Sum(value, scratch) / cols;
    __syncthreads();
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  float sum = Sum(square, scratch);
  const float inv = kind == static_cast<int>(Norm::kVae)
                        ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                        : rsqrtf(sum / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms)) {
      v *= 1.0F + float(w[c]);
    } else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(static_cast<float>(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu) {
      v = float(SiluBf16(Bf16(v)));
    }
    y[offset + c] = Bf16(v);
  }
}

// One wave owns each short row. Fold the eight original 32-lane
// partials in the same 256-thread reduction order before the wave reduction.
__device__ float WaveTree(float* p) {
#pragma unroll
  for (int j = 0; j < 4; j++)
    p[j] += p[j + 4];
#pragma unroll
  for (int j = 0; j < 2; j++)
    p[j] += p[j + 2];
  float sum = p[0] + p[1];
#pragma unroll
  for (int d = 16; d; d /= 2) {
    float v = __shfl_down(sum, d, 32);
    if (int(threadIdx.x % 32) < d)
      sum += v;
  }
  return __shfl(sum, 0, 32);
}
template<bool Silu>
__global__ void WaveNorm(const B* x, B* y, const B* w, const B* bias, int rows,
                         int cols, int kind, float eps) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  size_t offset = size_t(row) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float partial[8]{};
#pragma unroll
    for (int j = 0; j < 8; j++)
      for (int c = lane + j * 32; c < cols; c += 256)
        partial[j] += float(x[offset + c]);
    mean = WaveTree(partial) / cols;
  }
  float partial[8]{};
#pragma unroll
  for (int j = 0; j < 8; j++)
    for (int c = lane + j * 32; c < cols; c += 256) {
      float v = float(x[offset + c]) - mean;
      partial[j] += v * v;
    }
  float sum = WaveTree(partial);
  float inv = kind == static_cast<int>(Norm::kVae)
                  ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                  : rsqrtf(sum / cols + eps);
  for (int c = lane; c < cols; c += 32) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms))
      v *= 1.0F + float(w[c]);
    else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(float(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu) {
      v = float(SiluBf16(Bf16(v)));
    }
    y[offset + c] = Bf16(v);
  }
}

// Preserve the RMS reduction and both BF16 normalization boundaries, then
// rotate channel pairs while the normalized values remain in registers.
// The result goes to the query or key blocks of Attention128.
template<bool Split>
__global__ void RmsRotary128(const B* x, B* y, const B* weight,
                             const float* frequencies, int rows, int heads,
                             int stride, int pitch, float epsilon) {
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows * heads)
    return;
  const auto offset = std::size_t(row) * 128;
  float values[4], partial[8]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = float(x[offset + lane + j * 32]);
    partial[j] = values[j] * values[j];
  }
  const float inverse = rsqrtf(WaveTree(partial) / 128 + epsilon);
  const int token = row / heads, head = row % heads;
  auto* target = y + (std::size_t(head) * stride + token / 16) * pitch +
                 token % 16 * 8 + lane / 8 * 128 + lane % 8;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    values[j] =
        Round(Round(values[j] * inverse) * float(weight[lane + j * 32]));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int channel = lane + j * 32;
    const float value = values[j];
    float rotated;
    if constexpr (Split) {
      const int pair = token * 128 + channel % 64 * 2;
      const float cosine = Round(frequencies[pair]);
      const float sine = Round(frequencies[pair + 1]);
      const float other = values[j ^ 2];
      rotated = j < 2 ? Round(value * cosine) - Round(other * sine)
                      : Round(value * cosine) + Round(other * sine);
    } else {
      const int pair = token * 128 + (channel & ~1);
      const float cosine = frequencies[pair], sine = frequencies[pair + 1];
      const float other = __shfl_xor(value, 1, 32);
      rotated = lane % 2 ? value * cosine + other * sine
                         : value * cosine - other * sine;
    }
    target[j * 512] = Bf16(rotated);
  }
}

// 16 heads of 72 channels, padded to 80. Rotates channels (i, i + 36) and
// zeroes the padding.
__global__ void VisionHeads(const B* x, B* queries, B* keys,
                            const float* frequencies, int rows) {
  constexpr int kHeads = 16, kPairs = 40, kBlock = HeadBlock(72);
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int pair = i % kPairs, head = i / kPairs % kHeads,
            row = i / (kPairs * kHeads);
  const int blocks = PaddedRows(rows) / 16;
  if (row >= blocks * 16)
    return;
  const bool used = pair < 36 && row < rows;
  const int left = pair < 36 ? pair : pair * 2,
            right = pair < 36 ? pair + 36 : left + 1;
  const auto block = static_cast<std::size_t>(head * blocks + row / 16);
  const auto* source =
      x + (static_cast<std::size_t>(row) * 3 * kHeads + head) * 72;
  const auto* rotation =
      frequencies + (static_cast<std::size_t>(row) * 36 + pair) * 2;
  const auto rotate = [&](const B* values, B* target) {
    float a = 0, b = 0;
    if (used) {
      const float c = rotation[0], s = rotation[1];
      const float l = float(values[left]), r = float(values[right]);
      a = l * c - r * s;
      b = r * c + l * s;
    }
    target += row % 16 * 8;
    target[left / 8 * 128 + left % 8] = Bf16(a);
    target[right / 8 * 128 + right % 8] = Bf16(b);
  };
  rotate(source, queries + block * kBlock);
  rotate(source + kHeads * 72, keys + block * 2 * kBlock);
  source += 2 * kHeads * 72;
  auto* values = reinterpret_cast<_Float16*>(keys + (block * 2 + 1) * kBlock) +
                 row % 2 * 128 + row % 16 / 2;
  values[left / 16 * 256 + left % 16 * 8] =
      used ? static_cast<_Float16>(float(source[left])) : _Float16(0);
  values[right / 16 * 256 + right % 16 * 8] =
      used ? static_cast<_Float16>(float(source[right])) : _Float16(0);
}

__global__ void Elementwise(const B* x, const B* other, B* y, std::size_t n,
                            int op, float scalar) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float a = float(x[i]);
  float value = a;
  if (op == 0)
    value = float(SiluBf16(x[i]));
  if (op == 1)
    value = 0.5F * a *
            (1.0F + tanhf(0.7978845608028654F * (a + 0.044715F * a * a * a)));
  if (op == 2)
    value = 0.5F * a * (1.0F + erff(a * 0.7071067811865475F));
  if (op == 4)
    value = float(SiluBf16(x[i])) * float(other[i]);
  if (op == 5)
    value = a + float(other[i]);
  // FlowMatchEuler keeps dt * model_output in BF16 (a zero-dimensional
  // FP32 dt does not promote the BF16 tensor), then adds to the FP32 sample.
  if (op == 6)
    value = a + Round(scalar * float(other[i]));
  // True CFG in BF16 tensor arithmetic: negative + scale * (positive -
  // negative), each operation rounded as in the Diffusers pipeline.
  if (op == 7) {
    const float negative = float(other[i]);
    value = negative + Round(scalar * Round(a - negative));
  }
  // Image to image start: sigma * noise + (1 - sigma) * image in FP32.
  if (op == 8)
    value = scalar * a + (1.0F - scalar) * float(other[i]);
  if (op == 9)
    value = a - float(other[i]);
  y[i] = Bf16(value);
}

// Inpainting: repainted rows keep the denoised latent; kept rows take the
// start latent noised to `sigma` (as op 8), so the last step keeps it clean.
__global__ void InpaintBlend(const B* latent, const B* noise, const B* image,
                             const B* mask, B* y, std::size_t n, int cols,
                             float sigma) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float m = float(mask[i / cols]);
  const float kept = sigma * float(noise[i]) + (1.0F - sigma) * float(image[i]);
  y[i] = Bf16(m * float(latent[i]) + (1.0F - m) * Round(kept));
}

__global__ void PrepareModulation(const B* x, B* y, int count, bool gates) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float value = float(x[i]);
    y[i] = Bf16(gates && ((i / 4096) % 2) ? tanhf(value) : 1.0F + value);
  }
}

// LayerNorm's original sum tree and BF16 boundary, followed by modulation.
// Cache each lane's input so neither normalization nor the fused scale needs
// another full activation read. The result is in PackDense16 layout. Gated
// first replaces x by residual + x * gate, which it also stores.
template<bool Gated>
__global__ void NormModulation(const B* x, const B* gate, const B* residual,
                               B* sums, const B* mod, B* y, int rows) {
  constexpr int cols = 4096;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const auto offset = std::size_t(row) * cols;
  __shared__ float scratch[256];
  float values[16], add[16], sum = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    values[i] = float(x[offset + lane + i * 256]);
  if constexpr (Gated)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      add[i] = float(residual[offset + lane + i * 256]);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if constexpr (Gated) {
      const B value(add[i] + Round(values[i] * float(gate[lane + i * 256])));
      sums[offset + lane + i * 256] = value;
      values[i] = float(value);
    }
    sum += values[i];
  }
  const float mean = Sum(sum, scratch) / cols;
  __syncthreads();
  float square = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] -= mean;
    square += values[i] * values[i];
  }
  const float inv = rsqrtf(Sum(square, scratch) / cols + 1e-6F);
  const std::size_t stride = PaddedRows(rows) * 16;
  auto* target = y + lane / 16 * stride + row / 16 * 256 + row % 16 * 8 +
                 lane % 16 / 8 * 128 + lane % 8;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    target[i * 16 * stride] =
        Bf16(Round(values[i] * inv) * float(mod[lane + i * 256]));
}

__global__ void Softmax(const float* scores, float* probabilities, int kv_rows,
                        float scale) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * kv_rows;
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  maximum = Reduce<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    sum += expf(scores[offset + i] * scale - maximum);
  sum = Sum(sum, scratch);
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    probabilities[offset + i] =
        expf(scores[offset + i] * scale - maximum) / sum;
}

__global__ void CopyColumns(const B* x, B* y, int rows, int in_cols, int start,
                            int out_cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * out_cols)
    y[i] = x[(i / out_cols) * in_cols + start + i % out_cols];
}

__global__ void Scatter(const B* values, B* y, const int* positions, int count,
                        int cols, bool add) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * cols)
    return;
  const auto dst =
      static_cast<std::size_t>(positions[i / cols]) * cols + i % cols;
  y[dst] = add ? Bf16(float(y[dst]) + float(values[i])) : values[i];
}

__global__ void Shortcut(const B* x, B* y, int height, int width,
                         int in_channels, int out_channels, int temporal,
                         int spatial, bool up) {
  const int out_height = up ? height * spatial : height / spatial;
  const int out_width = up ? width * spatial : width / spatial;
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(out_height) * out_width * out_channels)
    return;
  const int c = i % out_channels;
  const int py = (i / out_channels) / out_width;
  const int px = (i / out_channels) % out_width;
  if (up) {
    const int repeats =
        out_channels * temporal * spatial * spatial / in_channels;
    const int expanded =
        ((c * temporal + temporal - 1) * spatial + py % spatial) * spatial +
        px % spatial;
    const int ic = expanded / repeats;
    y[i] = x[(static_cast<std::size_t>(py / spatial) * width + px / spatial) *
                 in_channels +
             ic];
  } else {
    const int group = in_channels * temporal * spatial * spatial / out_channels;
    float sum = 0;
    for (int j = 0; j < group; ++j) {
      const int index = c * group + j;
      const int ic = index / (temporal * spatial * spatial);
      const int time = (index / (spatial * spatial)) % temporal;
      if (time == temporal - 1) {
        const int iy = py * spatial + (index / spatial) % spatial;
        const int ix = px * spatial + index % spatial;
        sum += float(
            x[(static_cast<std::size_t>(iy) * width + ix) * in_channels + ic]);
      }
    }
    y[i] = Bf16(sum / group);
  }
}

__global__ void ScaleLatents(const B* x, B* y, const B* mean, const B* stddev,
                             std::size_t n, bool encode) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int c = i % 64;
  const float v = float(x[i]), m = float(mean[c]), s = float(stddev[c]);
  y[i] = Bf16(encode ? Round(v - m) / s : Round(v * s) + m);
}

__global__ void Position(const B* x, const B* table, B* y, int height,
                         int width) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(height) * width * 1152)
    return;
  const int token = i / 1152, c = i % 1152;
  const int py = (token / 4 / (width / 2)) * 2 + (token / 2) % 2;
  const int px = ((token / 4) % (width / 2)) * 2 + token % 2;
  const float fy = static_cast<float>(py) * 47.0F / (height - 1);
  const float fx = static_cast<float>(px) * 47.0F / (width - 1);
  const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
  const int y1 = min(y0 + 1, 47), x1 = min(x0 + 1, 47);
  const float dy = fy - y0, dx = fx - x0;
  // Transformers 5.17 interpolates the BF16 position table with FP32
  // coefficients and accumulates in FP32 before one final BF16 conversion.
  const float p0 =
      float(table[(y0 * 48 + x0) * 1152 + c]) * ((1 - dy) * (1 - dx));
  const float p1 = float(table[(y0 * 48 + x1) * 1152 + c]) * ((1 - dy) * dx);
  const float p2 = float(table[(y1 * 48 + x0) * 1152 + c]) * (dy * (1 - dx));
  const float p3 = float(table[(y1 * 48 + x1) * 1152 + c]) * (dy * dx);
  y[i] = Bf16(float(x[i]) + Round(p0 + p1 + p2 + p3));
}

__global__ void AddScaled(float* y, const float* x, std::size_t n,
                          float scale) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = fmaf(scale, x[i], y[i]);
}

// ComfyUI weight_decompose: the row norm is taken before the update, with the
// FP32 epsilon; strength 1 stores the scaled weight directly.
__global__ void Dora(float* w, const float* delta, const float* magnitude,
                     int cols, float strength) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    square += w[offset + c] * w[offset + c];
  const float scale =
      magnitude[blockIdx.x] / (sqrtf(Sum(square, scratch)) + FLT_EPSILON);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float value = w[offset + c];
    const float calc = (value + delta[offset + c]) * scale;
    w[offset + c] = strength == 1 ? calc : value + strength * (calc - value);
  }
}

__global__ void RelativeL1Kernel(const B* current, const B* reference,
                                 double* partials, std::size_t n) {
  __shared__ double diff_shared[256];
  __shared__ double ref_shared[256];
  double diff_sum = 0.0;
  double ref_sum = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       i < n; i += stride) {
    const double cur = static_cast<double>(float(current[i]));
    const double ref = static_cast<double>(float(reference[i]));
    diff_sum += fabs(cur - ref);
    ref_sum += fabs(ref);
  }
  const int tid = threadIdx.x;
  diff_shared[tid] = diff_sum;
  ref_shared[tid] = ref_sum;
  __syncthreads();
  for (int step = 128; step > 0; step /= 2) {
    if (tid < step) {
      diff_shared[tid] += diff_shared[tid + step];
      ref_shared[tid] += ref_shared[tid + step];
    }
    __syncthreads();
  }
  if (tid == 0) {
    partials[blockIdx.x * 2] = diff_shared[0];
    partials[blockIdx.x * 2 + 1] = ref_shared[0];
  }
}

void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Qwen-Image hipBLAS failed: " +
                             std::to_string(status));
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + 255) / 256);
}
B* Ptr(const Matrix& m) {
  return reinterpret_cast<B*>(m.data);
}

}  // namespace

void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream, bool silu) {
  const auto* x = reinterpret_cast<const B*>(input);
  auto* y = reinterpret_cast<B*>(output);
  const auto* w = reinterpret_cast<const B*>(weight);
  const auto* b = reinterpret_cast<const B*>(bias);
  if (cols <= 1152) {
    if (silu)
      WaveNorm<true><<<(rows + 7) / 8, 256, 0, stream>>>(
          x, y, w, b, rows, cols, static_cast<int>(kind), epsilon);
    else
      WaveNorm<false><<<(rows + 7) / 8, 256, 0, stream>>>(
          x, y, w, b, rows, cols, static_cast<int>(kind), epsilon);
  } else {
    if (silu)
      NormKernel<true><<<rows, 256, 0, stream>>>(
          x, y, w, b, cols, static_cast<int>(kind), epsilon);
    else
      NormKernel<false><<<rows, 256, 0, stream>>>(
          x, y, w, b, cols, static_cast<int>(kind), epsilon);
  }
}

void NormalizeRotary128(const std::uint16_t* input, std::uint16_t* output,
                        const std::uint16_t* weight, const float* frequencies,
                        int rows, int heads, int stride, int pitch,
                        float epsilon, RotaryPairs pairs, hipStream_t stream) {
  const auto launch = [&]<bool Split>() {
    RmsRotary128<Split><<<(rows * heads + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const B*>(input), reinterpret_cast<B*>(output),
        reinterpret_cast<const B*>(weight), frequencies, rows, heads, stride,
        pitch, epsilon);
  };
  if (pairs == RotaryPairs::kSplit)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

void RotaryHeads72(const std::uint16_t* input, std::uint16_t* queries,
                   std::uint16_t* keys, const float* frequencies, int rows,
                   hipStream_t stream) {
  VisionHeads<<<Blocks(PaddedRows(rows) * 16 * 40), 256, 0, stream>>>(
      reinterpret_cast<const B*>(input), reinterpret_cast<B*>(queries),
      reinterpret_cast<B*>(keys), frequencies, rows);
}

void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale) {
  // Without atomics the reduction order is fixed, so rebuilding a merged
  // weight after an adapter switch is bit-identical.
  hipblasAtomicsMode_t atomics{};
  BlasCheck(hipblasGetAtomicsMode(blas, &atomics));
  BlasCheck(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED));
  // Row-major W += s * U * D is column-major W^T += s * D^T * U^T.
  const float one = 1;
  const auto status =
      hipblasSgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, cols, rows, rank, &scale,
                   down, cols, up, rank, &one, weight, cols);
  BlasCheck(hipblasSetAtomicsMode(blas, atomics));
  BlasCheck(status);
}

void LoraDiff(float* weight, const float* diff, std::size_t count, float scale,
              hipStream_t stream) {
  AddScaled<<<Blocks(count), 256, 0, stream>>>(weight, diff, count, scale);
}

void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream) {
  Dora<<<rows, 256, 0, stream>>>(weight, delta, magnitude, cols, strength);
}

void RelativeL1Partials(const std::uint16_t* current,
                        const std::uint16_t* reference, double* partials,
                        std::size_t count, int blocks, hipStream_t stream) {
  RelativeL1Kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const B*>(current),
      reinterpret_cast<const B*>(reference), partials, count);
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen-Image HIP: ") +
                             hipGetErrorString(status));
}

Matrix Matrix::Slice(int start, int count) const {
  if (packed || start < 0 || count < 0 || start > rows - count)
    throw std::logic_error("invalid Qwen-Image tensor slice");
  return {owner, data + static_cast<std::size_t>(start) * cols, count, cols};
}

Matrix Matrix::Reshape(int r, int c) const {
  if (packed || r <= 0 || c <= 0 || static_cast<std::size_t>(r) * c != size())
    throw std::logic_error("invalid Qwen-Image tensor reshape");
  return {owner, data, r, c};
}

struct Runtime::Pool {
  std::size_t max_cached_bytes = 8ULL << 30;
  std::multimap<std::size_t, void*> free;
  std::size_t cached_bytes{0};
  ~Pool() { Clear(); }
  void Clear() noexcept {
    for (auto [size, p] : free) {
      (void)size;
      (void)hipFree(p);
    }
    free.clear();
    cached_bytes = 0;
  }
  void Limit(std::size_t bytes) noexcept {
    max_cached_bytes = bytes;
    while (cached_bytes > bytes) {
      const auto it = std::prev(free.end());
      cached_bytes -= it->first;
      (void)hipFree(it->second);
      free.erase(it);
    }
  }
  void Release(void* p, std::size_t bytes) noexcept {
    if (cached_bytes <= max_cached_bytes &&
        bytes <= max_cached_bytes - cached_bytes) {
      try {
        free.emplace(bytes, p);
        cached_bytes += bytes;
        return;
      } catch (...) {
        // Returning a tensor during exception unwinding must not throw.
      }
    }
    (void)hipFree(p);
  }
  // Weights arrive while activations are in the pool. As they stay, they take
  // no block larger than they are.
  std::shared_ptr<void> Allocate(std::size_t bytes,
                                 const std::shared_ptr<Pool>& self,
                                 bool weight) {
    void* p = nullptr;
    auto it = free.lower_bound(bytes);
    if (it != free.end() && it->first <= (weight ? bytes : bytes * 2)) {
      bytes = it->first;
      p = it->second;
      cached_bytes -= bytes;
      free.erase(it);
    } else {
      auto status = hipMalloc(&p, bytes);
      if (status == hipErrorOutOfMemory && !free.empty()) {
        Clear();
        (void)hipGetLastError();
        status = hipMalloc(&p, bytes);
      }
      Check(status);
    }
    return std::shared_ptr<void>(p, [self, bytes](void* value) noexcept {
      self->Release(value, bytes);
    });
  }
};

/// The weights of Runtime::Stream that are not resident yet.
struct Runtime::WeightStream {
  using Item = std::pair<std::string_view, const qwen_image_21::Weight*>;
  struct Batch {
    std::vector<std::pair<Item, StagedWeight>> weights;
    std::size_t bytes{0};
    std::uint64_t end{0};
  };
  std::deque<Item> waiting;
  std::deque<Batch> batches;
  // Last, as no worker may write to a batch that returned to the pool.
  std::unique_ptr<gufo::hip::WeightUpload> files;
  bool Staged(std::string_view name) const {
    return std::ranges::any_of(batches, [&](const Batch& batch) {
      return std::ranges::any_of(batch.weights, [&](const auto& weight) {
        return weight.first.first == name;
      });
    });
  }
  bool Contains(std::string_view name) const {
    return Staged(name) || std::ranges::any_of(waiting, [&](const Item& item) {
             return item.first == name;
           });
  }
};

Runtime::Runtime(const Weights& weights)
    : pool_(std::make_shared<Pool>()), weights_(weights) {
  Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  try {
    BlasCheck(hipblasCreate(&blas_));
    BlasCheck(hipblasSetStream(blas_, stream_));
    // The first products take 0.4 s, as both libraries load their tables and
    // kernels. Do not leave that to the first request.
    gemm_loaded_ = std::async(std::launch::async, [this] { gemm_.Load(); });
    constexpr int kSize = 64;
    const float one = 1, zero = 0;
    const auto values = Raw(kSize * kSize * 4), out = Raw(kSize * kSize * 4);
    for (const auto type : {HIP_R_16BF, HIP_R_32F})
      BlasCheck(hipblasGemmEx(
          blas_, type == HIP_R_16BF ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N,
          kSize, 2, kSize, &one, values.data, type, kSize, values.data, type,
          kSize, &zero, out.data, HIP_R_32F, kSize, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
    Synchronize();
  } catch (...) {
    if (blas_)
      (void)hipblasDestroy(blas_);
    (void)hipStreamDestroy(stream_);
    throw;
  }
}

Runtime::~Runtime() {
  (void)hipStreamSynchronize(stream_);
  loading_.reset();
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (staging_[i])
      (void)hipHostFree(staging_[i]);
    if (staging_done_[i])
      (void)hipEventDestroy(staging_done_[i]);
  }
  device_weights_.clear();
  packed_source_ = {};
  packed_input_ = {};
  pool_.reset();
  if (blas_)
    (void)hipblasDestroy(blas_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

// Copy mapped weights through runtime-owned pinned buffers. A direct
// hipMemcpyAsync from the file mapping lets HIP pin the mapped page-cache
// pages for the transfer; when the host reclaims them, every invalidation
// evicts this process's GPU queues, and a 64 GB host stalls indefinitely.
void Runtime::UploadMapped(void* device, const void* host, std::size_t bytes) {
  constexpr std::size_t kStagingBytes = 64ULL << 20;
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (!staging_[i])
      Check(hipHostMalloc(&staging_[i], kStagingBytes, hipHostMallocDefault));
    if (!staging_done_[i])
      Check(hipEventCreateWithFlags(&staging_done_[i], hipEventDisableTiming));
  }
  Synchronize();  // see CopyToDevice
  auto* target = static_cast<std::byte*>(device);
  const auto* source = static_cast<const std::byte*>(host);
  for (std::size_t offset = 0, slot = 0; offset < bytes;
       offset += kStagingBytes, slot ^= 1U) {
    const auto chunk = std::min(kStagingBytes, bytes - offset);
    // The buffer is reused only after its previous copy has completed.
    Check(hipEventSynchronize(staging_done_[slot]));
    std::memcpy(staging_[slot], source + offset, chunk);
    Check(hipMemcpyAsync(target + offset, staging_[slot], chunk,
                         hipMemcpyHostToDevice, stream_));
    Check(hipEventRecord(staging_done_[slot], stream_));
  }
}

// Pool blocks can still be in use by queued work. On Windows a host copy
// overtakes queued hipBLAS products that read its destination, so every host
// copy starts on an idle stream.
void Runtime::CopyToDevice(void* device, const void* host, std::size_t bytes) {
  Synchronize();
  Check(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, stream_));
}

Matrix Runtime::Raw(std::size_t bytes, bool weight) {
  if (!bytes || bytes > (32ULL << 30))
    throw std::length_error("Qwen-Image tensor exceeds memory limit");
  auto owner = pool_->Allocate(bytes, pool_, weight);
  return {owner, static_cast<std::uint16_t*>(owner.get()), 1, 1};
}

Matrix Runtime::New(int rows, int cols, bool weight) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Qwen-Image tensor");
  auto m = Raw(static_cast<std::size_t>(rows) * cols * 2, weight);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::NewPacked(int rows, int cols, bool weight) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Qwen-Image tensor");
  // Wide tiles read rows past the last fragment, and loads run ahead of their
  // products.
  constexpr std::size_t kReadAhead = 4096;
  auto m = Raw(PaddedRows(rows) * cols * 2 + kReadAhead, weight);
  m.rows = rows;
  m.cols = cols;
  m.packed = true;
  return m;
}

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("Qwen-Image upload size mismatch");
  Matrix result = New(rows, cols);
  std::vector<std::uint16_t> packed(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto bits = std::bit_cast<std::uint32_t>(values[i]);
    packed[i] = static_cast<std::uint16_t>(
        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
  }
  CopyToDevice(result.data, packed.data(), packed.size() * 2);
  Synchronize();
  return result;
}

Matrix Runtime::UploadFloat(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("FP32 upload size mismatch");
  auto out = New(rows, cols * 2);
  CopyToDevice(out.data, values.data(), values.size() * 4);
  Synchronize();
  return out;
}

Matrix Runtime::UploadLimits(std::span<const int> limits) {
  auto out = New(static_cast<int>(limits.size()), 2);
  CopyToDevice(out.data, limits.data(), limits.size() * 4);
  Synchronize();
  return out;
}

Matrix Runtime::Weight(std::string_view name) {
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  if (loading_ && loading_->Contains(name)) {
    while (!device_weights_.contains(name))
      StoreBatch();
    return device_weights_.find(name)->second;
  }
  // Load complete active components at once. Text-to-image never needs the
  // visual encoder.
  for (const std::string_view prefix :
       {"transformer.", "text_encoder.model.language_model.layers.",
        "text_encoder.model.visual.", "vae.encoder.", "vae.decoder."}) {
    if (name.starts_with(prefix) &&
        std::ranges::find(prefetched_groups_, prefix) ==
            prefetched_groups_.end()) {
      // Without a readable file, fault the component in parallel instead of
      // serial faults during each HIP upload.
      if (!UploadMissing(prefix))
        weights_.Prefetch(prefix);
      prefetched_groups_.push_back(prefix);
      break;
    }
  }
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  auto target = Stage(w);
  UploadMapped(target.raw.data ? target.raw.data : target.m.data, w.data,
               w.bytes);
  const auto m = Store(name, w, std::move(target));
  Synchronize();
  return m;
}

Runtime::StagedWeight Runtime::Stage(const qwen_image_21::Weight& w) {
  const int rows = w.shape.empty() ? 1 : w.shape[0];
  const auto count = w.bytes / (w.bf16 ? 2 : 4);
  if (count / rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("Qwen-Image weight exceeds matrix dimensions");
  StagedWeight target{.m = New(rows, static_cast<int>(count / rows), true),
                      .raw = {}};
  if (!w.bf16)
    target.raw = Raw(w.bytes);
  return target;
}

// Weights stream from their safetensors files through WeightUpload's bounded
// pinned buffers. Copying through the mapping faults every page into the
// process working set first; on Windows those pages stay resident, so a 31 GB
// model exhausts a 32 GB host beside the GPU carve-out.
bool Runtime::Stream(std::span<const std::string_view> prefixes) {
  // Names sort block 10 ahead of block 2.
  const auto block = [](std::string_view name) {
    int index = -1;
    for (const std::string_view list : {"blocks.", "layers."})
      if (const auto at = name.find(list); at != name.npos)
        std::from_chars(name.data() + at + list.size(),
                        name.data() + name.size(), index);
    return index;
  };
  std::vector<WeightStream::Item> missing;
  for (const auto prefix : prefixes) {
    const auto first = static_cast<std::ptrdiff_t>(missing.size());
    for (const auto& item : weights_.Group(prefix))
      if (!device_weights_.contains(item.first) &&
          !(loading_ && loading_->Contains(item.first)))
        missing.push_back(item);
    std::ranges::stable_sort(
        missing.begin() + first, missing.end(), {},
        [&](const WeightStream::Item& item) { return block(item.first); });
  }
  if (missing.empty())
    return true;
  if (!loading_) {
    auto upload = std::make_unique<WeightStream>();
    std::string error;
    upload->files = gufo::hip::WeightUpload::Create(weights_.Files(), &error);
    if (!upload->files)
      return false;
    loading_ = std::move(upload);
  }
  loading_->waiting.insert(loading_->waiting.end(), missing.begin(),
                           missing.end());
  // Pool blocks handed out below may still be read by queued kernels, and the
  // uploader copies on its own streams.
  Synchronize();
  StageBatches();
  return true;
}

// Hands the next weights to the uploader. The stream must be idle.
void Runtime::StageBatches() {
  // Batches bound temporary device storage: the files stream into the later
  // ones while the GPU packs the first. Keeping an entire F32 component staged
  // needs three times its final BF16 size.
  constexpr std::size_t kBatches = 4, kBatchBytes = 128ULL << 20;
  auto& [waiting, batches, files] = *loading_;
  while (!waiting.empty()) {
    const auto [name, w] = waiting.front();
    const auto bytes = w->bf16 ? w->bytes : w->bytes + w->bytes / 2;
    // A tensor larger than the budget is uploaded alone.
    if (batches.empty() ||
        bytes > kBatchBytes - std::min(batches.back().bytes, kBatchBytes)) {
      if (batches.size() == kBatches)
        return;
      batches.emplace_back();
    }
    auto& batch = batches.back();
    auto target = Stage(*w);
    void* destination = target.raw.data ? target.raw.data : target.m.data;
    batch.weights.emplace_back(waiting.front(), std::move(target));
    batch.bytes += bytes;
    waiting.pop_front();
    // StoreBatch reports a failure.
    (void)files->Copy(w->file, w->offset, w->bytes, destination, nullptr);
    batch.end = files->Position();
  }
}

void Runtime::StoreBatch() {
  std::string error;
  auto& batch = loading_->batches.front();
  if (!loading_->files->Wait(batch.end, &error))
    throw std::runtime_error("Qwen-Image weight upload failed: " + error);
  for (auto& [item, target] : batch.weights)
    Store(item.first, *item.second, std::move(target));
  Synchronize();
  loading_->batches.pop_front();
  StageBatches();
}

bool Runtime::Streaming() const {
  return loading_ && !loading_->batches.empty();
}

bool Runtime::UploadMissing(std::string_view prefix) {
  if (!Stream({&prefix, 1}))
    return false;
  for (const auto& [name, w] : weights_.Group(prefix))
    Weight(name);
  return true;
}

void Runtime::FinishUploads() {
  while (Streaming())
    StoreBatch();
}

Matrix Runtime::Store(std::string_view name, const qwen_image_21::Weight& w,
                      StagedWeight target) {
  Matrix m = std::move(target.m);
  const int rows = m.rows, cols = m.cols;
  const auto count = static_cast<std::size_t>(rows) * cols;
  if (target.raw.data) {
    FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
        reinterpret_cast<const float*>(target.raw.data), Ptr(m), count);
    target.raw = {};
  }
  if (const auto lora = loras_.find(name); lora != loras_.end())
    MergeLoras(m, lora->second);
  const bool convolution = w.shape.size() == 4 && w.shape[2] == w.shape[3] &&
                           ConvolutionShape(w.shape[1], rows, w.shape[2]);
  if (convolution) {
    auto ordered = New(rows, ConvolutionColumns(w.shape[1], w.shape[2]));
    OrderConvolution(m.data, ordered.data, rows, w.shape[1], w.shape[2],
                     stream_);
    m = std::move(ordered);
  }
  if (convolution ||
      (w.shape.size() == 2 && DenseShape(rows, cols) &&
       name.ends_with(".weight") &&
       !weights_.Contains(std::string(name.substr(0, name.size() - 7)) +
                          ".bias"))) {
    auto packed = NewPacked(rows, m.cols, true);
    PackDense16(m.data, packed.data, rows, m.cols, stream_);
    m = std::move(packed);
  }
  weight_bytes_ += count * 2;
  device_weights_.emplace(std::string(name), m);
  return m;
}

// Terms apply in order to an FP32 copy of the uploaded BF16 weight, which
// rounds back to BF16 (a second rounding for an FP32 checkpoint tensor). The
// copy covers a few rows at a time, so that it stays in the cache. Adapter
// tensors are widened to FP32 on the host; the device scratch comes from the
// buffer pool like any other temporary.
void Runtime::MergeLoras(Matrix& weight, std::span<const LoraTerm> terms) {
  const auto upload = [&](const LoraTensor& tensor, int first, int rows,
                          int cols) {
    const auto count = static_cast<std::size_t>(rows) * cols;
    const auto values =
        LoraFloats(tensor, static_cast<std::size_t>(first) * cols, count);
    auto device = Raw(count * 4);
    UploadMapped(device.data, values.data(), count * 4);
    return device;
  };
  struct Factors {
    Matrix diff, up, down, magnitude;
  };
  std::vector<Factors> uploaded;
  bool dora = false;
  for (const auto& term : terms) {
    const auto& patch = *term.patch;
    if (patch.base_row < 0 || patch.base_row + patch.rows > weight.rows ||
        patch.cols != weight.cols)
      throw std::logic_error("LoRA patch shape mismatch: " + patch.target);
    auto& factors = uploaded.emplace_back();
    if (patch.diff.data) {
      factors.diff =
          upload(patch.diff, patch.first_row, patch.rows, patch.cols);
      continue;
    }
    factors.up = upload(patch.up, patch.first_row, patch.rows, patch.rank);
    factors.down = upload(patch.down, 0, patch.rank, patch.cols);
    if (patch.magnitude.data) {
      dora = true;
      factors.magnitude =
          upload(patch.magnitude, patch.first_row, patch.rows, 1);
    }
  }
  constexpr unsigned kScratchValues = 2 << 20;
  const int cols = weight.cols;
  const int step = std::min(
      weight.rows, static_cast<int>(std::bit_floor(std::max(
                       kScratchValues / static_cast<unsigned>(cols), 1U))));
  const auto values = [](const Matrix& matrix, int row, int width) {
    return reinterpret_cast<float*>(matrix.data) +
           static_cast<std::size_t>(row) * width;
  };
  const auto scratch = Raw(static_cast<std::size_t>(step) * cols * 4);
  const auto delta =
      dora ? Raw(static_cast<std::size_t>(step) * cols * 4) : Matrix{};
  for (int start = 0; start < weight.rows; start += step) {
    const auto part = weight.Slice(start, std::min(step, weight.rows - start));
    auto* w = values(scratch, 0, cols);
    Bf16ToFloat<<<Blocks(part.size()), 256, 0, stream_>>>(Ptr(part), w,
                                                          part.size());
    for (std::size_t i = 0; i < terms.size(); ++i) {
      const auto& patch = *terms[i].patch;
      // The patch covers rows [base_row, base_row + rows) of the weight.
      const int first = std::max(start, patch.base_row);
      const int rows =
          std::min(start + part.rows, patch.base_row + patch.rows) - first;
      if (rows <= 0)
        continue;
      auto* target = values(scratch, first - start, cols);
      const int source = first - patch.base_row;
      const auto count = static_cast<std::size_t>(rows) * cols;
      const auto& [diff, up, down, magnitude] = uploaded[i];
      if (patch.diff.data) {
        LoraDiff(target, values(diff, source, cols), count, terms[i].strength,
                 stream_);
        continue;
      }
      const auto* u = values(up, source, patch.rank);
      const auto* d = values(down, 0, cols);
      if (!patch.magnitude.data) {
        LoraLowRank(blas_, target, u, d, rows, cols, patch.rank,
                    patch.scale * terms[i].strength);
        continue;
      }
      auto* dw = values(delta, 0, cols);
      Check(hipMemsetAsync(dw, 0, count * 4, stream_));
      LoraLowRank(blas_, dw, u, d, rows, cols, patch.rank, patch.scale);
      LoraDora(target, dw, values(magnitude, source, 1), rows, cols,
               terms[i].strength, stream_);
    }
    FloatToBf16<<<Blocks(part.size()), 256, 0, stream_>>>(w, Ptr(part),
                                                          part.size());
  }
  Check(hipGetLastError());
}

std::vector<std::string> Runtime::SetLoras(
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms) {
  std::vector<std::string> rebuild;
  const auto drop = [&](const std::string& name) {
    const auto it = device_weights_.find(name);
    if (it == device_weights_.end())
      return false;
    weight_bytes_ -= it->second.size() * 2;
    device_weights_.erase(it);
    return true;
  };
  for (const auto& entry : loras_)
    if (!terms.contains(entry.first) && drop(entry.first))
      rebuild.push_back(entry.first);
  for (const auto& [name, next] : terms) {
    const auto old = loras_.find(name);
    if (old != loras_.end() && device_weights_.contains(name) &&
        std::equal(old->second.begin(), old->second.end(), next.begin(),
                   next.end(), [](const LoraTerm& a, const LoraTerm& b) {
                     return a.patch == b.patch && a.strength == b.strength;
                   }))
      continue;
    drop(name);
    rebuild.push_back(name);
  }
  loras_ = std::move(terms);
  return rebuild;
}

void Runtime::Evict(std::string_view prefix) {
  Synchronize();
  for (auto it = device_weights_.begin(); it != device_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.size() * 2;
      it = device_weights_.erase(it);
    } else {
      ++it;
    }
  }
  std::erase(prefetched_groups_, prefix);
  Trim();
}

void Runtime::ProjectHeads(const Matrix& x, const HeadNames& names,
                           const Matrix& frequencies, RotaryPairs pairs,
                           const Matrix& queries, const Matrix& keys, int row) {
  const int key_heads = keys.cols / 256;
  if (x.cols != 4096 || frequencies.rows != x.rows || frequencies.cols != 256 ||
      !queries.packed || queries.cols != 4096 || !keys.packed ||
      keys.cols != key_heads * 256 || keys.rows != queries.rows || row < 0 ||
      row % 16 || row > queries.rows - x.rows)
    throw std::logic_error("Qwen-Image head projection shape mismatch");
  constexpr int kBlock = HeadBlock(128);
  const auto first = static_cast<std::size_t>(row) / 16 * kBlock;
  const int stride = static_cast<int>(PaddedRows(queries.rows) / 16);
  const auto rotary = reinterpret_cast<const float*>(frequencies.data);
  const auto rotate = [&](const std::string& projection,
                          const std::string& norm, std::uint16_t* output,
                          int heads, int pitch) {
    const auto w = Weight(norm + ".weight");
    const auto projected = Linear(x, projection);
    if (w.size() != 128 || projected.cols != heads * 128)
      throw std::logic_error("Qwen-Image head normalization shape mismatch");
    NormalizeRotary128(projected.data, output, w.data, rotary, x.rows, heads,
                       stride, pitch, 1e-6F, pairs, stream_);
  };
  rotate(names.q, names.q_norm, queries.data + first, 32, kBlock);
  rotate(names.k, names.k_norm, keys.data + 2 * first, key_heads, 2 * kBlock);
  const auto w = Weight(names.v + ".weight");
  if (!w.packed || w.rows != key_heads * 128 || w.cols != 4096)
    throw std::logic_error("Qwen-Image value projection shape mismatch");
  DenseValues(w.data, PackedInput(x).data, keys.data + 2 * first, stride,
              x.rows, w.rows, stream_);
  Check(hipGetLastError());
}

Matrix Runtime::HeadAttention(const Matrix& queries, int start, int count,
                              std::span<const KeyRows> spans,
                              const Matrix& limits) {
  if (!queries.packed || queries.cols != 4096 || start < 0 || start % 16 ||
      count < 1 || start > queries.rows - count || spans.empty() ||
      spans.size() > 3 || (limits.data && limits.rows < start + count))
    throw std::logic_error("Qwen-Image head attention shape mismatch");
  KeySpans keys;
  const int width = spans[0].keys.cols;
  keys.repeat = 8192 / width;
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const auto& [matrix, rows] = spans[i];
    if (!matrix.packed || matrix.cols != width || keys.repeat * width != 8192 ||
        rows < 1 || rows > matrix.rows)
      throw std::logic_error("Qwen-Image head attention key mismatch");
    keys.data[i] = matrix.data;
    keys.stride[i] = static_cast<int>(PaddedRows(matrix.rows) / 16);
    keys.rows[i] = rows;
  }
  auto out = NewPacked(count, 4096);
  Attention128(
      queries.data + static_cast<std::size_t>(start) / 16 * HeadBlock(128),
      static_cast<int>(PaddedRows(queries.rows) / 16), keys, out.data, 32,
      count, stream_,
      limits.data ? reinterpret_cast<const int*>(limits.data) + start
                  : nullptr);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VisionAttention(const Matrix& qkv, const Matrix& frequencies) {
  constexpr int kHeads = 16, kPadded = 80;
  if (qkv.cols != 3 * kHeads * 72 || frequencies.rows != qkv.rows ||
      frequencies.cols != 144)
    throw std::logic_error("Qwen-Image vision attention shape mismatch");
  const auto queries = NewPacked(qkv.rows, kHeads * kPadded),
             keys = NewPacked(qkv.rows, 2 * kHeads * kPadded);
  RotaryHeads72(qkv.data, queries.data, keys.data,
                reinterpret_cast<const float*>(frequencies.data), qkv.rows,
                stream_);
  const int stride = static_cast<int>(PaddedRows(qkv.rows) / 16);
  auto out = New(qkv.rows, kHeads * 72);
  Attention72(queries.data, stride,
              {.data = {keys.data}, .stride = {stride}, .rows = {qkv.rows}},
              out.data, kHeads, qkv.rows, stream_);
  Check(hipGetLastError());
  return out;
}

std::size_t Runtime::CachedBytes() const {
  return pool_->cached_bytes;
}

std::size_t Runtime::MissingBytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (const auto& [name, w] : weights_.Group(prefix))
    if (!device_weights_.contains(name) &&
        !(loading_ && loading_->Staged(name)))
      bytes += w->DeviceBytes();
  return bytes;
}

void Runtime::SetCacheLimit(std::size_t bytes) {
  pool_->Limit(bytes);
}

void Runtime::EndUploads() {
  loading_.reset();
}

void Runtime::Trim() {
  Synchronize();
  if (!Streaming())
    EndUploads();
  packed_source_ = {};
  packed_input_ = {};
  pool_->Clear();
}

Matrix Runtime::PackedInput(const Matrix& x) {
  if (x.packed)
    return x;
  // Inputs are immutable. Retaining the source owner prevents pool reuse
  // from mistaking a new tensor for a cached QKV/gate-up input.
  if (packed_source_.data != x.data || packed_source_.rows != x.rows ||
      packed_source_.cols != x.cols) {
    auto packed = NewPacked(x.rows, x.cols);
    PackDense16(x.data, packed.data, x.rows, x.cols, stream_);
    packed_source_ = x;
    packed_input_ = std::move(packed);
  }
  return packed_input_;
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, Matrix& output,
                     const Matrix* bias, bool convolution) {
  if (x.cols != w.cols || output.cols != w.rows || output.rows != x.rows)
    throw std::logic_error("Qwen-Image GEMM shape mismatch");
  if (bias && bias->size() != static_cast<std::size_t>(output.cols))
    throw std::logic_error("Qwen-Image bias shape mismatch");
  if (w.packed) {
    if (bias)
      throw std::logic_error("Qwen-Image packed projection contract mismatch");
    const auto packed = PackedInput(x);
    if (!DenseBf16(w.data, packed.data, output.data, x.rows, w.rows, x.cols,
                   stream_))
      throw std::logic_error("unsupported Qwen-Image packed projection");
    Check(hipGetLastError());
    return;
  }
  if (x.packed)
    throw std::logic_error(
        "Qwen-Image packed input requires a packed projection");
  const float alpha = 1, beta = 0;
  Matrix accumulation;
  void* dst = output.data;
  if (bias) {
    accumulation = Raw(output.size() * 4);
    dst = accumulation.data;
  }
  if (!LoadedGemm().Run(w.data, x.data, dst, x.rows, w.rows, x.cols,
                        bias != nullptr, stream_))
    BlasCheck(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows,
                            x.cols, &alpha, w.data, HIP_R_16BF, w.cols, x.data,
                            HIP_R_16BF, x.cols, &beta, dst,
                            bias ? HIP_R_32F : HIP_R_16BF, output.cols,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  if (bias) {
    if (convolution)
      Bias<true><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
    else
      Bias<false><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
  }
  Check(hipGetLastError());
}

Matrix Runtime::Linear(const Matrix& x, const std::string& name) {
  const auto w = Weight(name + ".weight");
  auto out = New(x.rows, w.rows);
  Matrix bias;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  Matmul(x, w, out, bias.data ? &bias : nullptr,
         weights_.Get(name + ".weight").shape.size() > 2);
  return out;
}

Matrix Runtime::Normalize(const Matrix& x, Norm kind, const std::string& weight,
                          float epsilon) {
  Matrix w, bias;
  if (!weight.empty()) {
    w = Weight(weight + (kind == Norm::kVae ? ".gamma" : ".weight"));
    if (weights_.Contains(weight + ".bias"))
      bias = Weight(weight + ".bias");
    if (w.size() != static_cast<std::size_t>(x.cols))
      throw std::logic_error("Qwen-Image norm shape mismatch");
    if (bias.data && bias.size() != w.size())
      throw std::logic_error("Qwen-Image norm bias shape mismatch");
  }
  auto out = New(x.rows, x.cols);
  NormalizeRows(x.data, out.data, w.data, bias.data, x.rows, x.cols, kind,
                epsilon, stream_);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Activate(const Matrix& x, Activation activation) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), nullptr, Ptr(out), x.size(), static_cast<int>(activation), 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::GatedLinear(const Matrix& x, const std::string& gate,
                            const std::string& up) {
  const auto g = Weight(gate + ".weight"), u = Weight(up + ".weight");
  if (!g.packed || !u.packed || g.rows != u.rows || g.cols != u.cols ||
      x.cols != g.cols)
    throw std::logic_error("Qwen-Image gated projection contract mismatch");
  auto out = NewPacked(x.rows, g.rows);
  const auto packed = PackedInput(x);
  if (!DenseSwiGlu(g.data, u.data, packed.data, out.data, x.rows, g.rows,
                   x.cols, stream_))
    throw std::logic_error("unsupported Qwen-Image gated projection");
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::logic_error("residual shape");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 5, 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Subtract(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols || a.packed || b.packed)
    throw std::logic_error("subtract shape");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 9, 0);
  Check(hipGetLastError());
  return out;
}

float Runtime::RelativeL1Distance(const Matrix& current,
                                  const Matrix& reference) {
  if (current.rows != reference.rows || current.cols != reference.cols ||
      current.packed || reference.packed)
    throw std::logic_error("relative L1 shape");
  const std::size_t count = current.size();
  if (count == 0)
    return 0.0F;
  constexpr int kMaxBlocks = 256;
  const int blocks =
      static_cast<int>(std::min<std::size_t>(kMaxBlocks, (count + 255) / 256));
  auto partials = Raw(static_cast<std::size_t>(blocks) * 2 * sizeof(double));
  RelativeL1Partials(current.data, reference.data,
                     reinterpret_cast<double*>(partials.data), count, blocks,
                     stream_);
  Check(hipGetLastError());
  std::vector<double> host(static_cast<std::size_t>(blocks) * 2);
  Check(hipMemcpyAsync(host.data(), partials.data,
                       host.size() * sizeof(double), hipMemcpyDeviceToHost,
                       stream_));
  Synchronize();
  double diff_sum = 0.0;
  double ref_sum = 0.0;
  for (int i = 0; i < blocks; ++i) {
    diff_sum += host[static_cast<std::size_t>(i) * 2];
    ref_sum += host[static_cast<std::size_t>(i) * 2 + 1];
  }
  if (ref_sum == 0.0)
    return diff_sum == 0.0 ? 0.0F : std::numeric_limits<float>::infinity();
  return static_cast<float>(diff_sum / ref_sum);
}

Matrix Runtime::ModulationFactors(const Matrix& mod, bool gates) {
  if (mod.rows != 2 || mod.cols != (gates ? 16384 : 4096))
    throw std::logic_error("Qwen-Image modulation factors shape mismatch");
  auto out = New(mod.rows, mod.cols);
  PrepareModulation<<<Blocks(mod.size()), 256, 0, stream_>>>(Ptr(mod), Ptr(out),
                                                             mod.size(), gates);
  Check(hipGetLastError());
  return out;
}

namespace {
/// Values of a one-row modulation matrix for one part of the block.
const B* ModulationPart(const Matrix& x, const Matrix& mod, int part) {
  if (x.packed || x.cols != 4096 || mod.rows != 1 ||
      (mod.cols != 4096 && mod.cols != 16384) || part < 0 ||
      part >= mod.cols / x.cols)
    throw std::logic_error("Qwen-Image modulation shape mismatch");
  return Ptr(mod) + static_cast<std::size_t>(part) * x.cols;
}
}  // namespace

Matrix Runtime::NormalizeModulate(const Matrix& x, const Matrix& mod,
                                  int part) {
  const auto* factors = ModulationPart(x, mod, part);
  auto out = NewPacked(x.rows, x.cols);
  NormModulation<false><<<x.rows, 256, 0, stream_>>>(
      Ptr(x), nullptr, nullptr, nullptr, factors, Ptr(out), x.rows);
  Check(hipGetLastError());
  return out;
}

Runtime::Hidden Runtime::AddModulated(const Matrix& x, const Matrix& gates,
                                      int gate, const Matrix& residual,
                                      const Matrix& mod, int part) {
  const auto* gated = ModulationPart(x, gates, gate);
  const auto* factors = ModulationPart(x, mod, part);
  if (residual.packed || residual.rows != x.rows || residual.cols != x.cols)
    throw std::logic_error("Qwen-Image modulation shape mismatch");
  Hidden out{New(x.rows, x.cols), NewPacked(x.rows, x.cols)};
  NormModulation<true><<<x.rows, 256, 0, stream_>>>(
      Ptr(x), gated, Ptr(residual), Ptr(out.values), factors, Ptr(out.input),
      x.rows);
  Check(hipGetLastError());
  return out;
}

Gemm& Runtime::LoadedGemm() {
  if (gemm_loaded_.valid())
    gemm_loaded_.get();
  return gemm_;
}

Matrix Runtime::Attention(const Matrix& q, const Matrix& k, const Matrix& v) {
  const int dim = q.cols;
  if (k.cols != dim || v.cols != dim || v.rows != k.rows)
    throw std::logic_error("attention shape mismatch");
  auto out = New(q.rows, dim);
  auto vf = Raw(v.size() * 4), of = Raw(out.size() * 4);
  Bf16ToFloat<<<Blocks(v.size()), 256, 0, stream_>>>(
      Ptr(v), reinterpret_cast<float*>(vf.data), v.size());
  const int tile = std::min(128, q.rows);
  auto scores = Raw(static_cast<std::size_t>(tile) * k.rows * 4);
  auto probabilities = Raw(static_cast<std::size_t>(tile) * k.rows * 4);
  const float alpha = 1, beta = 0;
  for (int start = 0; start < q.rows; start += tile) {
    const int count = std::min(tile, q.rows - start);
    auto* queries = q.data + static_cast<std::size_t>(start) * dim;
    if (!LoadedGemm().RunBatched(
            k.data, queries, scores.data, count, k.rows, dim, 1,
            static_cast<std::int64_t>(k.rows) * dim,
            static_cast<std::int64_t>(q.rows) * dim,
            static_cast<std::int64_t>(k.rows) * count, stream_))
      BlasCheck(hipblasGemmEx(
          blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, k.rows, count, dim, &alpha, k.data,
          HIP_R_16BF, dim, queries, HIP_R_16BF, dim, &beta, scores.data,
          HIP_R_32F, k.rows, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    Softmax<<<count, 256, 0, stream_>>>(
        reinterpret_cast<float*>(scores.data),
        reinterpret_cast<float*>(probabilities.data), k.rows,
        1.0F / std::sqrt(float(dim)));
    BlasCheck(hipblasGemmEx(
        blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, count, k.rows, &alpha, vf.data,
        HIP_R_32F, dim, probabilities.data, HIP_R_32F, k.rows, &beta,
        reinterpret_cast<float*>(of.data) +
            static_cast<std::size_t>(start) * dim,
        HIP_R_32F, dim, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  }
  FloatToBf16<<<Blocks(out.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(of.data), Ptr(out), out.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Pad(const Matrix& x, int rows) {
  if (x.rows >= rows)
    return x;
  auto out = New(rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2, hipMemcpyDeviceToDevice,
                       stream_));
  return out;
}

Matrix Runtime::Concat(std::span<const Matrix> matrices) {
  if (matrices.empty())
    throw std::logic_error("empty tensor concatenation");
  int rows = 0;
  for (const auto& m : matrices) {
    if (m.cols != matrices[0].cols)
      throw std::logic_error("concat shape");
    rows += m.rows;
  }
  auto out = New(rows, matrices[0].cols);
  std::size_t offset = 0;
  for (const auto& m : matrices) {
    Check(hipMemcpyAsync(out.data + offset, m.data, m.size() * 2,
                         hipMemcpyDeviceToDevice, stream_));
    offset += m.size();
  }
  return out;
}

Matrix Runtime::Columns(const Matrix& x, int start, int count) {
  if (start < 0 || count <= 0 || start > x.cols - count)
    throw std::logic_error("column slice");
  auto out = New(x.rows, count);
  CopyColumns<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), x.rows,
                                                       x.cols, start, count);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Embed(std::string_view name,
                      std::span<const std::uint32_t> ids) {
  const auto& table = weights_.Get(name);
  if (table.shape.size() != 2)
    throw std::logic_error("token embedding shape");
  const int count = static_cast<int>(ids.size()), cols = table.shape[1];
  const auto stride = table.bytes / table.shape[0];
  for (auto id : ids)
    if (id >= static_cast<unsigned>(table.shape[0]))
      throw std::logic_error("token ID range");
  std::vector<std::byte> rows(ids.size() * stride);
  // Rows of words that no prompt used yet come from the disk, page by page.
  constexpr std::size_t kReaders = 8;
  const auto read = [&](std::size_t first) {
    for (auto i = first; i < ids.size(); i += kReaders)
      std::memcpy(&rows[i * stride],
                  static_cast<const std::byte*>(table.data) + ids[i] * stride,
                  stride);
  };
  {
    std::vector<std::jthread> readers;
    for (std::size_t i = 1; i < std::min(kReaders, ids.size()); ++i)
      readers.emplace_back(read, i);
    read(0);
  }
  if (!table.bf16) {
    std::vector<float> values(rows.size() / sizeof(float));
    std::memcpy(values.data(), rows.data(), rows.size());
    return Upload(values, count, cols);
  }
  auto out = New(count, cols);
  CopyToDevice(out.data, rows.data(), rows.size());
  Synchronize();
  return out;
}

Matrix Runtime::ReplaceRows(const Matrix& x, const Matrix& values,
                            std::span<const int> positions, bool add) {
  if (values.rows != static_cast<int>(positions.size()) ||
      values.cols != x.cols)
    throw std::logic_error("image scatter shape");
  for (int i : positions)
    if (i < 0 || i >= x.rows)
      throw std::logic_error("image scatter index");
  auto indices = Raw(positions.size() * 4);
  CopyToDevice(indices.data, positions.data(), positions.size() * 4);
  Synchronize();
  auto out = New(x.rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2, hipMemcpyDeviceToDevice,
                       stream_));
  Scatter<<<Blocks(values.size()), 256, 0, stream_>>>(
      Ptr(values), Ptr(out), reinterpret_cast<int*>(indices.data), values.rows,
      values.cols, add);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Conv(const Matrix& x, int height, int width,
                     const std::string& name, const ConvOptions& options) {
  const auto& spec = weights_.Get(name + ".weight");
  if (spec.shape.size() != 4 || spec.shape[1] != x.cols ||
      spec.shape[2] != spec.shape[3] || x.rows != height * width)
    throw std::logic_error("convolution shape: " + name);
  const int kernel = spec.shape[2];
  const int rows = options.sampling == Sampling::kHalf     ? x.rows / 4
                   : options.sampling == Sampling::kDouble ? x.rows * 4
                                                           : x.rows;
  auto out = New(rows, spec.shape[0]);
  if (options.residual.data &&
      (options.residual.rows != out.rows || options.residual.cols != out.cols))
    throw std::logic_error("convolution residual shape: " + name);
  const auto w = Weight(name + ".weight");
  Matrix bias, input = x;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  if (kernel == 3) {
    Matrix gamma;
    if (!options.norm.empty())
      gamma = Weight(options.norm + ".gamma");
    // Fragments read up to 64 pixels past a row, and loads run ahead.
    input = Raw((ImageBlockValues(height, width, x.cols) + 2048) * 2);
    if (!PackImage(x.data, gamma.data, input.data, height, width, x.cols,
                   stream_))
      throw std::logic_error("unsupported Qwen-Image convolution: " + name);
  } else {
    input = Pad(x, kConvolveRows);
  }
  if (!w.packed ||
      !Convolve(input.data, w.data, bias.data, options.residual.data, out.data,
                height, width, x.cols, out.cols, kernel, options.sampling,
                stream_))
    throw std::logic_error("unsupported Qwen-Image convolution: " + name);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::DownShortcut(const Matrix& x, int height, int width,
                             int out_channels, int temporal, int spatial) {
  auto out = New((height / spatial) * (width / spatial), out_channels);
  Shortcut<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), height,
                                                    width, x.cols, out_channels,
                                                    temporal, spatial, false);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UpShortcut(const Matrix& x, int height, int width,
                           int out_channels, int temporal) {
  auto out = New(height * width * 4, out_channels);
  Shortcut<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), height, width, x.cols, out_channels, temporal, 2, true);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Euler(const Matrix& x, const Matrix& velocity, float dt) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(velocity), Ptr(out), out.size(), 6, dt);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Guidance(const Matrix& positive, const Matrix& negative,
                         float scale) {
  if (positive.rows != negative.rows || positive.cols != negative.cols)
    throw std::logic_error("Qwen-Image guidance shape mismatch");
  auto out = New(positive.rows, positive.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(positive), Ptr(negative), Ptr(out), out.size(), 7, scale);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NoiseMix(const Matrix& noise, const Matrix& image,
                         float sigma) {
  if (noise.rows != image.rows || noise.cols != image.cols)
    throw std::logic_error("Qwen-Image start latent shape mismatch");
  auto out = New(noise.rows, noise.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(noise), Ptr(image), Ptr(out), out.size(), 8, sigma);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::MaskBlend(const Matrix& latent, const Matrix& noise,
                          const Matrix& image, const Matrix& mask,
                          float sigma) {
  if (latent.rows != noise.rows || latent.cols != noise.cols ||
      latent.rows != image.rows || latent.cols != image.cols ||
      mask.rows != latent.rows || mask.cols != 1)
    throw std::logic_error("Qwen-Image inpainting shape mismatch");
  auto out = New(latent.rows, latent.cols);
  InpaintBlend<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(latent), Ptr(noise), Ptr(image), Ptr(mask), Ptr(out), out.size(),
      latent.cols, sigma);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::LatentScale(const Matrix& x, std::span<const float> mean,
                            std::span<const float> stddev, bool encode) {
  auto m = Upload(mean, 1, 64), s = Upload(stddev, 1, 64);
  auto out = New(x.rows, x.cols);
  ScaleLatents<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), Ptr(m), Ptr(s), out.size(), encode);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VisionPosition(const Matrix& x, int height, int width) {
  const auto w = Weight("text_encoder.model.visual.pos_embed.weight");
  if (x.cols != 1152 || x.rows != height * width || w.rows != 2304 ||
      w.cols != 1152)
    throw std::logic_error("Qwen-Image vision position shape mismatch");
  auto out = New(x.rows, x.cols);
  Position<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(w), Ptr(out),
                                                    height, width);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UploadPixels(std::span<const std::uint8_t> rgba) {
  auto out = New(static_cast<int>(rgba.size() / 4), 4);
  auto bytes = Raw(rgba.size());
  CopyToDevice(bytes.data, rgba.data(), rgba.size());
  PixelsFromBytes<<<Blocks(rgba.size()), 256, 0, stream_>>>(
      reinterpret_cast<const std::uint8_t*>(bytes.data), Ptr(out), rgba.size());
  Synchronize();
  return out;
}

std::vector<std::uint8_t> Runtime::DownloadPixels(const Matrix& pixels) {
  // The count of nonfinite values precedes the pixels.
  auto bytes = Raw(pixels.size() + 4);
  auto* invalid = reinterpret_cast<unsigned*>(bytes.data);
  Check(hipMemsetAsync(invalid, 0, 4, stream_));
  PixelsToBytes<<<Blocks(pixels.size()), 256, 0, stream_>>>(
      Ptr(pixels), reinterpret_cast<std::uint8_t*>(invalid + 1), invalid,
      pixels.size());
  unsigned count = 0;
  std::vector<std::uint8_t> result(pixels.size());
  Check(hipMemcpyAsync(&count, invalid, 4, hipMemcpyDeviceToHost, stream_));
  Check(hipMemcpyAsync(result.data(), invalid + 1, result.size(),
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  if (count)
    throw std::runtime_error("nonfinite image output");
  return result;
}

std::vector<float> Runtime::Download(const Matrix& matrix) {
  auto tmp = Raw(matrix.size() * 4);
  Bf16ToFloat<<<Blocks(matrix.size()), 256, 0, stream_>>>(
      Ptr(matrix), reinterpret_cast<float*>(tmp.data), matrix.size());
  std::vector<float> result(matrix.size());
  Check(hipMemcpyAsync(result.data(), tmp.data, result.size() * 4,
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  return result;
}

void Runtime::Observe(const Observer& observer, std::string_view name,
                      const Matrix& matrix) {
  if (observer.Wants(name))
    observer.write(name, Download(matrix), matrix.rows, matrix.cols);
}

void Runtime::Synchronize() {
  // hipStreamSynchronize alone spins, holding a CPU core for whole denoising
  // steps. A lost GPU may never run the callback, but fails the call.
  using Signal = std::promise<void>;
  auto done = std::make_unique<Signal>();
  const auto finished = done->get_future();
  Check(hipLaunchHostFunc(
      stream_,
      [](void* data) {
        const std::unique_ptr<Signal> signal(static_cast<Signal*>(data));
        signal->set_value();
      },
      done.get()));
  (void)done.release();
  (void)finished.wait_for(std::chrono::seconds(10));
  Check(hipStreamSynchronize(stream_));
}

}  // namespace gufo::models::qwen_image_21::hip
