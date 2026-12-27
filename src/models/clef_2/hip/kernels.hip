// Clef-2 joint head kernels (gfx1151, wave32). This is the reference
// arithmetic in F32; see hip/kernels.hpp.
#include "src/models/clef_2/hip/kernels.hpp"

#include <hip/hip_runtime.h>

namespace gufo::models::clef_2::hip {
namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
constexpr int kTile = 32;

/// Sum over the block: a butterfly in each wave, then the waves in order.
__device__ __forceinline__ float BlockSum(float value, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_xor(value, offset);
  if ((threadIdx.x & 31) == 0)
    shared[threadIdx.x >> 5] = value;
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int i = 0; i < kWaves; ++i)
    sum += shared[i];
  __syncthreads();
  return sum;
}

__global__ __launch_bounds__(kThreads) void LayerNormK(const float* in,
                                                       const float* weight,
                                                       const float* bias,
                                                       float* out, int width) {
  __shared__ float shared[kWaves];
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * width;
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += kThreads)
    sum += in[base + i];
  const float mean = BlockSum(sum, shared) / width;
  float squares = 0;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float centered = in[base + i] - mean;
    squares += centered * centered;
  }
  const float scale =
      1.0F / sqrtf(BlockSum(squares, shared) / width + kNormEps);
  for (int i = threadIdx.x; i < width; i += kThreads)
    out[base + i] = (in[base + i] - mean) * scale * weight[i] + bias[i];
}

// One block computes a tile of 32 x 32 outputs, a thread 4 of a row. Per step
// it stages 32 inputs of each row and one Q8_0 block of each matrix row.
template<Output kOutput>
__global__ __launch_bounds__(kThreads) void MultiplyK(Matrix matrix,
                                                      const float* in,
                                                      float* out, int rows) {
  __shared__ float inputs[kTile][kQ8Block];
  __shared__ float4 weights[kQ8Block][kTile / 4];
  const int lane = threadIdx.x & 31;
  const int group = threadIdx.x >> 5;
  const int row = blockIdx.y * kTile + lane;
  const int column = blockIdx.x * kTile;
  const bool live = row < rows;
  const float* input = in + static_cast<std::size_t>(row) * matrix.columns;
  const std::size_t weight_row = column + lane;
  const std::int8_t* values =
      matrix.values + weight_row * matrix.columns + group * 4;
  const float* scales =
      matrix.scales + weight_row * (matrix.columns / kQ8Block);
  float* staged = reinterpret_cast<float*>(weights);
  float sum[4] = {0, 0, 0, 0};
  for (int k = 0; k < matrix.columns; k += kQ8Block) {
    const float scale = scales[k / kQ8Block];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      inputs[lane][group * 4 + i] = live ? input[k + group * 4 + i] : 0.0F;
      staged[(group * 4 + i) * kTile + lane] =
          scale * static_cast<float>(values[k + i]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kQ8Block; ++i) {
      const float x = inputs[lane][i];
      const float4 w = weights[i][group];
      sum[0] = fmaf(x, w.x, sum[0]);
      sum[1] = fmaf(x, w.y, sum[1]);
      sum[2] = fmaf(x, w.z, sum[2]);
      sum[3] = fmaf(x, w.w, sum[3]);
    }
    __syncthreads();
  }
  if (!live)
    return;
  float* output = out + static_cast<std::size_t>(row) * matrix.rows + column +
                  group * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float y = sum[i];
    if (matrix.bias != nullptr)
      y += matrix.bias[column + group * 4 + i];
    if constexpr (kOutput == Output::kGelu)
      y = 0.5F * y * erfcf(-y * 0.70710678118654752F);
    if constexpr (kOutput == Output::kAdd)
      y += output[i];
    output[i] = y;
  }
}

// One block computes one head of one query. A thread takes every 256th key and
// keeps its softmax relative to the largest score it has seen, so that no
// score is stored.
__global__ __launch_bounds__(kThreads) void AttendK(const float* query,
                                                    const float* key,
                                                    const float* value,
                                                    float* out, int keys) {
  __shared__ float shared[kWaves];
  __shared__ float partial[kWaves][kHeadWidth];
  const int head = blockIdx.x * kHeadWidth;
  const float* q = query + static_cast<std::size_t>(blockIdx.y) * kWidth + head;
  float top = -INFINITY;
  float total = 0;
  float sum[kHeadWidth];
#pragma unroll
  for (int i = 0; i < kHeadWidth; ++i)
    sum[i] = 0;
  for (int t = threadIdx.x; t < keys; t += kThreads) {
    const std::size_t base = static_cast<std::size_t>(t) * kWidth + head;
    float score = 0;
#pragma unroll 8
    for (int i = 0; i < kHeadWidth; ++i)
      score = fmaf(q[i], key[base + i], score);
    score *= 0.125F;  // 1 / sqrt(kHeadWidth)
    float weight = 1;
    if (score > top) {
      const float shrink = expf(top - score);
      total *= shrink;
#pragma unroll
      for (int i = 0; i < kHeadWidth; ++i)
        sum[i] *= shrink;
      top = score;
    } else {
      weight = expf(score - top);
    }
    total += weight;
    // Whole, so that `sum` stays in registers.
#pragma unroll
    for (int i = 0; i < kHeadWidth; ++i)
      sum[i] = fmaf(weight, value[base + i], sum[i]);
  }
  float highest = top;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    highest = fmaxf(highest, __shfl_xor(highest, offset));
  if ((threadIdx.x & 31) == 0)
    shared[threadIdx.x >> 5] = highest;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kWaves; ++i)
    highest = fmaxf(highest, shared[i]);
  __syncthreads();
  const float shrink = expf(top - highest);  // 0 for a thread without a key
  total = BlockSum(total * shrink, shared);
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < kHeadWidth; ++i) {
    float s = sum[i] * shrink;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      s += __shfl_xor(s, offset);
    if (lane == (i & 31))
      partial[threadIdx.x >> 5][i] = s;
  }
  __syncthreads();
  if (threadIdx.x < kHeadWidth) {
    float s = 0;
#pragma unroll
    for (int i = 0; i < kWaves; ++i)
      s += partial[i][threadIdx.x];
    out[static_cast<std::size_t>(blockIdx.y) * kWidth + head + threadIdx.x] =
        s / total;
  }
}

__global__ __launch_bounds__(kThreads) void AddRowsK(const float* in,
                                                     const SumRange* ranges,
                                                     float* sums) {
  const SumRange range = ranges[blockIdx.x];
  float sum[kHidden / kThreads];
#pragma unroll
  for (float& s : sum)
    s = 0;
  for (int row = range.begin; row < range.end; ++row) {
#pragma unroll
    for (int i = 0; i < kHidden / kThreads; ++i)
      sum[i] += in[static_cast<std::size_t>(row) * kHidden + i * kThreads +
                   threadIdx.x];
  }
  float* out = sums + static_cast<std::size_t>(range.slot) * kHidden;
#pragma unroll
  for (int i = 0; i < kHidden / kThreads; ++i)
    out[i * kThreads + threadIdx.x] += sum[i];
}

hipError_t Launched() {
  return hipGetLastError();
}

}  // namespace

hipError_t LayerNorm(const float* in, const float* weight, const float* bias,
                     float* out, int rows, int width, hipStream_t stream) {
  LayerNormK<<<rows, kThreads, 0, stream>>>(in, weight, bias, out, width);
  return Launched();
}

hipError_t Multiply(const Matrix& matrix, const float* in, float* out, int rows,
                    Output output, hipStream_t stream) {
  const dim3 grid(matrix.rows / kTile, (rows + kTile - 1) / kTile);
  switch (output) {
    case Output::kStore:
      MultiplyK<Output::kStore>
          <<<grid, kThreads, 0, stream>>>(matrix, in, out, rows);
      break;
    case Output::kGelu:
      MultiplyK<Output::kGelu>
          <<<grid, kThreads, 0, stream>>>(matrix, in, out, rows);
      break;
    case Output::kAdd:
      MultiplyK<Output::kAdd>
          <<<grid, kThreads, 0, stream>>>(matrix, in, out, rows);
      break;
  }
  return Launched();
}

hipError_t Attend(const float* query, const float* key, const float* value,
                  float* out, int queries, int keys, hipStream_t stream) {
  AttendK<<<dim3(kHeads, queries), kThreads, 0, stream>>>(query, key, value,
                                                          out, keys);
  return Launched();
}

hipError_t AddRows(const float* in, const SumRange* ranges, float* sums,
                   int count, hipStream_t stream) {
  AddRowsK<<<count, kThreads, 0, stream>>>(in, ranges, sums);
  return Launched();
}

}  // namespace gufo::models::clef_2::hip
