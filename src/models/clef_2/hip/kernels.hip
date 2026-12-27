// Clef-2 joint head kernels (gfx1151, wave32). This is the reference
// arithmetic in F32; see hip/kernels.hpp.
#include "src/models/clef_2/hip/kernels.hpp"

#include <hip/hip_runtime.h>

namespace gufo::models::clef_2::hip {
namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
constexpr int kWideRows = 256;
constexpr int kWideOutputs = 128;
constexpr int kFewRows = 8;
/// Up to here MultiplyFewK is the faster one.
constexpr int kFewLimit = 48;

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

template<Output kOutput>
__device__ __forceinline__ float Finish(float y, const float& output) {
  if constexpr (kOutput == Output::kGelu)
    y = 0.5F * y * erfcf(-y * 0.70710678118654752F);
  if constexpr (kOutput == Output::kAdd)
    y += output;
  return y;
}

// One block computes 256 rows of 128 outputs, a thread 16 rows of 8 of them,
// all in registers: a value from shared memory then serves 8 or 16 products.
// Every output is one chain of fused products in the order of the columns, in
// MultiplyFewK too, so the bits do not depend on the number of rows. A step's
// inputs are loaded during the step before it.
template<Output kOutput>
__global__ __launch_bounds__(kThreads) void MultiplyWideK(Matrix matrix,
                                                          const float* in,
                                                          float* out,
                                                          int rows) {
  constexpr int kStep = 16;  // columns
  constexpr int kRows = 16;  // of a thread
  constexpr int kOutputs = 8;
  constexpr int kInputLoads = kWideRows * kStep / 4 / kThreads;
  constexpr int kWeightLoads = kWideOutputs * kStep / 4 / kThreads;
  __shared__ float4 inputs[kStep][kWideRows / 4];
  __shared__ float4 weights[kStep][kWideOutputs / 4];
  const int tid = threadIdx.x;
  const int first_row = blockIdx.y * kWideRows;
  const int first_output = blockIdx.x * kWideOutputs;
  float* staged_inputs = reinterpret_cast<float*>(inputs);
  float* staged_weights = reinterpret_cast<float*>(weights);

  // A load takes four columns of one row.
  const auto input_row = [&](int i) { return (tid + i * kThreads) / 4; };
  const auto weight_row = [&](int i) { return (tid + i * kThreads) / 4; };
  const int group = tid % 4;
  float4 next_inputs[kInputLoads];
  std::uint32_t next_weights[kWeightLoads];
  float next_scales[kWeightLoads];
  const auto fetch = [&](int k) {
#pragma unroll
    for (int i = 0; i < kInputLoads; ++i) {
      const int row = first_row + input_row(i);
      next_inputs[i] =
          row < rows ? *reinterpret_cast<const float4*>(
                           in + static_cast<std::size_t>(row) * matrix.columns +
                           k + group * 4)
                     : make_float4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < kWeightLoads; ++i) {
      const std::size_t row = first_output + weight_row(i);
      next_weights[i] = *reinterpret_cast<const std::uint32_t*>(
          matrix.values + row * matrix.columns + k + group * 4);
      next_scales[i] =
          matrix.scales[row * (matrix.columns / kQ8Block) + k / kQ8Block];
    }
  };
  const auto commit = [&] {
#pragma unroll
    for (int i = 0; i < kInputLoads; ++i) {
      const float4 x = next_inputs[i];
      const float values[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        staged_inputs[(group * 4 + j) * kWideRows + input_row(i)] = values[j];
    }
#pragma unroll
    for (int i = 0; i < kWeightLoads; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        staged_weights[(group * 4 + j) * kWideOutputs + weight_row(i)] =
            next_scales[i] * static_cast<float>(static_cast<std::int8_t>(
                                 next_weights[i] >> (8 * j)));
    }
  };

  const int row_tile = tid / (kWideOutputs / kOutputs);
  const int output_tile = tid % (kWideOutputs / kOutputs);
  float sum[kRows][kOutputs];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int o = 0; o < kOutputs; ++o)
      sum[r][o] = 0;
  fetch(0);
  for (int k = 0; k < matrix.columns; k += kStep) {
    commit();
    __syncthreads();
    if (k + kStep < matrix.columns)
      fetch(k + kStep);
#pragma unroll 1
    for (int i = 0; i < kStep; ++i) {
      float4 x4[kRows / 4];
      float4 w4[kOutputs / 4];
#pragma unroll
      for (int j = 0; j < kRows / 4; ++j)
        x4[j] = inputs[i][row_tile * (kRows / 4) + j];
#pragma unroll
      for (int j = 0; j < kOutputs / 4; ++j)
        w4[j] = weights[i][output_tile * (kOutputs / 4) + j];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float4 q = x4[r / 4];
        const float x = r % 4 == 0   ? q.x
                        : r % 4 == 1 ? q.y
                        : r % 4 == 2 ? q.z
                                     : q.w;
#pragma unroll
        for (int j = 0; j < kOutputs / 4; ++j) {
          sum[r][j * 4] = fmaf(x, w4[j].x, sum[r][j * 4]);
          sum[r][j * 4 + 1] = fmaf(x, w4[j].y, sum[r][j * 4 + 1]);
          sum[r][j * 4 + 2] = fmaf(x, w4[j].z, sum[r][j * 4 + 2]);
          sum[r][j * 4 + 3] = fmaf(x, w4[j].w, sum[r][j * 4 + 3]);
        }
      }
    }
    __syncthreads();
  }
  const int column = first_output + output_tile * kOutputs;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = first_row + row_tile * kRows + r;
    if (row >= rows)
      break;
    float* output = out + static_cast<std::size_t>(row) * matrix.rows + column;
#pragma unroll
    for (int o = 0; o < kOutputs; ++o) {
      float y = sum[r][o];
      if (matrix.bias != nullptr)
        y += matrix.bias[column + o];
      output[o] = Finish<kOutput>(y, output[o]);
    }
  }
}

// The same sums for few rows. A thread computes one output of up to eight
// rows and reads its matrix row straight from memory, some blocks ahead, so
// that the many short products of the decoder layers wait for the weights once
// instead of once per step. The inputs are the same for the whole block.
template<Output kOutput>
__global__ __launch_bounds__(kThreads) void MultiplyFewK(
    Matrix matrix, const float* __restrict__ in, float* __restrict__ out,
    int rows) {
  constexpr int kLoad = 16;  // weights
  const int first_row = blockIdx.y * kFewRows;
  const int live = min(rows - first_row, kFewRows);
  const int column = blockIdx.x * kThreads + threadIdx.x;
  const auto* values = reinterpret_cast<const uint4*>(
      matrix.values + static_cast<std::size_t>(column) * matrix.columns);
  const float* scales = matrix.scales + static_cast<std::size_t>(column) *
                                            (matrix.columns / kQ8Block);
  const float* input = in + static_cast<std::size_t>(first_row) * matrix.columns;
  float sum[kFewRows];
#pragma unroll
  for (float& s : sum)
    s = 0;
  constexpr int kAhead = 8;  // loads of a batch
  uint4 codes[kAhead];
  float scale[kAhead / 2];
  const auto fetch = [&](int k) {
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      codes[i] = values[k / kLoad + i];
#pragma unroll
    for (int i = 0; i < kAhead / 2; ++i)
      scale[i] = scales[k / kQ8Block + i];
  };
  fetch(0);
  for (int k = 0; k < matrix.columns; k += kAhead * kLoad) {
    uint4 now[kAhead];
    float now_scale[kAhead / 2];
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      now[i] = codes[i];
#pragma unroll
    for (int i = 0; i < kAhead / 2; ++i)
      now_scale[i] = scale[i];
    if (k + kAhead * kLoad < matrix.columns)
      fetch(k + kAhead * kLoad);
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const std::uint32_t words[4] = {now[i].x, now[i].y, now[i].z, now[i].w};
      float w[kLoad];
#pragma unroll
      for (int j = 0; j < kLoad; ++j)
        w[j] = now_scale[i / 2] * static_cast<float>(static_cast<std::int8_t>(
                                      words[j / 4] >> (8 * (j % 4))));
#pragma unroll
      for (int r = 0; r < kFewRows; ++r) {
        if (r >= live)
          break;
        const float* x = input + static_cast<std::size_t>(r) * matrix.columns +
                         k + i * kLoad;
#pragma unroll
        for (int j = 0; j < kLoad; ++j)
          sum[r] = fmaf(x[j], w[j], sum[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kFewRows; ++r) {
    if (r >= live)
      break;
    float y = sum[r];
    if (matrix.bias != nullptr)
      y += matrix.bias[column];
    float& output =
        out[static_cast<std::size_t>(first_row + r) * matrix.rows + column];
    output = Finish<kOutput>(y, output);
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

template<Output kOutput>
void LaunchMultiply(const Matrix& matrix, const float* in, float* out, int rows,
                    hipStream_t stream) {
  if (rows <= kFewLimit) {
    const dim3 grid(matrix.rows / kThreads, (rows + kFewRows - 1) / kFewRows);
    MultiplyFewK<kOutput>
        <<<grid, kThreads, 0, stream>>>(matrix, in, out, rows);
  } else {
    const dim3 grid(matrix.rows / kWideOutputs,
                    (rows + kWideRows - 1) / kWideRows);
    MultiplyWideK<kOutput>
        <<<grid, kThreads, 0, stream>>>(matrix, in, out, rows);
  }
}

hipError_t Multiply(const Matrix& matrix, const float* in, float* out, int rows,
                    Output output, hipStream_t stream) {
  switch (output) {
    case Output::kStore:
      LaunchMultiply<Output::kStore>(matrix, in, out, rows, stream);
      break;
    case Output::kGelu:
      LaunchMultiply<Output::kGelu>(matrix, in, out, rows, stream);
      break;
    case Output::kAdd:
      LaunchMultiply<Output::kAdd>(matrix, in, out, rows, stream);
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
