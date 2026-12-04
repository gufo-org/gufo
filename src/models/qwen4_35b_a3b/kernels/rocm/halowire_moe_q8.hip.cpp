// Wave32 WGP-mode Q8_0 routed MoE decode kernels for Qwen4-35B-A3B.
#include "src/models/qwen4_35b_a3b/kernels/rocm/halowire_moe_q8.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

constexpr int kMatrixRowPadding = 512;
constexpr int kQuantBlockSize = 256;
constexpr int kMaxBatch = 8;
constexpr int kMoeGroupAnchors = 256;

constexpr int kQK8_0 = 32;
constexpr int kQI8_0 = 8;
constexpr int kVdrQ8_0 = 2;
constexpr int kQK8_1 = 32;

struct BlockQ8_0 {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size");

struct BlockQ8_1 {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 size");

inline std::size_t PadUp(std::size_t n, std::size_t align) {
  return ((n + align - 1) / align) * align;
}

__device__ __forceinline__ int Dp4a(int a, int b, int c) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  return c;
#endif
}

template<int width = 32>
__device__ __forceinline__ float WarpReduceSum(float x) {
#pragma unroll
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor(x, offset, width);
  }
  return x;
}

template<int width = 32>
__device__ __forceinline__ int WarpReduceSumInt(int x) {
#pragma unroll
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor(x, offset, width);
  }
  return x;
}

template<int width = 32>
__device__ __forceinline__ float WarpReduceMax(float x) {
#pragma unroll
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    x = fmaxf(x, __shfl_xor(x, offset, width));
  }
  return x;
}

__device__ __forceinline__ int LoadWeightB2(const void* x, int i32) {
  const auto* x16 = static_cast<const std::uint16_t*>(x);
  const std::uint32_t lo = x16[2 * i32 + 0];
  const std::uint32_t hi = x16[2 * i32 + 1];
  return static_cast<int>(lo | (hi << 16));
}

__device__ __forceinline__ float VecDotQ8_0Q8_1(
    const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx,
    int iqs) {
  const BlockQ8_0* bq8_0 = static_cast<const BlockQ8_0*>(vbq) + kbx;
  int v[kVdrQ8_0];
  int u[kVdrQ8_0];
#pragma unroll
  for (int i = 0; i < kVdrQ8_0; ++i) {
    v[i] = LoadWeightB2(bq8_0->qs, iqs + i);
    u[i] = reinterpret_cast<const int*>(bq8_1->qs)[iqs + i];
  }
  int sumi = 0;
#pragma unroll
  for (int i = 0; i < kVdrQ8_0; ++i) {
    sumi = Dp4a(v[i], u[i], sumi);
  }
  const float d8_0 = __half2float(bq8_0->d);
  const float d8_1 = __low2float(bq8_1->ds);
  return d8_0 * d8_1 * static_cast<float>(sumi);
}

__launch_bounds__(kQuantBlockSize, 1) __global__
    void QuantizeQ8_1Rows(const float* __restrict__ x,
                          BlockQ8_1* __restrict__ y, int ne00, int ne0,
                          int n_rows) {
  const int i0 = blockDim.x * blockIdx.x + threadIdx.x;
  const int row = blockIdx.y;
  if (i0 >= ne0 || row >= n_rows)
    return;
  const int i_cont = row * ne0 + i0;
  const int ib = i_cont / kQK8_1;
  const int iqs = i_cont % kQK8_1;
  const float xi = i0 < ne00 ? x[row * ne00 + i0] : 0.0f;
  const float amax = WarpReduceMax<kQK8_1>(fabsf(xi));
  const float d = amax / 127.0f;
  const auto q =
      amax == 0.0f ? std::int8_t{0} : static_cast<std::int8_t>(roundf(xi / d));
  const int sumq = WarpReduceSumInt<kQK8_1>(static_cast<int>(q));
  y[ib].qs[iqs] = q;
  if (iqs == 0) {
    y[ib].ds = make_half2(d, d * sumq);
  }
}

template<int c_rows_per_block, bool gated>
__launch_bounds__(kMaxBatch*(gated ? 64 : 32), 1) __global__
    void MulMatVecQ8Moe(const void* __restrict__ weights,
                        const BlockQ8_1* __restrict__ vy,
                        const std::int32_t* __restrict__ ids,
                        float* __restrict__ dst, std::uint32_t ncols_x,
                        std::uint32_t nrows_x, std::uint32_t stride_row_x,
                        std::uint32_t stride_col_y,
                        std::uint32_t stride_col_dst,
                        std::uint32_t stride_channel_x,
                        std::uint32_t stride_channel_dst,
                        std::uint32_t ncols_dst, std::uint32_t ids_stride,
                        const void* __restrict__ up_weights = nullptr) {
  constexpr int kBlocksPerIter = kVdrQ8_0 * 32 / kQI8_0;
  const bool is_up = gated && threadIdx.y != 0;
  const std::uint32_t token_idx =
      gated ? 0u : blockIdx.z * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * static_cast<int>(blockIdx.x);
  const int blocks_per_row_x = static_cast<int>(ncols_x / kQK8_0);
  const std::uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst)
    return;

  const std::int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  const std::uint32_t channel_x =
      invalid_id ? 0u : static_cast<std::uint32_t>(id_raw);
  const BlockQ8_1* y = vy + token_idx * stride_col_y;

  std::uint32_t row_offsets[c_rows_per_block];
#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    const std::uint32_t row =
        min(static_cast<std::uint32_t>(row0 + i), nrows_x - 1u);
    row_offsets[i] = channel_x * stride_channel_x + row * stride_row_x;
  }

  float tmp[c_rows_per_block] = {0.0f};
  for (int kbx = static_cast<int>(threadIdx.x) / (kQI8_0 / kVdrQ8_0);
       !invalid_id && kbx < blocks_per_row_x; kbx += kBlocksPerIter) {
    const int kqs =
        kVdrQ8_0 * (static_cast<int>(threadIdx.x) % (kQI8_0 / kVdrQ8_0));
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
      tmp[i] += VecDotQ8_0Q8_1(vx, y + kbx,
                               static_cast<int>(row_offsets[i]) + kbx, kqs);
    }
  }

#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    tmp[i] = WarpReduceSum<32>(tmp[i]);
  }

  if constexpr (gated) {
    __shared__ float values[2][c_rows_per_block];
    if (threadIdx.x < c_rows_per_block) {
      const float value = tmp[threadIdx.x];
      values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
    }
    __syncthreads();
    if (!is_up && threadIdx.x < c_rows_per_block &&
        static_cast<std::uint32_t>(row0 + threadIdx.x) < nrows_x) {
      const float g = values[0][threadIdx.x];
      const float u = values[1][threadIdx.x];
      dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
          (g * (1.0f / (1.0f + __expf(-g)))) * u;
    }
  } else if (threadIdx.x < c_rows_per_block &&
             static_cast<std::uint32_t>(row0 + threadIdx.x) < nrows_x) {
    const float value = tmp[threadIdx.x];
    dst[token_idx * stride_col_dst + channel_dst * stride_channel_dst + row0 +
        threadIdx.x] = isfinite(value) ? value : 0.0f;
  }
}

__global__ void GroupMoeSlots(const std::int32_t* __restrict__ ids,
                              std::int32_t* __restrict__ groups, int tokens,
                              int experts_used) {
  const int anchors = tokens * experts_used;
  __shared__ std::int32_t routed[kMoeGroupAnchors];
  const int anchor = static_cast<int>(threadIdx.x);
  if (anchor < anchors)
    routed[anchor] = ids[anchor];
  __syncthreads();
  if (anchor >= anchors)
    return;
  std::int32_t* group = groups + anchor * (tokens + 1);
  group[0] = -1;
  const std::int32_t expert = routed[anchor];
  if (expert < 0) {
    group[0] = -2;
    return;
  }
  bool leader = true;
#pragma unroll 8
  for (int i = 0; i < anchor; ++i)
    leader &= routed[i] != expert;
  if (!leader)
    return;
  group[0] = expert;
  for (int t = 0; t < tokens; ++t) {
    std::uint32_t slots = 0;
    for (int j = 0; j < experts_used; ++j) {
      if (routed[t * experts_used + j] == expert)
        slots |= std::uint32_t{1} << j;
    }
    group[t + 1] = static_cast<std::int32_t>(slots);
  }
}

template<int tokens>
__launch_bounds__(64, 1) __global__
    void MulMatVecQ8MoeGrouped(const void* __restrict__ gate,
                               const void* __restrict__ up,
                               const BlockQ8_1* __restrict__ input,
                               const std::int32_t* __restrict__ groups,
                               float* __restrict__ output, int k, int rows,
                               int experts_used, int input_stride) {
  constexpr int kBlocksPerIter = kVdrQ8_0 * 32 / kQI8_0;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = static_cast<int>(blockIdx.x) * 2;
  const int anchor = static_cast<int>(blockIdx.y);
  const std::int32_t* group = groups + anchor * (tokens + 1);
  const int expert = group[0];
  if (expert < 0) {
    if (expert == -2 && tid < 2 && row0 + tid < rows)
      output[anchor * rows + row0 + tid] = 0.0f;
    return;
  }
  const void* weights = is_up ? up : gate;
  const int blocks_per_row = k / kQK8_0;
  std::uint32_t slots[tokens];
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    slots[t] = static_cast<std::uint32_t>(group[t + 1]);

  float sum[tokens][2] = {};
  for (int kb = lane / (kQI8_0 / kVdrQ8_0); kb < blocks_per_row;
       kb += kBlocksPerIter) {
    const int kqs = kVdrQ8_0 * (lane % (kQI8_0 / kVdrQ8_0));
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (slots[t] == 0)
        continue;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        sum[t][r] += VecDotQ8_0Q8_1(
            weights, input + t * input_stride + kb,
            (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
            kqs);
      }
    }
  }

  __shared__ float values[tokens][2][2];
#pragma unroll
  for (int t = 0; t < tokens; ++t) {
    if (slots[t] == 0)
      continue;
#pragma unroll
    for (int r = 0; r < 2; ++r)
      sum[t][r] = WarpReduceSum<32>(sum[t][r]);
    if (lane < 2)
      values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (slots[t] == 0)
        continue;
      const float g = values[t][0][lane];
      const float u = values[t][1][lane];
      std::uint32_t bits = slots[t];
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[(t * experts_used + slot) * rows + row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
}

template<int tokens = 2>
void LaunchMoeGrouped(const void* gate, const void* up, const BlockQ8_1* input,
                      const std::int32_t* groups, float* output, int k,
                      int rows, int n_tokens, int experts_used,
                      int input_stride, hipStream_t stream) {
  if (n_tokens == tokens) {
    const int anchors = tokens * experts_used;
    const dim3 grid((rows + 1) / 2, anchors);
    MulMatVecQ8MoeGrouped<tokens><<<grid, 64, 0, stream>>>(
        gate, up, input, groups, output, k, rows, experts_used, input_stride);
  } else if constexpr (tokens < kMaxBatch) {
    LaunchMoeGrouped<tokens + 1>(gate, up, input, groups, output, k, rows,
                                 n_tokens, experts_used, input_stride, stream);
  }
}

}  // namespace

std::size_t HalowireMoeQ8ScratchBytes(int max_tokens, int hidden_size,
                                      int expert_ff, int experts_used) {
  const int tokens = std::min(std::max(max_tokens, 1), kMaxBatch);
  const int slots = tokens * experts_used;
  const std::size_t x_pad =
      PadUp(static_cast<std::size_t>(hidden_size), kMatrixRowPadding);
  const std::size_t x_q8_bytes = PadUp(
      static_cast<std::size_t>(tokens) * (x_pad / kQK8_1) * sizeof(BlockQ8_1),
      256);
  const std::size_t groups_bytes =
      PadUp(static_cast<std::size_t>(slots) *
                static_cast<std::size_t>(tokens + 1) * sizeof(std::int32_t),
            256);
  const std::size_t d_pad =
      PadUp(static_cast<std::size_t>(expert_ff), kMatrixRowPadding);
  const std::size_t down_q8_bytes = PadUp(
      static_cast<std::size_t>(slots) * (d_pad / kQK8_1) * sizeof(BlockQ8_1),
      256);
  return std::max(x_q8_bytes + groups_bytes, down_q8_bytes);
}

bool HalowireMoeQ8DecodeRouted(const void* gate_w, const void* up_w,
                               const void* down_w, const float* x,
                               const std::int32_t* ids, float* gate_buf,
                               float* down_buf, void* scratch,
                               std::size_t scratch_bytes, int hidden_size,
                               int expert_ff, int n_tokens, int experts_used,
                               hipStream_t stream) {
  if (!gate_w || !up_w || !down_w || !x || !ids || !gate_buf || !down_buf ||
      !scratch) {
    return false;
  }
  if (n_tokens <= 0 || n_tokens > kMaxBatch || experts_used <= 0 ||
      experts_used > 32) {
    return false;
  }
  if (hidden_size % kQK8_0 != 0 || expert_ff % kQK8_0 != 0) {
    return false;
  }
  const int slots = n_tokens * experts_used;
  if (slots > kMoeGroupAnchors) {
    return false;
  }
  if (scratch_bytes < HalowireMoeQ8ScratchBytes(n_tokens, hidden_size,
                                                expert_ff, experts_used)) {
    return false;
  }

  auto* base = static_cast<char*>(scratch);
  const int x_pad = static_cast<int>(
      PadUp(static_cast<std::size_t>(hidden_size), kMatrixRowPadding));
  const int x_stride = x_pad / kQK8_1;
  const std::size_t x_q8_bytes =
      PadUp(static_cast<std::size_t>(n_tokens) *
                static_cast<std::size_t>(x_stride) * sizeof(BlockQ8_1),
            256);
  auto* x_q8 = reinterpret_cast<BlockQ8_1*>(base);
  auto* groups = reinterpret_cast<std::int32_t*>(base + x_q8_bytes);

  QuantizeQ8_1Rows<<<dim3((x_pad + kQuantBlockSize - 1) / kQuantBlockSize,
                          n_tokens),
                     kQuantBlockSize, 0, stream>>>(x, x_q8, hidden_size, x_pad,
                                                   n_tokens);

  if (n_tokens == 1) {
    const int rs = hidden_size / kQK8_0;
    const dim3 grid((expert_ff + 1) / 2, experts_used);
    const dim3 block(32, 2);
    MulMatVecQ8Moe<2, true><<<grid, block, 0, stream>>>(
        gate_w, x_q8, ids, gate_buf, hidden_size, expert_ff, rs, x_stride,
        expert_ff * experts_used, expert_ff * rs, expert_ff, 1, experts_used,
        up_w);
  } else {
    GroupMoeSlots<<<1, ((slots + 31) / 32) * 32, 0, stream>>>(
        ids, groups, n_tokens, experts_used);
    LaunchMoeGrouped(gate_w, up_w, x_q8, groups, gate_buf, hidden_size,
                     expert_ff, n_tokens, experts_used, x_stride, stream);
  }

  const int d_pad = static_cast<int>(
      PadUp(static_cast<std::size_t>(expert_ff), kMatrixRowPadding));
  const int d_stride = d_pad / kQK8_1;
  auto* down_q8 = reinterpret_cast<BlockQ8_1*>(base);
  QuantizeQ8_1Rows<<<dim3((d_pad + kQuantBlockSize - 1) / kQuantBlockSize,
                          slots),
                     kQuantBlockSize, 0, stream>>>(gate_buf, down_q8, expert_ff,
                                                   d_pad, slots);

  const int block_tokens = std::min(slots, kMaxBatch);
  const int down_rs = expert_ff / kQK8_0;
  MulMatVecQ8Moe<2, false><<<dim3((hidden_size + 1) / 2, 1,
                                  (slots + block_tokens - 1) / block_tokens),
                             dim3(32, block_tokens), 0, stream>>>(
      down_w, down_q8, ids, down_buf, expert_ff, hidden_size, down_rs, d_stride,
      hidden_size, hidden_size * down_rs, hidden_size, slots, 1);

  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
