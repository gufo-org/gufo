#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_load_once.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;

__device__ inline float WaveSum(float v) {
#pragma unroll
  for (int off = kWave / 2; off > 0; off /= 2)
    v += __shfl_xor(v, off, kWave);
  return v;
}

/// One thread per column.
__global__ __launch_bounds__(256) void ColumnEnergyKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, float* __restrict__ energy, float* __restrict__ sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= k)
    return;
  float e = 0.0f, m = 0.0f;
  for (int row = 0; row < n; row += 16) {
    const float v =
        static_cast<float>(qs[static_cast<std::size_t>(row) * ldq + i]) *
        __half2float(d[static_cast<std::size_t>(row) * (k / 32) + i / 32]);
    e = fmaf(v, v, e);
    m += v;
  }
  energy[i] = e;
  if (sum != nullptr)
    sum[i] = m;
}

/// One wave per gathered row; blockIdx.y picks the lane (its rows, x and y).
__global__ __launch_bounds__(256) void GatherGemvQ8Kernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int k,
    int ldq, const std::int32_t* __restrict__ rows, int m,
    const float* __restrict__ x, int ldx, float* __restrict__ y) {
  const int lane = threadIdx.x % kWave;
  const int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (j >= m)
    return;
  rows += static_cast<std::size_t>(blockIdx.y) * m;
  x += static_cast<std::size_t>(blockIdx.y) * ldx;
  y += static_cast<std::size_t>(blockIdx.y) * m;
  const int row = rows[j];
  const int blocks = k / 32;
  float acc = 0.0f;
  for (int b = lane; b < blocks; b += kWave) {
    const int4* q = reinterpret_cast<const int4*>(
        qs + static_cast<std::size_t>(row) * ldq + b * 32);
    const float dv =
        __half2float(d[static_cast<std::size_t>(row) * blocks + b]);
    const float4* xp = reinterpret_cast<const float4*>(x + b * 32);
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int4 v = LoadOnce(q + h);
      const int words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const float4 xv = xp[h * 4 + wi];
        const int word = words[wi];
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word)), xv.x, s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 8)), xv.y,
                 s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 16)), xv.z,
                 s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 24)), xv.w,
                 s);
      }
    }
    acc = fmaf(dv, s, acc);
  }
  acc = WaveSum(acc);
  if (lane == 0)
    y[j] = acc;
}

constexpr int kPickThreads = 1024;

/// One block a lane: the argmax (lowest index on ties) and its softmax
/// probability.
__global__ __launch_bounds__(kPickThreads) void ShortlistPickKernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids,
    int m, std::int32_t* __restrict__ token, float* __restrict__ prob) {
  logits += static_cast<std::size_t>(blockIdx.x) * m;
  ids += static_cast<std::size_t>(blockIdx.x) * m;
  token += blockIdx.x;
  prob += blockIdx.x;
  __shared__ float s_v[kPickThreads / kWave];
  __shared__ int s_i[kPickThreads / kWave];
  __shared__ float s_sum[kPickThreads / kWave];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < m; i += kPickThreads) {
    const float v = logits[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int off = kWave / 2; off > 0; off /= 2) {
    const float ov = __shfl_xor(bv, off, kWave);
    const int oi = __shfl_xor(bi, off, kWave);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_v[wave] = bv;
    s_i[wave] = bi;
  }
  __syncthreads();
  bv = s_v[0];
  bi = s_i[0];
  for (int w = 1; w < kPickThreads / kWave; ++w)
    if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
      bv = s_v[w];
      bi = s_i[w];
    }
  float sum = 0.0f;
  for (int i = threadIdx.x; i < m; i += kPickThreads)
    sum += expf(logits[i] - bv);
  sum = WaveSum(sum);
  if (lane == 0)
    s_sum[wave] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kPickThreads / kWave; ++w)
      total += s_sum[w];
    *token = bi < m ? ids[bi] : -1;
    *prob = 1.0f / total;
  }
}

__global__ void MapIdsKernel(const std::int32_t* __restrict__ table,
                             std::int32_t* __restrict__ idx, int k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k)
    idx[i] = table[idx[i]];
}

unsigned Blocks(std::size_t n, unsigned per) {
  return static_cast<unsigned>((n + per - 1) / per);
}

}  // namespace

void ColumnEnergy(hipStream_t s, const Q8Matrix& src, float* energy,
                  float* sum) {
  ColumnEnergyKernel<<<Blocks(src.k, 256), 256, 0, s>>>(
      src.qs, src.d, src.n, src.k, src.ldq, energy, sum);
}

void GatherGemvQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y) {
  if (m > 0)
    GatherGemvQ8Kernel<<<Blocks(m, 256 / kWave), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, 0, y);
}

void GatherGemvQ8Lanes(hipStream_t s, const Q8Matrix& w,
                       const std::int32_t* rows, int m, const float* x, int ldx,
                       int lanes, float* y) {
  if (m > 0 && lanes > 0)
    GatherGemvQ8Kernel<<<dim3(Blocks(m, 256 / kWave), lanes), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, ldx, y);
}

void ShortlistPick(hipStream_t s, const float* logits, const std::int32_t* ids,
                   int m, std::int32_t* token, float* prob) {
  ShortlistPickKernel<<<1, kPickThreads, 0, s>>>(logits, ids, m, token, prob);
}

void ShortlistPickLanes(hipStream_t s, const float* logits,
                        const std::int32_t* ids, int m, int lanes,
                        std::int32_t* token, float* prob) {
  if (lanes > 0)
    ShortlistPickKernel<<<lanes, kPickThreads, 0, s>>>(logits, ids, m, token,
                                                       prob);
}

void MapIds(hipStream_t s, const std::int32_t* table, std::int32_t* idx,
            int k) {
  if (k > 0)
    MapIdsKernel<<<Blocks(k, 64), 64, 0, s>>>(table, idx, k);
}

}  // namespace gufo::models::nemochonk::hipk
