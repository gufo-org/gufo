#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_q6k.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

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

/// One wave per slot: lane l takes the row's words l, l + 32, ...
__global__ __launch_bounds__(256) void BuildSignKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, int ldq, const std::int32_t* __restrict__ dims,
    std::uint32_t* __restrict__ bits, float* __restrict__ scale) {
  const int lane = threadIdx.x % kWave;
  const int slot = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (slot >= n)
    return;
  const int row = SignRow(slot, n);
  const std::int8_t* q = qs + static_cast<std::size_t>(row) * ldq;
  const __half* dr = d + static_cast<std::size_t>(row) * (k / 32);
  float sum = 0.0f;
  for (int w = lane; w < kSignDims / 32; w += kWave) {
    std::uint32_t word = 0;
    float a = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int c = dims[w * 32 + i];
      const float v = static_cast<float>(q[c]) * __half2float(dr[c / 32]);
      word |= (v >= 0.0f ? 1u : 0u) << i;
      a += fabsf(v);
    }
    bits[static_cast<std::size_t>(w) * n + slot] = word;
    sum += a;
  }
  sum = WaveSum(sum);
  if (lane == 0)
    scale[slot] = sum / static_cast<float>(kSignDims);
}

/// One thread per column (Q6_K).
__global__ __launch_bounds__(256) void ColumnEnergyQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d, int n,
    int k, int ld_ql, float* __restrict__ energy, float* __restrict__ sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= k)
    return;
  const int k_qh = Q6QhStride(k), k_sc = Q6ScStride(k), k_sb = k / 256;
  float e = 0.0f, m = 0.0f;
  for (int row = 0; row < n; row += 16) {
    const auto r = static_cast<std::size_t>(row);
    const float v = Q6DequantElement(ql + r * ld_ql, qh + r * k_qh,
                                     scales + r * k_sc, d + r * k_sb, i);
    e = fmaf(v, v, e);
    m += v;
  }
  energy[i] = e;
  if (sum != nullptr)
    sum[i] = m;
}

/// One wave per slot (Q6_K): lane l takes the row's words l, l + 32, ...
__global__ __launch_bounds__(256) void BuildSignQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d, int n,
    int k, int ld_ql, const std::int32_t* __restrict__ dims,
    std::uint32_t* __restrict__ bits, float* __restrict__ scale) {
  const int lane = threadIdx.x % kWave;
  const int slot = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (slot >= n)
    return;
  const int row = SignRow(slot, n);
  const auto r = static_cast<std::size_t>(row);
  const std::uint8_t* ql_r = ql + r * ld_ql;
  const std::uint8_t* qh_r = qh + r * Q6QhStride(k);
  const std::int8_t* sc_r = scales + r * Q6ScStride(k);
  const __half* d_r = d + r * (k / 256);
  float sum = 0.0f;
  for (int w = lane; w < kSignDims / 32; w += kWave) {
    std::uint32_t word = 0;
    float a = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int c = dims[w * 32 + i];
      const float v = Q6DequantElement(ql_r, qh_r, sc_r, d_r, c);
      word |= (v >= 0.0f ? 1u : 0u) << i;
      a += fabsf(v);
    }
    bits[static_cast<std::size_t>(w) * n + slot] = word;
    sum += a;
  }
  sum = WaveSum(sum);
  if (lane == 0)
    scale[slot] = sum / static_cast<float>(kSignDims);
}

constexpr int kSignThreads = kSignChunk / 2;
constexpr int kSignGroups = kSignDims / 4;  // 4-input groups of the table

/// Persistent sign scores and per-chunk selection (chunk size 2048). The
/// block first tabulates, for every group of 4 kept inputs, the signed sum of
/// each of the 16 sign patterns; a row is then the sum of its groups' entries
/// in group order, kept in registers.
/// kPair (n even): thread t of a chunk takes its rows 2t and 2t + 1, one
/// 8-byte load a word (else rows t and t + 1024). The picks are the same:
/// each round takes the chunk's largest (value, lowest row) wherever its
/// rows sit.
template<bool kPair>
__global__ __launch_bounds__(kSignThreads, 1) void SignScoresChunkTopKernel(
    const std::uint32_t* __restrict__ bits, const float* __restrict__ scale,
    const std::int32_t* __restrict__ dims, int n, const float* __restrict__ x,
    int k, std::int32_t* __restrict__ ids) {
  __shared__ float lut[kSignGroups * 16];
  __shared__ float s_v[kSignThreads / kWave];
  __shared__ int s_i[kSignThreads / kWave];
  __shared__ int s_pick;
  for (int e = threadIdx.x; e < kSignGroups * 16; e += kSignThreads) {
    const int g = e / 16, v = e % 16;
    const int4 c = reinterpret_cast<const int4*>(dims)[g];
    float t = (v & 1) ? x[c.x] : -x[c.x];
    t += (v & 2) ? x[c.y] : -x[c.y];
    t += (v & 4) ? x[c.z] : -x[c.z];
    t += (v & 8) ? x[c.w] : -x[c.w];
    lut[e] = t;
  }
  __syncthreads();
  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int num_chunks = (n + 2 * kSignThreads - 1) / (2 * kSignThreads);
  for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
    const int base = chunk * (2 * kSignThreads);
    const int r0 = kPair ? base + 2 * tid : base + tid;
    const int r1 = kPair ? r0 + 1 : base + kSignThreads + tid;
    const bool valid0 = r0 < n;
    const bool valid1 = r1 < n;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll 4
    for (int w = 0; w < kSignGroups / 8; ++w) {
      const std::size_t woff = static_cast<std::size_t>(w) * n;
      std::uint32_t word0, word1;
      if constexpr (kPair) {
        const uint2 p2 =
            valid1 ? *reinterpret_cast<const uint2*>(bits + woff + r0)
                   : uint2{valid0 ? bits[woff + r0] : 0u, 0u};
        word0 = p2.x;
        word1 = p2.y;
      } else {
        word0 = valid0 ? bits[woff + r0] : 0u;
        word1 = valid1 ? bits[woff + r1] : 0u;
      }
      const float* l = lut + w * 8 * 16;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc0 += l[j * 16 + ((word0 >> (4 * j)) & 15u)];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc1 += l[j * 16 + ((word1 >> (4 * j)) & 15u)];
    }
    float v0 = valid0 ? scale[r0] * acc0 : -INFINITY;
    float v1 = valid1 ? scale[r1] * acc1 : -INFINITY;
    if (v0 != v0)
      v0 = -INFINITY;
    if (v1 != v1)
      v1 = -INFINITY;
    for (int r = 0; r < k; ++r) {
      float bv = v0;
      int bi = r0;
      if (v1 > bv || (v1 == bv && r1 < bi)) {
        bv = v1;
        bi = r1;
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
      if (wave == 0) {
        bv = s_v[lane];
        bi = s_i[lane];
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
          const int pick = bi < n ? bi : base;
          ids[chunk * k + r] = SignRow(pick, n);
          s_pick = pick;
        }
      }
      __syncthreads();
      const int pick = s_pick;
      if (r0 == pick)
        v0 = -INFINITY;
      if (r1 == pick)
        v1 = -INFINITY;
    }
  }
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
    const float dv = __half2float(d[static_cast<std::size_t>(row) * blocks + b]);
    const float4* xp = reinterpret_cast<const float4*>(x + b * 32);
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int4 v = q[h];
      const int words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const float4 xv = xp[h * 4 + wi];
        const int word = words[wi];
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word)), xv.x, s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 8)), xv.y,
                 s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 16)),
                 xv.z, s);
        s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 24)),
                 xv.w, s);
      }
    }
    acc = fmaf(dv, s, acc);
  }
  acc = WaveSum(acc);
  if (lane == 0)
    y[j] = acc;
}

/// One wave per gathered Q6_K row; blockIdx.y picks the lane.
__global__ __launch_bounds__(256) void GatherGemvQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d, int k,
    int ld_ql, const std::int32_t* __restrict__ rows, int m,
    const float* __restrict__ x, int ldx, float* __restrict__ y) {
  const int lane = threadIdx.x % kWave;
  const int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave;
  if (j >= m)
    return;
  rows += static_cast<std::size_t>(blockIdx.y) * m;
  x += static_cast<std::size_t>(blockIdx.y) * ldx;
  y += static_cast<std::size_t>(blockIdx.y) * m;
  const auto row = static_cast<std::size_t>(rows[j]);
  const int k_qh = Q6QhStride(k), k_sc = Q6ScStride(k), k_sb = k / 256;
  const int lane_off = lane * 16;
  const int ql_lane = Q6QlOffset16(lane_off);
  const int qh_lane = Q6QhOffset16(lane_off);
  const int ql_shift = Q6QlShift(lane_off);
  const int qh_shift = Q6QhShift(lane_off);
  float acc = 0.0f;
  for (int off0 = 0; off0 < k; off0 += 512) {
    const int off = off0 + lane_off;
    if (off >= k)
      break;
    const uint4 ql4 = *reinterpret_cast<const uint4*>(
        ql + row * ld_ql + (off0 >> 1) + ql_lane);
    const uint4 qh4 = *reinterpret_cast<const uint4*>(
        qh + row * k_qh + (off0 >> 2) + qh_lane);
    const int4 q = Q6Unpack16(ql4, qh4, ql_shift, qh_shift);
    const float scv =
        __half2float(d[row * k_sb + (off >> 8)]) *
        static_cast<float>(scales[row * k_sc + (off >> 4)]);
    const float4* xp = reinterpret_cast<const float4*>(x + off);
    const int words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const float4 xv = xp[wi];
      const int word = words[wi];
      s = fmaf(static_cast<float>(static_cast<std::int8_t>(word)), xv.x, s);
      s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 8)), xv.y,
               s);
      s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 16)), xv.z,
               s);
      s = fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 24)), xv.w,
               s);
    }
    acc = fmaf(scv, s, acc);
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

void ColumnEnergy(hipStream_t s, const Q6Matrix& src, float* energy,
                  float* sum) {
  ColumnEnergyQ6Kernel<<<Blocks(src.k, 256), 256, 0, s>>>(
      src.ql, src.qh, src.scales, src.d, src.n, src.k, src.ld_ql, energy, sum);
}

void BuildSignMatrix(hipStream_t s, const Q8Matrix& src,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale) {
  BuildSignKernel<<<Blocks(src.n, 256 / kWave), 256, 0, s>>>(
      src.qs, src.d, src.n, src.k, src.ldq, dims, bits, scale);
}

void BuildSignMatrix(hipStream_t s, const Q6Matrix& src,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale) {
  BuildSignQ6Kernel<<<Blocks(src.n, 256 / kWave), 256, 0, s>>>(
      src.ql, src.qh, src.scales, src.d, src.n, src.k, src.ld_ql, dims, bits,
      scale);
}

int ChunkCount(int n) {
  return static_cast<int>(Blocks(n, 2 * kSignThreads));
}

void SignScoresChunkTop(hipStream_t s, const SignMatrix& w, const float* x,
                        int k, std::int32_t* ids) {
  if (w.n <= 0 || k <= 0)
    return;
  const unsigned chunks = Blocks(w.n, 2 * kSignThreads);
  // At most one block a WGP (40), each taking the same number of chunks: a
  // block with one chunk more than the others is the kernel's tail (128
  // chunks: 32 blocks of 4 beat 40 blocks of 3 or 4).
  constexpr unsigned kWgps = 40;
  const unsigned per = (chunks + kWgps - 1) / kWgps;
  const unsigned grid = (chunks + per - 1) / per;
  // Row pairs: 442 -> 421 us at 262,144 rows (fewer, wider loads).
  if (w.n % 2 == 0)
    SignScoresChunkTopKernel<true><<<grid, kSignThreads, 0, s>>>(
        w.bits, w.scale, w.dims, w.n, x, k, ids);
  else
    SignScoresChunkTopKernel<false><<<grid, kSignThreads, 0, s>>>(
        w.bits, w.scale, w.dims, w.n, x, k, ids);
}

void GatherGemvQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y) {
  if (m > 0)
    GatherGemvQ8Kernel<<<Blocks(m, 256 / kWave), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, 0, y);
}

void GatherGemvQ6(hipStream_t s, const Q6Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y) {
  if (m > 0)
    GatherGemvQ6Kernel<<<Blocks(m, 256 / kWave), 256, 0, s>>>(
        w.ql, w.qh, w.scales, w.d, w.k, w.ld_ql, rows, m, x, 0, y);
}

void GatherGemvQ8Lanes(hipStream_t s, const Q8Matrix& w,
                       const std::int32_t* rows, int m, const float* x,
                       int ldx, int lanes, float* y) {
  if (m > 0 && lanes > 0)
    GatherGemvQ8Kernel<<<dim3(Blocks(m, 256 / kWave), lanes), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, ldx, y);
}

void GatherGemvQ6Lanes(hipStream_t s, const Q6Matrix& w,
                       const std::int32_t* rows, int m, const float* x,
                       int ldx, int lanes, float* y) {
  if (m > 0 && lanes > 0)
    GatherGemvQ6Kernel<<<dim3(Blocks(m, 256 / kWave), lanes), 256, 0, s>>>(
        w.ql, w.qh, w.scales, w.d, w.k, w.ld_ql, rows, m, x, ldx, y);
}

void ShortlistPick(hipStream_t s, const float* logits,
                   const std::int32_t* ids, int m, std::int32_t* token,
                   float* prob) {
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
