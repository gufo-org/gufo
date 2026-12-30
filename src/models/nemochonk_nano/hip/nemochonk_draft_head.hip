#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_load_once.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_sign_keep.hpp"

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
    const float* __restrict__ spread, std::uint32_t* __restrict__ bits,
    float* __restrict__ scale) {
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
      a += fabsf(v) / spread[w * 32 + i];
    }
    const auto rest = static_cast<std::size_t>(kSignLeadWords) * n;
    bits[w < kSignLeadWords
             ? static_cast<std::size_t>(w) * n + slot
             : rest + static_cast<std::size_t>(slot) * kSignRestWords + w -
                   kSignLeadWords] = word;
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
/// in group order, kept in registers: the lead's groups of every row, the
/// rest's of the rows SignThreshold keeps.
/// kPair (n even): thread t of a chunk takes its rows 2t and 2t + 1, one
/// 8-byte load a word (else rows t and t + 1024). The picks are the same: the
/// chunk's largest by (value, lowest row), wherever its rows sit.
template<bool kPair>
__global__ __launch_bounds__(kSignThreads, 1) void SignScoresChunkTopKernel(
    const std::uint32_t* __restrict__ bits, const float* __restrict__ scale,
    const std::int32_t* __restrict__ dims, const float* __restrict__ spread,
    int n, const float* __restrict__ x, int k, std::int32_t* __restrict__ ids) {
  __shared__ float lut[kSignGroups * 16];
  // Each wave's best kept rows in order (see below).
  constexpr int kListed = 4;
  __shared__ float s_v[kListed][kWave];
  __shared__ int s_i[kListed][kWave];
  __shared__ int s_used[kWave];
  __shared__ int s_taken;
  __shared__ float s_sums[2][kSignChunk / 64];
  for (int e = threadIdx.x; e < kSignGroups * 16; e += kSignThreads) {
    const int g = e / 16, v = e % 16;
    const int4 c = reinterpret_cast<const int4*>(dims)[g];
    lut[e] = SignEntry(x, c, reinterpret_cast<const float4*>(spread)[g], v);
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
    for (int w = 0; w < kSignLeadWords; ++w) {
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
    const float scale0 = valid0 ? scale[r0] : 0.0f;
    const float scale1 = valid1 ? scale[r1] : 0.0f;
    float v0 = scale0 * acc0, v1 = scale1 * acc1;
    const float least = SignThreshold(v0, v1, s_sums);
    const bool keep0 = valid0 && v0 >= least, keep1 = valid1 && v1 >= least;
    // The thread's kept row, then its second one where both are.
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      if (!(pass == 0 ? keep0 || keep1 : keep0 && keep1))
        break;
      const bool first = pass == 0 && keep0;
      const uint4* p = reinterpret_cast<const uint4*>(
          bits + static_cast<std::size_t>(kSignLeadWords) * n +
          static_cast<std::size_t>(first ? r0 : r1) * kSignRestWords);
      uint4 q[kSignRestWords / 4];
#pragma unroll
      for (int i = 0; i < kSignRestWords / 4; ++i)
        q[i] = LoadOnce(p + i);
      const float* l = lut + kSignLeadWords * 8 * 16;
      float acc = first ? acc0 : acc1;
#pragma unroll
      for (int i = 0; i < kSignRestWords / 4; ++i) {
        const std::uint32_t word[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
#pragma unroll
        for (int j = 0; j < 32; ++j)
          acc += l[(i * 32 + j) * 16 + ((word[j / 8] >> (4 * (j % 8))) & 15u)];
      }
      (first ? acc0 : acc1) = acc;
    }
    v0 = keep0 ? scale0 * acc0 : -INFINITY;
    v1 = keep1 ? scale1 * acc1 : -INFINITY;
    if (v0 != v0)
      v0 = -INFINITY;
    if (v1 != v1)
      v1 = -INFINITY;
    // Every wave lists its best kListed rows, then wave 0 merges the lists: k
    // times the largest head by (value, lowest row). Two barriers in all, not
    // two a pick. When a list runs dry before that (rare), its rest may hold
    // the next pick: the waves take back what was not picked and list again.
    const auto best = [](float& v, int& i) __attribute__((always_inline)) {
#pragma unroll
      for (int off = kWave / 2; off > 0; off /= 2) {
        const float ov = __shfl_xor(v, off, kWave);
        const int oi = __shfl_xor(i, off, kWave);
        if (ov > v || (ov == v && oi < i)) {
          v = ov;
          i = oi;
        }
      }
    };
    for (int taken = 0;;) {
#pragma unroll 1
      for (int j = 0; j < kListed; ++j) {
        float bv = v0;
        int bi = r0;
        if (v1 > bv) {
          bv = v1;
          bi = r1;
        }
        best(bv, bi);
        if (lane == 0) {
          s_v[j][wave] = bv;
          s_i[j][wave] = bi;
        }
        if (r0 == bi)
          v0 = -INFINITY;
        if (r1 == bi)
          v1 = -INFINITY;
      }
      __syncthreads();
      if (wave == 0) {  // lane w holds the head of wave w's list
        int used = 0;
        float hv = s_v[0][lane];
        int hi = s_i[0][lane];
        for (bool dry = false; taken < k && !dry; ++taken) {
          float bv = hv;
          int bi = hi;
          best(bv, bi);
          if (lane == 0)
            ids[chunk * k + taken] = SignRow(bi < n ? bi : base, n);
          if (hi == bi && ++used < kListed) {
            hv = s_v[used][lane];
            hi = s_i[used][lane];
          }
          dry = __ballot(used == kListed) != 0;
        }
        s_used[lane] = used;
        if (lane == 0)
          s_taken = taken;
      }
      __syncthreads();
      taken = s_taken;
      if (taken >= k)
        break;
      for (int j = s_used[wave]; j < kListed; ++j) {
        const float v = s_v[j][wave];
        const int i = s_i[j][wave];
        if (v > -INFINITY && i == r0)
          v0 = v;
        if (v > -INFINITY && i == r1)
          v1 = v;
      }
      __syncthreads();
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
      const int4 v = LoadOnce(q + h);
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

void BuildSignMatrix(hipStream_t s, const Q8Matrix& src,
                     const std::int32_t* dims, const float* spread,
                     std::uint32_t* bits, float* scale) {
  BuildSignKernel<<<Blocks(src.n, 256 / kWave), 256, 0, s>>>(
      src.qs, src.d, src.n, src.k, src.ldq, dims, spread, bits, scale);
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
        w.bits, w.scale, w.dims, w.spread, w.n, x, k, ids);
  else
    SignScoresChunkTopKernel<false><<<grid, kSignThreads, 0, s>>>(
        w.bits, w.scale, w.dims, w.spread, w.n, x, k, ids);
}

void GatherGemvQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* rows,
                  int m, const float* x, float* y) {
  if (m > 0)
    GatherGemvQ8Kernel<<<Blocks(m, 256 / kWave), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, 0, y);
}

void GatherGemvQ8Lanes(hipStream_t s, const Q8Matrix& w,
                       const std::int32_t* rows, int m, const float* x,
                       int ldx, int lanes, float* y) {
  if (m > 0 && lanes > 0)
    GatherGemvQ8Kernel<<<dim3(Blocks(m, 256 / kWave), lanes), 256, 0, s>>>(
        w.qs, w.d, w.k, w.ldq, rows, m, x, ldx, y);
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
