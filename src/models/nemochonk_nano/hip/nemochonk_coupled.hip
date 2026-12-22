#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_coupled.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;
/// ArgmaxFastKernel's split: 128 blocks a row of 262,144 values, 8 values a
/// thread; the row's last block combines the parts.
constexpr int kN = 262144, kBlocks = 128, kThreads = 256;
constexpr int kSpan = kN / kBlocks;  // 2,048

__device__ inline unsigned Signal(unsigned* word) {
  return __hip_atomic_fetch_add(word, 1u, __ATOMIC_ACQ_REL,
                                __HIP_MEMORY_SCOPE_AGENT);
}

/// (score, id) pairs are totally ordered (larger score, then lower id), so
/// no result depends on the combining order.
__device__ inline void Pick(float& bv, int& bi, float ov, int oi) {
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}

__device__ inline void PickWave(float& bv, int& bi) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    Pick(bv, bi, __shfl_xor(bv, o, kWave), __shfl_xor(bi, o, kWave));
}

__device__ inline float MaxWave(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, kWave));
  return v;
}

/// A block's eight waves to thread 0 (max).
__device__ inline float MaxBlock(float v, float* red) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  v = MaxWave(v);
  __syncthreads();
  if (lane == 0)
    red[wave] = v;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < kThreads / kWave; ++w)
      v = fmaxf(v, red[w]);
  return v;
}

__device__ inline void PickBlock(float& bv, int& bi, float* sv, int* si) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  PickWave(bv, bi);
  __syncthreads();
  if (lane == 0) {
    sv[wave] = bv;
    si[wave] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < kThreads / kWave; ++w)
      Pick(bv, bi, sv[w], si[w]);
}

/// The thread's eight values: [i0, i0 + 4) and [i0 + 1024, i0 + 1028), -inf
/// at or past n (NaN stays NaN: never a maximum, never in S).
__device__ inline void Load(const float* row, int i0, int n, float (&v)[8]) {
  const float4* r = reinterpret_cast<const float4*>(row + i0);
  const float4 a = r[0], b = r[256];
  v[0] = a.x;
  v[1] = a.y;
  v[2] = a.z;
  v[3] = a.w;
  v[4] = b.x;
  v[5] = b.y;
  v[6] = b.z;
  v[7] = b.w;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (i0 + (j & 3) + (j >> 2) * 1024 >= n)
      v[j] = -INFINITY;
}

}  // namespace

struct CoupledScratch {
  float part_v[kCoupledMaxRows][kBlocks];
  int part_i[kCoupledMaxRows][kBlocks];
  float row_max[kCoupledMaxRows];
  unsigned done_max[kCoupledMaxRows];
  unsigned done_pick[kCoupledMaxRows];
  unsigned near_n[kCoupledMaxRows];
};

std::size_t CoupledScratchBytes() {
  return sizeof(CoupledScratch);
}

namespace {

__global__ __launch_bounds__(kThreads) void CoupledMaxKernel(
    const float* __restrict__ x, int ld, int n, CoupledScratch* sc) {
  __shared__ float red[kThreads / kWave];
  __shared__ bool last;
  const int row = blockIdx.y, part = blockIdx.x;
  const int i0 = part * kSpan + 4 * threadIdx.x;
  float v[8];
  Load(x + static_cast<std::size_t>(row) * ld, i0, n, v);
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    m = fmaxf(m, v[j]);
  m = MaxBlock(m, red);
  if (threadIdx.x == 0) {
    sc->part_v[row][part] = m;
    last = Signal(&sc->done_max[row]) == kBlocks - 1;
  }
  __syncthreads();
  if (!last)
    return;
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  m = threadIdx.x < kBlocks
          ? __hip_atomic_load(&sc->part_v[row][threadIdx.x], __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_AGENT)
          : -INFINITY;
  m = MaxBlock(m, red);
  if (threadIdx.x == 0) {
    sc->row_max[row] = m;
    sc->done_max[row] = 0;
  }
}

__global__ __launch_bounds__(kThreads) void CoupledPickKernel(
    const float* __restrict__ x, int ld, int n, CoupledRows pos,
    CoupledKey key, float inv_t, float delta, CoupledScratch* sc,
    std::int32_t* __restrict__ ids, float* __restrict__ values) {
  __shared__ float sv[kThreads / kWave];
  __shared__ int si[kThreads / kWave];
  __shared__ bool last;
  const int row = blockIdx.y, part = blockIdx.x;
  const int i0 = part * kSpan + 4 * threadIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * ld;
  float v[8];
  Load(xr, i0, n, v);
  const float m = sc->row_max[row];
  const std::uint32_t p = pos.pos[row];
  float bv = -INFINITY;
  int bi = 0x7FFFFFFF;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    // NaN for a non-finite maximum; -inf for an unscreened row.
    const float d = v[j] - m;
    if (d >= delta && d > -INFINITY) {
      const int id = i0 + (j & 3) + (j >> 2) * 1024;
      Pick(bv, bi, d * inv_t + CoupledGumbel(key, p, static_cast<std::uint32_t>(id)),
           id);
    }
  }
  PickBlock(bv, bi, sv, si);
  if (threadIdx.x == 0) {
    sc->part_v[row][part] = bv;
    sc->part_i[row][part] = bi;
    last = Signal(&sc->done_pick[row]) == kBlocks - 1;
  }
  __syncthreads();
  if (!last)
    return;
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  bv = -INFINITY;
  bi = 0x7FFFFFFF;
  if (threadIdx.x < kBlocks) {
    bv = __hip_atomic_load(&sc->part_v[row][threadIdx.x], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
    bi = __hip_atomic_load(&sc->part_i[row][threadIdx.x], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
  PickBlock(bv, bi, sv, si);
  if (threadIdx.x == 0) {
    const bool none = bi == 0x7FFFFFFF;
    ids[row] = none ? -1 : bi;
    values[row] = none ? NAN : xr[bi];
    sc->done_pick[row] = 0;
  }
}

/// Appends each value within `window` of its row's maximum (row_max,
/// CoupledMaxKernel's) to the row's list; the row's last block publishes the
/// count and resets the counters.
__global__ __launch_bounds__(kThreads) void CollectNearKernel(
    const float* __restrict__ x, int ld, int n, float window,
    CoupledScratch* sc, NearRow* __restrict__ out) {
  const int row = blockIdx.y, part = blockIdx.x;
  const int i0 = part * kSpan + 4 * threadIdx.x;
  float v[8];
  Load(x + static_cast<std::size_t>(row) * ld, i0, n, v);
  const float m = sc->row_max[row];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d = v[j] - m;
    if (d >= window && d > -INFINITY) {
      const unsigned at = __hip_atomic_fetch_add(
          &sc->near_n[row], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (at < static_cast<unsigned>(kNearCap)) {
        out[row].ids[at] = i0 + (j & 3) + (j >> 2) * 1024;
        out[row].values[at] = v[j];
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && Signal(&sc->done_pick[row]) == kBlocks - 1) {
    out[row].max = m;
    out[row].count = static_cast<std::int32_t>(__hip_atomic_load(
        &sc->near_n[row], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    sc->near_n[row] = 0;
    sc->done_pick[row] = 0;
  }
}

bool InShape(const float* x, int ld, int n, int rows,
             const CoupledScratch* scratch) {
  return rows >= 1 && rows <= kCoupledMaxRows && n >= 1 && n <= kN &&
         ld >= kN && ld % 4 == 0 &&
         reinterpret_cast<std::uintptr_t>(x) % 16 == 0 && scratch != nullptr;
}

}  // namespace

bool CollectNear(hipStream_t s, const float* x, int ld, int n, int rows,
                 float window, CoupledScratch* scratch, NearRow* out) {
  if (!InShape(x, ld, n, rows, scratch))
    return false;
  CoupledMaxKernel<<<dim3(kBlocks, rows), kThreads, 0, s>>>(x, ld, n, scratch);
  CollectNearKernel<<<dim3(kBlocks, rows), kThreads, 0, s>>>(
      x, ld, n, window, scratch, out);
  return true;
}

bool CoupledArgmax(hipStream_t s, const float* x, int ld, int n, int rows,
                   const CoupledRows& pos, CoupledKey key, float inv_t,
                   float delta, CoupledScratch* scratch, std::int32_t* ids,
                   float* values) {
  if (!InShape(x, ld, n, rows, scratch))
    return false;
  CoupledMaxKernel<<<dim3(kBlocks, rows), kThreads, 0, s>>>(x, ld, n, scratch);
  CoupledPickKernel<<<dim3(kBlocks, rows), kThreads, 0, s>>>(
      x, ld, n, pos, key, inv_t, delta, scratch, ids, values);
  return true;
}

}  // namespace gufo::models::nemochonk::hipk
