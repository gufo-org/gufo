#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/nemochonk_nano/hip/nemochonk_mega_spec.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kPickedRows = 16;

__global__ __launch_bounds__(kPickedRows) void PickedValuesKernel(
    const float* __restrict__ x, int ld, int n,
    const std::int32_t* __restrict__ ids, int rows,
    float* __restrict__ values) {
  const int r = static_cast<int>(threadIdx.x);
  if (r >= rows)
    return;
  const int id = min(max(ids[r], 0), n - 1);
  values[r] = x[static_cast<std::size_t>(r) * ld + id];
}

constexpr int kWave = 32;
constexpr int kTopSmallK = 8;
constexpr int kTopSmallN = 2048;

/// TopRowKernel's order key: larger value, larger key; -0 and +0 share one.
__device__ __forceinline__ std::uint32_t TopKey(float v) {
  std::uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// One wave: each lane keeps the best kTopSmallK of its values as (key,
/// ~position) pairs, sorted; then k rounds pop the wave's best head. The
/// pairs order the values exactly as TopRowKernel does (key, then lower
/// position), and 0 (no value) sorts below every pair.
__global__ __launch_bounds__(kWave) void TopRowMapSmallKernel(
    const float* __restrict__ x, int n, int k,
    const std::int32_t* __restrict__ table, std::int32_t* __restrict__ ids,
    float* __restrict__ vals, int ld_out) {
  const int lane = static_cast<int>(threadIdx.x);
  // Block r: row r of x and of the table (n apart).
  x += static_cast<std::size_t>(blockIdx.x) * n;
  table += static_cast<std::size_t>(blockIdx.x) * n;
  ids += static_cast<std::size_t>(blockIdx.x) * ld_out;
  vals += static_cast<std::size_t>(blockIdx.x) * ld_out;
  std::uint64_t a[kTopSmallK];
#pragma unroll
  for (int p = 0; p < kTopSmallK; ++p)
    a[p] = 0;
#pragma unroll 8
  for (int i = lane; i < n; i += kWave) {
    const float v = x[i];
    if (v != v)
      continue;
    std::uint64_t c = (static_cast<std::uint64_t>(TopKey(v)) << 32) |
                      (0xFFFFFFFFu - static_cast<std::uint32_t>(i));
#pragma unroll
    for (int p = 0; p < kTopSmallK; ++p) {
      const std::uint64_t hi = a[p] > c ? a[p] : c;
      c = a[p] > c ? c : a[p];
      a[p] = hi;
    }
  }
  for (int r = 0; r < k; ++r) {
    std::uint64_t m = a[0];
#pragma unroll
    for (int off = kWave / 2; off > 0; off /= 2) {
      const auto lo = static_cast<std::uint32_t>(m);
      const auto hi = static_cast<std::uint32_t>(m >> 32);
      const std::uint64_t o =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(
               __shfl_xor(static_cast<int>(hi), off, kWave)))
           << 32) |
          static_cast<std::uint32_t>(
              __shfl_xor(static_cast<int>(lo), off, kWave));
      m = o > m ? o : m;
    }
    // Positions are distinct: one lane holds the best head.
    if (m != 0 && a[0] == m) {
#pragma unroll
      for (int p = 0; p + 1 < kTopSmallK; ++p)
        a[p] = a[p + 1];
      a[kTopSmallK - 1] = 0;
    }
    if (lane == 0) {
      if (m == 0) {
        ids[r] = 0x7FFFFFFF;
        vals[r] = -INFINITY;
      } else {
        const int i =
            static_cast<int>(0xFFFFFFFFu - static_cast<std::uint32_t>(m));
        ids[r] = table[i];
        vals[r] = x[i];
      }
    }
  }
}

}  // namespace

bool TopRowMapSmall(hipStream_t s, const float* x, int n, int k,
                    const std::int32_t* table, std::int32_t* ids, float* vals,
                    int rows, int ld_out) {
  if (n < 1 || n > kTopSmallN || k < 1 || k > kTopSmallK || rows < 1)
    return false;
  TopRowMapSmallKernel<<<rows, kWave, 0, s>>>(x, n, k, table, ids, vals,
                                              ld_out);
  return true;
}

void PickedValues(hipStream_t s, const float* x, int ld, int n,
                  const std::int32_t* ids, int rows, float* values) {
  if (rows < 1 || rows > kPickedRows || n < 1)
    throw std::logic_error("nemochonk: picked values rows out of range");
  PickedValuesKernel<<<1, kPickedRows, 0, s>>>(x, ld, n, ids, rows, values);
}

}  // namespace gufo::models::nemochonk::hipk
