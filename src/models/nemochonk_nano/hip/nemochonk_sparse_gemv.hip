#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/nemochonk_nano/hip/nemochonk_sparse_gemv.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_load_once.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kSlots = 32;         // GemvQ8's lanes
constexpr int kRowsPerThread = 4;  // one u32 of a column
constexpr int kColThreads = 64;
constexpr int kColRows = kColThreads * kRowsPerThread;  // rows per block

int Blocks(int n, int per) {
  return (n + per - 1) / per;
}

__global__ __launch_bounds__(256) void BuildColQ8Kernel(
    const std::int8_t* __restrict__ src, const __half* __restrict__ sd, int n,
    int k, int ldq, std::int8_t* __restrict__ qs, __half* __restrict__ d) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y;
  if (row >= n)
    return;
  qs[static_cast<std::size_t>(col) * n + row] =
      src[static_cast<std::size_t>(row) * ldq + col];
  if (col % 32 == 0)
    d[static_cast<std::size_t>(col / 32) * n + row] =
        sd[static_cast<std::size_t>(row) * (k / 32) + col / 32];
}

/// Block (b, slot): rows [kColRows b, +kColRows) of slot `slot`'s partial
/// sums for every token: partial[t][slot][row].
template<int kT>
__global__ __launch_bounds__(kColThreads) void ColGemvPartialKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int n,
    int k, const float* __restrict__ x, int ldx, int rows,
    float* __restrict__ partial) {
  const int slot = blockIdx.y;
  const int r0 = blockIdx.x * kColRows + threadIdx.x * kRowsPerThread;
  const bool live = r0 < n;  // n % kRowsPerThread == 0
  float acc[kT][kRowsPerThread] = {};
  for (int off = slot * 16; off < k; off += 16 * kSlots) {
    float s[kT][kRowsPerThread] = {};
    // The half's inputs; the columns some token needs (the same for the
    // whole block) load first via float4, so their reads overlap.
    float xv[16][kT];
    unsigned need = 0;
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      if (t < rows) {
        const float4* xp = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t) * ldx + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 v = xp[q];
          xv[4 * q + 0][t] = v.x;
          xv[4 * q + 1][t] = v.y;
          xv[4 * q + 2][t] = v.z;
          xv[4 * q + 3][t] = v.w;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          xv[i][t] = 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      bool any = false;
#pragma unroll
      for (int t = 0; t < kT; ++t)
        any |= xv[i][t] != 0.0f;
      need |= any ? 1u << i : 0u;
    }
    if (need == 0 || !live)
      continue;
    std::uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      w[i] = (need >> i) & 1u
                 ? LoadOnce(reinterpret_cast<const std::uint32_t*>(
                       qs + static_cast<std::size_t>(off + i) * n + r0))
                 : 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (((need >> i) & 1u) == 0)
        continue;
#pragma unroll
      for (int r = 0; r < kRowsPerThread; ++r) {
        const float qv =
            static_cast<float>(static_cast<std::int8_t>(w[i] >> (8 * r)));
#pragma unroll
        for (int t = 0; t < kT; ++t)
          s[t][r] = fmaf(qv, xv[i][t], s[t][r]);
      }
    }
    if (!live)
      continue;
    const uint2 dv = *reinterpret_cast<const uint2*>(
        d + static_cast<std::size_t>(off / 32) * n + r0);
    const std::uint32_t dw[2] = {dv.x, dv.y};
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
      const float sc = __half2float(__ushort_as_half(
          static_cast<unsigned short>(dw[r / 2] >> (16 * (r % 2)))));
#pragma unroll
      for (int t = 0; t < kT; ++t)
        acc[t][r] = fmaf(sc, s[t][r], acc[t][r]);
    }
  }
  if (!live)
    return;
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    if (t >= rows)
      break;
    *reinterpret_cast<float4*>(
        partial + (static_cast<std::size_t>(t) * kSlots + slot) * n + r0) =
        make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
  }
}

/// One thread per (row, token): the slots added in WaveSum's butterfly
/// order as lane 0 sees it (level o adds slot i + o to slot i, i < o), the
/// same value since each add is commutative. `done` counts the blocks.
__global__ __launch_bounds__(256) void ColGemvReduceKernel(
    const float* __restrict__ partial, int n, float* __restrict__ y, int ldy,
    unsigned* __restrict__ done) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (row >= n)
    return;
  const float* p = partial + static_cast<std::size_t>(t) * kSlots * n + row;
  float v[kSlots];
#pragma unroll
  for (int i = 0; i < kSlots; ++i)
    v[i] = p[static_cast<std::size_t>(i) * n];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int i = 0; i < o; ++i)
      v[i] = v[i] + v[i + o];
  y[static_cast<std::size_t>(t) * ldy + row] = v[0];
  if (done != nullptr && threadIdx.x == 0)
    __hip_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
}

}  // namespace

std::size_t ColQ8Bytes(int n, int k) {
  return static_cast<std::size_t>(n) * k +
         static_cast<std::size_t>(n) * (k / 32) * sizeof(__half);
}

void BuildColQ8(hipStream_t s, const Q8Matrix& src, std::int8_t* qs,
                __half* d) {
  if (src.n % kRowsPerThread != 0 || src.k % (16 * kSlots) != 0)
    throw std::invalid_argument("nemochonk: column Q8 shape");
  BuildColQ8Kernel<<<dim3(Blocks(src.n, 256), src.k), 256, 0, s>>>(
      src.qs, src.d, src.n, src.k, src.ldq, qs, d);
}

std::size_t ColGemvScratchBytes(int n) {
  return static_cast<std::size_t>(kColGemvTokens) * kSlots * n * sizeof(float);
}

unsigned ColGemvQ8(hipStream_t s, const ColQ8Matrix& w, const float* x, int ldx,
                   float* y, int ldy, int rows, float* scratch,
                   unsigned* done) {
  if (rows < 1 || rows > kColGemvTokens)
    throw std::invalid_argument("nemochonk: column GEMV rows");
  const dim3 grid(Blocks(w.n, kColRows), kSlots);
  if (rows == 1)
    ColGemvPartialKernel<1><<<grid, kColThreads, 0, s>>>(w.qs, w.d, w.n, w.k, x,
                                                         ldx, rows, scratch);
  else if (rows == 2)
    ColGemvPartialKernel<2><<<grid, kColThreads, 0, s>>>(w.qs, w.d, w.n, w.k, x,
                                                         ldx, rows, scratch);
  else if (rows == 3)
    ColGemvPartialKernel<3><<<grid, kColThreads, 0, s>>>(w.qs, w.d, w.n, w.k, x,
                                                         ldx, rows, scratch);
  else
    ColGemvPartialKernel<4><<<grid, kColThreads, 0, s>>>(w.qs, w.d, w.n, w.k, x,
                                                         ldx, rows, scratch);
  const int blocks = Blocks(w.n, 256);
  ColGemvReduceKernel<<<dim3(blocks, rows), 256, 0, s>>>(scratch, w.n, y, ldy,
                                                         done);
  return static_cast<unsigned>(blocks * rows);
}

}  // namespace gufo::models::nemochonk::hipk
