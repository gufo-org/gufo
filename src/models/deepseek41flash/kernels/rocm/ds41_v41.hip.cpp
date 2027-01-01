/* DeepSeek V4.1 Flash decode and prefill kernels; see ds41_v41.h. */
#include "ds41_v41.h"

#include <hip/hip_ext.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#ifdef DS41_AQL_QUEUES
#include <hsa/amd_hsa_queue.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <type_traits>
#include <utility>

#include "ds41_gemv_tasks.hpp"
#include "ds41_launch.hpp"
#include "ds41_router_screen.hpp"
#include "ds41_wave.hpp"

namespace {

constexpr uint32_t kThreads = 256;

int launch_ok(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: %s launch failed: %s\n", what, hipGetErrorString(err));
  return 1;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float((uint32_t)v << 16);
}

/* Block-wide sum over blockDim.x <= 1024 threads; every thread gets the result.
 */
__device__ float block_sum(float v) {
  __shared__ float partial[32];
  v = ds41_wave_sum(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0)
    partial[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  float total = 0.0f;
  for (int i = 0; i < warps; i++)
    total += partial[i];
  return total;
}

__device__ float block_max(float v) {
  __shared__ float partial[32];
  v = ds41_wave_max(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0)
    partial[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  float m = -INFINITY;
  for (int i = 0; i < warps; i++)
    m = fmaxf(m, partial[i]);
  return m;
}

/* Exclusive prefix sum of one value per thread. */
__device__ uint32_t block_exclusive_scan(uint32_t v, uint32_t* total) {
  __shared__ uint32_t values[1024];
  values[threadIdx.x] = v;
  __syncthreads();
  for (uint32_t step = 1; step < blockDim.x; step <<= 1) {
    const uint32_t add = threadIdx.x >= step ? values[threadIdx.x - step] : 0u;
    __syncthreads();
    values[threadIdx.x] += add;
    __syncthreads();
  }
  const uint32_t inclusive = values[threadIdx.x];
  *total = values[blockDim.x - 1];
  __syncthreads();
  return inclusive - v;
}

/* 2^ceil(log2(x)) for positive normal x. */
__device__ __forceinline__ float pow2_ceil(float x) {
  int e = 0;
  const float m = frexpf(x, &e);
  return ldexpf(1.0f, m == 0.5f ? e - 1 : e);
}

/* Round to the nearest E4M3FN value (|x| <= 448), ties to even. */
__device__ __forceinline__ float round_e4m3(float x) {
  const float a = fminf(fabsf(x), 448.0f);
  float step;
  if (a <
      0.015625f) {  // below the smallest normal 2^-6: subnormal spacing 2^-9
    step = 0.001953125f;
  } else {
    int e = 0;
    frexpf(a, &e);  // a = m * 2^e, m in [0.5, 1)
    step = ldexpf(1.0f, e - 1 - 3);
  }
  return copysignf(fminf(rintf(a / step) * step, 448.0f), x);
}

/* Round to the nearest E2M1 value (|x| <= 6), ties to even. */
__device__ __forceinline__ float round_e2m1(float x) {
  const float a = fminf(fabsf(x), 6.0f);
  const float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f);
  return copysignf(fminf(rintf(a / step) * step, 6.0f), x);
}

/* Compressed rows visible at position p of a ratio-r layer. */
__device__ __forceinline__ uint32_t comp_len(uint32_t p, uint32_t ratio) {
  return ratio ? (p + 1) / ratio : 0u;
}

/* Compressed KV and index-K rows are stored as FP4 (see ds41_fp4_rows).
 * Decoding multiplies the same E2M1 value and block scale as the
 * quantization, so it returns the quantized floats exactly. */
__device__ __forceinline__ float e2m1_value(uint32_t c) {
  const uint32_t m = c & 7u;
  const uint32_t bits = m < 2u ? (m ? 0x3f000000u : 0u)
                               : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
  return __uint_as_float(bits | (c & 8u) << 28);
}
__device__ __forceinline__ uint32_t e2m1_code(float r) {
  const float a = fabsf(r);
  const uint32_t idx =
      a < 2.0f ? (uint32_t)(a * 2.0f)
               : (a < 4.0f ? (uint32_t)a + 2u : (uint32_t)a / 2u + 4u);
  return idx | (signbit(r) ? 8u : 0u);
}
/* Positive E4M3FN values (subnormals included) and their bytes. */
__device__ __forceinline__ float e4m3_value(uint32_t b) {
  const uint32_t e = b >> 3, m = b & 7u;
  return e ? __uint_as_float(((e + 120u) << 23) | (m << 20))
           : (float)m * 0.001953125f;
}
__device__ __forceinline__ uint32_t e4m3_byte(float s) {
  if (s < 0.015625f)
    return (uint32_t)(s * 512.0f);
  const uint32_t bits = __float_as_uint(s);
  return (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
}
__device__ __forceinline__ float4 fp4x4(uint32_t codes, float scale) {
  return make_float4(e2m1_value(codes) * scale, e2m1_value(codes >> 4) * scale,
                     e2m1_value(codes >> 8) * scale,
                     e2m1_value(codes >> 12) * scale);
}
/* Values d .. d + 3 (d a multiple of 4) of a KV row (block 16, E4M3 scales)
 * or an index-K row (block 32, power-of-two scales) of `dim` values. */
__device__ __forceinline__ float4 kv_load4(ds41_fp4_rows r, uint64_t row,
                                           uint32_t d, uint32_t dim) {
  const uint32_t codes =
      *reinterpret_cast<const uint16_t*>(r.codes + row * (dim / 2) + d / 2);
  return fp4x4(codes, e4m3_value(r.scales[row * (dim / 16) + d / 16]));
}
__device__ __forceinline__ float4 ik_load4(ds41_fp4_rows r, uint64_t row,
                                           uint32_t d, uint32_t dim) {
  const uint32_t codes =
      *reinterpret_cast<const uint16_t*>(r.codes + row * (dim / 2) + d / 2);
  return fp4x4(codes, __uint_as_float(
                          (uint32_t)r.scales[row * (dim / 32) + d / 32] << 23));
}
__device__ __forceinline__ void ik_load8(ds41_fp4_rows r, uint64_t row,
                                         uint32_t d, uint32_t dim, float4* lo,
                                         float4* hi) {
  const uint32_t codes =
      *reinterpret_cast<const uint32_t*>(r.codes + row * (dim / 2) + d / 2);
  const float scale =
      __uint_as_float((uint32_t)r.scales[row * (dim / 32) + d / 32] << 23);
  *lo = fp4x4(codes, scale);
  *hi = fp4x4(codes >> 16, scale);
}
__device__ __forceinline__ uint2 half4_bits(float4 v) {
  const __half2 lo = __floats2half2_rn(v.x, v.y);
  const __half2 hi = __floats2half2_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}
__device__ __forceinline__ float kv_value(ds41_fp4_rows r, uint64_t row,
                                          uint32_t d, uint32_t dim) {
  return e2m1_value(r.codes[row * (dim / 2) + d / 2] >> (4 * (d & 1u))) *
         e4m3_value(r.scales[row * (dim / 16) + d / 16]);
}
__device__ __forceinline__ float ik_value(ds41_fp4_rows r, uint64_t row,
                                          uint32_t d, uint32_t dim) {
  return e2m1_value(r.codes[row * (dim / 2) + d / 2] >> (4 * (d & 1u))) *
         __uint_as_float((uint32_t)r.scales[row * (dim / 32) + d / 32] << 23);
}

constexpr uint32_t kTokenTile = 8;

/* Warp per weight row, kTokenTile tokens per block column. */
template<typename W>
__global__ void matmul_kernel(const W* w, const float* x, float* out,
                              uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t t0 = blockIdx.y * kTokenTile;
  const uint32_t tn = min(kTokenTile, n - t0);
  const W* r = w + (uint64_t)row * k;
  float acc[kTokenTile] = {};
  for (uint32_t i = threadIdx.x % warpSize; i < k; i += warpSize) {
    float wv;
    if constexpr (std::is_same_v<W, uint16_t>)
      wv = bf16_to_f32(r[i]);
    else
      wv = (float)r[i];
#pragma unroll
    for (uint32_t j = 0; j < kTokenTile; j++)
      if (j < tn)
        acc[j] += wv * x[(uint64_t)(t0 + j) * k + i];
  }
#pragma unroll
  for (uint32_t j = 0; j < kTokenTile; j++) {
    float v = acc[j];
    v = ds41_wave_sum(v);
    if (j < tn && threadIdx.x % warpSize == 0)
      out[(uint64_t)(t0 + j) * rows + row] = v;
  }
}

/* FP32 rows for a few tokens: a wave per row of one token (blockIdx.y). Each
 * lane sums the same elements in the same order as matmul_kernel and the
 * wave reduces alike, so results are bit-identical; a 128-row router gets
 * 16 x n blocks instead of 16 (the drafter's took 133-162 us for 6 rows). */
__global__ void matmul_f32_row_token_kernel(const float* w, const float* x,
                                            float* out, uint32_t rows,
                                            uint32_t k, uint32_t* done) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;  // no ticket covers a short last block
  const uint32_t t = blockIdx.y;
  const float* r = w + (uint64_t)row * k;
  const float* xt = x + (uint64_t)t * k;
  float acc = 0.0f;
#pragma unroll 4
  for (uint32_t i = threadIdx.x % warpSize; i < k; i += warpSize)
    acc += r[i] * xt[i];
  acc = ds41_wave_sum(acc);
  if (threadIdx.x % warpSize == 0)
    out[(uint64_t)t * rows + row] = acc;
  if (done) {
    ds41_ticket_post_group(done);
  }
}

/* BF16 rows with k % 256 == 0: each lane loads eight weights (16 bytes) and
 * the matching eight inputs per step. A wave takes one row of one token
 * (blockIdx.y): with a wave per token, more waves keep loads in flight (the
 * 384-row router took 83.6 -> 39.0 us at 8 tokens, 29.0 -> 22.3 at one). */
static __device__ __forceinline__ float bf16_dot8_fma(float acc,
                                                      const float wv[8],
                                                      float4 a, float4 b) {
  acc = fmaf(wv[0], a.x, acc);
  acc = fmaf(wv[1], a.y, acc);
  acc = fmaf(wv[2], a.z, acc);
  acc = fmaf(wv[3], a.w, acc);
  acc = fmaf(wv[4], b.x, acc);
  acc = fmaf(wv[5], b.y, acc);
  acc = fmaf(wv[6], b.z, acc);
  acc = fmaf(wv[7], b.w, acc);
  return acc;
}

__device__ __forceinline__ void bf16_vec8_row(const uint16_t* w, const float* x,
                                              float* out, uint32_t rows,
                                              uint32_t k) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = blockIdx.y;
  const uint4* r = reinterpret_cast<const uint4*>(w + (uint64_t)row * k);
  const float4* xt = reinterpret_cast<const float4*>(x + (uint64_t)t * k);
  float acc = 0.0f;
  /* Four rows of loads in flight per lane (router 22 -> 19 us); the sums keep
   * their order. */
#pragma unroll 4
  for (uint32_t i = lane; i < k / 8; i += warpSize) {
    const uint4 packed = r[i];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float wv[8];
#pragma unroll
    for (uint32_t e = 0; e < 4; e++) {
      wv[2 * e] = __uint_as_float(words[e] << 16);
      wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
    }
    const float4 a = xt[2 * i], b = xt[2 * i + 1];
    acc = bf16_dot8_fma(acc, wv, a, b);
  }
  acc = ds41_wave_sum(acc);
  if (lane == 0)
    out[(uint64_t)t * rows + row] = acc;
}

__global__ void matmul_bf16_vec8_kernel(const uint16_t* w, const float* x,
                                        float* out, uint32_t rows, uint32_t k,
                                        ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  bf16_vec8_row(w, x, out, rows, k);
  ds41_steps_post(steps);
}

/* Batched BF16 matmul on the matrix cores. Each FP32 activation splits into
 * three bfloat16 terms (hi + mid + lo, rounded in turn: together they carry
 * the full FP32 mantissa), so every product with a BF16 weight is exact. The
 * matrix-core accumulator loses precision over long chains of adds (2e-5
 * relative over k = 5120), so each K step of 32 starts from zero, takes the
 * three terms smallest first, and is added to FP32 registers: about 8e-7
 * relative to the largest output, against 2.5e-7 for the FP32 kernel. Block
 * tile kRowTile (128 or 64) weight rows x 64 tokens, 8 waves of 16 rows x
 * (kRowTile / 2) tokens; rows a multiple of kRowTile and k of 32. The wider
 * tile splits each activation step once per 128 rows (router 1.25 -> 0.98
 * ms at 2,048 tokens); every output keeps the same products and sums. */
constexpr uint32_t kBf16Tile = 64, kBf16K = 32, kBf16Pitch = kBf16K + 8;
__device__ __forceinline__ uint32_t bf16_rn_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
/* A matrix-core operand of 16 rows x 16 values from LDS, in rocWMMA's
 * layout (the sums inside a product depend on it): lane L holds values
 * 8 h .. 8 h + 7 of row L % 16, h = L / 16, followed by the other eight,
 * which it takes from the opposite half of the wave. One 16-byte LDS read
 * and four lane exchanges per operand: rocWMMA's own load and packing took
 * more instructions for the same registers. */
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float bf16_acc __attribute__((ext_vector_type(8)));
__device__ __forceinline__ bf16x16 bf16_exchange(uint4 own) {
  uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[4 + i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u,
                                            0xfedcba98u, true, true);
  return __builtin_bit_cast(bf16x16, v);
}
__device__ __forceinline__ bf16x16 bf16_fragment(const uint16_t* rows,
                                                 uint32_t pitch,
                                                 uint32_t lane) {
  return bf16_exchange(*reinterpret_cast<const uint4*>(
      rows + (lane % 16) * pitch + 8 * (lane / 16)));
}

template<uint32_t kRowTile>
__global__ __launch_bounds__(256) void matmul_bf16_wmma_kernel(
    const uint16_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kRowTile / 32;  // 16-token fragments per wave
  __shared__ uint16_t w_sh[kRowTile * kBf16Pitch];
  __shared__ uint16_t x_sh[3][kBf16Tile * kBf16Pitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * kRowTile, t0 = blockIdx.y * kBf16Tile;
  /* Wave tile: weight rows wr .. wr + 15, tokens wt .. wt + 16 kFr - 1. */
  const uint32_t wr = (wave % (kRowTile / 16)) * 16,
                 wt = (wave / (kRowTile / 16)) * 16 * kFr;
  float s[kFr][8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kBf16K) {
    bf16_acc c[kFr];
#pragma unroll
    for (int f = 0; f < kFr; f++)
      c[f] = bf16_acc{};
    /* kRowTile rows x 32 values of W: uint4s (8 values) per thread. */
#pragma unroll
    for (uint32_t r = tid / 4; r < kRowTile; r += 64) {
      const uint32_t c = (tid % 4) * 8;
      *reinterpret_cast<uint4*>(&w_sh[r * kBf16Pitch + c]) =
          *reinterpret_cast<const uint4*>(w + (uint64_t)(r0 + r) * k + k0 + c);
    }
    for (uint32_t i = tid; i < kBf16Tile * kBf16K / 4; i += 256) {
      const uint32_t t = i / (kBf16K / 4), c = (i % (kBf16K / 4)) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (t0 + t < n)
        v = *reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k + k0 +
                                             c);
      const float in[4] = {v.x, v.y, v.z, v.w};
      uint32_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        hi[e] = bf16_rn_bits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = bf16_rn_bits(r1);
        lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kBf16Pitch + c]) =
          make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[1][t * kBf16Pitch + c]) =
          make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[2][t * kBf16Pitch + c]) =
          make_uint2(lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t kk = 0; kk < kBf16K; kk += 16) {
      const bf16x16 a =
          bf16_fragment(w_sh + wr * kBf16Pitch + kk, kBf16Pitch, lane);
#pragma unroll
      for (int part = 2; part >= 0; part--) {
#pragma unroll
        for (int f = 0; f < kFr; f++) {
          const bf16x16 b = bf16_fragment(
              x_sh[part] + (wt + 16 * f) * kBf16Pitch + kk, kBf16Pitch, lane);
          c[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[f]);
        }
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
#pragma unroll
      for (int f = 0; f < kFr; f++)
        s[f][e] += c[f][e];
    __syncthreads();
  }
  /* Accumulator element e of a lane is (row 2 * e + lane / 16, token lane %
   * 16). */
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wr + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + wt + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

/* matmul_bf16_wmma_kernel for a few tokens: kWaves waves of 16 weight rows
 * share one split of kTokens tokens' activations, so a 384-row router at 20
 * tokens runs 48 waves instead of 3 blocks. Every output takes the same
 * products, 32-value K steps, part order and FP32 sums as the wide kernel,
 * so the results are bit-identical. kSteps K steps share one barrier, and
 * the next group's weights and activations load into registers during this
 * group's matrix-core work. The weights never pass through LDS: each lane
 * loads its own half of every operand of the group (bf16_fragment's layout)
 * and exchanges it when the product needs it; a thread splits eight
 * consecutive activations of a token, so each part is one 16-byte store. */
constexpr uint32_t kBf16NarrowTokens = 16, kBf16NarrowWaves = 4,
                   kBf16NarrowSteps = 4;
template<uint32_t kTokens, uint32_t kWaves, uint32_t kSteps>
__global__ __launch_bounds__(32 * kWaves) void matmul_bf16_wmma_narrow_kernel(
    const uint16_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kTokens / 16;
  constexpr uint32_t kThreadsN = 32 * kWaves, kGroupK = kBf16K * kSteps,
                     kPitch = kGroupK + 8;
  constexpr uint32_t kXLoads =
      kTokens * kGroupK / 8 /
      kThreadsN;  // eight activations per thread per group
  constexpr uint32_t kWLoads =
      kGroupK / 16;  // operand halves per lane per group
  static_assert(kXLoads * kThreadsN * 8 == kTokens * kGroupK);
  __shared__ __attribute__((aligned(16))) uint16_t x_sh[3][kTokens * kPitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * 16 * kWaves, t0 = blockIdx.y * kTokens;
  /* Group k0 covers K values k0 .. k0 + kGroupK - 1; the caller requires k %
   * kGroupK == 0. */
  const uint16_t* wr =
      w + (uint64_t)(r0 + wave * 16 + lane % 16) * k + 8 * (lane / 16);
  const auto load_w = [&](uint32_t k0, uint4(&v)[kWLoads]) {
#pragma unroll
    for (uint32_t i = 0; i < kWLoads; i++)
      v[i] = *reinterpret_cast<const uint4*>(wr + k0 + 16 * i);
  };
  struct Eight {
    float4 a, b;
  };
  const auto load_x = [&](uint32_t k0, Eight(&v)[kXLoads]) {
#pragma unroll
    for (uint32_t i = 0; i < kXLoads; i++) {
      const uint32_t q = tid + kThreadsN * i, t = q / (kGroupK / 8),
                     c = (q % (kGroupK / 8)) * 8;
      const float4* p =
          reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k + k0 + c);
      const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      v[i] = t0 + t < n ? Eight{p[0], p[1]} : Eight{zero, zero};
    }
  };
  uint4 wv[kWLoads], wn[kWLoads];
  Eight xv[kXLoads];
  load_w(0, wn);
  load_x(0, xv);
  float s[kFr][8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kGroupK) {
#pragma unroll
    for (uint32_t i = 0; i < kWLoads; i++)
      wv[i] = wn[i];
#pragma unroll
    for (uint32_t i = 0; i < kXLoads; i++) {
      const uint32_t q = tid + kThreadsN * i, t = q / (kGroupK / 8),
                     c = (q % (kGroupK / 8)) * 8;
      const float in[8] = {xv[i].a.x, xv[i].a.y, xv[i].a.z, xv[i].a.w,
                           xv[i].b.x, xv[i].b.y, xv[i].b.z, xv[i].b.w};
      uint32_t hi[8], mid[8], lo[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        hi[e] = bf16_rn_bits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = bf16_rn_bits(r1);
        lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
      }
      const auto pack = [](const uint32_t (&v)[8]) {
        return make_uint4(v[0] | v[1] << 16, v[2] | v[3] << 16,
                          v[4] | v[5] << 16, v[6] | v[7] << 16);
      };
      *reinterpret_cast<uint4*>(&x_sh[0][t * kPitch + c]) = pack(hi);
      *reinterpret_cast<uint4*>(&x_sh[1][t * kPitch + c]) = pack(mid);
      *reinterpret_cast<uint4*>(&x_sh[2][t * kPitch + c]) = pack(lo);
    }
    __syncthreads();
    if (k0 + kGroupK < k) {
      load_w(k0 + kGroupK, wn);
      load_x(k0 + kGroupK, xv);
    }
#pragma unroll
    for (uint32_t step = 0; step < kSteps; step++) {
      bf16_acc c[kFr];
#pragma unroll
      for (int f = 0; f < kFr; f++)
        c[f] = bf16_acc{};
#pragma unroll
      for (uint32_t kk = step * kBf16K; kk < (step + 1) * kBf16K; kk += 16) {
        const bf16x16 a = bf16_exchange(wv[kk / 16]);
#pragma unroll
        for (int part = 2; part >= 0; part--) {
#pragma unroll
          for (int f = 0; f < kFr; f++) {
            const bf16x16 b =
                bf16_fragment(x_sh[part] + 16 * f * kPitch + kk, kPitch, lane);
            c[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[f]);
          }
        }
      }
#pragma unroll
      for (uint32_t e = 0; e < 8; e++)
#pragma unroll
        for (int f = 0; f < kFr; f++)
          s[f][e] += c[f][e];
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wave * 16 + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

__global__ void copy_rows_kernel(float* dst, uint64_t dst_stride,
                                 const float* src, uint64_t src_stride,
                                 uint32_t cols) {
  const float* s = src + (uint64_t)blockIdx.x * src_stride;
  float* d = dst + (uint64_t)blockIdx.x * dst_stride;
  for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x)
    d[i] = s[i];
}

__global__ void init_hc_kernel(const float* __restrict__ src,
                               float* __restrict__ h, float* __restrict__ pre,
                               uint32_t hc, uint32_t dim) {
  const uint32_t row = blockIdx.x;
  const float* s = src + (uint64_t)row * dim;
  float* d = h + (uint64_t)row * hc * dim;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = s[i];
    for (uint32_t c = 0; c < hc; ++c)
      d[(uint64_t)c * dim + i] = v;
  }
  if (pre && threadIdx.x < hc)
    pre[(uint64_t)row * hc + threadIdx.x] = threadIdx.x == 0 ? 1.0f : 0.0f;
}

/* Copy blockIdx.y of the list; values move as bits. */
__global__ void copy_list_kernel(ds41_v41_copy_list list,
                                 ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const ds41_v41_copy c = list.copy[blockIdx.y];
  const uint32_t* s = reinterpret_cast<const uint32_t*>(c.src);
  uint32_t* d = reinterpret_cast<uint32_t*>(c.dst);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < c.count;
       i += gridDim.x * blockDim.x)
    d[i] = s[i];
}

__global__ void rms_norm_kernel(const float* x, const float* weight, float* out,
                                uint32_t n, float eps) {
  const float* r = x + (uint64_t)blockIdx.x * n;
  float* o = out + (uint64_t)blockIdx.x * n;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += r[i] * r[i];
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    o[i] = (weight ? weight[i] : 1.0f) * (r[i] * scale);
}

__global__ void rope_tail_kernel(float* x, uint32_t rows, uint32_t row_dim,
                                 uint32_t rope_dim, const float* inv_freq,
                                 uint32_t pos0, uint32_t rows_per_pos,
                                 uint32_t pos_step, int inverse) {
  const uint32_t half = rope_dim / 2;
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (uint64_t)rows * half)
    return;
  const uint32_t row = (uint32_t)(i / half);
  const uint32_t pair = (uint32_t)(i % half);
  const uint32_t pos = pos0 + (row / rows_per_pos) * pos_step;
  float* p = x + (uint64_t)row * row_dim + (row_dim - rope_dim) + 2 * pair;
  const float angle = (float)pos * inv_freq[pair];
  const float c = cosf(angle);
  const float s = inverse ? -sinf(angle) : sinf(angle);
  const float re = p[0];
  const float im = p[1];
  p[0] = re * c - im * s;
  p[1] = re * s + im * c;
}

/* The rope_tail rotation of the 16 pairs in v, from the row's pair0 on. */
__device__ __forceinline__ void rope_block(float (&v)[32], uint32_t pair0,
                                           const float* inv_freq, uint32_t pos,
                                           int inverse) {
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const float angle = (float)pos * inv_freq[pair0 + k];
    const float c = cosf(angle);
    const float s = inverse ? -sinf(angle) : sinf(angle);
    const float re = v[2 * k];
    const float im = v[2 * k + 1];
    v[2 * k] = re * c - im * s;
    v[2 * k + 1] = re * s + im * c;
  }
}

/* The 32 values at column col of a row at position pos: the rope_tail
 * rotation of their pairs when they lie in the rope tail, then the FP8 fake
 * quantization, stored to out. */
__device__ __forceinline__ void rope_fp8_block(float (&v)[32], float* out,
                                               uint32_t col, uint32_t row_dim,
                                               uint32_t rope_dim,
                                               const float* inv_freq,
                                               uint32_t pos, int inverse) {
  if (col >= row_dim - rope_dim)
    rope_block(v, (col - (row_dim - rope_dim)) / 2, inv_freq, pos, inverse);
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; i++)
    amax = fmaxf(amax, fabsf(v[i]));
  const float scale = pow2_ceil(fmaxf(amax, 1.0e-4f) / 448.0f);
#pragma unroll
  for (int i = 0; i < 32; i++)
    out[i] = round_e4m3(fminf(fmaxf(v[i] / scale, -448.0f), 448.0f)) * scale;
}

/* Thread per 32-value block. */
__global__ void rope_fp8_kernel(float* x, uint32_t blocks, uint32_t row_dim,
                                uint32_t rope_dim, const float* inv_freq,
                                uint32_t pos0, uint32_t rows_per_pos,
                                uint32_t pos_step, int inverse) {
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  const uint32_t per_row = row_dim / 32;
  const uint32_t row = b / per_row;
  float* p = x + (uint64_t)b * 32;
  float v[32];
#pragma unroll
  for (int i = 0; i < 32; i++)
    v[i] = p[i];
  rope_fp8_block(v, p, (b % per_row) * 32, row_dim, rope_dim, inv_freq,
                 pos0 + (row / rows_per_pos) * pos_step, inverse);
}

/* Block (part, token): part 0 writes qr = RMSNorm(qa) * q_weight; part 1
 * writes kvn = RMSNorm(kv) * kv_weight followed by rope_fp8 at position
 * pos0 + token. The norm loops are rms_norm_kernel's, so the values match
 * the separate launches; the KV row passes through shared memory to its
 * 32-value blocks. */
constexpr uint32_t kQkvThreads = 256;
constexpr uint32_t kQkvMaxKv = 1024;
__global__ void __launch_bounds__(kQkvThreads)
    q_kv_norm_kernel(const float* qa, const float* q_weight, float* qr,
                     _Float16* qr_half, uint32_t q_dim, const float* kv,
                     const float* kv_weight, float* kvn, uint32_t kv_dim,
                     uint32_t rope_dim, const float* inv_freq, uint32_t pos0,
                     float eps, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const bool is_kv = blockIdx.x == 1;
  const uint32_t n = is_kv ? kv_dim : q_dim;
  const float* r = (is_kv ? kv : qa) + (uint64_t)token * n;
  const float* weight = is_kv ? kv_weight : q_weight;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += r[i] * r[i];
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  if (!is_kv) {
    float* o = qr + (uint64_t)token * n;
    _Float16* oh = qr_half ? qr_half + (uint64_t)token * n : nullptr;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const float v = weight[i] * (r[i] * scale);
      o[i] = v;
      if (oh)
        oh[i] = static_cast<_Float16>(v);
    }
    ds41_steps_post(steps);
    return;
  }
  __shared__ float row[kQkvMaxKv];
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    row[i] = weight[i] * (r[i] * scale);
  __syncthreads();
  const uint32_t col = threadIdx.x * 32;
  if (col < n) {
    float b[32];
#pragma unroll
    for (int i = 0; i < 32; i++)
      b[i] = row[col + i];
    rope_fp8_block(b, kvn + (uint64_t)token * n + col, col, n, rope_dim,
                   inv_freq, pos0 + token, 0);
  }
  ds41_steps_post(steps);
}

constexpr uint32_t kQkvBatchMaxJobs = 8;
struct QkvNormBatch {
  const float* inv_freq[kQkvBatchMaxJobs];
  uint32_t pos0[kQkvBatchMaxJobs];
};

__global__ void __launch_bounds__(kQkvThreads)
    q_kv_norm_batch_kernel(const float* qa, const float* q_weight, float* qr,
                           _Float16* qr_half, uint32_t q_dim, const float* kv,
                           const float* kv_weight, float* kvn, uint32_t kv_dim,
                           uint32_t rope_dim, QkvNormBatch batch,
                           uint32_t rows_per_job, float eps) {
  const uint32_t token = blockIdx.y;
  const bool is_kv = blockIdx.x == 1;
  const uint32_t n = is_kv ? kv_dim : q_dim;
  const float* r = (is_kv ? kv : qa) + (uint64_t)token * n;
  const float* weight = is_kv ? kv_weight : q_weight;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += r[i] * r[i];
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  if (!is_kv) {
    float* o = qr + (uint64_t)token * n;
    _Float16* oh = qr_half ? qr_half + (uint64_t)token * n : nullptr;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const float v = weight[i] * (r[i] * scale);
      o[i] = v;
      if (oh)
        oh[i] = static_cast<_Float16>(v);
    }
    return;
  }
  __shared__ float row[kQkvMaxKv];
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    row[i] = weight[i] * (r[i] * scale);
  __syncthreads();
  const uint32_t col = threadIdx.x * 32;
  if (col >= n)
    return;
  float b[32];
#pragma unroll
  for (int i = 0; i < 32; i++)
    b[i] = row[col + i];
  const uint32_t job = token / rows_per_job;
  const uint32_t local_t = token % rows_per_job;
  rope_fp8_block(b, kvn + (uint64_t)token * n + col, col, n, rope_dim,
                 batch.inv_freq[job], batch.pos0[job] + local_t, 0);
}

/* Block (part, token): one token's row of a part, normed, roped and rounded as
 * q_kv_norm_kernel's KV row, in its slot of the part's ring. */
__global__ void __launch_bounds__(kQkvThreads)
    ring_rows_kernel(ds41_v41_ring_rows_desc d, uint32_t pos0, float eps) {
  const uint32_t part = blockIdx.x, token = blockIdx.y, n = d.dim;
  const float* r = d.x + ((uint64_t)part * d.part_rows + token) * n;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += r[i] * r[i];
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  __shared__ float row[kQkvMaxKv];
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    row[i] = d.weight[part][i] * (r[i] * scale);
  __syncthreads();
  const uint32_t col = threadIdx.x * 32, pos = pos0 + token;
  if (col >= n)
    return;
  float b[32];
#pragma unroll
  for (int i = 0; i < 32; i++)
    b[i] = row[col + i];
  rope_fp8_block(
      b, d.ring + ((uint64_t)part * d.window + pos % d.window) * n + col, col,
      n, d.rope_dim, d.inv_freq, pos, 0);
}

/* The scale of an FP4 block with the largest magnitude amax. */
__device__ __forceinline__ float fp4_scale(float amax, bool e4m3_scale) {
  return e4m3_scale ? round_e4m3(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f)
                    : pow2_ceil(fmaxf(amax, 6.0f * 1.1754943508e-38f) / 6.0f);
}
__device__ __forceinline__ uint8_t fp4_scale_code(float scale,
                                                  bool e4m3_scale) {
  return (uint8_t)(e4m3_scale ? e4m3_byte(scale)
                              : __float_as_uint(scale) >> 23);
}

/* With codes set, the quantized values are packed there (ds41_fp4_rows) and
 * x is left unchanged. */
__global__ void fp4_fake_quant_kernel(float* x, uint8_t* codes, uint8_t* scales,
                                      uint32_t blocks, uint32_t block,
                                      int e4m3_scale) {
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  float* v = x + (uint64_t)b * block;
  float amax = 0.0f;
  for (uint32_t i = 0; i < block; i++)
    amax = fmaxf(amax, fabsf(v[i]));
  const float scale = fp4_scale(amax, e4m3_scale);
  if (codes)
    scales[b] = fp4_scale_code(scale, e4m3_scale);
  for (uint32_t i = 0; i < block; i += 2) {
    const float r0 = round_e2m1(fminf(fmaxf(v[i] / scale, -6.0f), 6.0f));
    const float r1 = round_e2m1(fminf(fmaxf(v[i + 1] / scale, -6.0f), 6.0f));
    if (codes) {
      codes[((uint64_t)b * block + i) / 2] =
          (uint8_t)(e2m1_code(r0) | e2m1_code(r1) << 4);
    } else {
      v[i] = r0 * scale;
      v[i + 1] = r1 * scale;
    }
  }
}

/* The index queries' rotation (rope_tail_kernel) and FP4 rounding
 * (fp4_fake_quant_kernel with a power-of-two scale), a thread per 32 values. */
__global__ void rope_fp4_kernel(float* x, uint32_t blocks, uint32_t row_dim,
                                uint32_t rope_dim, const float* inv_freq,
                                uint32_t pos0, uint32_t rows_per_pos,
                                ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < blocks) {
    const uint32_t col = b % (row_dim / 32) * 32;
    const uint32_t pos = pos0 + b / (row_dim / 32) / rows_per_pos;
    float* p = x + (uint64_t)b * 32;
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; i++)
      v[i] = p[i];
    if (col >= row_dim - rope_dim)
      rope_block(v, (col - (row_dim - rope_dim)) / 2, inv_freq, pos, 0);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i++)
      amax = fmaxf(amax, fabsf(v[i]));
    const float scale = fp4_scale(amax, false);
#pragma unroll
    for (int i = 0; i < 32; i++)
      p[i] = round_e2m1(fminf(fmaxf(v[i] / scale, -6.0f), 6.0f)) * scale;
  }
  ds41_steps_post(steps);
}

/* One row of n values that the workgroup holds in shared memory:
 * rms_norm_kernel (also into `out`, if set), then rope_tail_kernel at pos and
 * fp4_fake_quant_kernel into codes, a thread per 32 values. */
template<uint32_t kBlock, bool kE4m3Scale>
__device__ __forceinline__ void norm_fp4_row(float* row, uint32_t n,
                                             const float* weight, float eps,
                                             float* out, uint32_t rope_dim,
                                             const float* inv_freq,
                                             uint32_t pos, uint8_t* codes,
                                             uint8_t* scales) {
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += row[i] * row[i];
  const float norm = rsqrtf(block_sum(ss) / (float)n + eps);
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = weight[i] * (row[i] * norm);
    row[i] = v;
    if (out)
      out[i] = v;
  }
  __syncthreads();
  const uint32_t col = threadIdx.x * 32;
  if (col < n) {
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; i++)
      v[i] = row[col + i];
    if (col >= n - rope_dim)
      rope_block(v, (col - (n - rope_dim)) / 2, inv_freq, pos, 0);
    for (uint32_t b = 0; b < 32; b += kBlock) {
      float amax = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kBlock; i++)
        amax = fmaxf(amax, fabsf(v[b + i]));
      const float scale = fp4_scale(amax, kE4m3Scale);
      scales[(col + b) / kBlock] = fp4_scale_code(scale, kE4m3Scale);
#pragma unroll
      for (uint32_t i = b; i < b + kBlock; i += 2)
        codes[(col + i) / 2] =
            (uint8_t)(e2m1_code(
                          round_e2m1(fminf(fmaxf(v[i] / scale, -6.0f), 6.0f))) |
                      e2m1_code(round_e2m1(
                          fminf(fmaxf(v[i + 1] / scale, -6.0f), 6.0f)))
                          << 4);
    }
  }
  __syncthreads();
}

/* The index keys of a few compressed rows, one per workgroup. */
__global__ void __launch_bounds__(kThreads)
    index_keys_kernel(const float* x, const float* weight, uint32_t n,
                      float eps, uint32_t rope_dim, const float* inv_freq,
                      uint32_t pos0, uint32_t pos_step, uint8_t* codes,
                      uint8_t* scales, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  __shared__ float row[kQkvMaxKv];
  const uint64_t r = blockIdx.x;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    row[i] = x[r * n + i];
  norm_fp4_row<32, false>(row, n, weight, eps, nullptr, rope_dim, inv_freq,
                          pos0 + blockIdx.x * pos_step, codes + r * n / 2,
                          scales + r * n / 32);
  ds41_steps_post(steps);
}

/* Block (mix, token). */
__global__ void hc_mixes_kernel(const float* fn, const float* h, float* mixes,
                                uint32_t n, uint32_t mixes_n, float eps) {
  const float* r = fn + (uint64_t)blockIdx.x * n;
  const float* x = h + (uint64_t)blockIdx.y * n;
  float dot = 0.0f;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    dot += r[i] * x[i];
    ss += x[i] * x[i];
  }
  dot = block_sum(dot);
  ss = block_sum(ss);
  if (threadIdx.x == 0)
    mixes[(uint64_t)blockIdx.y * mixes_n + blockIdx.x] =
        dot * rsqrtf(ss / (float)n + eps);
}

/* Batched form: a block takes kMixTokens tokens and all MIX rows, so each
 * token's state is read once (the per-row form reads it MIX times). 256
 * threads; n % 4 == 0. */
constexpr uint32_t kMixTokens = 2;
template<uint32_t MIX>
__global__ __launch_bounds__(256) void hc_mixes_rows_kernel(
    const float* fn, const float* h, float* mixes, uint32_t n, uint32_t tokens,
    float eps) {
  constexpr uint32_t T = kMixTokens, V = MIX * T + T;
  const uint32_t t0 = blockIdx.x * T;
  const uint32_t n4 = n / 4;
  float acc[V] = {};
  for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
    float4 x[T];
#pragma unroll
    for (uint32_t t = 0; t < T; t++) {
      x[t] =
          t0 + t < tokens
              ? reinterpret_cast<const float4*>(h + (uint64_t)(t0 + t) * n)[i]
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      acc[MIX * T + t] +=
          x[t].x * x[t].x + x[t].y * x[t].y + x[t].z * x[t].z + x[t].w * x[t].w;
    }
#pragma unroll
    for (uint32_t j = 0; j < MIX; j++) {
      const float4 w = reinterpret_cast<const float4*>(fn + (uint64_t)j * n)[i];
#pragma unroll
      for (uint32_t t = 0; t < T; t++)
        acc[j * T + t] +=
            w.x * x[t].x + w.y * x[t].y + w.z * x[t].z + w.w * x[t].w;
    }
  }
  __shared__ float partial[V][8];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (uint32_t v = 0; v < V; v++) {
    float a = acc[v];
    a = ds41_wave_sum(a);
    if (lane == 0)
      partial[v][warp] = a;
  }
  __syncthreads();
  for (uint32_t v = threadIdx.x; v < MIX * T; v += blockDim.x) {
    const uint32_t t = v % T;
    if (t0 + t >= tokens)
      continue;
    float dot = 0.0f, ss = 0.0f;
    for (uint32_t w = 0; w < 8; w++) {
      dot += partial[v][w];
      ss += partial[MIX * T + t][w];
    }
    mixes[(uint64_t)(t0 + t) * MIX + v / T] = dot * rsqrtf(ss / (float)n + eps);
  }
}

/* Stream c of a token's expanded state at four channels: post_c y + sum_a
 * comb[a, c] h_a, in this order. Both state passes compute it, and the FFN
 * close may repeat what the attention close left unstored, so the order may
 * not follow either kernel's surroundings. */
__device__ __forceinline__ float4 hc_expand4(const float* post,
                                             const float* comb, uint32_t c,
                                             const float4& y,
                                             const float4 (&h)[4]) {
  const float pc = post[c];
  float4 v = make_float4(pc * y.x, pc * y.y, pc * y.z, pc * y.w);
#pragma unroll
  for (uint32_t a = 0; a < 4; a++) {
    const float w = comb[a * 4 + c];
    v.x = __builtin_fmaf(w, h[a].x, v.x);
    v.y = __builtin_fmaf(w, h[a].y, v.y);
    v.z = __builtin_fmaf(w, h[a].z, v.z);
    v.w = __builtin_fmaf(w, h[a].w, v.w);
  }
  return v;
}

/* Four channels of a normed row: FP32 into xn and rounded to FP16 (as
 * to_half_kernel) into half, whichever are set. */
__device__ __forceinline__ void store_row4(float* xn, _Float16* half,
                                           uint64_t at, const float4& v) {
  typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
  if (xn)
    *reinterpret_cast<float4*>(xn + at) = v;
  if (half)
    *reinterpret_cast<half4_t*>(half + at) =
        half4_t{(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
}

/* Batched pass over the mHC state (hc = 4) of kMixTokens tokens per block,
 * each thread taking two 4-channel groups of every copy: with kExpand the
 * state is first expanded, s = post y + comb^T h with y = y + sum_r x[r]
 * (as hc_expand_sum_kernel), and stored to h_out (when set);
 * then the mixes of s (as hc_mixes_rows_kernel) and the collapse
 * weight * RMSNorm(sum_c pre_c s_c) come from the same registers, so the
 * state is read once. */
/* MoE close (rows > 0): T = 1 keeps state registers within budget (zero
 * spills) and uses non-temporal loads/stores on the streaming state buffers so
 * the 2 MiB `fn` matrix stays resident in MALL cache. With kDeferred the
 * attention close before it stored no state: h still holds the state that
 * pass read, which is first expanded with its y0, post0 and comb0, and h_out
 * may be h (a thread writes only the channels it has read). */
template<bool kDeferred>
__global__ __launch_bounds__(640) void hc_state_pass_moe_kernel(
    const float* __restrict__ y, const float* __restrict__ x, uint32_t rows,
    const float* __restrict__ post, const float* __restrict__ comb,
    const float* __restrict__ y0, const float* __restrict__ post0,
    const float* __restrict__ comb0, const float* h, float* h_out,
    const float* __restrict__ pre, const float* __restrict__ norm_w,
    float* __restrict__ xn, _Float16* __restrict__ xn_half,
    const float* __restrict__ fn, float* __restrict__ mixes, uint32_t dim,
    uint32_t tokens, float eps) {
  constexpr uint32_t HC = 4, MIX = 24, G = 2;
  const uint32_t tok = blockIdx.x, groups = dim / 4, n = HC * dim;
  if (tok >= tokens)
    return;
  auto ld4_nt = [](const float4* p) -> float4 {
    return make_float4(
        __builtin_nontemporal_load(&p->x), __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z), __builtin_nontemporal_load(&p->w));
  };
  auto st4_nt = [](float4* p, float4 v) {
    __builtin_nontemporal_store(v.x, &p->x);
    __builtin_nontemporal_store(v.y, &p->y);
    __builtin_nontemporal_store(v.z, &p->z);
    __builtin_nontemporal_store(v.w, &p->w);
  };
  float4 st[G][HC], col[G];
  float acc_st = 0.0f, acc_col = 0.0f;
  const float4* ht = reinterpret_cast<const float4*>(h + (uint64_t)tok * n);
#pragma unroll
  for (uint32_t g = 0; g < G; g++) {
    const uint32_t q = threadIdx.x + g * blockDim.x;
    float4 yv =
        ld4_nt(reinterpret_cast<const float4*>(y + (uint64_t)tok * dim) + q);
    for (uint32_t r = 0; r < rows; r++) {
      const float4 xv = ld4_nt(reinterpret_cast<const float4*>(
                                   x + ((uint64_t)tok * rows + r) * dim) +
                               q);
      yv.x += xv.x, yv.y += xv.y, yv.z += xv.z, yv.w += xv.w;
    }
    float4 hv[HC];
#pragma unroll
    for (uint32_t a = 0; a < HC; a++)
      hv[a] = ld4_nt(ht + a * groups + q);
    if constexpr (kDeferred) {
      const float4 y0v =
          ld4_nt(reinterpret_cast<const float4*>(y0 + (uint64_t)tok * dim) + q);
      float4 sv[HC];
#pragma unroll
      for (uint32_t c = 0; c < HC; c++)
        sv[c] = hc_expand4(post0 + (uint64_t)tok * HC,
                           comb0 + (uint64_t)tok * HC * HC, c, y0v, hv);
#pragma unroll
      for (uint32_t c = 0; c < HC; c++)
        hv[c] = sv[c];
    }
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
      const float4 v = hc_expand4(post + (uint64_t)tok * HC,
                                  comb + (uint64_t)tok * HC * HC, c, yv, hv);
      st[g][c] = v;
      st4_nt(
          reinterpret_cast<float4*>(h_out + (uint64_t)tok * n) + c * groups + q,
          v);
    }
    float4 cv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t c = 0; c < HC; c++) {
      const float pc = pre[(uint64_t)tok * HC + c];
      const float4 xv = st[g][c];
      cv.x += pc * xv.x, cv.y += pc * xv.y, cv.z += pc * xv.z,
          cv.w += pc * xv.w;
      acc_st += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    col[g] = cv;
    acc_col += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
  }
  __shared__ float partial[MIX + 1][32];
  __shared__ float total[MIX + 1];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32,
                 warps = blockDim.x / 32;
  /* Finish xn before the fn loop so col[G] is dead during mix dots. */
  {
    float a = acc_col;
    a = ds41_wave_sum(a);
    if (lane == 0)
      partial[0][warp] = a;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (uint32_t w = 0; w < warps; w++)
      sum += partial[0][w];
    total[0] = rsqrtf(sum / (float)dim + eps);
  }
  __syncthreads();
  const float scale = total[0];
#pragma unroll
  for (uint32_t g = 0; g < G; g++) {
    const uint32_t q = threadIdx.x + g * blockDim.x;
    const float4 w = reinterpret_cast<const float4*>(norm_w)[q], v = col[g];
    store_row4(xn, xn_half, (uint64_t)tok * dim + 4 * q,
               make_float4(w.x * (v.x * scale), w.y * (v.y * scale),
                           w.z * (v.z * scale), w.w * (v.w * scale)));
  }
  __syncthreads();
#pragma unroll 1
  for (uint32_t j = 0; j < MIX; j++) {
    float dot = 0.0f;
#pragma unroll
    for (uint32_t g = 0; g < G; g++)
#pragma unroll
      for (uint32_t c = 0; c < HC; c++) {
        const float4 w = reinterpret_cast<const float4*>(
            fn + (uint64_t)j * n)[c * groups + threadIdx.x + g * blockDim.x];
        const float4 xv = st[g][c];
        dot += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
      }
    dot = ds41_wave_sum(dot);
    if (lane == 0)
      partial[j][warp] = dot;
  }
  {
    float a = acc_st;
    a = ds41_wave_sum(a);
    if (lane == 0)
      partial[MIX][warp] = a;
  }
  __syncthreads();
  for (uint32_t v = threadIdx.x; v < MIX + 1; v += blockDim.x) {
    float sum = 0.0f;
    for (uint32_t w = 0; w < warps; w++)
      sum += partial[v][w];
    total[v] = sum;
  }
  __syncthreads();
  if (threadIdx.x < MIX)
    mixes[(uint64_t)tok * MIX + threadIdx.x] =
        total[threadIdx.x] * rsqrtf(total[MIX] / (float)n + eps);
}

template<bool kExpand>
__global__ __launch_bounds__(1024) void hc_state_pass_kernel(
    const float* y, const float* x, uint32_t rows, const float* post,
    const float* comb, const float* h, float* h_out, const float* pre,
    const float* norm_w, float* xn, _Float16* xn_half, const float* fn,
    float* mixes, uint32_t dim, uint32_t tokens, float eps) {
  constexpr uint32_t T = kMixTokens, HC = 4, MIX = 24, G = 2;
  constexpr uint32_t V = T * (MIX + 2);  // per token: the mix dots, the state
                                         // and the collapse sums of squares
  const uint32_t t0 = blockIdx.x * T, groups = dim / 4, n = HC * dim;
  float4 st[T][G][HC], col[T][G];
  float acc[2 * T] = {};  // the state and the collapse sums of squares
#pragma unroll
  for (uint32_t t = 0; t < T; t++) {
    const bool live = t0 + t < tokens;
    const uint64_t tok = live ? t0 + t : 0;
    const float4* ht = reinterpret_cast<const float4*>(h + tok * n);
#pragma unroll
    for (uint32_t g = 0; g < G; g++) {
      const uint32_t q = threadIdx.x + g * blockDim.x;
      if constexpr (kExpand) {
        float4 yv = reinterpret_cast<const float4*>(y + tok * dim)[q];
        for (uint32_t r = 0; r < rows; r++) {
          const float4 xv =
              reinterpret_cast<const float4*>(x + (tok * rows + r) * dim)[q];
          yv.x += xv.x, yv.y += xv.y, yv.z += xv.z, yv.w += xv.w;
        }
        float4 hv[HC];
#pragma unroll
        for (uint32_t a = 0; a < HC; a++)
          hv[a] = ht[a * groups + q];
#pragma unroll
        for (uint32_t c = 0; c < HC; c++)
          st[t][g][c] =
              hc_expand4(post + tok * HC, comb + tok * HC * HC, c, yv, hv);
        if (live && h_out) {
#pragma unroll
          for (uint32_t c = 0; c < HC; c++)
            reinterpret_cast<float4*>(h_out + tok * n)[c * groups + q] =
                st[t][g][c];
        }
      } else {
#pragma unroll
        for (uint32_t c = 0; c < HC; c++)
          st[t][g][c] = ht[c * groups + q];
      }
      if (!live) {
#pragma unroll
        for (uint32_t c = 0; c < HC; c++)
          st[t][g][c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (uint32_t c = 0; c < HC; c++) {
        const float pc = live ? pre[tok * HC + c] : 0.0f;
        const float4 x = st[t][g][c];
        v.x += pc * x.x, v.y += pc * x.y, v.z += pc * x.z, v.w += pc * x.w;
        acc[t] += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
      }
      col[t][g] = v;
      acc[T + t] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  __shared__ float partial[V][32];
  __shared__ float total[V];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32,
                 warps = blockDim.x / 32;
  /* One copy of the mix body (the kernel's code stays within the
   * instruction cache), each mix reduced across the wave in turn. */
#pragma unroll 1
  for (uint32_t j = 0; j < MIX; j++) {
    float dot[T] = {};
#pragma unroll
    for (uint32_t g = 0; g < G; g++)
#pragma unroll
      for (uint32_t c = 0; c < HC; c++) {
        const float4 w = reinterpret_cast<const float4*>(
            fn + (uint64_t)j * n)[c * groups + threadIdx.x + g * blockDim.x];
#pragma unroll
        for (uint32_t t = 0; t < T; t++) {
          const float4 x = st[t][g][c];
          dot[t] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
      }
#pragma unroll
    for (uint32_t t = 0; t < T; t++) {
      float a = dot[t];
      a = ds41_wave_sum(a);
      if (lane == 0)
        partial[j * T + t][warp] = a;
    }
  }
#pragma unroll
  for (uint32_t v = MIX * T; v < V; v++) {
    float a = acc[v - MIX * T];
    a = ds41_wave_sum(a);
    if (lane == 0)
      partial[v][warp] = a;
  }
  __syncthreads();
  for (uint32_t v = threadIdx.x; v < V; v += blockDim.x) {
    float sum = 0.0f;
    for (uint32_t w = 0; w < warps; w++)
      sum += partial[v][w];
    total[v] = sum;
  }
  __syncthreads();
  for (uint32_t v = threadIdx.x; v < MIX * T; v += blockDim.x) {
    const uint32_t t = v % T;
    if (t0 + t < tokens)
      mixes[(uint64_t)(t0 + t) * MIX + v / T] =
          total[v] * rsqrtf(total[MIX * T + t] / (float)n + eps);
  }
#pragma unroll
  for (uint32_t t = 0; t < T; t++) {
    if (t0 + t >= tokens)
      continue;
    const float scale = rsqrtf(total[MIX * T + T + t] / (float)dim + eps);
#pragma unroll
    for (uint32_t g = 0; g < G; g++) {
      const uint32_t q = threadIdx.x + g * blockDim.x;
      const float4 w = reinterpret_cast<const float4*>(norm_w)[q],
                   v = col[t][g];
      store_row4(xn, xn_half, (uint64_t)(t0 + t) * dim + 4 * q,
                 make_float4(w.x * (v.x * scale), w.y * (v.y * scale),
                             w.z * (v.z * scale), w.w * (v.w * scale)));
    }
  }
}

__device__ __forceinline__ float sigmoidf(float x) {
  return 1.0f / (1.0f + expf(-x));
}

/* Thread per token. */
/* hc is a template constant so the matrix stays in registers; a runtime
 * bound puts it in scratch memory (90 us per call at hc = 4). */
template<uint32_t hc>
__device__ __forceinline__ void sinkhorn_token(const float* mixes,
                                               const float* scale,
                                               const float* base, float* pre,
                                               float* post, float* comb,
                                               uint32_t iters, float eps) {
  float c[hc][hc];
#pragma unroll
  for (uint32_t i = 0; i < hc; i++) {
    pre[i] = sigmoidf(mixes[i] * scale[0] + base[i]) + eps;
    post[i] = 2.0f * sigmoidf(mixes[hc + i] * scale[1] + base[hc + i]);
  }
#pragma unroll
  for (uint32_t a = 0; a < hc; a++) {
    float m = -INFINITY;
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      c[a][b] =
          mixes[2 * hc + a * hc + b] * scale[2] + base[2 * hc + a * hc + b];
      m = fmaxf(m, c[a][b]);
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      c[a][b] = expf(c[a][b] - m);
      sum += c[a][b];
    }
#pragma unroll
    for (uint32_t b = 0; b < hc; b++)
      c[a][b] = c[a][b] / sum + eps;
  }
  auto normalize_columns = [&] {
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t a = 0; a < hc; a++)
        sum += c[a][b];
#pragma unroll
      for (uint32_t a = 0; a < hc; a++)
        c[a][b] /= sum + eps;
    }
  };
  normalize_columns();
  for (uint32_t it = 1; it < iters; it++) {
#pragma unroll
    for (uint32_t a = 0; a < hc; a++) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t b = 0; b < hc; b++)
        sum += c[a][b];
#pragma unroll
      for (uint32_t b = 0; b < hc; b++)
        c[a][b] /= sum + eps;
    }
    normalize_columns();
  }
#pragma unroll
  for (uint32_t a = 0; a < hc; a++)
#pragma unroll
    for (uint32_t b = 0; b < hc; b++)
      comb[a * hc + b] = c[a][b];
}

/* Batched form. It keeps its own copy of sinkhorn_token's arithmetic: under
 * fast-math, calling the shared function rounds differently and moved the
 * batched 3K scores. */
template<uint32_t hc>
__global__ void hc_sinkhorn_kernel(const float* all_mixes, const float* scale,
                                   const float* base, float* all_pre,
                                   float* all_post, float* all_comb,
                                   uint32_t iters, float eps, uint32_t n) {
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n)
    return;
  const float* mixes = all_mixes + (uint64_t)t * (2 * hc + hc * hc);
  float* pre = all_pre + (uint64_t)t * hc;
  float* post = all_post + (uint64_t)t * hc;
  float* comb = all_comb + (uint64_t)t * hc * hc;
  float c[hc][hc];
#pragma unroll
  for (uint32_t i = 0; i < hc; i++) {
    pre[i] = sigmoidf(mixes[i] * scale[0] + base[i]) + eps;
    post[i] = 2.0f * sigmoidf(mixes[hc + i] * scale[1] + base[hc + i]);
  }
#pragma unroll
  for (uint32_t a = 0; a < hc; a++) {
    float m = -INFINITY;
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      c[a][b] =
          mixes[2 * hc + a * hc + b] * scale[2] + base[2 * hc + a * hc + b];
      m = fmaxf(m, c[a][b]);
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      c[a][b] = expf(c[a][b] - m);
      sum += c[a][b];
    }
#pragma unroll
    for (uint32_t b = 0; b < hc; b++)
      c[a][b] = c[a][b] / sum + eps;
  }
  auto normalize_columns = [&] {
#pragma unroll
    for (uint32_t b = 0; b < hc; b++) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t a = 0; a < hc; a++)
        sum += c[a][b];
#pragma unroll
      for (uint32_t a = 0; a < hc; a++)
        c[a][b] /= sum + eps;
    }
  };
  normalize_columns();
  for (uint32_t it = 1; it < iters; it++) {
#pragma unroll
    for (uint32_t a = 0; a < hc; a++) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t b = 0; b < hc; b++)
        sum += c[a][b];
#pragma unroll
      for (uint32_t b = 0; b < hc; b++)
        c[a][b] /= sum + eps;
    }
    normalize_columns();
  }
#pragma unroll
  for (uint32_t a = 0; a < hc; a++)
#pragma unroll
    for (uint32_t b = 0; b < hc; b++)
      comb[a * hc + b] = c[a][b];
}

/* Small batches: each mix row of each token is split over kMixSlices blocks
 * with 16-byte loads, unrolled so a thread's loads are in flight together.
 * Blocks leave partial sums in g_mix_dot and g_mix_ss; the last block to finish
 * a token (counted in g_mix_done, which it resets) reduces them and runs that
 * token's Sinkhorn. Launches with the same set of slots must never overlap:
 * that can also spoil the counts for the next launches. Set 0 serves the null
 * stream, set 1 a side stream. */
constexpr uint32_t kMixSmallTokens = 16;
constexpr uint32_t kMixSmallThreads = 256;
constexpr uint32_t kMixSlices = 8;
constexpr uint32_t kMixMax = 24;
constexpr uint32_t kMixSlots = DS41_V41_MIX_UNORDERED_ROWS;
constexpr uint32_t kMixSets = 2;
__device__ uint32_t g_mix_done[kMixSets][kMixSlots];
__device__ float g_mix_dot[kMixSets][kMixSlots][kMixMax * kMixSlices];
__device__ float g_mix_ss[kMixSets][kMixSlots][kMixMax * kMixSlices];

/* This block's slice of token t's mixes; the block that finishes the token
 * returns true and holds its first `rows` mixes in `mixes`. */
__device__ __forceinline__ bool mix_small_rows(const float* fn, const float* h,
                                               uint32_t rows, uint32_t n,
                                               float eps, uint32_t set,
                                               float* mixes) {
  const uint32_t t = blockIdx.y;
  const uint32_t row = blockIdx.x / kMixSlices;
  const uint32_t slice = blockIdx.x % kMixSlices;
  const uint32_t n4 = n / 4;
  const uint32_t per = (n4 + kMixSlices - 1) / kMixSlices;
  const uint32_t end = min(n4, (slice + 1) * per);
  const float4* r = reinterpret_cast<const float4*>(fn + (uint64_t)row * n);
  const float4* x = reinterpret_cast<const float4*>(h + (uint64_t)t * n);
  float dot = 0.0f;
  float ss = 0.0f;
#pragma unroll 4
  for (uint32_t i = slice * per + threadIdx.x; i < end; i += kMixSmallThreads) {
    const float4 w = r[i];
    const float4 v = x[i];
    dot += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  dot = block_sum(dot);
  ss = block_sum(ss);
  __shared__ bool last;
  if (threadIdx.x == 0) {
    g_mix_dot[set][t][blockIdx.x] = dot;
    g_mix_ss[set][t][blockIdx.x] = ss;
    __threadfence();
    last = atomicAdd(&g_mix_done[set][t], 1u) == rows * kMixSlices - 1;
  }
  __syncthreads();
  if (!last)
    return false;
  __threadfence();
  if (threadIdx.x < rows) {
    float d = 0.0f, q = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kMixSlices; k++) {
      d += __hip_atomic_load(&g_mix_dot[set][t][threadIdx.x * kMixSlices + k],
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      q += __hip_atomic_load(&g_mix_ss[set][t][k], __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
    }
    mixes[threadIdx.x] = d * rsqrtf(q / (float)n + eps);
  }
  __syncthreads();
  if (threadIdx.x == 0)
    g_mix_done[set][t] = 0;
  return true;
}

template<uint32_t hc>
__global__ void __launch_bounds__(kMixSmallThreads)
    hc_mix_small_kernel(const float* fn, const float* h, const float* scale,
                        const float* base, float* all_mixes, float* all_pre,
                        float* all_post, float* all_comb, uint32_t n, float eps,
                        uint32_t iters, float hc_eps, uint32_t set,
                        const uint32_t* after, uint32_t count) {
  if (after)
    ds41_ticket_wait(after, count);
  constexpr uint32_t kMix = 2 * hc + hc * hc;
  static_assert(kMix <= kMixMax, "mix rows");
  __shared__ float mixes[kMix];
  if (!mix_small_rows(fn, h, kMix, n, eps, set, mixes))
    return;
  const uint32_t t = blockIdx.y;
  if (threadIdx.x < kMix)
    all_mixes[(uint64_t)t * kMix + threadIdx.x] = mixes[threadIdx.x];
  if (threadIdx.x != 0)
    return;
  sinkhorn_token<hc>(mixes, scale, base, all_pre + (uint64_t)t * hc,
                     all_post + (uint64_t)t * hc,
                     all_comb + (uint64_t)t * hc * hc, iters, hc_eps);
}

/* `rows` of the mixes alone, packed per token. */
__global__ void __launch_bounds__(kMixSmallThreads)
    hc_mix_rows_kernel(const float* fn, const float* h, float* out,
                       uint32_t rows, uint32_t n, float eps,
                       const uint32_t* after, uint32_t count) {
  if (after)
    ds41_ticket_wait(after, count);
  __shared__ float mixes[kMixMax];
  if (mix_small_rows(fn, h, rows, n, eps, 0, mixes) && threadIdx.x < rows)
    out[blockIdx.y * rows + threadIdx.x] = mixes[threadIdx.x];
}

/* What hc_mix_small_kernel does once a token's mixes are there. */
template<uint32_t hc>
__global__ void __launch_bounds__(32)
    hc_mix_finish_kernel(const float* all_mixes, const float* scale,
                         const float* base, float* all_pre, float* all_post,
                         float* all_comb, uint32_t n, uint32_t iters,
                         float hc_eps, const uint32_t* after, uint32_t count) {
  if (after)
    ds41_ticket_wait(after, count);
  const uint32_t t = threadIdx.x;
  if (t < n)
    sinkhorn_token<hc>(all_mixes + t * (2 * hc + hc * hc), scale, base,
                       all_pre + t * hc, all_post + t * hc,
                       all_comb + t * hc * hc, iters, hc_eps);
}

/* Block per token; each thread keeps its kPer collapsed values in registers
 * between the sum of squares and the scaled store, so every load of a row is
 * issued up front instead of one per loop iteration. */
constexpr uint32_t kCollapseThreads = 1024;
constexpr uint32_t kCollapsePer = 8;
/* The routed rows a decode MoE sum adds (the model's top-k). */
constexpr uint32_t kCollapseRows = 6;

template<uint32_t kHcN>
__global__ void __launch_bounds__(kCollapseThreads)
    hc_collapse_norm_kernel(const float* h, const float* pre,
                            const float* weight, float* out, uint32_t dim,
                            float eps) {
  const uint64_t t = blockIdx.x;
  const float* ht = h + t * kHcN * dim;
  float p[kHcN];
#pragma unroll
  for (uint32_t c = 0; c < kHcN; c++)
    p[c] = pre[t * kHcN + c];
  float v[kCollapsePer];
  float ss = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kCollapsePer; j++) {
    const uint32_t i = threadIdx.x + j * kCollapseThreads;
    float acc = 0.0f;
    if (i < dim) {
#pragma unroll
      for (uint32_t c = 0; c < kHcN; c++)
        acc += p[c] * ht[(uint64_t)c * dim + i];
    }
    v[j] = acc;
    ss += acc * acc;
  }
  const float scale = rsqrtf(block_sum(ss) / (float)dim + eps);
#pragma unroll
  for (uint32_t j = 0; j < kCollapsePer; j++) {
    const uint32_t i = threadIdx.x + j * kCollapseThreads;
    if (i < dim)
      out[t * dim + i] = weight[i] * (v[j] * scale);
  }
}

/* DSpark acceptance head for one row: sigmoid(w . [collapse(h, pre); m] + b),
 * the collapse before its RMSNorm and m the row's Markov W1 input. */
__global__ void __launch_bounds__(kCollapseThreads)
    dspark_confidence_kernel(const float* h, const float* pre,
                             const float* markov_x, const float* w,
                             const float* bias, uint32_t dim, uint32_t rank,
                             uint32_t row, float* out) {
  const float* ht = h + (uint64_t)row * 4 * dim;
  float p[4];
#pragma unroll
  for (uint32_t c = 0; c < 4; c++)
    p[c] = pre[row * 4 + c];
  float acc = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < 4; c++)
      v += p[c] * ht[(uint64_t)c * dim + i];
    acc += v * w[i];
  }
  for (uint32_t i = threadIdx.x; i < rank; i += blockDim.x)
    acc += markov_x[i] * w[dim + i];
  acc = block_sum(acc);
  if (threadIdx.x == 0)
    out[row] = 1.0f / (1.0f + expf(-(acc + (bias ? *bias : 0.0f))));
}

/* Exact target draws (ds41_v41_sample_row). Blocks own contiguous token
 * spans: per-span maxima, then per-span FP64 softmax sums, then one block
 * locates the draw's span and walks it in token order. */
constexpr uint32_t kSampleBlocks = 128, kSampleThreads = 256, kSamplePer = 8;
/* Softmax terms above this stay nonzero after normalization by any total
 * of at most 2^17 (the vocabulary); smaller terms may round to zero. */
constexpr double kSampleTiny = 1e-300;

struct SampleScratch {
  ds41_v41_sample_result result;
  float max[kSampleBlocks];
  int32_t arg[kSampleBlocks];
  int32_t big[kSampleBlocks];
  double sum[kSampleBlocks];
  /* With a mask: the unmasked row's per-span maxima, for the argmax. */
  float raw_max[kSampleBlocks];
  int32_t raw_arg[kSampleBlocks];
};
static_assert(sizeof(SampleScratch) <= DS41_V41_SAMPLE_SCRATCH_BYTES);

/* Larger finite logit, lower token on ties; a < 0 is empty. */
__device__ bool sample_better(float v, int32_t a, float best, int32_t best_a) {
  return a >= 0 && (best_a < 0 || v > best || (v == best && a < best_a));
}

/* Logit i of the row the draw sees: -inf where `mask` (32 tokens per word,
 * bit i % 32 of word i / 32) excludes i, as the host's constrained logits. */
__device__ __forceinline__ float sample_logit(const float* logits,
                                              const uint32_t* mask,
                                              uint32_t i) {
  return !mask || (mask[i >> 5] >> (i & 31) & 1u) ? logits[i] : -INFINITY;
}

__device__ void sample_span(uint32_t n, uint32_t b, uint32_t* lo,
                            uint32_t* hi) {
  const uint32_t span = (n + kSampleBlocks - 1) / kSampleBlocks;
  *lo = min(n, b * span);
  *hi = min(n, *lo + span);
}

/* The span's largest finite logit and its token, of the masked row and,
 * with a mask, of the unmasked row too. */
__global__ void __launch_bounds__(kSampleThreads)
    sample_max_kernel(const float* logits, const uint32_t* mask, uint32_t n,
                      SampleScratch* s) {
  __shared__ float sv[kSampleThreads], rv[kSampleThreads];
  __shared__ int32_t sa[kSampleThreads], ra[kSampleThreads];
  uint32_t lo, hi;
  sample_span(n, blockIdx.x, &lo, &hi);
  float v = -INFINITY, w = -INFINITY;
  int32_t a = -1, b = -1;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kSampleThreads) {
    const float x = logits[i];
    if (!isfinite(x))
      continue;
    if (sample_better(x, (int32_t)i, w, b))
      w = x, b = (int32_t)i;
    if (isfinite(sample_logit(logits, mask, i)) &&
        sample_better(x, (int32_t)i, v, a))
      v = x, a = (int32_t)i;
  }
  sv[threadIdx.x] = v;
  sa[threadIdx.x] = a;
  rv[threadIdx.x] = w;
  ra[threadIdx.x] = b;
  __syncthreads();
  for (uint32_t o = kSampleThreads / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o &&
        sample_better(sv[threadIdx.x + o], sa[threadIdx.x + o], sv[threadIdx.x],
                      sa[threadIdx.x]))
      sv[threadIdx.x] = sv[threadIdx.x + o],
      sa[threadIdx.x] = sa[threadIdx.x + o];
    if (threadIdx.x < o &&
        sample_better(rv[threadIdx.x + o], ra[threadIdx.x + o], rv[threadIdx.x],
                      ra[threadIdx.x]))
      rv[threadIdx.x] = rv[threadIdx.x + o],
      ra[threadIdx.x] = ra[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s->max[blockIdx.x] = sv[0], s->arg[blockIdx.x] = sa[0];
    s->raw_max[blockIdx.x] = rv[0], s->raw_arg[blockIdx.x] = ra[0];
  }
}

__device__ void sample_global_max(const float* max, const int32_t* arg,
                                  float* v, int32_t* a) {
  *v = -INFINITY;
  *a = -1;
  for (uint32_t b = 0; b < kSampleBlocks; b++)
    if (sample_better(max[b], arg[b], *v, *a))
      *v = max[b], *a = arg[b];
}

/* The host's softmax term of a finite logit. */
__device__ double sample_term(float x, double mx, double t) {
  return isfinite(x) ? exp(((double)x - mx) / t) : 0.0;
}

__global__ void __launch_bounds__(kSampleThreads)
    sample_sum_kernel(const float* logits, const uint32_t* mask, uint32_t n,
                      float temperature, SampleScratch* s) {
  __shared__ double ss[kSampleThreads];
  __shared__ int32_t sb[kSampleThreads];
  __shared__ float smax;
  if (threadIdx.x == 0) {
    int32_t a;
    sample_global_max(s->max, s->arg, &smax, &a);
  }
  __syncthreads();
  uint32_t lo, hi;
  sample_span(n, blockIdx.x, &lo, &hi);
  const double mx = smax, t = temperature;
  double sum = 0.0;
  int32_t big = 0;
  if (isfinite(smax))
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kSampleThreads) {
      const double e = sample_term(sample_logit(logits, mask, i), mx, t);
      sum += e;
      big += e > kSampleTiny;
    }
  ss[threadIdx.x] = sum;
  sb[threadIdx.x] = big;
  __syncthreads();
  for (uint32_t o = kSampleThreads / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o)
      ss[threadIdx.x] += ss[threadIdx.x + o],
          sb[threadIdx.x] += sb[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    s->sum[blockIdx.x] = ss[0], s->big[blockIdx.x] = sb[0];
}

__global__ void __launch_bounds__(kSampleThreads)
    sample_pick_kernel(const float* logits, const uint32_t* mask, uint32_t n,
                       const ds41_v41_proposal* q, float temperature, double u,
                       double u2, SampleScratch* s) {
  __shared__ double scan[kSampleThreads];
  __shared__ double sh_total, sh_residual, sh_start;
  __shared__ float sh_max;
  __shared__ int32_t sh_owner, sh_found, sh_last, sh_done, sh_qsize;
  __shared__ int32_t sh_qid[8];
  __shared__ double sh_qp[8];
  if (threadIdx.x == 0) {
    ds41_v41_sample_result r{-1, 0, 1, 0, -1};
    int32_t arg;
    sample_global_max(s->max, s->arg, &sh_max, &arg);
    r.argmax = arg;
    if (mask) {
      float raw;
      sample_global_max(s->raw_max, s->raw_arg, &raw, &r.argmax);
    }
    double total = 0.0;
    int32_t big = 0;
    for (uint32_t b = 0; b < kSampleBlocks; b++)
      total += s->sum[b], big += s->big[b];
    const double mx = sh_max, t = temperature;
    const int32_t qsize = q && q->size > 1 ? (int32_t)min(q->size, 8u) : 0;
    sh_qsize = qsize;
    sh_done = 1;
    sh_total = total;
    if (arg < 0 || !(total > 0.0)) {
      r.degenerate = 1;
    } else if (qsize) {
      /* p/q acceptance of the proposal's token. */
      double qd = 0.0;
      int32_t q_big = 0;
      for (int32_t k = 0; k < qsize; k++) {
        sh_qid[k] = q->ids[k];
        sh_qp[k] = (double)((float)q->masses[k] / 16777216.0f);
        if (qd == 0.0 && q->ids[k] == q->token)
          qd = sh_qp[k];
        q_big += q->ids[k] >= 0 && (uint32_t)q->ids[k] < n &&
                 sample_term(sample_logit(logits, mask, q->ids[k]), mx, t) >
                     kSampleTiny;
      }
      const double pd =
          q->token >= 0 && (uint32_t)q->token < n
              ? sample_term(sample_logit(logits, mask, q->token), mx, t) / total
              : 0.0;
      if (u * qd < pd) {
        r.token = q->token;
        r.accepted = 1;
      } else if (big - q_big < 2) {
        r.uniforms = 2;
        r.degenerate = 1;
      } else {
        /* Residual mass per span: p minus min(p, q) at the proposal's tokens.
         */
        r.uniforms = 2;
        double residual = 0.0;
        for (uint32_t b = 0; b < kSampleBlocks; b++)
          residual += s->sum[b] / total;
        for (int32_t k = 0; k < qsize; k++) {
          const double p =
              sample_term(sample_logit(logits, mask, sh_qid[k]), mx, t) / total;
          residual -= fmin(p, sh_qp[k]);
        }
        sh_residual = residual;
        sh_done = !(residual > 0.0);
        r.degenerate = sh_done;
      }
    } else if (big < 2) {
      r.degenerate = 1;
    } else {
      sh_done = 0;
    }
    if (!sh_done) {
      /* The span holding the draw: subtract span masses in token order. */
      const double target = qsize ? u2 : u;
      double left = target;
      int32_t owner = -1, last = -1;
      for (uint32_t b = 0; b < kSampleBlocks; b++) {
        uint32_t lo, hi;
        sample_span(n, b, &lo, &hi);
        double w = s->sum[b] / total;
        for (int32_t k = 0; qsize && k < qsize; k++)
          if ((uint32_t)sh_qid[k] >= lo && (uint32_t)sh_qid[k] < hi)
            w -=
                fmin(sample_term(sample_logit(logits, mask, sh_qid[k]), mx, t) /
                         total,
                     sh_qp[k]);
        if (qsize)
          w /= sh_residual;
        if (!(w > 0.0))
          continue;
        last = (int32_t)b;
        if (left - w < 0.0) {
          owner = (int32_t)b;
          break;
        }
        left -= w;
      }
      sh_owner = owner >= 0 ? owner : last;
      sh_start = owner >= 0 ? left : INFINITY;
      if (sh_owner < 0)
        r.degenerate = sh_done = 1;
    }
    s->result = r;
  }
  __syncthreads();
  if (sh_done)
    return;
  /* Walk the owning span in token order: per-thread runs of kSamplePer
   * tokens, an exclusive scan of their masses, then each run's draw. */
  uint32_t lo, hi;
  sample_span(n, (uint32_t)sh_owner, &lo, &hi);
  const double mx = sh_max, t = temperature, total = sh_total;
  const int32_t qsize = sh_qsize;
  const auto mass = [&](uint32_t i) {
    double p = sample_term(sample_logit(logits, mask, i), mx, t) / total;
    if (!qsize || p == 0.0)
      return p;
    for (int32_t k = 0; k < qsize; k++)
      if ((uint32_t)sh_qid[k] == i)
        p = fmax(p - sh_qp[k], 0.0);
    return p / sh_residual;
  };
  const uint32_t first = lo + threadIdx.x * kSamplePer;
  double run[kSamplePer];
  double local = 0.0;
#pragma unroll
  for (uint32_t j = 0; j < kSamplePer; j++) {
    run[j] = first + j < hi ? mass(first + j) : 0.0;
    local += run[j];
  }
  scan[threadIdx.x] = local;
  if (threadIdx.x == 0)
    sh_found = INT32_MAX, sh_last = -1;
  __syncthreads();
  for (uint32_t o = 1; o < kSampleThreads; o <<= 1) {
    const double add = threadIdx.x >= o ? scan[threadIdx.x - o] : 0.0;
    __syncthreads();
    scan[threadIdx.x] += add;
    __syncthreads();
  }
  double left = sh_start - (scan[threadIdx.x] - local);
  int32_t found = -1, last = -1;
#pragma unroll
  for (uint32_t j = 0; j < kSamplePer; j++) {
    if (!(run[j] > 0.0))
      continue;
    last = (int32_t)(first + j);
    left -= run[j];
    if (found < 0 && left < 0.0)
      found = (int32_t)(first + j);
  }
  if (found >= 0)
    atomicMin(&sh_found, found);
  if (last >= 0)
    atomicMax(&sh_last, last);
  __syncthreads();
  if (threadIdx.x == 0)
    s->result.token = sh_found != INT32_MAX ? sh_found : sh_last;
}

/* hc_expand of y = extra + sum_r x[r]. */
__global__ void hc_expand_sum_kernel(const float* x, const float* extra,
                                     uint32_t rows, const float* residual,
                                     const float* post, const float* comb,
                                     float* out, uint32_t hc, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const uint64_t t = blockIdx.y;
  float y = extra ? extra[t * dim + i] : 0.0f;
  for (uint32_t r = 0; r < rows; r++)
    y += x[(t * rows + r) * dim + i];
  const float* rt = residual + t * hc * dim;
  const float* ct = comb + t * hc * hc;
  float* ot = out + t * hc * dim;
  for (uint32_t b = 0; b < hc; b++) {
    float acc = post[t * hc + b] * y;
    for (uint32_t a = 0; a < hc; a++)
      acc += ct[a * hc + b] * rt[(uint64_t)a * dim + i];
    ot[(uint64_t)b * dim + i] = acc;
  }
}

/* y = extra + sum_r x[r], summed as hc_expand_sum_kernel sums it: a TP2 rank
 * sums its own columns, and the gathered rows equal the one-rank sum. */
__global__ void slot_sum_kernel(const float* x, const float* extra,
                                uint32_t rows, float* out, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const uint64_t t = blockIdx.y;
  float y = extra ? extra[t * dim + i] : 0.0f;
  for (uint32_t r = 0; r < rows; r++)
    y += x[(t * rows + r) * dim + i];
  out[t * dim + i] = y;
}

__global__ void hc_expand_kernel(const float* y, const float* residual,
                                 const float* post, const float* comb,
                                 float* out, uint32_t hc, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const uint64_t t = blockIdx.y;
  const float* rt = residual + t * hc * dim;
  const float* ct = comb + t * hc * hc;
  float* ot = out + t * hc * dim;
  const float yt = y[t * dim + i];
  for (uint32_t b = 0; b < hc; b++) {
    float acc = post[t * hc + b] * yt;
    for (uint32_t a = 0; a < hc; a++)
      acc += ct[a * hc + b] * rt[(uint64_t)a * dim + i];
    ot[(uint64_t)b * dim + i] = acc;
  }
}

/* Thread per channel; tokens in order, since groups span the frontier. */
__global__ void compress_pool_kernel(const float* kv, const float* score,
                                     float* state_kv, float* state_score,
                                     uint32_t pos0, uint32_t n, uint32_t ratio,
                                     float* out, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  uint32_t emitted = 0;
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t pos = pos0 + t;
    const uint32_t slot = pos % ratio;
    state_kv[(uint64_t)slot * dim + i] = kv[(uint64_t)t * dim + i];
    state_score[(uint64_t)slot * dim + i] = score[(uint64_t)t * dim + i];
    if ((pos + 1) % ratio != 0)
      continue;
    float m = -INFINITY;
    for (uint32_t s = 0; s < ratio; s++)
      m = fmaxf(m, state_score[(uint64_t)s * dim + i]);
    float sum = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0; s < ratio; s++) {
      const float e = expf(state_score[(uint64_t)s * dim + i] - m);
      sum += e;
      acc += e * state_kv[(uint64_t)s * dim + i];
    }
    out[(uint64_t)emitted++ * dim + i] = acc / sum;
  }
}

/* compress_pool_kernel (from ratio 2 on) and what the rows it completes go
 * through, for a few tokens in one workgroup. */
__global__ void __launch_bounds__(kThreads)
    compress_rows_kernel(const float* kv, const float* score, float* state_kv,
                         float* state_score, uint32_t pos0, uint32_t n,
                         uint32_t ratio, const float* weight, float eps,
                         float* latent, uint32_t dim, uint32_t rope_dim,
                         const float* inv_freq, uint8_t* codes, uint8_t* scales,
                         ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  __shared__ float row[kQkvMaxKv];
  uint64_t emitted = 0;
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t pos = pos0 + t;
    if (ratio == 1) {
      for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
        row[i] = kv[(uint64_t)t * dim + i];
    } else {
      const uint32_t slot = pos % ratio;
      for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        state_kv[(uint64_t)slot * dim + i] = kv[(uint64_t)t * dim + i];
        state_score[(uint64_t)slot * dim + i] = score[(uint64_t)t * dim + i];
      }
      if ((pos + 1) % ratio != 0)
        continue;
      for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float m = -INFINITY;
        for (uint32_t s = 0; s < ratio; s++)
          m = fmaxf(m, state_score[(uint64_t)s * dim + i]);
        float sum = 0.0f;
        float acc = 0.0f;
        for (uint32_t s = 0; s < ratio; s++) {
          const float e = expf(state_score[(uint64_t)s * dim + i] - m);
          sum += e;
          acc += e * state_kv[(uint64_t)s * dim + i];
        }
        row[i] = acc / sum;
      }
    }
    norm_fp4_row<16, true>(row, dim, weight, eps, latent + emitted * dim,
                           rope_dim, inv_freq, pos / ratio * ratio,
                           codes + emitted * dim / 2,
                           scales + emitted * dim / 16);
    emitted++;
  }
  ds41_steps_post(steps);
}

/* Block (key tile, token); one thread per key; the query heads live in shared
 * memory. */
__global__ void indexer_score_kernel(const float* q, ds41_fp4_rows keys,
                                     const float* w, float w_scale,
                                     float* score, uint64_t score_stride,
                                     uint32_t pos0, uint32_t ratio,
                                     uint32_t heads, uint32_t head_dim) {
  const uint32_t token = blockIdx.y;
  const uint32_t len = comp_len(pos0 + token, ratio);
  if (blockIdx.x * blockDim.x >= len)
    return;
  extern __shared__ float sq[];
  const float* qt = q + (uint64_t)token * heads * head_dim;
  for (uint32_t i = threadIdx.x; i < heads * head_dim; i += blockDim.x)
    sq[i] = qt[i];
  __shared__ float sw[64];
  for (uint32_t i = threadIdx.x; i < heads; i += blockDim.x)
    sw[i] = w[(uint64_t)token * heads + i] * w_scale;
  __syncthreads();
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= len)
    return;
  float acc = 0.0f;
  for (uint32_t h = 0; h < heads; h++) {
    float dot = 0.0f;
    for (uint32_t d = 0; d < head_dim; d++)
      dot += sq[h * head_dim + d] * ik_value(keys, j, d, head_dim);
    acc += fmaxf(dot, 0.0f) * sw[h];
  }
  score[token * score_stride + j] = acc;
}

/* Small batches with head_dim 128 and 32 heads: a block takes 64 keys,
 * staged in padded shared memory by coalesced loads; thread (key, group)
 * computes the fp32 dots of heads 8 * group .. 8 * group + 7 against the
 * queries (float4 broadcasts), and the four groups' relu-weighted sums are
 * added in shared memory. Grid (ceil(len / 64), n). */
constexpr uint32_t kScoreHeads = 32;
constexpr uint32_t kScoreSmallTokens = 4;
constexpr uint32_t kScoreKeys = 64;

/* The arithmetic both kernels of a few tokens share, in one written order:
 * -ffast-math would otherwise choose one for each of them. score_dot4 adds four
 * products to a head's dot, score_group weights eight heads, score_total adds
 * the four groups. */
__device__ __forceinline__ float score_dot4(float dot, float4 q, float4 k) {
#pragma clang fp reassociate(off) contract(off)
  return __builtin_fmaf(
      q.w, k.w,
      __builtin_fmaf(q.z, k.z,
                     __builtin_fmaf(q.y, k.y, __builtin_fmaf(q.x, k.x, dot))));
}
__device__ __forceinline__ float score_group(const float* dot,
                                             const float* weight) {
#pragma clang fp reassociate(off) contract(off)
  float acc = fmaxf(dot[0], 0.0f) * weight[0];
#pragma unroll
  for (uint32_t h = 1; h < 8; h++)
    acc = __builtin_fmaf(fmaxf(dot[h], 0.0f), weight[h], acc);
  return acc;
}
__device__ __forceinline__ float score_total(float a, float b, float c,
                                             float d) {
#pragma clang fp reassociate(off) contract(off)
  return ((a + d) + c) + b;
}

template<bool Compact>
__device__ __forceinline__ void indexer_score_small(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, uint32_t pos0, uint32_t ratio,
    const uint32_t* candidates, uint32_t candidate_stride) {
  constexpr uint32_t DIM = 128, D4 = DIM / 4, PITCH4 = D4 + 1,
                     GROUPS = 256 / kScoreKeys, HG = kScoreHeads / GROUPS;
  const uint32_t token = blockIdx.y;
  const uint32_t len = comp_len(pos0 + token, ratio);
  const uint32_t key0 = blockIdx.x * kScoreKeys;
  const uint32_t slots =
      Compact ? min((len + 7) / 8, candidate_stride) * 8 : len;
  if (key0 >= slots)
    return;
  const auto source_key = [&](uint32_t key) {
    if constexpr (Compact)
      return candidates[(uint64_t)token * candidate_stride + key / 8] * 8 +
             key % 8;
    return key;
  };
  __shared__ float4 sk[kScoreKeys * PITCH4];
  __shared__ float4 sq[kScoreHeads * D4];
  __shared__ float sw[kScoreHeads];
  __shared__ float part[GROUPS][kScoreKeys];
  const float4* qt =
      reinterpret_cast<const float4*>(q + (uint64_t)token * kScoreHeads * DIM);
  for (uint32_t i = threadIdx.x; i < kScoreHeads * D4; i += 256)
    sq[i] = qt[i];
  const uint32_t rows = min(kScoreKeys, slots - key0);
  for (uint32_t i = threadIdx.x; i < kScoreKeys * D4; i += 256) {
    const uint32_t r = i / D4;
    sk[r * PITCH4 + i % D4] =
        r < rows && source_key(key0 + r) < len
            ? ik_load4(keys, source_key(key0 + r), (i % D4) * 4, DIM)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (threadIdx.x < kScoreHeads)
    sw[threadIdx.x] = w[(uint64_t)token * kScoreHeads + threadIdx.x] * w_scale;
  __syncthreads();
  const uint32_t key = threadIdx.x % kScoreKeys;
  const uint32_t group = threadIdx.x / kScoreKeys;
  float dot[HG] = {};
#pragma unroll 4
  for (uint32_t d4 = 0; d4 < D4; d4++) {
    const float4 kv = sk[key * PITCH4 + d4];
#pragma unroll
    for (uint32_t h = 0; h < HG; h++) {
      const float4 qv = sq[(group * HG + h) * D4 + d4];
      dot[h] = score_dot4(dot[h], qv, kv);
    }
  }
  static_assert(HG == 8 && GROUPS == 4);
  part[group][key] = score_group(dot, &sw[group * HG]);
  __syncthreads();
  if (group != 0 || key >= rows)
    return;
  const uint32_t dest = source_key(key0 + key);
  if (dest < len)
    score[token * score_stride + dest] =
        score_total(part[0][key], part[1][key], part[2][key], part[3][key]);
}
template<bool Compact>
__global__ __launch_bounds__(256) void indexer_score_small_kernel(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, uint32_t pos0, uint32_t ratio,
    const uint32_t* candidates, uint32_t candidate_stride,
    ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  indexer_score_small<Compact>(q, keys, w, w_scale, score, score_stride, pos0,
                               ratio, candidates, candidate_stride);
  ds41_steps_post(steps);
}

/* The scores of indexer_score_small_kernel for 1 to 4 tokens on the matrix
 * cores, for 32 heads of 128 dims: a tile is 16 heads of one token by 16 keys,
 * so one token fills two tiles.
 *
 * Keys and queries are E2M1 codes times a power of two per 32 dims. A block's
 * codes are integers of at most 12 half steps, so the INT8 matrix cores return
 * each block's dot D[b], |D[b]| <= 32 * 144, exactly, and the head's dot is the
 * sum of D[b] * 2^e[b] over its four blocks. While the exponents of the blocks
 * that are not zero lie within 2^10 of each other, every partial sum of the
 * products is a multiple of the smallest 2^e[b] below 2^24 of them
 * (4608 * (1 + 3 * 2^10) < 2^24), hence exact in fp32 in any order: both
 * kernels get the same dot. A key for which the spreads of the key and of the
 * token's widest head do not add up to that (or whose scales are near fp32's
 * ends), and a token whose queries are not rounded to FP4, take score_dot4 over
 * their values instead, as the small kernel does.
 *
 * A wave unpacks 16 keys once for every head and token; the workgroup keeps the
 * queries in shared memory for its kScoreTileBatches batches of keys. Compact:
 * a workgroup is one token's candidate blocks (blockIdx.y = token), written
 * back to their own rows. Otherwise it is N tokens over the same keys. */
constexpr uint32_t kScoreTileWaves = 16, kScoreTileBatches = 4,
                   kScoreTileKeys = 16 * kScoreTileWaves * kScoreTileBatches;
/* Below this many keys the small kernel is as fast. */
constexpr uint32_t kScoreTileMinKeys = 4096;
constexpr uint32_t kScoreExactSpread = 10;
/* Biased exponents of a block's half step for which no product leaves fp32. */
constexpr uint32_t kScoreMinExponent = 77, kScoreMaxExponent = 177;

/* Four E2M1 codes, one per byte, as signed bytes in half steps. */
__device__ __forceinline__ uint32_t score_half_steps(uint32_t codes) {
  const uint32_t magnitude = codes & 0x07070707u;
  const uint32_t plus =
      __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, magnitude);
  const uint32_t minus =
      __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, magnitude);
  return __builtin_amdgcn_perm(minus, plus,
                               0x03020100u + ((codes & 0x08080808u) >> 1));
}

template<bool Compact, uint32_t N>
__global__
__launch_bounds__(32 * kScoreTileWaves) void indexer_score_tiles_kernel(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, uint32_t pos0, uint32_t ratio,
    const uint32_t* candidates, uint32_t candidate_stride,
    ds41_launch_steps steps) {
  using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;
  union Frag {
    v4i i;
    uint4 u;
  };
  static_assert(!Compact || N == 1);
  constexpr uint32_t DIM = 128, HEADS = kScoreHeads, BLOCKS = DIM / 32,
                     PITCH = DIM + 16, THREADS = 32 * kScoreTileWaves;
  ds41_steps_wait(steps);
  const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const uint32_t l16 = lane % 16, half = lane / 16;
  const uint32_t token0 = Compact ? blockIdx.y : 0u;
  const uint32_t len = comp_len(pos0 + token0 + N - 1, ratio);
  const uint32_t slots =
      Compact ? min((len + 7) / 8, candidate_stride) * 8 : len;
  const uint32_t group0 = blockIdx.x * kScoreTileKeys;
  if (group0 < slots) {
    /* Row 2 e + u of a tile holds head 8 u + e, so accumulator element e of
     * half-wave u is that head: one group of eight per thread. Of a block's 32
     * values the even ones come first, as the codes' nibbles unpack. */
    __shared__ __align__(16) uint8_t sq[N][HEADS][PITCH];
    __shared__ float step[N][HEADS][BLOCKS];
    __shared__ float sw[N][HEADS];
    __shared__ uint32_t spread[N][HEADS];
    /* Each round a wave holds one head, a thread four of its values. */
    for (uint32_t i = tid; i < N * HEADS * DIM / 4; i += THREADS) {
      const uint32_t t = i / (HEADS * DIM / 4), h = i / (DIM / 4) % HEADS,
                     d = i % (DIM / 4) * 4, b = d / 32;
      const uint32_t row = h / 16 * 16 + h % 8 * 2 + h / 8 % 2;
      const float4 v = *reinterpret_cast<const float4*>(
          q + ((uint64_t)(token0 + t) * HEADS + h) * DIM + d);
      /* The largest value of a block is 3, 4 or 6 times its scale, so an eighth
       * of that value's power of two divides all of them, at most 12 times. */
      float most =
          fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
      for (int o = 4; o > 0; o >>= 1)
        most = fmaxf(most, ds41_xor_lane(most, o));
      const uint32_t e = most > 0.0f ? (__float_as_uint(most) >> 23) - 3u : 0u;
      const float inverse =
          e ? __uint_as_float((254u - min(e, 253u)) << 23) : 0.0f;
      const auto code = [&](float x) {
        return (uint32_t)(int)(x * inverse) & 0xffu;
      };
      uint16_t* const to =
          reinterpret_cast<uint16_t*>(&sq[t][row][b * 32 + d % 32 / 2]);
      to[0] = (uint16_t)(code(v.x) | code(v.z) << 8);
      to[8] = (uint16_t)(code(v.y) | code(v.w) << 8);
      if (lane % 8 == 0)
        step[t][h][b] = __uint_as_float(e << 23);
      const auto whole = [&](float x) {
        return x * inverse == (float)(int)(x * inverse);
      };
      const bool rounded = whole(v.x) && whole(v.y) && whole(v.z) && whole(v.w);
      uint32_t least = e ? e : 255u, last = rounded ? e : 255u;
#pragma unroll
      for (int o = 16; o >= 8; o >>= 1) {
        least = min(least, (uint32_t)ds41_xor_lane((int)least, o));
        last = max(last, (uint32_t)ds41_xor_lane((int)last, o));
      }
      if (lane == 0)
        spread[t][h] = last == 0u ? 0u
                       : least < kScoreMinExponent || last > kScoreMaxExponent
                           ? 255u
                           : last - least;
    }
    if (tid < N * HEADS)
      sw[tid / HEADS][tid % HEADS] =
          w[(uint64_t)token0 * HEADS + tid] * w_scale;
    __syncthreads();
    uint32_t widest[N];
#pragma unroll
    for (uint32_t t = 0; t < N; t++) {
      uint32_t most = spread[t][lane];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        most = max(most, (uint32_t)ds41_xor_lane((int)most, o));
      widest[t] = most;
    }
    for (uint32_t batch = 0; batch < kScoreTileBatches; batch++) {
      const uint32_t base = group0 + (batch * kScoreTileWaves + warp) * 16;
      if (base >= slots)
        break;
      const uint32_t slot = base + l16;
      const uint32_t key =
          !Compact ? slot
          : slot < slots
              ? candidates[(uint64_t)token0 * candidate_stride + slot / 8] * 8 +
                    slot % 8
              : len;
      /* Both half-waves hold the same 16 keys. */
      Frag k[2 * BLOCKS] = {};
      float key_step[BLOCKS] = {};
      uint32_t key_spread = 0u;
      if (key < len) {
        const uint4* const codes = reinterpret_cast<const uint4*>(
            keys.codes + (uint64_t)key * (DIM / 2));
        const uint32_t scales = *reinterpret_cast<const uint32_t*>(
            keys.scales + (uint64_t)key * (DIM / 32));
        uint32_t least = 255u, last = 0u;
#pragma unroll
        for (uint32_t b = 0; b < BLOCKS; b++) {
          const uint4 c = codes[b];
          const uint32_t scale = (scales >> (8 * b)) & 0xffu;
          if (((c.x | c.y | c.z | c.w) & 0x77777777u) != 0u) {
            const uint32_t e = max(scale, 1u) - 1u;
            least = min(least, e);
            last = max(last, e);
            key_step[b] = __uint_as_float(e << 23);
          }
          const auto half_steps = [&](uint32_t shift) {
            return make_uint4(score_half_steps((c.x >> shift) & 0x0f0f0f0fu),
                              score_half_steps((c.y >> shift) & 0x0f0f0f0fu),
                              score_half_steps((c.z >> shift) & 0x0f0f0f0fu),
                              score_half_steps((c.w >> shift) & 0x0f0f0f0fu));
          };
          k[2 * b].u = half_steps(0);
          k[2 * b + 1].u = half_steps(4);
        }
        key_spread = last == 0u && least == 255u ? 0u
                     : least < kScoreMinExponent || last > kScoreMaxExponent
                         ? 255u
                         : last - least;
      }
#pragma unroll
      for (uint32_t t = 0; t < N; t++) {
        const bool exact =
            key >= len || key_spread + widest[t] <= kScoreExactSpread;
        float part[2];
#pragma unroll
        for (uint32_t tile = 0; tile < 2; tile++) {
          const uint32_t head0 = tile * 16 + half * 8;
          float dot[8] = {};
#pragma unroll
          for (uint32_t b = 0; b < BLOCKS; b++) {
            v8i sum = {};
#pragma unroll
            for (uint32_t s = 0; s < 2; s++) {
              Frag a;
              a.u = *reinterpret_cast<const uint4*>(
                  &sq[t][tile * 16 + l16][b * 32 + s * 16]);
              sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                  true, a.i, true, k[2 * b + s].i, sum, false);
            }
#pragma unroll
            for (uint32_t e = 0; e < 8; e++)
              dot[e] = __builtin_fmaf((float)sum[e] * key_step[b],
                                      step[t][head0 + e][b], dot[e]);
          }
          if (__builtin_expect(!exact, 0)) {
            const float* const row =
                q + ((uint64_t)(token0 + t) * HEADS + head0) * DIM;
            for (uint32_t e = 0; e < 8; e++) {
              float sum = 0.0f;
              for (uint32_t d = 0; d < DIM; d += 4)
                sum = score_dot4(
                    sum, *reinterpret_cast<const float4*>(row + e * DIM + d),
                    ik_load4(keys, key, d, DIM));
              dot[e] = sum;
            }
          }
          part[tile] = score_group(dot, &sw[t][head0]);
        }
        const float up0 = ds41_xor_lane(part[0], 16);
        const float up1 = ds41_xor_lane(part[1], 16);
        if (half == 0 && key < comp_len(pos0 + token0 + t, ratio))
          score[(token0 + t) * score_stride + key] =
              score_total(part[0], up0, part[1], up1);
      }
    }
  }
  ds41_steps_post(steps);
}

/* The same scores on the matrix cores, after the V4 engine's
 * indexer_scores_wmma128_kernel: a block covers 16 tokens and
 * kScoreWmmaRows compressed rows. Each wave keeps its 16 rows in registers
 * as binary16 A fragments; the block stages one head's queries at a time as
 * binary16 [token][dim] (double buffered), and the relu-weighted head sum
 * stays in fp32. Rows were 128 per block, each block converting every head's
 * queries again: twice the rows halve that traffic. head_dim 128; grid
 * (ceil(len / kScoreWmmaRows), ceil(n / 16)). Ten waves per SIMD (144
 * VGPRs, was 224) fit two 16-wave blocks per WGP: 8,192 tokens over a 20K
 * history 22.4 -> 15.2 ms, the same scores. */
constexpr uint32_t kScoreWmmaWaves = 16, kScoreWmmaRows = 16 * kScoreWmmaWaves,
                   kScoreWmmaTokens = 32;
template<bool kMasked>
__global__ __launch_bounds__(32 * kScoreWmmaWaves)
    __attribute__((amdgpu_waves_per_eu(10))) void indexer_score_wmma_kernel(
        const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
        float* score, uint64_t score_stride, const uint32_t* mask,
        uint64_t mask_stride, uint32_t pos0, uint32_t n, uint32_t ratio,
        uint32_t heads) {
  using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
  using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
  union Frag {
    v16h f;
    uint4 u[2];
  };
  constexpr uint32_t DIM = 128, STEPS = DIM / 16, Q_PITCH = DIM + 8;
  constexpr uint32_t THREADS = 32 * kScoreWmmaWaves;
  const uint32_t tile_c = blockIdx.x * kScoreWmmaRows;
  const uint32_t tile_t = blockIdx.y * kScoreWmmaTokens;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t last = min(tile_t + kScoreWmmaTokens, n);
  const uint32_t visible_max = comp_len(pos0 + last - 1, ratio);
  if (tile_c >= visible_max)
    return;

  __shared__ uint32_t tok_mask[kScoreWmmaTokens];
  __shared__ uint32_t any_mask_sh;
  if constexpr (kMasked) {
    if (warp == 0) {
      const uint32_t t = tile_t + lane;
      uint32_t m = t < n ? mask[(uint64_t)t * mask_stride + blockIdx.x] : 0u;
      tok_mask[lane] = m;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        m |= ds41_xor_lane(m, o);
      if (lane == 0)
        any_mask_sh = m;
    }
    __syncthreads();
    if (any_mask_sh == 0u) {
      for (uint32_t r = warp; r < kScoreWmmaTokens; r += kScoreWmmaWaves) {
        const uint32_t t = tile_t + r;
        if (t >= n)
          break;
        const uint32_t visible = comp_len(pos0 + t, ratio);
        for (uint32_t j = lane; j < kScoreWmmaRows && tile_c + j < visible;
             j += 32)
          score[(uint64_t)t * score_stride + tile_c + j] = -INFINITY;
      }
      return;
    }
  }
  const uint32_t wave_mask = kMasked ? ((any_mask_sh >> (2 * warp)) & 3u) : 3u;

  __shared__ __align__(16) union {
    __half q_sh[2][kScoreWmmaTokens * Q_PITCH];
    float out_sh[16][kScoreWmmaRows + 1];
  } sh;
  /* Q of one head as [token][d]: each thread loads two float4s (rows q_row and
   * q_row + 16) of the next head before the current head's products and stores
   * them after. */
  static_assert(16 * DIM / 4 == THREADS,
                "one float4 of a 16-token tile's queries per thread");
  const uint32_t q_row = tid / (DIM / 4), q_dim = (tid % (DIM / 4)) * 4;
  const auto load_q_row = [&](uint32_t row_off, uint32_t h) {
    return tile_t + row_off < n
               ? *reinterpret_cast<const float4*>(
                     q + ((uint64_t)(tile_t + row_off) * heads + h) * DIM +
                     q_dim)
               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  };
  const auto store_q_row = [&](uint32_t row_off, float4 v4, __half* dst) {
    __half* o = dst + row_off * Q_PITCH + q_dim;
    *reinterpret_cast<uint2*>(o) = half4_bits(v4);
  };
  store_q_row(q_row, load_q_row(q_row, 0), sh.q_sh[0]);
  store_q_row(q_row + 16, load_q_row(q_row + 16, 0), sh.q_sh[0]);
  /* A fragments: compressed row lane % 16 of this wave's 16, dims 16 s .. 16 s
   * + 15. The upper half-wave holds each step's two 8-dim halves swapped, as
   * the rocwmma fragments did: the odd output rows sum the products in that
   * order. */
  const uint32_t swap = lane / 16;
  Frag a[STEPS];
  if (wave_mask != 0u) {
    const uint32_t row = tile_c + warp * 16 + lane % 16;
#pragma unroll
    for (uint32_t s = 0; s < STEPS; s++) {
#pragma unroll
      for (uint32_t part = 0; part < 2; part++) {
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (row < visible_max) {
          float4 lo, hi;
          ik_load8(keys, row, s * 16 + (part ^ swap) * 8, DIM, &lo, &hi);
          const uint2 x = half4_bits(lo), y = half4_bits(hi);
          packed = make_uint4(x.x, x.y, y.x, y.y);
        }
        a[s].u[part] = packed;
      }
    }
  }
  __syncthreads();

  /* Accumulator element e is compressed row 2 * e + lane / 16 of this wave's
   * 16 and token lane % 16 (gfx1151 wave32 layout). */
  const uint32_t l16 = lane % 16;
  const uint32_t comp_base = tile_c + warp * 16 + lane / 16;
  const uint32_t off0 = swap * 8;
  const uint32_t off1 = (swap ^ 1u) * 8;
  float acc0[8] = {};
  float acc1[8] = {};
  for (uint32_t h = 0; h < heads; h++) {
    const uint32_t cur = h & 1u;
    const float4 next0 = h + 1 < heads ? load_q_row(q_row, h + 1)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 next1 = h + 1 < heads ? load_q_row(q_row + 16, h + 1)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (wave_mask != 0u) {
      const __half* qb0 = sh.q_sh[cur] + l16 * Q_PITCH;
      const __half* qb1 = sh.q_sh[cur] + (16 + l16) * Q_PITCH;
      v8f c0 = {};
      v8f c1 = {};
#pragma unroll
      for (uint32_t s = 0; s < STEPS; s++) {
        Frag b0, b1;
        b0.u[0] = *reinterpret_cast<const uint4*>(qb0 + s * 16 + off0);
        b0.u[1] = *reinterpret_cast<const uint4*>(qb0 + s * 16 + off1);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[s].f, b0.f, c0);
        b1.u[0] = *reinterpret_cast<const uint4*>(qb1 + s * 16 + off0);
        b1.u[1] = *reinterpret_cast<const uint4*>(qb1 + s * 16 + off1);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[s].f, b1.f, c1);
      }
      const uint32_t token0 = tile_t + l16;
      const uint32_t token1 = token0 + 16;
      const float wh0 =
          (token0 < n) ? w[(uint64_t)token0 * heads + h] * w_scale : 0.0f;
      const float wh1 =
          (token1 < n) ? w[(uint64_t)token1 * heads + h] * w_scale : 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < 8; e++) {
        acc0[e] += fmaxf(c0[e], 0.0f) * wh0;
        acc1[e] += fmaxf(c1[e], 0.0f) * wh1;
      }
    }
    if (h + 1 < heads) {
      store_q_row(q_row, next0, sh.q_sh[cur ^ 1u]);
      store_q_row(q_row + 16, next1, sh.q_sh[cur ^ 1u]);
    }
    __syncthreads();
  }
  /* Through shared memory, so each token's rows are stored contiguously. */
#pragma unroll
  for (uint32_t tt = 0; tt < 2; tt++) {
    if (tile_t + tt * 16 >= n)
      break;
    const float* acc = tt == 0 ? acc0 : acc1;
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
      sh.out_sh[l16][comp_base - tile_c + 2 * e] = acc[e];
    __syncthreads();
    for (uint32_t r = warp; r < 16; r += kScoreWmmaWaves) {
      const uint32_t t = tile_t + tt * 16 + r;
      if (t >= n)
        break;
      const uint32_t visible = comp_len(pos0 + t, ratio);
      const uint32_t tm = kMasked ? tok_mask[tt * 16 + r] : 0xffffffffu;
      for (uint32_t j = lane; j < kScoreWmmaRows && tile_c + j < visible;
           j += 32) {
        const bool keep = !kMasked || ((tm >> (j / 8)) & 1u) != 0u;
        score[(uint64_t)t * score_stride + tile_c + j] =
            keep ? sh.out_sh[r][j] : -INFINITY;
      }
    }
    if (tt == 0 && tile_t + 16 < n)
      __syncthreads();
  }
}

__device__ __forceinline__ uint32_t ordered_key(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7fffffffu) == 0u)
    u = 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/* Top-k selection, a block of kTopkThreads per token: the k-th largest key,
 * then the keys above it in index order followed by its lowest-index ties.
 *
 * The row is read twice, coalesced: a 12-bit histogram finds the bin holding
 * the k-th key (narrowed by further passes only while that bin holds more
 * than kTopkCap keys), then one ordered pass appends the keys of higher bins
 * and those of the bin itself to shared lists. The exact key and its ties are
 * resolved among the bin's keys in shared memory, and the two index-ordered
 * lists are merged. */
constexpr uint32_t kTopkThreads = 1024, kTopkWaves = kTopkThreads / 32,
                   kTopkBins = 4096, kTopkCap = 2048, kTopkItems = 4;

/* Exclusive sum of v (0..7) over the lanes below this one. */
__device__ __forceinline__ uint32_t lane_prefix(uint32_t v) {
  uint32_t r = 0u;
#pragma unroll
  for (uint32_t b = 0; b < 3; b++)
    r += __builtin_amdgcn_mbcnt_lo((uint32_t)__ballot((v >> b) & 1u), 0u) << b;
  return r;
}

/* Thread-ordered exclusive offsets of two per-thread counts (each 0..7) and
 * their block totals. Calls alternate between the two halves of `tot`. */
__device__ __forceinline__ void block_offsets(uint32_t a, uint32_t c,
                                              uint32_t* tot, uint32_t* a_off,
                                              uint32_t* c_off,
                                              uint32_t* a_total,
                                              uint32_t* c_total) {
  const uint32_t lane = threadIdx.x % 32u, wave = threadIdx.x / 32u;
  const uint32_t pa = lane_prefix(a), pc = lane_prefix(c);
  if (lane == 31u) {
    tot[wave] = pa + a;
    tot[kTopkWaves + wave] = pc + c;
  }
  __syncthreads();
  const uint32_t wa = tot[lane], wc = tot[kTopkWaves + lane];
  uint32_t ia = wa, ic = wc;
#pragma unroll
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t ua = __shfl_up(ia, o, 32), uc = __shfl_up(ic, o, 32);
    if (lane >= o) {
      ia += ua;
      ic += uc;
    }
  }
  *a_off = __shfl(ia - wa, (int)wave, 32) + pa;
  *c_off = __shfl(ic - wc, (int)wave, 32) + pc;
  *a_total = __shfl(ia, 31, 32);
  *c_total = __shfl(ic, 31, 32);
}

/* The bin of hist[0, bins) holding the rank-th largest key, counting from the
 * top bin, into *bin; *rank becomes the rank within it and *count its size. */
__device__ void select_bin(const uint32_t* hist, uint32_t bins, uint32_t* bin,
                           uint32_t* rank, uint32_t* count) {
  const uint32_t per = (bins + kTopkThreads - 1) / kTopkThreads;
  uint32_t c[kTopkBins / kTopkThreads];
  uint32_t sum = 0u;
#pragma unroll
  for (uint32_t j = 0; j < kTopkBins / kTopkThreads; j++) {
    const uint32_t i = per * threadIdx.x + j;
    c[j] = j < per && i < bins ? hist[bins - 1u - i] : 0u;
    sum += c[j];
  }
  const uint32_t want = *rank;
  uint32_t total = 0u;
  uint32_t acc = block_exclusive_scan(sum, &total);
  if (acc < want && want <= acc + sum) {
#pragma unroll
    for (uint32_t j = 0; j < kTopkBins / kTopkThreads; j++) {
      if (acc + c[j] >= want) {
        *bin = bins - 1u - (per * threadIdx.x + j);
        *rank = want - acc;
        *count = c[j];
        break;
      }
      acc += c[j];
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint32_t lower_bound(const uint32_t* v, uint32_t n,
                                                uint32_t x) {
  uint32_t lo = 0u;
  while (n) {
    const uint32_t half = n / 2u;
    if (v[lo + half] < x) {
      lo += half + 1u;
      n -= half + 1u;
    } else {
      n = half;
    }
  }
  return lo;
}

__device__ __forceinline__ void topk(const float* all_score,
                                     uint64_t score_stride, uint32_t* all_out,
                                     uint32_t k_max, uint32_t pos0,
                                     uint32_t ratio, uint32_t div) {
  __shared__ uint32_t hist[kTopkBins];  // then the bin's selected indices
  __shared__ uint32_t above[kTopkCap];
  __shared__ uint32_t cand_key[kTopkCap], cand_idx[kTopkCap];
  __shared__ uint32_t tot[2][2 * kTopkWaves];
  __shared__ uint32_t sel_bin, sel_rank, sel_count;
  const uint32_t token = blockIdx.x, tid = threadIdx.x;
  const uint32_t n = (comp_len(pos0 + token, ratio) + div - 1) / div;
  const uint32_t k = min(k_max, n);
  if (k == 0)
    return;
  const float* score = all_score + token * score_stride;
  uint32_t* out = all_out + (uint64_t)token * k_max;
  /* Bins over bits [20, 32), then [8, 20), then [0, 8). */
  uint32_t prefix = 0u, mask = 0u, shift = 32u;
  if (tid == 0)
    sel_rank = k;
  for (;;) {
    const uint32_t width = shift > 8u ? 12u : 8u, bins = 1u << width;
    shift -= width;
    for (uint32_t i = tid; i < bins; i += kTopkThreads)
      hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += kTopkThreads) {
      const uint32_t key = ordered_key(score[i]);
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & (bins - 1u)], 1u);
    }
    __syncthreads();
    select_bin(hist, bins, &sel_bin, &sel_rank, &sel_count);
    prefix |= sel_bin << shift;
    mask |= (bins - 1u) << shift;
    if (sel_count <= kTopkCap || shift == 0u)
      break;
  }
  /* Index-ordered keys of the higher bins (`above`) and of the bin (`cand_*`;
   * past kTopkCap only when every one of them is the k-th key). */
  uint32_t a_count = 0u, c_count = 0u;
  for (uint32_t t0 = 0, it = 0; t0 < n; t0 += kTopkThreads * kTopkItems, it++) {
    const uint32_t i0 = t0 + tid * kTopkItems;
    uint32_t keys[kTopkItems];
    uint32_t na = 0u, nc = 0u;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; e++) {
      keys[e] = i0 + e < n ? ordered_key(score[i0 + e]) : 0u;
      const uint32_t m = keys[e] & mask;
      na += i0 + e < n && m > prefix;
      nc += i0 + e < n && m == prefix;
    }
    uint32_t a_at, c_at, a_total, c_total;
    block_offsets(na, nc, tot[it & 1u], &a_at, &c_at, &a_total, &c_total);
    a_at += a_count;
    c_at += c_count;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; e++) {
      if (i0 + e >= n)
        break;
      const uint32_t m = keys[e] & mask;
      if (m > prefix) {
        above[a_at++] = i0 + e;
      } else if (m == prefix) {
        if (c_at < kTopkCap) {
          cand_key[c_at] = keys[e];
          cand_idx[c_at] = i0 + e;
        }
        c_at++;
      }
    }
    a_count += a_total;
    c_count += c_total;
  }
  __syncthreads();
  /* The exact k-th key among the bin's keys, a byte at a time. */
  const uint32_t cands = min(c_count, kTopkCap);
  while (shift) {
    const uint32_t width = min(shift, 8u), bins = 1u << width;
    shift -= width;
    for (uint32_t i = tid; i < bins; i += kTopkThreads)
      hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < cands; i += kTopkThreads) {
      const uint32_t key = cand_key[i];
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & (bins - 1u)], 1u);
    }
    __syncthreads();
    select_bin(hist, bins, &sel_bin, &sel_rank, &sel_count);
    prefix |= sel_bin << shift;
    mask |= (bins - 1u) << shift;
  }
  /* The bin's keys above the k-th go to `sel`, its first ties to the end of
   * the output; the keys above the k-th are then merged in index order. */
  const uint32_t t = prefix, ties = sel_rank, n_above = k - ties;
  uint32_t* sel = hist;
  {
    const uint32_t j0 = tid * 2u;
    uint32_t ng = 0u, ne = 0u;
#pragma unroll
    for (uint32_t e = 0; e < 2u; e++) {
      ng += j0 + e < cands && cand_key[j0 + e] > t;
      ne += j0 + e < cands && cand_key[j0 + e] == t;
    }
    uint32_t g_at, e_at, g_total, e_total;
    block_offsets(ng, ne, tot[0], &g_at, &e_at, &g_total, &e_total);
#pragma unroll
    for (uint32_t e = 0; e < 2u; e++) {
      if (j0 + e >= cands)
        break;
      const uint32_t key = cand_key[j0 + e];
      if (key > t) {
        sel[g_at++] = cand_idx[j0 + e];
      } else if (key == t) {
        if (e_at < ties)
          out[n_above + e_at] = cand_idx[j0 + e];
        e_at++;
      }
    }
  }
  __syncthreads();
  const uint32_t n_sel = n_above - a_count;
  for (uint32_t i = tid; i < a_count; i += kTopkThreads)
    out[i + lower_bound(sel, n_sel, above[i])] = above[i];
  for (uint32_t i = tid; i < n_sel; i += kTopkThreads)
    out[i + lower_bound(above, a_count, sel[i])] = sel[i];
}
__global__ __launch_bounds__(kTopkThreads) void topk_kernel(
    const float* score, uint64_t score_stride, uint32_t* out, uint32_t k,
    uint32_t pos0, uint32_t ratio, uint32_t div, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  topk(score, score_stride, out, k, pos0, ratio, div);
  ds41_steps_post(steps);
}

/* The k best scores for 1 to 4 tokens over many keys: the picks of topk() and
 * their order (the scores above the k-th in index order, then the lowest
 * indices of those equal to it).
 *
 * A workgroup reads its scores once, into registers (kTopkItems neighbors a
 * thread and round), narrows the k-th key down in three histogram passes over
 * them and writes the picks in one ordered pass. Dense rows: a workgroup per
 * kPickChunk keys leaves its own k best in index order, and one more per token
 * picks from those lists; a key among the row's k best is among its chunk's,
 * and the lists keep the index order that ties are resolved in. Compact rows:
 * one workgroup per token picks from its candidate blocks' rows only. */
constexpr uint32_t kPickRound = kTopkThreads * kTopkItems, kPickRounds = 8,
                   kPickChunk = kPickRounds * kPickRound, kPickSlotRounds = 4,
                   kPickSlots = kPickSlotRounds * kPickRound, kPickMaxK = 512;
/* Below this many keys topk() is about as fast. */
constexpr uint32_t kPickMinKeys = 65536;
/* ordered_key(-INFINITY), the score of every row outside the candidates. */
constexpr uint32_t kPickFloor = 0x007fffffu;

struct pick_shared {
  uint32_t hist[kTopkBins];
  uint32_t tot[2][2 * kTopkWaves];
  uint32_t bin, rank;
};
struct pick_cut {
  uint32_t key, ties;  // the k-th key, and how many of its equals are picked
};

/* select_bin with three barriers: the bin of s.hist[0, bins) that holds the
 * s.rank-th largest key, into s.bin; s.rank becomes the rank within it. */
__device__ __forceinline__ void pick_bin(pick_shared& s, uint32_t bins) {
  constexpr uint32_t PER = kTopkBins / kTopkThreads;
  const uint32_t lane = threadIdx.x % 32u, wave = threadIdx.x / 32u;
  const uint32_t per = (bins + kTopkThreads - 1) / kTopkThreads;
  const uint32_t want = s.rank;
  uint32_t c[PER], sum = 0u;
#pragma unroll
  for (uint32_t j = 0; j < PER; j++) {
    const uint32_t i = per * threadIdx.x + j;
    c[j] = j < per && i < bins ? s.hist[bins - 1u - i] : 0u;
    sum += c[j];
  }
  uint32_t in_wave = sum;
#pragma unroll
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t up = __shfl_up(in_wave, o, 32);
    if (lane >= o)
      in_wave += up;
  }
  if (lane == 31u)
    s.tot[0][wave] = in_wave;
  __syncthreads();
  const uint32_t own = s.tot[0][lane];  // there are as many waves as lanes
  uint32_t waves = own;
#pragma unroll
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t up = __shfl_up(waves, o, 32);
    if (lane >= o)
      waves += up;
  }
  uint32_t acc = __shfl(waves - own, (int)wave, 32) + in_wave - sum;
  __syncthreads();
  if (acc < want && want <= acc + sum) {
#pragma unroll
    for (uint32_t j = 0; j < PER; j++) {
      if (acc + c[j] >= want) {
        s.bin = bins - 1u - (per * threadIdx.x + j);
        s.rank = want - acc;
        break;
      }
      acc += c[j];
    }
  }
  __syncthreads();
}

/* The k-th largest of the n keys held by the workgroup (1 <= k <= n). */
template<uint32_t R>
__device__ __forceinline__ pick_cut
pick_threshold(const uint32_t (&keys)[R][kTopkItems], uint32_t n, uint32_t k,
               pick_shared& s) {
  const uint32_t tid = threadIdx.x;
  uint32_t prefix = 0u, mask = 0u, shift = 32u;
  if (tid == 0)
    s.rank = k;
  /* Bins over bits [20, 32), then [8, 20), then [0, 8). */
  while (shift) {
    const uint32_t width = shift > 8u ? 12u : 8u, bins = 1u << width;
    shift -= width;
    for (uint32_t i = tid; i < bins; i += kTopkThreads)
      s.hist[i] = 0u;
    __syncthreads();
#pragma unroll
    for (uint32_t r = 0; r < R; r++) {
      const uint32_t at = r * kPickRound + tid * kTopkItems;
#pragma unroll
      for (uint32_t e = 0; e < kTopkItems; e++)
        if (at + e < n && (keys[r][e] & mask) == prefix)
          atomicAdd(&s.hist[(keys[r][e] >> shift) & (bins - 1u)], 1u);
    }
    __syncthreads();
    pick_bin(s, bins);
    prefix |= s.bin << shift;
    mask |= (bins - 1u) << shift;
  }
  return {prefix, s.rank};
}

/* Calls put(above, a, c, slot, key) for every key of at least t: above, or
 * equal to it, with a keys above t and c keys equal to it before this one in
 * slot order. Returns the number of keys above t. */
template<uint32_t R, typename Put>
__device__ __forceinline__ uint32_t
pick_walk(const uint32_t (&keys)[R][kTopkItems], uint32_t n, uint32_t t,
          pick_shared& s, Put&& put) {
  uint32_t a_count = 0u, c_count = 0u;
#pragma unroll
  for (uint32_t r = 0; r < R; r++) {
    if (r * kPickRound < n) {
      const uint32_t at = r * kPickRound + threadIdx.x * kTopkItems;
      uint32_t na = 0u, nc = 0u;
#pragma unroll
      for (uint32_t e = 0; e < kTopkItems; e++) {
        na += at + e < n && keys[r][e] > t;
        nc += at + e < n && keys[r][e] == t;
      }
      uint32_t a_at, c_at, a_total, c_total;
      block_offsets(na, nc, s.tot[r & 1u], &a_at, &c_at, &a_total, &c_total);
      a_at += a_count;
      c_at += c_count;
#pragma unroll
      for (uint32_t e = 0; e < kTopkItems; e++) {
        if (at + e < n && keys[r][e] > t)
          put(true, a_at++, c_at, at + e, keys[r][e]);
        else if (at + e < n && keys[r][e] == t)
          put(false, a_at, c_at++, at + e, keys[r][e]);
      }
      a_count += a_total;
      c_count += c_total;
    }
  }
  return a_count;
}

/* Block (chunk, token): the chunk's k best keys and their rows, in row order,
 * to words [chunk * k, + k) of the two halves of the token's scratch. */
__global__ __launch_bounds__(kTopkThreads) void topk_chunk_kernel(
    const float* score, uint64_t score_stride, uint32_t* scratch,
    uint64_t scratch_stride, uint32_t k, uint32_t pos0, uint32_t ratio,
    ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  __shared__ pick_shared s;
  const uint32_t token = blockIdx.y, tid = threadIdx.x;
  const uint32_t len = comp_len(pos0 + token, ratio);
  const uint32_t base = blockIdx.x * kPickChunk;
  if (base < len) {
    const uint32_t n = min(len - base, kPickChunk), kk = min(k, n);
    const float* row = score + (uint64_t)token * score_stride + base;
    uint32_t* to_key =
        scratch + (uint64_t)token * scratch_stride + (uint64_t)blockIdx.x * k;
    uint32_t* to_row = to_key + scratch_stride / 2;
    uint32_t keys[kPickRounds][kTopkItems];
#pragma unroll
    for (uint32_t r = 0; r < kPickRounds; r++) {
      const uint32_t at = r * kPickRound + tid * kTopkItems;
      if (at + kTopkItems <= n) {
#pragma unroll
        for (uint32_t e = 0; e < kTopkItems; e++)
          keys[r][e] = ordered_key(row[at + e]);
      } else {
#pragma unroll
        for (uint32_t e = 0; e < kTopkItems; e++)
          keys[r][e] = at + e < n ? ordered_key(row[at + e]) : 0u;
      }
    }
    const pick_cut cut = pick_threshold(keys, n, kk, s);
    pick_walk(
        keys, n, cut.key, s,
        [&](bool above, uint32_t a, uint32_t c, uint32_t slot, uint32_t key) {
          if (above || c < cut.ties) {
            const uint32_t j = a + min(c, cut.ties);
            to_key[j] = key;
            to_row[j] = base + slot;
          }
        });
    /* A short last chunk: the lowest key, behind every real one. */
    if (tid >= kk && tid < k) {
      to_key[tid] = 0u;
      to_row[tid] = 0u;
    }
  }
  ds41_steps_post(steps);
}

/* Block (token): the k best of its chunks' lists. */
__global__ __launch_bounds__(kTopkThreads) void topk_merge_kernel(
    const uint32_t* scratch, uint64_t scratch_stride, uint32_t* all_out,
    uint32_t k, uint32_t pos0, uint32_t ratio, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  __shared__ pick_shared s;
  const uint32_t token = blockIdx.x, tid = threadIdx.x;
  const uint32_t len = comp_len(pos0 + token, ratio);
  const uint32_t slots = (len + kPickChunk - 1) / kPickChunk * k;
  const uint32_t* from_key = scratch + (uint64_t)token * scratch_stride;
  const uint32_t* from_row = from_key + scratch_stride / 2;
  uint32_t* out = all_out + (uint64_t)token * k;
  uint32_t keys[kPickSlotRounds][kTopkItems];
#pragma unroll
  for (uint32_t r = 0; r < kPickSlotRounds; r++) {
    const uint32_t at = r * kPickRound + tid * kTopkItems;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; e++)
      keys[r][e] = at + e < slots ? from_key[at + e] : 0u;
  }
  const pick_cut cut = pick_threshold(keys, slots, k, s);
  pick_walk(keys, slots, cut.key, s,
            [&](bool above, uint32_t a, uint32_t c, uint32_t slot, uint32_t) {
              if (above)
                out[a] = from_row[slot];
              else if (c < cut.ties)
                out[k - cut.ties + c] = from_row[slot];
            });
  ds41_steps_post(steps);
}

/* Block (token): the k best of a row that is -INFINITY outside the token's
 * candidate_stride blocks of eight rows (ascending). At least k rows must lie
 * outside them. */
__global__ __launch_bounds__(kTopkThreads) void topk_candidates_kernel(
    const float* score, uint64_t score_stride, const uint32_t* candidates,
    uint32_t candidate_stride, uint32_t* all_out, uint32_t k, uint32_t pos0,
    uint32_t ratio, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  __shared__ pick_shared s;
  const uint32_t token = blockIdx.x, tid = threadIdx.x;
  const uint32_t len = comp_len(pos0 + token, ratio);
  const uint32_t slots = candidate_stride * 8;
  const float* row = score + (uint64_t)token * score_stride;
  const uint32_t* blocks = candidates + (uint64_t)token * candidate_stride;
  uint32_t* out = all_out + (uint64_t)token * k;
  uint32_t keys[kPickSlotRounds][kTopkItems];
#pragma unroll
  for (uint32_t r = 0; r < kPickSlotRounds; r++) {
    const uint32_t at = r * kPickRound + tid * kTopkItems;
    const uint32_t first = at < slots ? blocks[at / 8] * 8 + at % 8 : len;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; e++)
      keys[r][e] = first + e < len ? ordered_key(row[first + e]) : 0u;
  }
  pick_cut cut = pick_threshold(keys, slots, k, s);
  /* Fewer than k candidates above -INFINITY: the rest are the row's first
   * -INFINITY scores, inside the candidate blocks or not. */
  const bool few = cut.key <= kPickFloor;
  if (few)
    cut = {kPickFloor, 0u};
  const uint32_t above_count = pick_walk(
      keys, slots, cut.key, s,
      [&](bool above, uint32_t a, uint32_t c, uint32_t slot, uint32_t) {
        if (above)
          out[a] = blocks[slot / 8] * 8 + slot % 8;
        else if (c < cut.ties)
          out[k - cut.ties + c] = blocks[slot / 8] * 8 + slot % 8;
      });
  if (few) {
    __syncthreads();
    uint32_t at = above_count;
    for (uint32_t t0 = 0, it = 0; t0 < len && at < k; t0 += kPickRound, it++) {
      const uint32_t i0 = t0 + tid * kTopkItems;
      bool hit[kTopkItems];
      uint32_t count = 0u;
#pragma unroll
      for (uint32_t e = 0; e < kTopkItems; e++) {
        hit[e] = i0 + e < len && ordered_key(row[i0 + e]) == kPickFloor;
        count += hit[e];
      }
      uint32_t none, j, none_total, total;
      block_offsets(0u, count, s.tot[it & 1u], &none, &j, &none_total, &total);
      j += at;
#pragma unroll
      for (uint32_t e = 0; e < kTopkItems; e++) {
        if (hit[e]) {
          if (j < k)
            out[j] = i0 + e;
          j++;
        }
      }
      at += total;
    }
  }
  ds41_steps_post(steps);
}

/* Launches the pick for a few tokens over long rows, or returns false and
 * launches nothing: then topk_kernel takes them. With `candidates`, scores
 * outside these blocks are -INFINITY. Otherwise scratch holds scratch_stride
 * words per token and is overwritten. */
bool launch_topk_few(const float* score, uint64_t score_stride,
                     const uint32_t* candidates, uint32_t candidate_stride,
                     uint32_t* scratch, uint64_t scratch_stride, uint32_t* out,
                     uint32_t k, uint32_t pos0, uint32_t n, uint32_t ratio,
                     ds41_v41_ticket* ticket) {
  if (k == 0 || k > kPickMaxK || n == 0 || n > kScoreSmallTokens || ratio == 0)
    return false;
  const uint32_t least = (pos0 + 1) / ratio, most = (pos0 + n) / ratio;
  if (candidates) {
    if (candidate_stride > kPickSlots / 8 || candidate_stride * 8 < k ||
        least < candidate_stride * 8 + k)
      return false;
    ds41_launch_steps_on(ticket, topk_candidates_kernel, dim3(n),
                         dim3(kTopkThreads), score, score_stride, candidates,
                         candidate_stride, out, k, pos0, ratio);
    return true;
  }
  const uint32_t chunks = (most + kPickChunk - 1) / kPickChunk;
  if (!scratch || least < kPickMinKeys || (uint64_t)chunks * k > kPickSlots ||
      scratch_stride < 2ull * chunks * k)
    return false;
  ds41_launch_steps_on(ticket, topk_chunk_kernel, dim3(chunks, n),
                       dim3(kTopkThreads), score, score_stride, scratch,
                       scratch_stride, k, pos0, ratio);
  ds41_launch_steps_on(ticket, topk_merge_kernel, dim3(n), dim3(kTopkThreads),
                       scratch, scratch_stride, out, k, pos0, ratio);
  return true;
}

/* The candidate mask holds one bit per block (bit b % 32 of word b / 32). */
__global__ void clear_mask_kernel(uint32_t* mask, uint64_t stride,
                                  uint32_t pos0, uint32_t ratio, uint32_t block,
                                  ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < ((comp_len(pos0 + token, ratio) + block - 1) / block + 31) / 32)
    mask[token * stride + w] = 0u;
  ds41_steps_post(steps);
}

__global__ void block_max_kernel(const float* score, uint64_t score_stride,
                                 float* blocks, uint64_t block_stride,
                                 uint32_t pos0, uint32_t ratio, uint32_t block,
                                 ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const uint32_t n = comp_len(pos0 + token, ratio);
  const uint32_t nb = (n + block - 1) / block;
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < nb) {
    const float* s = score + token * score_stride;
    float m = -INFINITY;
    for (uint32_t i = b * block; i < min(n, (b + 1) * block); i++)
      m = fmaxf(m, s[i]);
    blocks[token * block_stride + b] = b == nb - 1 ? INFINITY : m;
  }
  ds41_steps_post(steps);
}

/* Thread per selected block, grid.y per token. */
__global__ void fill_mask_kernel(uint32_t* mask, uint64_t stride,
                                 const uint32_t* selected, uint32_t k_max,
                                 uint32_t pos0, uint32_t ratio, uint32_t block,
                                 ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const uint32_t n = comp_len(pos0 + token, ratio);
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < min(k_max, (n + block - 1) / block)) {
    const uint32_t b = selected[(uint64_t)token * k_max + j];
    atomicOr(&mask[token * stride + b / 32], 1u << (b % 32));
  }
  ds41_steps_post(steps);
}

__global__ void apply_mask_kernel(float* score, uint64_t stride,
                                  const uint32_t* mask, uint64_t mask_stride,
                                  uint32_t pos0, uint32_t ratio, uint32_t block,
                                  ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t b = i / block;
  if (i < comp_len(pos0 + token, ratio) &&
      !((mask[token * mask_stride + b / 32] >> (b % 32)) & 1u))
    score[token * stride + i] = -INFINITY;
  ds41_steps_post(steps);
}

/* Stable block compaction keeps physical key order, including the newest
 * partial block. Scratch is the source layer's now-dead block-select buffer. */
__global__ void compact_candidate_blocks_kernel(const uint32_t* mask,
                                                uint64_t mask_stride,
                                                uint32_t* out,
                                                uint32_t out_stride,
                                                uint32_t pos0, uint32_t ratio,
                                                ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.x;
  const uint32_t blocks = (comp_len(pos0 + token, ratio) + 7) / 8;
  const uint32_t words = (blocks + 31) / 32;
  const uint32_t per = (words + blockDim.x - 1) / blockDim.x;
  const uint32_t begin = min(words, threadIdx.x * per),
                 end = min(words, begin + per);
  uint32_t count = 0;
  for (uint32_t i = begin; i < end; i++)
    count += __popc(mask[(uint64_t)token * mask_stride + i]);
  uint32_t total = 0;
  uint32_t at = block_exclusive_scan(count, &total);
  for (uint32_t i = begin; i < end; i++) {
    uint32_t bits = mask[(uint64_t)token * mask_stride + i];
    while (bits) {
      const uint32_t bit = __ffs(bits) - 1;
      if (at < out_stride)
        out[(uint64_t)token * out_stride + at] = i * 32 + bit;
      ++at;
      bits &= bits - 1;
    }
  }
  ds41_steps_post(steps);
}

__global__ void clear_index_scores_kernel(float* score, uint64_t stride,
                                          uint32_t pos0, uint32_t ratio,
                                          ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t token = blockIdx.y;
  const uint32_t key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key < comp_len(pos0 + token, ratio))
    score[(uint64_t)token * stride + key] = -INFINITY;
  ds41_steps_post(steps);
}

/* Block (head, token). Scores for every key are kept in shared memory. */
__global__ void attention_kernel(const float* q, const float* ring,
                                 const float* chunk, uint32_t window,
                                 uint32_t floor, ds41_fp4_rows comp,
                                 const uint32_t* all_idx, uint32_t k,
                                 uint32_t ratio, const float* sinks, float* out,
                                 uint32_t pos0, uint32_t heads,
                                 uint32_t head_dim, float scale) {
  extern __shared__ float scores[];
  const uint32_t head = blockIdx.x;
  const uint32_t token = blockIdx.y;
  const uint32_t p = pos0 + token;
  const uint32_t lo = max(p + 1 > window ? p + 1 - window : 0u, min(floor, p));
  const uint32_t n_window = p - lo + 1;
  const uint32_t n_comp = min(k, comp_len(p, ratio));
  const uint32_t* idx = all_idx + (uint64_t)token * k;
  const float* qh = q + ((uint64_t)token * heads + head) * head_dim;
  auto key_at = [&](uint32_t j, uint32_t d) -> float {
    if (j >= n_window)
      return kv_value(comp, idx[j - n_window], d, head_dim);
    const uint32_t pos = lo + j;
    return pos < pos0 ? ring[(uint64_t)(pos % window) * head_dim + d]
                      : chunk[(uint64_t)(pos - pos0) * head_dim + d];
  };
  const uint32_t n = n_window + n_comp;
  const uint32_t warps = blockDim.x / warpSize;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  for (uint32_t j = warp; j < n; j += warps) {
    float dot = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += warpSize)
      dot += qh[d] * key_at(j, d);
    dot = ds41_wave_sum(dot);
    if (lane == 0)
      scores[j] = dot * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t j = threadIdx.x; j < n; j += blockDim.x)
    m = fmaxf(m, scores[j]);
  m = fmaxf(block_max(m), -1.0e30f);
  float sum = 0.0f;
  for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
    scores[j] = expf(scores[j] - m);
    sum += scores[j];
  }
  sum = block_sum(sum) + expf(sinks[head] - m);
  __syncthreads();
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t j = 0; j < n; j++)
      acc += scores[j] * key_at(j, d);
    out[((uint64_t)token * heads + head) * head_dim + d] = acc / sum;
  }
}

/* (cos, sin) of each rope pair of n positions from pos0: table[t * half + i].
 */
__global__ void rope_table_kernel(const float* inv_freq, float2* table,
                                  uint32_t half, uint32_t pos0, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * half)
    return;
  const float angle = (float)(pos0 + i / half) * inv_freq[i % half];
  table[i] = make_float2(cosf(angle), sinf(angle));
}

/* pow2_ceil(x) = 2^pow2_ceil_exp(x). */
__device__ __forceinline__ int pow2_ceil_exp(float x) {
  int e = 0;
  const float m = frexpf(x, &e);
  return m == 0.5f ? e - 1 : e;
}

/* round_e4m3(clamp(v / 2^eb, -448, 448)) * 2^eb, with the power-of-two
 * divisions as exact exponent shifts. */
__device__ __forceinline__ float fp8_round_scaled(float v, int eb) {
  const float x = fminf(fmaxf(ldexpf(v, -eb), -448.0f), 448.0f);
  const float a = fabsf(x);
  int e = 0;
  frexpf(a, &e);
  const int se = a < 0.015625f ? -9 : e - 4;
  return copysignf(ldexpf(fminf(ldexpf(rintf(ldexpf(a, -se)), se), 448.0f), eb),
                   x);
}

/* Max and sum over the 16 lanes of each half-wave (DPP quad permutes, then
 * the half-row and row mirrors). */
template<int kCtrl>
__device__ __forceinline__ float dpp_f32(float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), kCtrl,
                                                    0xf, 0xf, false));
}
/* One instruction a step: through fmaxf each step also copied its permuted
 * operand and quieted both. Every lane must be active. */
__device__ __forceinline__ float max16(float v) {
  asm("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
      : "+v"(v));
  asm("v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
      : "+v"(v));
  asm("v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf"
      : "+v"(v));
  asm("v_max_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf"
      : "+v"(v));
  return v;
}

constexpr uint32_t kAttnRope = 64;  // the fused rotations' rope_dim
constexpr uint32_t kAttnRows = 16;
constexpr uint32_t kAttnMaxTopk = 512;       // attention_f16_kernel's k
constexpr uint32_t kAttnRowPitch = 512 + 8;  // halves per staged KV row
constexpr uint32_t kAttnProbPitch = 16 + 8;  // halves per probability row
typedef _Float16 attn_half2 __attribute__((ext_vector_type(2)));
typedef float attn_float8 __attribute__((ext_vector_type(8)));
/* A lane's 16 FP16 values of a matrix-core operand, two a word: as words,
 * packing two rows' values takes one permute (as halves, real-true16 moved
 * each value through its own register half). */
typedef uint32_t attn_frag __attribute__((ext_vector_type(8)));

__device__ __forceinline__ attn_float8 attn_wmma(attn_frag a, attn_frag b,
                                                 attn_float8 c) {
  typedef _Float16 half16 __attribute__((ext_vector_type(16)));
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      __builtin_bit_cast(half16, a), __builtin_bit_cast(half16, b), c);
}

/* p (the same for every lane) held in scalar registers, so a load at p[lane
 * offset] takes no vector arithmetic: the compiler otherwise adds the lane's
 * offset to the array's base first and each row's offset to that sum. */
template<typename T>
using attn_global = const __attribute__((address_space(1))) T;
template<typename T>
__device__ __forceinline__ attn_global<T>* uniform_ptr(const T* p) {
  auto* g = (attn_global<T>*)p;
  asm("" : "+s"(g));
  return g;
}

__device__ __forceinline__ uint32_t attn_pack(float lo, float hi) {
  return __builtin_bit_cast(uint32_t, attn_half2{static_cast<_Float16>(lo),
                                                 static_cast<_Float16>(hi)});
}

__device__ __forceinline__ attn_frag lds_frag(const _Float16* p) {
  const uint4 a = reinterpret_cast<const uint4*>(p)[0],
              b = reinterpret_cast<const uint4*>(p)[1];
  return attn_frag{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}

/* The opposite half-wave's copy of a fragment. Fetch-inactive and
 * bound-control are set so the permute keeps no old destination value (every
 * lane is active here) and needs no register copied for it. */
__device__ __forceinline__ attn_frag swap_halves(attn_frag v) {
#pragma unroll
  for (int i = 0; i < 8; i++)
    v[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u,
                                        true, true);
  return v;
}

/* A workgroup barrier that waits for the LDS accesses only (__syncthreads
 * also waits for the outstanding global loads, the next tile's prefetch). */
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/* The same attention for 32 heads per block on the matrix cores: block
 * (token, 32 heads), 256 threads; head_dim 512, window a power of two
 * <= 256, k <= 512. The window rows and the compressed rows run as separate
 * 16-row tiles. Thread t stages dimensions 2 t, 2 t + 1 of each tile,
 * loaded into registers one tile ahead: as FP16 rows in LDS for the scores,
 * and as two FP16 columns of 16 rows in its own registers for the output
 * products. Wave w scores heads 16 (w % 2) .. + 15 over dimensions
 * 128 (w / 2) .. + 127 with its Q fragments in registers; the four partial
 * scores meet in LDS for the online softmax (scores and sums in fp32, half a
 * wave per head). Wave w accumulates the output of all 32 heads over the
 * dimensions its lanes stage, 64 w .. 64 w + 63, in fp32 registers: each
 * half of a wave multiplies by its own B operand copy, so a product with
 * the lanes' own columns and one with the opposite half's (permlanex16)
 * cover them. With `rope` (rope_table_kernel at pos0 for the batch), q's
 * tail kAttnRope dimensions are rotated as ds41_v41_rope_tail does, and the
 * output gets ds41_v41_rope_fp8's inverse rotation and FP8 rounding. With
 * out16 the output rows are stored as FP16 there instead of out, with gap16
 * values between them. With kQRope
 * q holds DS41_V41_DENSE_OUT_QROPE heads: the FP16 dimensions are the values
 * the FP32 rows round to, and the rope dimensions the same floats. The
 * kernel's code is kept within the instruction cache (a rolled epilogue,
 * DPP reductions, table decoding); larger code ran several times slower.
 * Six waves per SIMD (235 VGPRs instead of 253) let two blocks share a
 * compute unit, which hides each block's barrier phases: 8,192 rows of 32
 * heads 18.0 -> 14.6 ms. */
template<bool kQRope>
__global__ __launch_bounds__(256)
    __attribute__((amdgpu_waves_per_eu(6))) void attention_f16_kernel(
        const void* q, const float* ring, const float* chunk, uint32_t window,
        uint32_t floor, ds41_fp4_rows comp, const uint32_t* all_idx, uint32_t k,
        uint32_t ratio, const float* sinks, float* out, _Float16* out16,
        uint32_t pos0, uint32_t heads, float scale, const float2* rope,
        uint32_t gap16) {
  constexpr uint32_t DIM = 512, HEADS = 32, ROWS = kAttnRows, ROPE = kAttnRope,
                     TAIL = DIM - ROPE;
  const uint32_t token = blockIdx.x;
  const uint32_t head0 = blockIdx.y * HEADS;
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32,
                 h = lane / 16, l16 = lane % 16;
  const uint32_t p = pos0 + token;
  const uint32_t lo = max(p + 1 > window ? p + 1 - window : 0u, min(floor, p));
  const uint32_t n_window = p - lo + 1;
  const uint32_t n_comp = min(k, comp_len(p, ratio));

  /* Code byte -> its two E2M1 values times 2^8 as FP16. An E4M3 scale byte b
   * read as the FP16 bits b << 7 is the scale times 2^-8 (the exponent biases
   * differ by 8; subnormals too), and every product is exact, so the scales
   * need no table. */
  __shared__ uint32_t fp4_pairs[256];
  /* The token's compressed row indices: a tile's rows then cost no chain
   * of dependent global loads (index, then the row's bytes). */
  __shared__ uint32_t comp_idx[kAttnMaxTopk];
  __shared__ __attribute__((aligned(16))) _Float16 kv_row[ROWS * kAttnRowPitch];
  __shared__
      __attribute__((aligned(16))) _Float16 probs[HEADS * kAttnProbPitch];
  __shared__ float part[4][ROWS][HEADS + 1];
  __shared__ float softmax_rescale[HEADS];
  __shared__ float softmax_den[HEADS];
  /* The last tile in which one of heads 16 hb .. + 15 raised its maximum. */
  __shared__ int32_t softmax_moved[2];

  /* The window's positions lo .. p fill the first window tiles (chunk row
   * pos - pos0 when the position is in this batch, else ring slot
   * pos % window), the compressed rows idx[0 .. n_comp) the tiles after
   * them. A tile's rows past the end repeat its last row; the softmax masks
   * them. The products of E2M1 values and E4M3 scales are exact in FP16. */
  const uint32_t* idx = all_idx + (uint64_t)token * k;
  const uint32_t window_tiles = (n_window + ROWS - 1) / ROWS;
  const uint32_t tiles = window_tiles + (n_comp + ROWS - 1) / ROWS;
  {
    const _Float16 lo_value = (_Float16)(e2m1_value(tid) * 256.0f),
                   hi_value = (_Float16)(e2m1_value(tid >> 4) * 256.0f);
    fp4_pairs[tid] = (uint32_t)__builtin_bit_cast(uint16_t, lo_value) |
                     (uint32_t)__builtin_bit_cast(uint16_t, hi_value) << 16;
    for (uint32_t i = tid; i < n_comp; i += 256)
      comp_idx[i] = idx[i];
    if (tid < 2)
      softmax_moved[tid] = -1;
  }

  /* Q fragments (B operand: lane = head, 16 dimensions per step). */
  const uint32_t qk_heads = 16 * (wave % 2), qk_dim = 128 * (wave / 2);
  attn_frag qf[8];
  {
    const uint64_t q_head = (uint64_t)token * heads + head0 + qk_heads + l16;
    const uint8_t* qmix =
        static_cast<const uint8_t*>(q) + q_head * DS41_V41_QROPE_HEAD_BYTES;
    const float* qrow = static_cast<const float*>(q) + q_head * DIM;
    float2 cs[8][8];  // rope dimensions only
    /* Only the last quarter holds rope dimensions. */
    const bool rotate = rope && qk_dim == DIM - 128;
    if (rotate) {
#pragma unroll
      for (uint32_t i = 8 - ROPE / 16; i < 8; i++)
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
          cs[i][j] = rope[token * (ROPE / 2) + (16 * i - (128 - ROPE)) / 2 + j];
    }
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) {
      const uint32_t d0 = qk_dim + 16 * i;
      if constexpr (kQRope) {
        if (d0 < TAIL) {
          qf[i] = lds_frag(reinterpret_cast<const _Float16*>(qmix) + d0);
          continue;
        }
      }
      const float* src =
          kQRope ? reinterpret_cast<const float*>(qmix + TAIL * 2) + (d0 - TAIL)
                 : qrow + d0;
      float v[16];
#pragma unroll
      for (uint32_t c = 0; c < 4; c++) {
        const float4 f = reinterpret_cast<const float4*>(src)[c];
        v[4 * c] = f.x;
        v[4 * c + 1] = f.y;
        v[4 * c + 2] = f.z;
        v[4 * c + 3] = f.w;
      }
      if (i >= 8 - ROPE / 16 && rotate) {
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
          const float c = cs[i][j].x;
          const float s = cs[i][j].y;
          const float re = v[2 * j];
          const float im = v[2 * j + 1];
          v[2 * j] = re * c - im * s;
          v[2 * j + 1] = re * s + im * c;
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < 8; j++)
        qf[i][j] = attn_pack(v[2 * j], v[2 * j + 1]);
    }
  }
  /* Softmax state of the heads this half-wave owns (4 wave + 2 jj + h). */
  float soft_max[2], soft_den[2];
#pragma unroll
  for (uint32_t jj = 0; jj < 2; jj++) {
    soft_max[jj] = sinks[head0 + 4 * wave + 2 * jj + h];
    soft_den[jj] = 1.0f;
  }
  /* acc[4 hb + s]: heads 16 hb .. + 15 by the lanes' own even (s 0) and odd
   * (s 1) dimensions, then the opposite half's (s 2, 3). */
  attn_float8 acc[8];
#pragma unroll
  for (uint32_t j = 0; j < 8; j++)
    acc[j] = attn_float8{};
  __syncthreads();

  /* Staging: two floats of window rows, (code byte, scale byte) of
   * compressed rows. A window row's address is the same for every lane, so
   * it is scalar arithmetic. The compressed rows' stay 32-bit vector offsets
   * from the uniform bases (a context's rows stay far below 4 GiB): reading
   * their indices into scalar registers was 15% slower. */
  uint2 raw[ROWS];
  const auto fetch = [&](uint32_t tile) {
    if (tile < window_tiles) {
#pragma unroll
      for (uint32_t r = 0; r < ROWS; r++) {
        const uint32_t pos = lo + min(tile * ROWS + r, n_window - 1);
        const auto at = (int32_t)(pos - pos0);
        const float* row = at < 0 ? ring + (uint64_t)(pos & (window - 1)) * DIM
                                  : chunk + (uint64_t)(uint32_t)at * DIM;
        const uint64_t pair =
            uniform_ptr(reinterpret_cast<const uint64_t*>(row))[tid];
        raw[r] = make_uint2((uint32_t)pair, (uint32_t)(pair >> 32));
      }
    } else {
      const uint32_t c0 = (tile - window_tiles) * ROWS;
#pragma unroll
      for (uint32_t r = 0; r < ROWS; r++) {
        const uint32_t row = comp_idx[min(c0 + r, n_comp - 1)];
        raw[r] = make_uint2(comp.codes[row * (DIM / 2) + tid],
                            comp.scales[row * (DIM / 16) + tid / 8]);
      }
    }
  };
  /* The tile's columns 2 t (even) and 2 t + 1 (odd) as B operands, and its
   * rows' values of both in LDS. */
  attn_frag col_even, col_odd;
  const auto put = [&](uint32_t r, uint32_t pair0, uint32_t pair1) {
    col_even[r / 2] = __builtin_amdgcn_perm(pair1, pair0, 0x05040100u);
    col_odd[r / 2] = __builtin_amdgcn_perm(pair1, pair0, 0x07060302u);
    auto* at = reinterpret_cast<uint32_t*>(&kv_row[2 * tid]);
    at[r * (kAttnRowPitch / 2)] = pair0;
    at[(r + 1) * (kAttnRowPitch / 2)] = pair1;
  };
  /* One branch per tile, not per row. */
  const auto store = [&](uint32_t tile) {
    if (tile < window_tiles) {
      const auto pair = [&](uint32_t r) {
        return attn_pack(__uint_as_float(raw[r].x), __uint_as_float(raw[r].y));
      };
#pragma unroll
      for (uint32_t r = 0; r < ROWS; r += 2)
        put(r, pair(r), pair(r + 1));
    } else {
      const auto pair = [&](uint32_t r) {
        const _Float16 sc =
            __builtin_bit_cast(_Float16, (uint16_t)(raw[r].y << 7));
        return __builtin_bit_cast(
            uint32_t, __builtin_bit_cast(attn_half2, fp4_pairs[raw[r].x]) *
                          attn_half2{sc, sc});
      };
#pragma unroll
      for (uint32_t r = 0; r < ROWS; r += 2)
        put(r, pair(r), pair(r + 1));
    }
  };

  /* Tile -1 only prefetches tile 0 (one copy of the staging code). */
  for (int32_t tile = -1; tile < (int32_t)tiles; tile++) {
    if (tile >= 0) {
      store(tile);
      lds_barrier();
    }
    if (tile + 1 < (int32_t)tiles)
      fetch(tile + 1);
    if (tile < 0)
      continue;
    const uint32_t nr = tile < (int32_t)window_tiles
                            ? min(ROWS, n_window - tile * ROWS)
                            : min(ROWS, n_comp - (tile - window_tiles) * ROWS);

    /* Partial scores: rows (A operand: lane = row) by this wave's heads. */
    {
      attn_float8 s = attn_float8{};
#pragma unroll
      for (uint32_t i = 0; i < 8; i++)
        s = attn_wmma(lds_frag(&kv_row[l16 * kAttnRowPitch + qk_dim + 16 * i]),
                      qf[i], s);
      /* Accumulator element e of a lane is (row 2 e + lane / 16, head lane %
       * 16). */
#pragma unroll
      for (uint32_t e = 0; e < 8; e++)
        part[wave / 2][2 * e + h][qk_heads + l16] = s[e];
    }
    lds_barrier();

    /* Online softmax: half-wave per head, lane = row. */
#pragma unroll
    for (uint32_t jj = 0; jj < 2; jj++) {
      const uint32_t head = 4 * wave + 2 * jj + h;
      const float s = l16 < nr ? (part[0][l16][head] + part[1][l16][head] +
                                  part[2][l16][head] + part[3][l16][head]) *
                                     scale
                               : -INFINITY;
      const float m_new = fmaxf(soft_max[jj], max16(s));
      const float e = l16 < nr ? expf(s - m_new) : 0.0f;
      /* The sum's last exchange enters the denominator's FMA, with the
       * other partial added after it: fast math left this order to the
       * compiler, whose choice changed with the register budget. */
      float part_sum = e;
      part_sum += dpp_f32<0xb1>(part_sum);
      part_sum += dpp_f32<0x4e>(part_sum);
      part_sum += dpp_f32<0x141>(part_sum);
      const float last = dpp_f32<0x140>(part_sum);
      const float factor = expf(soft_max[jj] - m_new);
      {
#pragma clang fp reassociate(off) contract(off)
        soft_den[jj] = __builtin_fmaf(soft_den[jj], factor, last) + part_sum;
      }
      if (l16 == 0) {
        softmax_rescale[head] = factor;
        if (m_new != soft_max[jj])
          softmax_moved[head / 16] = tile;
      }
      soft_max[jj] = m_new;
      probs[head * kAttnProbPitch + l16] = (_Float16)e;
    }
    lds_barrier();

    /* Output: probabilities (A operand: lane = head) by the staged columns. */
    {
      const attn_frag cols[4] = {col_even, col_odd, swap_halves(col_even),
                                 swap_halves(col_odd)};
#pragma unroll
      for (uint32_t hb = 0; hb < 2; hb++) {
        const attn_frag pa = lds_frag(&probs[(16 * hb + l16) * kAttnProbPitch]);
        /* With every maximum unchanged the factors are all 1. */
        if (softmax_moved[hb] == tile) {
          float factor[8];
#pragma unroll
          for (uint32_t e = 0; e < 8; e++)
            factor[e] = softmax_rescale[16 * hb + 2 * e + h];
#pragma unroll
          for (uint32_t c = 0; c < 4; c++)
#pragma unroll
            for (uint32_t e = 0; e < 8; e++)
              acc[4 * hb + c][e] *= factor[e];
        }
#pragma unroll
        for (uint32_t c = 0; c < 4; c++)
          acc[4 * hb + c] = attn_wmma(pa, cols[c], acc[4 * hb + c]);
      }
    }
    /* The next store overwrites kv_row and the next softmax probs. */
    lds_barrier();
  }

  if (l16 == 0) {
    softmax_den[4 * wave + h] = soft_den[0];
    softmax_den[4 * wave + 2 + h] = soft_den[1];
  }
  __syncthreads();

  /* Accumulator element e of a lane is head 16 hb + 2 e + lane / 16 at
   * dimensions (d, d + 1): d = 64 wave + 32 h + 2 (lane % 16) for the own
   * columns and 64 wave + 32 (1 - h) + 2 (lane % 16) for the opposite
   * half's. */
  const uint32_t d_own = 64 * wave + 32 * h + 2 * l16,
                 d_other = 64 * wave + 32 * (1 - h) + 2 * l16;
  /* The rope dimensions are the last wave's. */
  const bool rotate = rope && wave == 7;
  float2 cs_own = make_float2(1.0f, 0.0f), cs_other = cs_own;
  if (rotate && d_own >= TAIL)
    cs_own = rope[token * (ROPE / 2) + (d_own - TAIL) / 2];
  if (rotate && d_other >= TAIL)
    cs_other = rope[token * (ROPE / 2) + (d_other - TAIL) / 2];
#pragma unroll
  for (uint32_t hb = 0; hb < 2; hb++) {
    /* Element 0 of the accumulators, rotated after each head (a rolled
     * loop keeps the kernel's code within the instruction cache). */
#pragma unroll 1
    for (uint32_t e = 0; e < 8; e++) {
      const uint32_t head = 16 * hb + 2 * e + h;
      const float den = softmax_den[head];
      float v[4];
#pragma unroll
      for (uint32_t c = 0; c < 4; c++) {
        v[c] = acc[4 * hb + c][0] / den;
        acc[4 * hb + c] = __builtin_shufflevector(
            acc[4 * hb + c], acc[4 * hb + c], 1, 2, 3, 4, 5, 6, 7, 0);
      }
      if (rotate) {
#pragma unroll
        for (uint32_t pr = 0; pr < 2; pr++) {
          const float2 cs = pr ? cs_other : cs_own;
          if ((pr ? d_other : d_own) >= TAIL) {
            const float c = cs.x;
            const float s = -cs.y;
            const float re = v[2 * pr];
            const float im = v[2 * pr + 1];
            v[2 * pr] = re * c - im * s;
            v[2 * pr + 1] = re * s + im * c;
          }
        }
      }
      if (rope) {
        /* FP8 blocks of 32 dimensions: the own columns of a half-wave form
         * one, the opposite half's the other. */
#pragma unroll
        for (uint32_t pr = 0; pr < 2; pr++) {
          const float amax =
              max16(fmaxf(fabsf(v[2 * pr]), fabsf(v[2 * pr + 1])));
          const int eb = pow2_ceil_exp(fmaxf(amax, 1.0e-4f) / 448.0f);
#pragma unroll
          for (uint32_t c = 0; c < 2; c++)
            v[2 * pr + c] = fp8_round_scaled(v[2 * pr + c], eb);
        }
      }
      const uint64_t o = ((uint64_t)token * heads + head0 + head) * DIM;
      if (out16) {
        const uint64_t o16 = o + (uint64_t)token * gap16;
        *reinterpret_cast<attn_half2*>(out16 + o16 + d_own) =
            attn_half2{(_Float16)v[0], (_Float16)v[1]};
        *reinterpret_cast<attn_half2*>(out16 + o16 + d_other) =
            attn_half2{(_Float16)v[2], (_Float16)v[3]};
      } else {
        *reinterpret_cast<float2*>(out + o + d_own) = make_float2(v[0], v[1]);
        *reinterpret_cast<float2*>(out + o + d_other) = make_float2(v[2], v[3]);
      }
    }
  }
}

/* Decode attention split over the rows (flash decoding): block (group, split,
 * token) stages its share of the rows in LDS once for 16 heads, one wave per
 * head with an online softmax, and leaves (max, sum, out[512]) per head and
 * split in `partial`; attention_combine_kernel merges the splits with the
 * sink. head_dim 512, 512 threads. */
constexpr uint32_t kAttnSplits = 10;
constexpr uint32_t kAttnSplitHeads = 16;
/* (max, sum, pad, pad, out[512]) per head and split. */
constexpr uint32_t kAttnPartial = 512 + 4;

__global__ __launch_bounds__(512) void attention_split_kernel(
    const float* q, const float* ring, const float* chunk, uint32_t window,
    uint32_t floor, ds41_fp4_rows comp, const uint32_t* all_idx, uint32_t k,
    uint32_t ratio, float* partial, uint32_t pos0, uint32_t heads, float scale,
    const float* inv_freq, ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
  constexpr uint32_t DIM = 512, STAGE = 16;
  const uint32_t token = blockIdx.z;
  const uint32_t split = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t head = blockIdx.x * kAttnSplitHeads + warp;
  const uint32_t p = pos0 + token;
  const uint32_t lo = max(p + 1 > window ? p + 1 - window : 0u, min(floor, p));
  const uint32_t n_window = p - lo + 1;
  const uint32_t n_rows = n_window + min(k, comp_len(p, ratio));
  const uint32_t per = (n_rows + kAttnSplits - 1) / kAttnSplits;
  const uint32_t r0 = min(n_rows, split * per);
  const uint32_t r1 = min(n_rows, r0 + per);
  const uint32_t* idx = all_idx + (uint64_t)token * k;
  __shared__ union {
    float4 f32[STAGE * DIM / 4];
    struct {
      uint2 kv[STAGE * DIM / 4];
      _Float16 e4m3[256];
      uint32_t fp4_pairs[256];
    } f16;
  } sh;

  const float4* q4 = reinterpret_cast<const float4*>(
      q + ((uint64_t)token * heads + head) * DIM);
  const float4 q0 = q4[lane], q1 = q4[lane + 32], q2 = q4[lane + 64];
  float4 q3 = q4[lane + 96];
  /* With inv_freq, rope_tail's rotation of the last kAttnRope dimensions
   * (lanes 16-31 of q3), its expressions and contraction; the empty asm
   * keeps the score sums from reassociating with it. */
  if (inv_freq && lane >= 16) {
    const uint32_t pair0 = 2 * lane - 32;
    float* v = &q3.x;
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) {
      const float angle = (float)p * inv_freq[pair0 + k];
      const float c = cosf(angle);
      const float sn = sinf(angle);
      const float re = v[2 * k];
      const float im = v[2 * k + 1];
      v[2 * k] = __builtin_fmaf(re, c, -(im * sn));
      v[2 * k + 1] = __builtin_fmaf(im, c, re * sn);
    }
  }
  __asm__ volatile("" : "+v"(q3.x), "+v"(q3.y), "+v"(q3.z), "+v"(q3.w));
  float m = -INFINITY, l = 0.0f;
  float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o1 = o0, o2 = o0, o3 = o0;
  auto dot4 = [](const float4& a, const float4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  };
  auto update_row = [&](const float4& k0, const float4& k1, const float4& k2,
                        const float4& k3) {
    float dot = dot4(q0, k0) + dot4(q1, k1) + dot4(q2, k2) + dot4(q3, k3);
    dot = ds41_wave_sum(dot);
    const float score = dot * scale;
    if (score > m) {
      const float old_scale = expf(m - score);
      l = l * old_scale + 1.0f;
      o0.x = o0.x * old_scale + k0.x, o0.y = o0.y * old_scale + k0.y,
      o0.z = o0.z * old_scale + k0.z, o0.w = o0.w * old_scale + k0.w;
      o1.x = o1.x * old_scale + k1.x, o1.y = o1.y * old_scale + k1.y,
      o1.z = o1.z * old_scale + k1.z, o1.w = o1.w * old_scale + k1.w;
      o2.x = o2.x * old_scale + k2.x, o2.y = o2.y * old_scale + k2.y,
      o2.z = o2.z * old_scale + k2.z, o2.w = o2.w * old_scale + k2.w;
      o3.x = o3.x * old_scale + k3.x, o3.y = o3.y * old_scale + k3.y,
      o3.z = o3.z * old_scale + k3.z, o3.w = o3.w * old_scale + k3.w;
      m = score;
    } else {
      const float row_scale = expf(score - m);
      l += row_scale;
      o0.x += k0.x * row_scale, o0.y += k0.y * row_scale,
          o0.z += k0.z * row_scale, o0.w += k0.w * row_scale;
      o1.x += k1.x * row_scale, o1.y += k1.y * row_scale,
          o1.z += k1.z * row_scale, o1.w += k1.w * row_scale;
      o2.x += k2.x * row_scale, o2.y += k2.y * row_scale,
          o2.z += k2.z * row_scale, o2.w += k2.w * row_scale;
      o3.x += k3.x * row_scale, o3.y += k3.y * row_scale,
          o3.z += k3.z * row_scale, o3.w += k3.w * row_scale;
    }
  };
  if (r0 >= n_window && r0 < r1) {
    /* Pure compressed-KV split: E2M1 * E4M3 is exact in FP16, halving LDS
     * bandwidth and footprint while keeping FP32 dot/softmax accumulation. */
    if (tid < 256) {
      sh.f16.e4m3[tid] = (_Float16)e4m3_value(tid);
      const half2_t pair = {(_Float16)e2m1_value(tid & 15u),
                            (_Float16)e2m1_value(tid >> 4)};
      sh.f16.fp4_pairs[tid] = __builtin_bit_cast(uint32_t, pair);
    }
    __syncthreads();
    auto unpack4 = [](uint2 u) -> float4 {
      const half2_t a = __builtin_bit_cast(half2_t, u.x);
      const half2_t b = __builtin_bit_cast(half2_t, u.y);
      return make_float4((float)a.x, (float)a.y, (float)b.x, (float)b.y);
    };
    for (uint32_t row0 = r0; row0 < r1; row0 += STAGE) {
      const uint32_t nr = min(STAGE, r1 - row0);
      for (uint32_t i = tid; i < nr * (DIM / 4); i += blockDim.x) {
        const uint32_t col4 = i & 127u;
        const uint32_t row = idx[(row0 + (i >> 7)) - n_window];
        const uint32_t b = (row * DIM + col4 * 4) / 2;
        const uint16_t c01 = *reinterpret_cast<const uint16_t*>(comp.codes + b);
        const _Float16 sc =
            sh.f16.e4m3[comp.scales[(row * DIM + col4 * 4) / 16]];
        const half2_t sc2 = {sc, sc};
        const half2_t p0 =
            __builtin_bit_cast(half2_t, sh.f16.fp4_pairs[c01 & 0xffu]) * sc2;
        const half2_t p1 =
            __builtin_bit_cast(half2_t, sh.f16.fp4_pairs[c01 >> 8]) * sc2;
        sh.f16.kv[i] = make_uint2(__builtin_bit_cast(uint32_t, p0),
                                  __builtin_bit_cast(uint32_t, p1));
      }
      __syncthreads();
      for (uint32_t r = 0; r < nr; r++) {
        const uint2* kv = sh.f16.kv + r * (DIM / 4);
        update_row(unpack4(kv[lane]), unpack4(kv[lane + 32]),
                   unpack4(kv[lane + 64]), unpack4(kv[lane + 96]));
      }
      __syncthreads();
    }
  } else {
    for (uint32_t row0 = r0; row0 < r1; row0 += STAGE) {
      const uint32_t nr = min(STAGE, r1 - row0);
      for (uint32_t i = tid; i < nr * (DIM / 4); i += blockDim.x) {
        const uint32_t j = row0 + i / (DIM / 4);
        if (j >= n_window) {
          sh.f32[i] =
              kv_load4(comp, idx[j - n_window], (i % (DIM / 4)) * 4, DIM);
        } else {
          const uint32_t pos = lo + j;
          const float* src = pos < pos0 ? ring + (uint64_t)(pos % window) * DIM
                                        : chunk + (uint64_t)(pos - pos0) * DIM;
          sh.f32[i] = reinterpret_cast<const float4*>(src)[i % (DIM / 4)];
        }
      }
      __syncthreads();
      for (uint32_t r = 0; r < nr; r++) {
        const float4* kv = sh.f32 + r * (DIM / 4);
        update_row(kv[lane], kv[lane + 32], kv[lane + 64], kv[lane + 96]);
      }
      __syncthreads();
    }
  }
  float* out =
      partial +
      (((uint64_t)token * heads + head) * kAttnSplits + split) * kAttnPartial;
  if (lane == 0) {
    out[0] = m;
    out[1] = l;
  }
  float4* out4 = reinterpret_cast<float4*>(out + 4);
  out4[lane] = o0;
  out4[lane + 32] = o1;
  out4[lane + 64] = o2;
  out4[lane + 96] = o3;
  ds41_steps_post(steps);
}

/* Block (head, token): out = sum_s exp(m_s - M) o_s / (exp(sink - M) + sum_s
 * exp(m_s - M) l_s). With inv_freq, each thread holds 4 consecutive dimensions
 * and applies rope_fp8_block's inverse rotation and FP8 rounding (block maximum
 * over 8 lanes) to the values ds41_v41_rope_fp8 would read back. 128 threads.
 */
/* Row t of chunk into slot (pos0 + t) % window of ring: the window ring's
 * newest rows, stored once the attention has read the ring. */
__device__ __forceinline__ void store_ring_row(float* ring, const float* chunk,
                                               uint32_t window, uint32_t pos0,
                                               uint32_t t) {
  const float4* src =
      reinterpret_cast<const float4*>(chunk + (uint64_t)t * 512);
  float4* dst =
      reinterpret_cast<float4*>(ring + (uint64_t)((pos0 + t) % window) * 512);
  for (uint32_t i = threadIdx.x; i < 128; i += blockDim.x)
    dst[i] = src[i];
}

__global__ void store_ring_kernel(float* ring, const float* chunk,
                                  uint32_t window, uint32_t pos0) {
  store_ring_row(ring, chunk, window, pos0, blockIdx.x);
}

__global__ void attention_combine_kernel(const float* partial,
                                         const float* sinks, float* out,
                                         uint32_t heads, const float* inv_freq,
                                         uint32_t pos0, float* ring_store,
                                         const float* chunk, uint32_t window,
                                         ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  const uint32_t head = blockIdx.x;
  const uint32_t token = blockIdx.y;
  if (ring_store && head == 0)
    store_ring_row(ring_store, chunk, window, pos0, token);
  const float* part =
      partial + ((uint64_t)token * heads + head) * kAttnSplits * kAttnPartial;
  float m = sinks[head];
  for (uint32_t s = 0; s < kAttnSplits; s++)
    m = fmaxf(m, part[s * kAttnPartial]);
  float den = expf(sinks[head] - m);
  float factor[kAttnSplits];
  for (uint32_t s = 0; s < kAttnSplits; s++) {
    const float ms = part[s * kAttnPartial];
    factor[s] = ms == -INFINITY ? 0.0f : expf(ms - m);
    den += factor[s] * part[s * kAttnPartial + 1];
  }
  float* row = out + ((uint64_t)token * heads + head) * 512;
  if (!inv_freq) {
    for (uint32_t d = threadIdx.x; d < 512; d += blockDim.x) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < kAttnSplits; s++)
        acc += factor[s] * part[s * kAttnPartial + 4 + d];
      row[d] = acc / den;
    }
    ds41_steps_post(steps);
    return;
  }
  const uint32_t d0 = 4 * threadIdx.x;
  float v[4];
#pragma unroll
  for (uint32_t i = 0; i < 4; i++) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < kAttnSplits; s++)
      acc += factor[s] * part[s * kAttnPartial + 4 + d0 + i];
    v[i] = acc / den;
  }
  if (d0 >= 512 - kAttnRope) {
    const uint32_t pair0 = (d0 - (512 - kAttnRope)) / 2;
    const uint32_t pos = pos0 + token;
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) {
      const float angle = (float)pos * inv_freq[pair0 + k];
      const float c = cosf(angle);
      const float s = -sinf(angle);
      const float re = v[2 * k];
      const float im = v[2 * k + 1];
      /* rope_fp8_block's contraction of the same expressions. */
      v[2 * k] = __builtin_fmaf(re, c, -(im * s));
      v[2 * k + 1] = __builtin_fmaf(im, c, re * s);
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 4; i++)
    amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int off = 1; off < 8; off <<= 1)
    amax = fmaxf(amax, ds41_xor_lane(amax, off));
  const float scale = pow2_ceil(fmaxf(amax, 1.0e-4f) / 448.0f);
#pragma unroll
  for (uint32_t i = 0; i < 4; i++)
    row[d0 + i] =
        round_e4m3(fminf(fmaxf(v[i] / scale, -448.0f), 448.0f)) * scale;
  ds41_steps_post(steps);
}

/* Block (head, token): the DSpark block attention. Keys are the ring rows of
 * positions first .. first + n_ring - 1 (slot pos % window) and every block
 * row. */
__global__ void dspark_attention_kernel(const float* q, const float* ring,
                                        uint32_t first, uint32_t n_ring,
                                        uint32_t window, const float* block_kv,
                                        uint32_t n_block, const float* sinks,
                                        float* out, uint32_t heads,
                                        uint32_t head_dim, float scale) {
  extern __shared__ float scores[];
  const uint32_t head = blockIdx.x;
  const uint32_t token = blockIdx.y;
  const float* qh = q + ((uint64_t)token * heads + head) * head_dim;
  auto key = [&](uint32_t j) {
    return j < n_ring ? ring + (uint64_t)((first + j) % window) * head_dim
                      : block_kv + (uint64_t)(j - n_ring) * head_dim;
  };
  const uint32_t n = n_ring + n_block;
  const uint32_t warps = blockDim.x / warpSize;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  for (uint32_t j = warp; j < n; j += warps) {
    const float* k = key(j);
    float dot = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += warpSize)
      dot += qh[d] * k[d];
    dot = ds41_wave_sum(dot);
    if (lane == 0)
      scores[j] = dot * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t j = threadIdx.x; j < n; j += blockDim.x)
    m = fmaxf(m, scores[j]);
  m = fmaxf(block_max(m), sinks[head]);
  float sum = 0.0f;
  for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
    scores[j] = expf(scores[j] - m);
    sum += scores[j];
  }
  sum = block_sum(sum) + expf(sinks[head] - m);
  __syncthreads();
  for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t j = 0; j < n; j++)
      acc += scores[j] * key(j)[d];
    out[((uint64_t)token * heads + head) * head_dim + d] = acc / sum;
  }
}

/* Block = one head and all n_block <= kMaxT queries: the queries share every
 * key, so the block reads each key row once for all of them. head_dim is a
 * multiple of 128 (float4 per lane); the output phase interleaves the keys
 * over four thread groups and sums their partials. */
template<uint32_t kMaxT>
__global__ void __launch_bounds__(512)
    dspark_attention_head_kernel(const float* q, const float* ring,
                                 uint32_t first, uint32_t n_ring,
                                 uint32_t window, const float* block_kv,
                                 uint32_t n_block, const float* sinks,
                                 float* out, uint32_t heads, uint32_t head_dim,
                                 float scale) {
  extern __shared__ float smem[];
  const uint32_t head = blockIdx.x;
  const uint32_t n = n_ring + n_block;
  const uint32_t dim4 = head_dim / 4;
  float4* qs = (float4*)smem;  // [n_block][dim4], later partial sums
  float* scores = smem + n_block * head_dim;  // [n_block][n]
  float* inv = scores + n_block * n;          // [n_block]
  auto key = [&](uint32_t j) {
    return (const float4*)(j < n_ring
                               ? ring +
                                     (uint64_t)((first + j) % window) * head_dim
                               : block_kv + (uint64_t)(j - n_ring) * head_dim);
  };
  for (uint32_t i = threadIdx.x; i < n_block * dim4; i += blockDim.x) {
    const uint32_t t = i / dim4, d = i % dim4;
    qs[i] = ((const float4*)(q + ((uint64_t)t * heads + head) * head_dim))[d];
  }
  __syncthreads();
  const uint32_t warps = blockDim.x / warpSize;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  for (uint32_t j = warp; j < n; j += warps) {
    const float4* k = key(j);
    float dot[kMaxT] = {};
    for (uint32_t d = lane; d < dim4; d += warpSize) {
      const float4 kd = k[d];
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float4 qd = qs[t * dim4 + d];
          dot[t] += qd.x * kd.x + qd.y * kd.y + qd.z * kd.z + qd.w * kd.w;
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < kMaxT; t++) {
      if (t >= n_block)
        break;
      float v = dot[t];
      v = ds41_wave_sum(v);
      if (lane == 0)
        scores[t * n + j] = v * scale;
    }
  }
  __syncthreads();
  for (uint32_t t = warp; t < n_block; t += warps) {
    float* row = scores + t * n;
    float m = sinks[head];
    for (uint32_t j = lane; j < n; j += warpSize)
      m = fmaxf(m, row[j]);
    m = ds41_wave_max(m);
    float sum = 0.0f;
    for (uint32_t j = lane; j < n; j += warpSize) {
      const float e = expf(row[j] - m);
      row[j] = e;
      sum += e;
    }
    sum = ds41_wave_sum(sum);
    if (lane == 0)
      inv[t] = 1.0f / (sum + expf(sinks[head] - m));
  }
  __syncthreads();
  constexpr uint32_t kParts = 4;
  const uint32_t part = threadIdx.x / dim4;
  const uint32_t d = threadIdx.x % dim4;
  float4 acc[kMaxT];
#pragma unroll
  for (uint32_t t = 0; t < kMaxT; t++)
    acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (part < kParts)
    for (uint32_t j = part; j < n; j += kParts) {
      const float4 kd = key(j)[d];
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float p = scores[t * n + j];
          acc[t].x += p * kd.x;
          acc[t].y += p * kd.y;
          acc[t].z += p * kd.z;
          acc[t].w += p * kd.w;
        }
    }
  for (uint32_t from = 1; from < kParts; from++) {
    if (part == from)
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block)
          qs[t * dim4 + d] = acc[t];
    __syncthreads();
    if (part == 0)
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float4 o = qs[t * dim4 + d];
          acc[t].x += o.x;
          acc[t].y += o.y;
          acc[t].z += o.z;
          acc[t].w += o.w;
        }
    __syncthreads();
  }
  if (part == 0)
#pragma unroll
    for (uint32_t t = 0; t < kMaxT; t++)
      if (t < n_block) {
        const float s = inv[t];
        ((float4*)(out + ((uint64_t)t * heads + head) * head_dim))[d] =
            make_float4(acc[t].x * s, acc[t].y * s, acc[t].z * s, acc[t].w * s);
      }
}

constexpr uint32_t kDsparkAttnMaxJobs = 8;
struct DsparkAttnBatch {
  ds41_dspark_attn_job jobs[kDsparkAttnMaxJobs];
};

/* Fused and batched DSpark block attention: applies forward rope_tail(q) on
 * shared-memory load and inverse rope_fp8(out) on store (8-lane warp amax) for
 * blockIdx.y's session, eliminating 2 launches and 2 global round-trips per
 * job.
 */
template<uint32_t kMaxT>
__global__ void __launch_bounds__(512)
    dspark_attention_head_rope_batch_kernel(DsparkAttnBatch batch,
                                            uint32_t window, uint32_t n_block,
                                            const float* sinks, uint32_t heads,
                                            uint32_t head_dim,
                                            uint32_t rope_dim, float scale) {
  extern __shared__ float smem[];
  const ds41_dspark_attn_job job = batch.jobs[blockIdx.y];
  const uint32_t head = blockIdx.x;
  const uint32_t n_ring = job.n_ring;
  const uint32_t n = n_ring + n_block;
  const uint32_t dim4 = head_dim / 4;
  float4* qs = (float4*)smem;
  float* scores = smem + n_block * head_dim;
  float* inv = scores + n_block * n;
  auto key = [&](uint32_t j) {
    return (
        const float4*)(j < n_ring
                           ? job.ring +
                                 (uint64_t)((job.first + j) % window) * head_dim
                           : job.block_kv + (uint64_t)(j - n_ring) * head_dim);
  };
  for (uint32_t i = threadIdx.x; i < n_block * dim4; i += blockDim.x) {
    const uint32_t t = i / dim4, d = i % dim4;
    float4 qd =
        ((const float4*)(job.q + ((uint64_t)t * heads + head) * head_dim))[d];
    const uint32_t d0 = 4 * d;
    if (job.inv_freq && d0 >= head_dim - rope_dim) {
      const uint32_t pair0 = (d0 - (head_dim - rope_dim)) / 2;
      const uint32_t pos = job.pos0 + t;
      const float a0 = (float)pos * job.inv_freq[pair0];
      const float c0 = cosf(a0), s0 = sinf(a0);
      const float re0 = qd.x, im0 = qd.y;
      qd.x = re0 * c0 - im0 * s0;
      qd.y = re0 * s0 + im0 * c0;
      const float a1 = (float)pos * job.inv_freq[pair0 + 1];
      const float c1 = cosf(a1), s1 = sinf(a1);
      const float re1 = qd.z, im1 = qd.w;
      qd.z = re1 * c1 - im1 * s1;
      qd.w = re1 * s1 + im1 * c1;
    }
    qs[i] = qd;
  }
  __syncthreads();
  const uint32_t warps = blockDim.x / warpSize;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  for (uint32_t j = warp; j < n; j += warps) {
    const float4* k = key(j);
    float dot[kMaxT] = {};
    for (uint32_t d = lane; d < dim4; d += warpSize) {
      const float4 kd = k[d];
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float4 qd = qs[t * dim4 + d];
          dot[t] += qd.x * kd.x + qd.y * kd.y + qd.z * kd.z + qd.w * kd.w;
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < kMaxT; t++) {
      if (t >= n_block)
        break;
      float v = dot[t];
      v = ds41_wave_sum(v);
      if (lane == 0)
        scores[t * n + j] = v * scale;
    }
  }
  __syncthreads();
  for (uint32_t t = warp; t < n_block; t += warps) {
    float* row = scores + t * n;
    float m = sinks[head];
    for (uint32_t j = lane; j < n; j += warpSize)
      m = fmaxf(m, row[j]);
    m = ds41_wave_max(m);
    float sum = 0.0f;
    for (uint32_t j = lane; j < n; j += warpSize) {
      const float e = expf(row[j] - m);
      row[j] = e;
      sum += e;
    }
    sum = ds41_wave_sum(sum);
    if (lane == 0)
      inv[t] = 1.0f / (sum + expf(sinks[head] - m));
  }
  __syncthreads();
  constexpr uint32_t kParts = 4;
  const uint32_t part = threadIdx.x / dim4;
  const uint32_t d = threadIdx.x % dim4;
  float4 acc[kMaxT];
#pragma unroll
  for (uint32_t t = 0; t < kMaxT; t++)
    acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (part < kParts)
    for (uint32_t j = part; j < n; j += kParts) {
      const float4 kd = key(j)[d];
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float p = scores[t * n + j];
          acc[t].x += p * kd.x;
          acc[t].y += p * kd.y;
          acc[t].z += p * kd.z;
          acc[t].w += p * kd.w;
        }
    }
  for (uint32_t from = 1; from < kParts; from++) {
    if (part == from)
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block)
          qs[t * dim4 + d] = acc[t];
    __syncthreads();
    if (part == 0)
#pragma unroll
      for (uint32_t t = 0; t < kMaxT; t++)
        if (t < n_block) {
          const float4 o = qs[t * dim4 + d];
          acc[t].x += o.x;
          acc[t].y += o.y;
          acc[t].z += o.z;
          acc[t].w += o.w;
        }
    __syncthreads();
  }
  if (part == 0) {
    const uint32_t d0 = 4 * d;
#pragma unroll
    for (uint32_t t = 0; t < kMaxT; t++)
      if (t < n_block) {
        const float s = inv[t];
        float v[4] = {acc[t].x * s, acc[t].y * s, acc[t].z * s, acc[t].w * s};
        if (job.inv_freq) {
          if (d0 >= head_dim - rope_dim) {
            const uint32_t pair0 = (d0 - (head_dim - rope_dim)) / 2;
            const uint32_t pos = job.pos0 + t;
#pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
              const float angle = (float)pos * job.inv_freq[pair0 + k];
              const float c = cosf(angle);
              const float sn = -sinf(angle);
              const float re = v[2 * k];
              const float im = v[2 * k + 1];
              v[2 * k] = __builtin_fmaf(re, c, -(im * sn));
              v[2 * k + 1] = __builtin_fmaf(im, c, re * sn);
            }
          }
          float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                             fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
          for (int off = 1; off < 8; off <<= 1)
            amax = fmaxf(amax, ds41_xor_lane(amax, off));
          const float scale_fp8 = pow2_ceil(fmaxf(amax, 1.0e-4f) / 448.0f);
#pragma unroll
          for (uint32_t i = 0; i < 4; i++)
            v[i] = round_e4m3(fminf(fmaxf(v[i] / scale_fp8, -448.0f), 448.0f)) *
                   scale_fp8;
        }
        ((float4*)(job.out + ((uint64_t)t * heads + head) * head_dim))[d] =
            make_float4(v[0], v[1], v[2], v[3]);
      }
  }
}

__global__ void hc_mean_kernel(const float* h, float* out, uint64_t out_stride,
                               uint32_t hc, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (i >= dim)
    return;
  const float* row = h + (uint64_t)t * hc * dim + i;
  float sum = 0.0f;
  for (uint32_t c = 0; c < hc; c++)
    sum += row[(uint64_t)c * dim];
  out[t * out_stride + i] = sum / (float)hc;
}

/* out[0:rank] = table row tokens[index] (F32, or BF16 when bf16). */
__global__ void gather_row_kernel(const void* table, int format,
                                  const int32_t* tokens, uint32_t index,
                                  float* out, uint32_t rank) {
  const uint64_t row = (uint64_t)tokens[index] * rank;
  for (uint32_t d = threadIdx.x; d < rank; d += blockDim.x)
    out[d] = ds41_gemv_tasks::TableValue(table, format, row + d);
}

/* tokens[index] = argmax over finite x[v] + bias[v], the first on ties; -1 when
 * none. One block. */
/* Block b takes row b of x (tokens[index + b]). */
__global__ void __launch_bounds__(1024)
    argmax_bias_kernel(const float* x, const float* bias, uint32_t n,
                       int32_t* tokens, uint32_t index,
                       const int32_t* id_map = nullptr) {
  x += (uint64_t)blockIdx.x * n;
  index += blockIdx.x;
  __shared__ float best_v[1024];
  __shared__ int32_t best_i[1024];
  float v = -INFINITY;
  int32_t at = -1;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float s = x[i] + (bias ? bias[i] : 0.0f);
    if (isfinite(s) && (at < 0 || s > v)) {
      v = s;
      at = (int32_t)i;
    }
  }
  best_v[threadIdx.x] = v;
  best_i[threadIdx.x] = at;
  __syncthreads();
  for (uint32_t step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      const float ov = best_v[threadIdx.x + step];
      const int32_t oi = best_i[threadIdx.x + step];
      if (oi >= 0 &&
          (best_i[threadIdx.x] < 0 || ov > best_v[threadIdx.x] ||
           (ov == best_v[threadIdx.x] && oi < best_i[threadIdx.x]))) {
        best_v[threadIdx.x] = ov;
        best_i[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0)
    tokens[index] = id_map && best_i[0] >= 0 ? id_map[best_i[0]] : best_i[0];
}

/* argmax_bias_kernel's selection (bias-free) over a row in kArgmaxBlocks
 * blocks: block b of row r leaves its best finite (value, lowest index) in
 * g_argmax_v/i[r][b], and the row's last block merges them by the same
 * order, so the token is the one block's. */
constexpr uint32_t kArgmaxBlocks = 64, kArgmaxRows = 64;
__device__ float g_argmax_v[kArgmaxRows][kArgmaxBlocks];
__device__ int32_t g_argmax_i[kArgmaxRows][kArgmaxBlocks];
__device__ uint32_t g_argmax_done[kArgmaxRows];

__device__ __forceinline__ bool argmax_better(float ov, int32_t oi, float v,
                                              int32_t i) {
  return oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i));
}

__global__ void __launch_bounds__(256)
    argmax_wide_kernel(const float* x, uint32_t n, int32_t* tokens) {
  const uint32_t row = blockIdx.y;
  x += (uint64_t)row * n;
  __shared__ float best_v[256];
  __shared__ int32_t best_i[256];
  __shared__ bool last;
  const uint32_t stride = gridDim.x * blockDim.x;
  float v = -INFINITY;
  int32_t at = -1;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float s = x[i];
    if (isfinite(s) && (at < 0 || s > v)) {
      v = s;
      at = (int32_t)i;
    }
  }
  best_v[threadIdx.x] = v;
  best_i[threadIdx.x] = at;
  __syncthreads();
  for (uint32_t step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step &&
        argmax_better(best_v[threadIdx.x + step], best_i[threadIdx.x + step],
                      best_v[threadIdx.x], best_i[threadIdx.x])) {
      best_v[threadIdx.x] = best_v[threadIdx.x + step];
      best_i[threadIdx.x] = best_i[threadIdx.x + step];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    g_argmax_v[row][blockIdx.x] = best_v[0];
    g_argmax_i[row][blockIdx.x] = best_i[0];
    __threadfence();
    last = atomicAdd(&g_argmax_done[row], 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last || threadIdx.x >= 32)
    return;
  __threadfence();
  /* One warp merges the blocks: lane l takes blocks l and l + 32. */
  float bv = -INFINITY;
  int32_t bi = -1;
  for (uint32_t b = threadIdx.x; b < gridDim.x; b += 32) {
    const float ov = __hip_atomic_load(&g_argmax_v[row][b], __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
    const int32_t oi = __hip_atomic_load(&g_argmax_i[row][b], __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT);
    if (argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) {
    const float ov = ds41_xor_lane(bv, off);
    const int32_t oi = ds41_xor_lane(bi, off);
    if (argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (threadIdx.x == 0) {
    tokens[row] = bi;
    g_argmax_done[row] = 0;
  }
}

/* Markov rows fused with their selection: block b owns tokens
 * [b * span, (b + 1) * span) and emits its kSel best finite values of
 * logits[t] + W2[t] . x (W2 FP16 rows of 256), descending and then lowest
 * token. Contiguous ownership makes the candidate index order the token
 * order, so a merge over candidates keeps the lowest-token tie rule. */
constexpr uint32_t kMarkovBlocks = 256;

template<uint32_t kSel>
__global__ void __launch_bounds__(256)
    markov_select_kernel(const _Float16* w2, const float* x,
                         const float* logits, uint32_t n, float* cand_v,
                         int32_t* cand_i) {
  const uint32_t lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const uint32_t span = (n + gridDim.x - 1) / gridDim.x;
  const uint32_t begin = blockIdx.x * span, end = min(n, begin + span);
  float xv[8];
  {
    const float4* xp = reinterpret_cast<const float4*>(x) + 2 * lane;
    const float4 a = xp[0], b = xp[1];
    xv[0] = a.x, xv[1] = a.y, xv[2] = a.z, xv[3] = a.w, xv[4] = b.x,
    xv[5] = b.y, xv[6] = b.z, xv[7] = b.w;
  }
  float best_v[kSel];
  int32_t best_i[kSel];
#pragma unroll
  for (uint32_t j = 0; j < kSel; ++j) {
    best_v[j] = -INFINITY;
    best_i[j] = -1;
  }
  constexpr uint32_t kUnroll = 4;
  for (uint32_t r0 = begin + wave; r0 < end; r0 += 8 * kUnroll) {
    uint4 packed[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + 8 * u;
      packed[u] =
          r < end ? reinterpret_cast<const uint4*>(w2 + (uint64_t)r * 256)[lane]
                  : uint4{};
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + 8 * u;
      const _Float16* h = reinterpret_cast<const _Float16*>(&packed[u]);
      float dot = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < 8; ++e)
        dot += (float)h[e] * xv[e];
      dot = ds41_wave_sum(dot);
      if (r >= end)
        continue;
      const float v = logits[r] + dot;
      if (!isfinite(v))
        continue;
      // Rows arrive in increasing token order, so a strict test keeps ties
      // stable.
      uint32_t at = kSel;
#pragma unroll
      for (uint32_t j = 0; j < kSel; ++j)
        if (at == kSel && (best_i[j] < 0 || v > best_v[j]))
          at = j;
#pragma unroll
      for (uint32_t j = kSel - 1; j > 0; --j)
        if (j > at) {
          best_v[j] = best_v[j - 1];
          best_i[j] = best_i[j - 1];
        }
      if (at < kSel) {
        best_v[at] = v;
        best_i[at] = (int32_t)r;
      }
    }
  }
  __shared__ float sv[8][kSel];
  __shared__ int32_t si[8][kSel];
  if (lane == 0)
#pragma unroll
    for (uint32_t j = 0; j < kSel; ++j) {
      sv[wave][j] = best_v[j];
      si[wave][j] = best_i[j];
    }
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  uint32_t head[8] = {};
  for (uint32_t j = 0; j < kSel; ++j) {
    int w = -1;
    for (int c = 0; c < 8; ++c) {
      if (head[c] >= kSel || si[c][head[c]] < 0)
        continue;
      const float cv = sv[c][head[c]];
      const int32_t ci = si[c][head[c]];
      if (w < 0 || cv > sv[w][head[w]] ||
          (cv == sv[w][head[w]] && ci < si[w][head[w]]))
        w = c;
    }
    cand_v[blockIdx.x * kSel + j] = w < 0 ? -INFINITY : sv[w][head[w]];
    cand_i[blockIdx.x * kSel + j] = w < 0 ? -1 : si[w][head[w]];
    if (w >= 0)
      ++head[w];
  }
}

/* Eight best finite biased logits, descending and then lowest token id.
 * Each lane retains its local eight; global rounds merge those sorted lists. */
template<bool kPropose>
__global__ void __launch_bounds__(256)
    top8_bias_kernel(const float* x, const float* bias, uint32_t n,
                     int32_t* ids, float* logits, const uint32_t* draw,
                     float temperature, ds41_v41_proposal* proposal,
                     int32_t* token, const int32_t* id_map = nullptr) {
  constexpr uint32_t K = 8;
  float local_v[K];
  int32_t local_i[K];
#pragma unroll
  for (uint32_t j = 0; j < K; ++j) {
    local_v[j] = -INFINITY;
    local_i[j] = -1;
  }
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = x[i] + (bias ? bias[i] : 0.0f);
    if (!isfinite(v))
      continue;
    uint32_t at = K;
#pragma unroll
    for (uint32_t j = 0; j < K; ++j)
      if (at == K && (local_i[j] < 0 || v > local_v[j]))
        at = j;
#pragma unroll
    for (uint32_t j = K - 1; j > 0; --j)
      if (j > at) {
        local_v[j] = local_v[j - 1];
        local_i[j] = local_i[j - 1];
      }
    if (at < K) {
      local_v[at] = v;
      local_i[at] = (int32_t)i;
    }
  }
  __shared__ float best_v[256];
  __shared__ int32_t best_i[256];
  uint32_t cursor = 0;
  for (uint32_t j = 0; j < K; ++j) {
    best_v[threadIdx.x] = cursor < K ? local_v[cursor] : -INFINITY;
    best_i[threadIdx.x] = cursor < K ? local_i[cursor] : -1;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2; step; step >>= 1) {
      if (threadIdx.x < step) {
        const float ov = best_v[threadIdx.x + step];
        const int32_t oi = best_i[threadIdx.x + step];
        if (oi >= 0 &&
            (best_i[threadIdx.x] < 0 || ov > best_v[threadIdx.x] ||
             (ov == best_v[threadIdx.x] && oi < best_i[threadIdx.x]))) {
          best_v[threadIdx.x] = ov;
          best_i[threadIdx.x] = oi;
        }
      }
      __syncthreads();
    }
    const int32_t winner = best_i[0];
    if (threadIdx.x == 0) {
      ids[j] = id_map && winner >= 0 ? id_map[winner] : winner;
      logits[j] = best_v[0];
    }
    if (cursor < K && local_i[cursor] == winner)
      ++cursor;
    __syncthreads();  // every lane consumes the winner before the next round
  }
  if constexpr (kPropose) {
    if (threadIdx.x != 0)
      return;
    /* q: the temperature softmax of the eight candidates in 24-bit units
     * (the remainder joins the best), or a point mass on a concentrated best;
     * the draw uses this exact q, which the host retains for verification. */
    ds41_v41_proposal q{};
    if (ids[K - 1] < 0) {
      q.token = -1;
      *proposal = q;
      return;
    }
    float e[K], total = 0.0f;
    for (uint32_t j = 0; j < K; ++j)
      total += e[j] = expf((logits[j] - logits[0]) / temperature);
    constexpr uint32_t kUnits = 1u << 24;
    if (e[0] / total >= 0.7f) {
      q.size = 1;
      q.ids[0] = q.token = ids[0];
      q.masses[0] = kUnits;
    } else {
      uint32_t sum = 0;
      for (uint32_t j = 0; j < K; ++j) {
        q.ids[j] = ids[j];
        sum += q.masses[j] = (uint32_t)floorf(e[j] / total * (float)kUnits);
      }
      q.masses[0] += kUnits - sum;
      q.size = K;
      uint32_t cumulative = 0;
      q.token = ids[K - 1];
      for (uint32_t j = 0; j < K; ++j) {
        cumulative += q.masses[j];
        if (*draw < cumulative) {
          q.token = ids[j];
          break;
        }
      }
    }
    *proposal = q;
    *token = q.token;
  }
}

/* Block per token. */
/* Routing of one token per block, one expert per thread: each wave takes its
 * k best (larger choice, then lower index) with shuffles, and wave 0 takes
 * the k best of those candidates in the same order, which are the k rounds
 * of a block-wide argmax without their barriers. */
__device__ __forceinline__ bool route_better(float v, uint32_t a, float bv,
                                             uint32_t ba) {
  return v > bv || (v == bv && a < ba);
}
constexpr uint32_t kRouteMaxExperts = 512, kRouteMaxK = 16,
                   kRouteWaves = kRouteMaxExperts / 32;
/* Shows the host that a token's ranked routes, in its own memory, are whole:
 * by the thread that wrote them. */
__device__ __forceinline__ void land_routes(uint32_t* landed) {
  if (landed)
    __hip_atomic_fetch_add(landed, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void __launch_bounds__(kRouteMaxExperts)
    route_kernel(const float* all_logits, const float* bias, int32_t* all_ids,
                 float* all_weights, uint32_t n_experts, uint32_t k,
                 float route_scale, int32_t* all_ranked, uint32_t ranks,
                 uint32_t* done, uint32_t count, uint32_t* landed) {
  if (done)
    ds41_ticket_wait(done, count);
  __shared__ float cand_v[kRouteWaves][kRouteMaxK];
  __shared__ float cand_s[kRouteWaves][kRouteMaxK];
  __shared__ uint32_t cand_i[kRouteWaves][kRouteMaxK];
  const float* logits = all_logits + (uint64_t)blockIdx.x * n_experts;
  int32_t* ids = all_ids + (uint64_t)blockIdx.x * k;
  float* weights = all_weights + (uint64_t)blockIdx.x * k;
  /* With all_ranked, rows of `ranks` (> k) more picks in the same order: the
   * first k picks, and so ids and weights, are unchanged. */
  const uint32_t picks = all_ranked ? ranks : k;
  int32_t* ranked =
      all_ranked ? all_ranked + (uint64_t)blockIdx.x * ranks : nullptr;
  const uint32_t e = threadIdx.x, lane = e % warpSize, wave = e / warpSize,
                 waves = blockDim.x / warpSize;
  float score = 0.0f, choice = -INFINITY;
  uint32_t idx = 0xffffffffu;
  if (e < n_experts) {
    const float x = __hip_atomic_load(&logits[e], __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT);
    const float softplus = x > 20.0f ? x : log1pf(expf(x));
    score = sqrtf(softplus);
    choice = score + bias[e];
    idx = e;
  }
  for (uint32_t s = 0; s < picks; s++) {
    float v = choice;
    uint32_t at = idx;
#pragma unroll
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = ds41_xor_lane(v, o);
      const uint32_t oa = ds41_xor_lane(at, o);
      if (route_better(ov, oa, v, at)) {
        v = ov;
        at = oa;
      }
    }
    const float sc = __shfl(score, at % warpSize);
    if (lane == 0) {
      cand_v[wave][s] = v;
      cand_i[wave][s] = at;
      cand_s[wave][s] = sc;
    }
    if (idx == at) {
      choice = -INFINITY;
      idx = 0xffffffffu;
    }
  }
  __syncthreads();
  if (wave != 0)
    return;
  constexpr uint32_t kPer = kRouteWaves * kRouteMaxK / 32;
  const uint32_t n_cand = waves * picks;
  float cv[kPer], cs[kPer];
  uint32_t ci[kPer];
#pragma unroll
  for (uint32_t j = 0; j < kPer; j++) {
    const uint32_t q = lane + 32 * j;
    cv[j] = -INFINITY;
    ci[j] = 0xffffffffu;
    cs[j] = 0.0f;
    if (q < n_cand) {
      cv[j] = cand_v[q / picks][q % picks];
      ci[j] = cand_i[q / picks][q % picks];
      cs[j] = cand_s[q / picks][q % picks];
    }
  }
  float picked[kRouteMaxK];
  for (uint32_t s = 0; s < picks; s++) {
    float v = -INFINITY, sc = 0.0f;
    uint32_t at = 0xffffffffu;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++)
      if (route_better(cv[j], ci[j], v, at)) {
        v = cv[j];
        at = ci[j];
        sc = cs[j];
      }
#pragma unroll
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = ds41_xor_lane(v, o);
      const uint32_t oa = ds41_xor_lane(at, o);
      const float os = ds41_xor_lane(sc, o);
      if (route_better(ov, oa, v, at)) {
        v = ov;
        at = oa;
        sc = os;
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++)
      if (ci[j] == at) {
        cv[j] = -INFINITY;
        ci[j] = 0xffffffffu;
      }
    if (lane == 0 && ranked)
      ranked[s] = at < n_experts ? (int32_t)at : -1;
    if (s >= k)
      continue;
    picked[s] = sc;
    if (lane == 0)
      ids[s] = (int32_t)at;
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++)
      sum += picked[s];
    for (uint32_t s = 0; s < k; s++)
      weights[s] = picked[s] / (sum + 1.0e-20f) * route_scale;
    land_routes(landed);
    if (done)
      ds41_ticket_post(done);
  }
}

__device__ __forceinline__ float swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  return g / (1.0f + expf(-g)) * u;
}

__global__ void swiglu_half_kernel(const float* gate, const float* up,
                                   _Float16* out, uint32_t count, uint32_t n,
                                   uint32_t stride, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float value = swiglu(gate[i], up[i], limit);
  /* Rounded to FP32 first, as in swiglu_kernel's output: the compiler would
   * fuse the last product with the conversion, which rounds once and differs
   * for some ties. */
  __asm__ volatile("" : "+v"(value));
  const uint32_t row = i / n;
  out[(uint64_t)row * stride + (i - row * n)] = (_Float16)value;
}

__global__ void swiglu_kernel(const float* gate, const float* up,
                              const float* weight, float* out, uint32_t rows,
                              uint32_t n, float limit) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (uint64_t)rows * n)
    return;
  const float h = swiglu(gate[i], up[i], limit);
  out[i] = weight ? weight[i / n] * h : h;
}

/* Block (copy, token). */
__global__ void engram_gate_kernel(float* h, const float* kv,
                                   const float* weight, uint32_t dim,
                                   uint32_t hc, float eps) {
  const uint32_t c = blockIdx.x;
  const uint64_t t = blockIdx.y;
  float* hc_row = h + (t * hc + c) * dim;
  const float* kvt = kv + t * (hc + 1) * dim;
  const float* key = kvt + (uint64_t)c * dim;
  const float* value = kvt + (uint64_t)hc * dim;
  float hh = 0.0f;
  float kk = 0.0f;
  float dot = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float w = weight[(uint64_t)c * dim + i];
    hh += hc_row[i] * hc_row[i];
    kk += key[i] * key[i];
    dot += hc_row[i] * w * key[i];
  }
  hh = block_sum(hh);
  kk = block_sum(kk);
  dot = block_sum(dot);
  const float rstd =
      rsqrtf(hh / (float)dim + eps) * rsqrtf(kk / (float)dim + eps);
  const float d = dot * rstd * rsqrtf((float)dim);
  const float gate =
      1.0f / (1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1.0e-6f)), d)));
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    hc_row[i] += gate * value[i];
}

uint32_t blocks_for(uint64_t n, uint32_t threads = kThreads) {
  return (uint32_t)((n + threads - 1) / threads);
}

uint32_t max_comp_len(uint32_t pos0, uint32_t n, uint32_t ratio) {
  return ratio ? (pos0 + n) / ratio : 0u;
}

}  // namespace

__global__ void bridge_kernel() {}

/* Block b's i-th piece is the (i * blocks + b)-th of the listed weights'
 * pieces taken in turn, so the pieces read when the ticket's steps arrive are
 * the weights' heads. */
constexpr uint32_t kAheadBlocks = 16, kAheadThreads = 256, kAheadLoads = 4;
constexpr uint64_t kAheadPiece = 16ull * kAheadThreads * kAheadLoads;
constexpr uint64_t kAheadBytes = 12ull << 20;
__global__ void __launch_bounds__(kAheadThreads)
    read_ahead_kernel(ds41_v41_read_list list, uint32_t pieces,
                      const uint32_t* done, uint32_t count) {
  for (uint32_t p = blockIdx.x; p < pieces; p += gridDim.x) {
    if ((int32_t)(__hip_atomic_load(done, __ATOMIC_RELAXED,
                                    __HIP_MEMORY_SCOPE_AGENT) -
                  count) >= 0)
      return;
    const uint32_t r = p % list.count;
    const uint64_t at = p / list.count * kAheadPiece;
    if (at + kAheadPiece > list.bytes[r])
      continue;
    const auto* w = reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(list.w[r]) + at);
    uint4 v[kAheadLoads];
#pragma unroll
    for (uint32_t i = 0; i < kAheadLoads; i++)
      v[i] = w[i * kAheadThreads + threadIdx.x];
#pragma unroll
    for (uint32_t i = 0; i < kAheadLoads; i++)
      asm volatile("" : : "v"(v[i].x), "v"(v[i].y), "v"(v[i].z), "v"(v[i].w));
  }
}

extern "C" int ds41_v41_read_ahead(const ds41_v41_read_list* list,
                                   const ds41_v41_ticket* until) {
  if (list->count == 0 || list->count > 4)
    return list->count != 0;
  uint64_t longest = 0;
  for (uint32_t r = 0; r < list->count; r++)
    longest = std::max(longest, list->bytes[r] / kAheadPiece);
  const uint32_t pieces =
      (uint32_t)std::min(longest * list->count, kAheadBytes / kAheadPiece);
  if (pieces != 0)
    (void)ds41_launch_unordered(read_ahead_kernel, dim3(kAheadBlocks),
                                dim3(kAheadThreads), *list, pieces, until->done,
                                until->count);
  return launch_ok("read ahead");
}

/* ds41_v41_read_on: the waves of kOnTeams workgroups take parts of the listed
 * weights in turn, a word of every cache line. They start one only while no
 * matvec takes further rows (two looks at the meter agree), so they fill the
 * gaps between matvecs and leave DRAM to them otherwise, and only within
 * kOnLead bytes of the last row started, which is what the 32 MiB cache keeps
 * beside the rest. They leave out the last ones of every kOnOf chunks: the
 * matvec then has DRAM to read beside the cache and passes both rates. Parts a
 * matvec has reached are left to it. Reading every chunk, 3 of 4 or 1 of 2 was
 * slower.
 *
 * Matvecs under kOnSmall bytes take as long from the cache as from DRAM. Of
 * their weights every chunk is read, and since they then leave DRAM idle, the
 * waves read on beside them. */
constexpr uint32_t kOnTeams = 12, kOnThreads = 256, kOnLine = 128;
constexpr uint32_t kOnChunk = kOnThreads * kOnLine;
constexpr uint32_t kOnPart = 32 * kOnLine;  // one wave's
constexpr uint32_t kOnTake = 3, kOnOf = 5;
constexpr int64_t kOnLead = 24ll << 20;
constexpr int64_t kOnSmall = 8ll << 20;
/* The shader cycles without a change of the meter, some 8 ms, after which the
 * launch gives up. A pair's rank waits that long for its peer's draft: while
 * this kernel stays, so does the GPU's clock, which falls to a fifth within
 * 2.5 ms without work and takes the next layer to recover. */
constexpr uint32_t kOnPatience = 23'000'000;
/* Cycles of such waiting, some 11 us, between two looks at the launch's queue.
 * Its write index lies in host memory, where the host writes it with every
 * launch: looks by all waves cost 6% of the decode speed, by one wave of a
 * workgroup nothing measurable. */
constexpr uint32_t kOnLook = 1u << 15;

/* The wave's cycle count, 20 bits. (A wall clock is a message of which the
 * whole GPU handles one at a time: waves that keep asking stop the others.) */
__device__ __forceinline__ uint32_t shader_cycles() {
  uint32_t now;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)"
               : "=s"(now));
  return now;
}

#ifdef DS41_AQL_QUEUES
/* The packets that the host has queued behind this launch in its hardware
 * queue. */
__device__ __forceinline__ uint32_t queued_behind() {
  /* The queue lies in the constant address space, which has no atomic loads,
   * and its write index changes: the compiler must not see where it points. */
  auto address = reinterpret_cast<uint64_t>(__builtin_amdgcn_queue_ptr());
  asm volatile("" : "+s"(address));
  const auto* queue = reinterpret_cast<const amd_queue_t*>(address);
  const auto packet =
      reinterpret_cast<uint64_t>(__builtin_amdgcn_dispatch_ptr());
  const auto ring = reinterpret_cast<uint64_t>(queue->hsa_queue.base_address);
  const uint64_t at = (packet - ring) / sizeof(hsa_kernel_dispatch_packet_t);
  const uint64_t end =
      __hip_atomic_load(const_cast<const uint64_t*>(&queue->write_dispatch_id),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  // The ring's size is a power of two.
  return (uint32_t)(end - at - 1) & (queue->hsa_queue.size - 1);
}

/* The bytes of `next` a matvec reads, all its slots together. */
__device__ __forceinline__ uint32_t read_on_ways(const ds41_v41_weights& next) {
  return next.up || next.up_table ? 2 : 1;
}

__device__ __forceinline__ int64_t read_on_bytes(const ds41_v41_weights& next) {
  return (int64_t)next.bytes * read_on_ways(next) * (next.ids ? next.slots : 1);
}

__global__ void __launch_bounds__(kOnThreads)
    read_on_kernel(ds41_v41_read_on_list list, const uint64_t* started,
                   uint64_t launched, uint32_t* left, const uint32_t* launches,
                   uint32_t launch) {
  const uint32_t part = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const uint32_t lane = threadIdx.x % 32;
  int64_t seen = INT64_MIN / 2;  // started bytes, from `launched`
  int64_t reached = seen;        // the same without the entries not read
  bool still = false;            // the last two looks agree
  bool cached = false;           // the last matvec started is a small one
  const auto ask = [&] {
    return __hip_atomic_load(started, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
  };
  const auto take = [&](uint64_t answer) {
    const uint64_t now = answer - launched;
    const auto to = (int64_t)(((uint64_t)__builtin_amdgcn_readfirstlane(
                                   (uint32_t)(now >> 32))
                               << 32) |
                              __builtin_amdgcn_readfirstlane((uint32_t)now));
    still = to == seen;
    if (still)
      return;
    seen = to;
    cached = false;
    reached = to < 0 ? to : 0;
    int64_t at = 0;
    for (uint32_t e = 0; e < list.count && at < to; e++) {
      const int64_t bytes = read_on_bytes(list.next[e]);
      if (list.next[e].w || list.next[e].table)
        reached += to - at < bytes ? to - at : bytes;
      cached = bytes < kOnSmall;
      at += bytes;
    }
  };
  take(ask());
  int64_t at = 0;  // where the entry starts among the bytes after `launched`
  int64_t listed = 0;  // the same without the entries not read
  uint32_t turn = 0;
  for (uint32_t e = 0; e < list.count; e++) {
    const ds41_v41_weights& next = list.next[e];
    const int64_t bytes = read_on_bytes(next);
    const uint32_t ways = read_on_ways(next);
    /* Guessed experts too are read whole: their matvec keeps DRAM busy with the
     * others. */
    const bool guessed = next.ids && ways == 2;
    const uint32_t picked = bytes < kOnSmall || guessed ? kOnOf : kOnTake;
    if (next.w || next.table) {
      const uint32_t slots = next.ids ? next.slots : 1;
      const uint32_t chunks = (uint32_t)(next.bytes / kOnChunk) * ways;
      for (uint32_t s = 0; s < slots; s++, turn += chunks) {
        const uint8_t* w =
            next.ids ? nullptr : static_cast<const uint8_t*>(next.w);
        const uint8_t* up = static_cast<const uint8_t*>(next.up);
        for (uint32_t c = 0; c < chunks; c++) {
          const uint32_t nth = turn + c;
          if (nth % kOnOf >= picked ||
              (nth / kOnOf * picked + nth % kOnOf) % kOnTeams != blockIdx.x)
            continue;
          const int64_t in = s * (int64_t)next.bytes * ways + c * kOnChunk;
          const auto passed = [&] { return at + in + kOnChunk <= seen; };
          uint32_t waited = 0, looked = 0, last = shader_cycles();
          while (!passed() &&
                 !((still || cached) && listed + in < reached + kOnLead)) {
            __builtin_amdgcn_s_sleep(1);
            take(ask());
            const uint32_t now = shader_cycles();
            waited = still ? waited + (now - last) % (1u << 20) : 0;
            if (waited == 0)
              looked = 0;
            last = now;
            /* Anything but later launches of this kernel (a packet each)
             * waits for this one to end, and may be the matvec that it waits
             * for. The host counts a launch before it queues it. One wave of
             * a workgroup looks and tells all, whose own looks are as rare:
             * the word shares a cache line with the count that every matvec
             * adds to. What decides to end is one lane's value: with a value
             * of each lane, the compiler keeps the state of this whole loop
             * per lane, which cost a pair 3% of its decode speed. */
            if (waited - looked > kOnLook) {
              looked = waited;
              const uint32_t last_left = __hip_atomic_load(
                  left, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
              if ((int32_t)(__builtin_amdgcn_readfirstlane(last_left) -
                            launch) >= 0)
                return;
              if (part == 0) {
                const uint32_t behind = queued_behind();
                __atomic_signal_fence(__ATOMIC_SEQ_CST);  // the count after it
                const uint32_t later =
                    __hip_atomic_load(launches, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_SYSTEM) -
                    launch;
                if (__builtin_amdgcn_readfirstlane(behind > later)) {
                  __hip_atomic_store(left, launch, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_AGENT);
                  return;
                }
              }
            }
            if (waited > kOnPatience)
              return;
          }
          if (passed())
            continue;
          if (!w) {
            const int32_t id = __builtin_amdgcn_readfirstlane(__hip_atomic_load(
                next.ids + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            if (id < 0)
              break;
            w = next.table
                    ? static_cast<const uint8_t*>(next.table[id])
                    : static_cast<const uint8_t*>(next.w) + id * next.bytes;
            if (next.up_table)
              up = static_cast<const uint8_t*>(next.up_table[id]);
            else if (up)
              up += id * next.bytes;
            if (!w || (ways == 2 && !up))
              break;
          }
          const uint8_t* const from = (c % ways ? up : w) +
                                      (uint64_t)(c / ways) * kOnChunk +
                                      part * kOnPart;
          const uint32_t word = __hip_atomic_load(
              reinterpret_cast<const uint32_t*>(from + lane * kOnLine),
              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WAVEFRONT);
          const uint64_t answer = ask();
          asm volatile("" : : "v"(word));
          take(answer);
        }
      }
      listed += bytes;
    }
    at += bytes;
  }
}

#endif

/* A stream of its own, but not always a hardware queue of its own: HIP spreads
 * a process's streams over GPU_MAX_HW_QUEUES queues (two under `serve llm`),
 * moves them between the queues while they are idle, and ignores their
 * priority unless DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 (ROCm 10.1). On the null
 * stream's queue the launch sits ahead of the matvecs it paces itself by, so
 * it must leave instead of waiting for them (queued_behind). */
hipStream_t read_on_stream() {
  static const hipStream_t stream = [] {
    hipStream_t s = nullptr;
    int least = 0, greatest = 0;
    if (hipDeviceGetStreamPriorityRange(&least, &greatest) != hipSuccess ||
        least == 0 ||
        hipStreamCreateWithPriority(&s, hipStreamNonBlocking, least) !=
            hipSuccess) {
      (void)hipGetLastError();
      s = nullptr;
    }
    return s;
  }();
  return stream;
}

/* The launches of the kernel so far, which it compares with its queue. */
uint32_t* read_on_launches() {
  static uint32_t* const launches = [] {
    auto& host = *new gufo::hip::HostAllocations;  // outlives the HIP runtime
    uint32_t* p = nullptr;
    if (host.Allocate(&p, sizeof(*p), hipHostMallocCoherent) != hipSuccess) {
      (void)hipGetLastError();
      return static_cast<uint32_t*>(nullptr);
    }
    *p = 0;
    return p;
  }();
  return launches;
}

extern "C" int ds41_v41_read_on(const ds41_v41_read_on_list* list) {
  if (list->count > DS41_V41_READ_ON_MAX)
    return 1;
  hipStream_t const stream = read_on_stream();
  uint64_t* const started = ds41_meter_started();
  uint32_t* const launches = read_on_launches();
  if (!stream || !started || !launches || list->count == 0)
    return 0;
#ifdef DS41_AQL_QUEUES
  const uint32_t launch =
      std::atomic_ref(*launches).fetch_add(1, std::memory_order_release) + 1;
  read_on_kernel<<<kOnTeams, kOnThreads, 0, stream>>>(
      *list, started, ds41_meter_launched(), ds41_meter_left(), launches,
      launch);
#endif
  return launch_ok("read on");
}

extern "C" void ds41_v41_read_on_finish(void) {
  if (hipStream_t const stream = read_on_stream())
    (void)hipStreamSynchronize(stream);
}

/* A route sketch: n_experts rows of kGuessDim / 2 bytes, two weights a byte, a
 * scale for each row, and the words of the kernel's launches. */
constexpr uint32_t kGuessDim = 5120, kGuessThreads = 128;
constexpr uint32_t kGuessRow = kGuessDim / 2;
constexpr uint32_t kGuessTokens = DS41_V41_ROUTE_GUESS_TOKENS;
constexpr uint32_t kGuessRows = kGuessThreads / 32;  // of a workgroup
struct GuessView {
  uint8_t* codes;
  float* scales;
  float* logits;     // of each token
  int32_t* best;     // [token][DS41_V41_ROUTE_GUESSES]
  uint32_t* done;    // each token's workgroups whose logits are stored
  uint32_t* ranked;  // tokens whose best are stored
  __host__ __device__ GuessView(void* sketch, uint32_t n_experts)
      : codes(static_cast<uint8_t*>(sketch)),
        scales(
            reinterpret_cast<float*>(codes + (uint64_t)n_experts * kGuessRow)),
        logits(scales + n_experts),
        best(reinterpret_cast<int32_t*>(logits + kGuessTokens * n_experts)),
        done(reinterpret_cast<uint32_t*>(best + kGuessTokens *
                                                    DS41_V41_ROUTE_GUESSES)),
        ranked(done + kGuessTokens) {}
};

/* One row a workgroup. The step is the best of 16 for normal weights. */
__global__ void __launch_bounds__(256)
    route_sketch_kernel(const uint16_t* w, const float* from, const float* to,
                        uint32_t n_experts, void* sketch) {
  const GuessView view(sketch, n_experts);
  const uint32_t row = blockIdx.x;
  __shared__ float squares[256];
  const auto weight = [&](uint32_t i) {
    const float v =
        __uint_as_float((uint32_t)w[(uint64_t)row * kGuessDim + i] << 16) *
        (to[i] / from[i]);
    return isfinite(v) ? v : 0.0f;
  };
  float sum = 0.0f;
  for (uint32_t i = threadIdx.x; i < kGuessDim; i += 256)
    sum += weight(i) * weight(i);
  squares[threadIdx.x] = sum;
  __syncthreads();
  sum = 0.0f;
  for (uint32_t i = 0; i < 256; i++)
    sum += squares[i];
  const float step = 0.335f * sqrtf(sum / kGuessDim);
  const auto code = [&](uint32_t i) {
    const float q = step > 0.0f ? weight(i) / step : 0.0f;
    return (uint32_t)(int32_t)rintf(fminf(fmaxf(q, -8.0f), 7.0f)) & 15u;
  };
  for (uint32_t i = threadIdx.x; i < kGuessRow; i += 256)
    view.codes[(uint64_t)row * kGuessRow + i] =
        (uint8_t)(code(2 * i) | code(2 * i + 1) << 4);
  if (threadIdx.x == 0) {
    view.scales[row] = step;
    if (row == 0)
      for (uint32_t i = 0; i <= kGuessTokens; i++)
        view.done[i] = 0;
  }
}

/* A wave computes a row's logit for the token blockIdx.y, whose last workgroup
 * ranks them; the last of these merges the tokens' ranks. All loads of a row
 * leave at once: this has to end within the attention it runs beside. */
__global__ void __launch_bounds__(kGuessThreads)
    guess_routes_kernel(void* sketch, const float4* x, const float* bias,
                        int32_t* ids, uint32_t guesses, uint32_t n_experts,
                        ds41_launch_steps steps) {
  ds41_steps_wait(steps);
  constexpr uint32_t kStep = 256;  // fours of activations a wave takes at once
  constexpr uint32_t kSteps = kGuessDim / 4 / kStep;
  constexpr uint32_t kLoads = kSteps * kStep / kGuessThreads;
  static_assert(kGuessDim % (4 * kStep) == 0);
  const GuessView view(sketch, n_experts);
  const uint32_t token = blockIdx.y;
  x += token * (kGuessDim / 4);
  float* const logits = view.logits + token * n_experts;
  __shared__ float4 xs[kSteps * kStep];
  __shared__ bool last;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t row = blockIdx.x * kGuessRows + threadIdx.x / 32;
  const ds41_gemv_tasks::OnceRead codes(view.codes + (uint64_t)row * kGuessRow);
  uint4 c[kSteps];
  float4 v[kLoads];
#pragma unroll
  for (uint32_t s = 0; s < kSteps; s++)
    c[s] = codes.Words4(s * kStep * 2 + lane * 16);
  /* The k-th four of a step's lane l at k * 32 + l: a wave's lanes then read
   * banks of their own. */
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++) {
    const uint32_t at = s * kGuessThreads + threadIdx.x;
    v[s] = x[at / kStep * kStep + at % 32 * 8 + at % kStep / 32];
  }
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++)
    xs[s * kGuessThreads + threadIdx.x] = v[s];
  __syncthreads();
  float sum = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSteps; s++) {
    const uint32_t words[4] = {c[s].x, c[s].y, c[s].z, c[s].w};
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) {
      const float4 f = xs[s * kStep + k * 32 + lane];
      const auto q = (int32_t)(k % 2 ? words[k / 2] : words[k / 2] << 16);
      sum += (float)(q << 12 >> 28) * f.x + (float)(q << 8 >> 28) * f.y +
             (float)(q << 4 >> 28) * f.z + (float)(q >> 28) * f.w;
    }
  }
  sum = ds41_wave_sum(sum);
  if (lane == 0)
    logits[row] = sum * view.scales[row];
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(view.done + token, 1u) == gridDim.x - 1u;
    if (last)
      view.done[token] = 0;
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  /* A thread's best expert, ranked by the threads that have a better one. Of
   * two likely experts a multiple of kGuessThreads apart one is lost, which is
   * a guess's right. */
  float best = -INFINITY;
  int32_t expert = 0;
  for (uint32_t e = threadIdx.x; e < n_experts; e += kGuessThreads) {
    const float logit = __hip_atomic_load(logits + e, __ATOMIC_RELAXED,
                                          __HIP_MEMORY_SCOPE_AGENT);
    const float softplus = logit > 20.0f ? logit : log1pf(expf(logit));
    const float choice = sqrtf(softplus) + bias[e];
    if (choice > best) {
      best = choice;
      expert = (int32_t)e;
    }
  }
  reinterpret_cast<float*>(xs)[threadIdx.x] = best;
  __syncthreads();
  uint32_t better = 0;
#pragma unroll
  for (uint32_t i = 0; i < kGuessThreads / 4; i++) {
    const float4 o = xs[(threadIdx.x + i) % (kGuessThreads / 4)];
    better += (o.x > best) + (o.y > best) + (o.z > best) + (o.w > best);
  }
  if (better < DS41_V41_ROUTE_GUESSES)
    view.best[token * DS41_V41_ROUTE_GUESSES + better] = expert;
  __threadfence();
  __syncthreads();
  if (threadIdx.x != 0 || atomicAdd(view.ranked, 1u) != gridDim.y - 1u)
    return;
  *view.ranked = 0;
  __threadfence();
  uint32_t count = 0;
  for (uint32_t i = 0;
       i < DS41_V41_ROUTE_GUESSES * gridDim.y && count < guesses; i++) {
    const int32_t id = __hip_atomic_load(
        view.best + i % gridDim.y * DS41_V41_ROUTE_GUESSES + i / gridDim.y,
        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    bool known = false;
    for (uint32_t k = 0; k < count; k++)
      known = known || ids[k] == id;
    if (!known)
      ids[count++] = id;
  }
  for (; count < guesses; count++)
    ids[count] = -1;
}

extern "C" uint64_t ds41_v41_route_sketch_bytes(uint32_t n_experts,
                                                uint32_t dim) {
  if (dim != kGuessDim || n_experts < kGuessThreads ||
      n_experts % kGuessRows != 0)
    return 0;
  const GuessView view(nullptr, n_experts);
  return (reinterpret_cast<uintptr_t>(view.ranked + 1) + 255) / 256 * 256;
}

extern "C" int ds41_v41_route_sketch(const uint16_t* w, const float* from,
                                     const float* to, uint32_t n_experts,
                                     uint32_t dim, void* sketch) {
  if (ds41_v41_route_sketch_bytes(n_experts, dim) == 0)
    return 1;
  route_sketch_kernel<<<n_experts, 256>>>(w, from, to, n_experts, sketch);
  return launch_ok("route sketch");
}

extern "C" int ds41_v41_guess_routes(const void* sketch, const float* x,
                                     uint32_t n, const float* bias,
                                     int32_t* ids, uint32_t guesses,
                                     uint32_t n_experts, uint32_t dim,
                                     const ds41_v41_ticket* after) {
  if (ds41_v41_route_sketch_bytes(n_experts, dim) == 0 || n == 0 ||
      n > kGuessTokens || guesses > DS41_V41_ROUTE_GUESSES)
    return 1;
  (void)ds41_launch_unordered(
      guess_routes_kernel, dim3(n_experts / kGuessRows, n), dim3(kGuessThreads),
      const_cast<void*>(sketch), reinterpret_cast<const float4*>(x), bias, ids,
      guesses, n_experts,
      ds41_launch_steps{after ? after->done : nullptr, after ? after->count : 0,
                        nullptr});
  return launch_ok("guess routes");
}

extern "C" void ds41_v41_bridge(uint64_t bytes) {
  if (bytes < DS41_V41_BRIDGE_BYTES)
    return;
  /* A failed launch only loses the head start: clear its error so the next
   * launch check does not report it. */
  if (hipExtLaunchKernel(reinterpret_cast<const void*>(bridge_kernel), dim3(1),
                         dim3(32), nullptr, 0, nullptr, nullptr, nullptr,
                         hipExtAnyOrderLaunch) != hipSuccess)
    (void)hipGetLastError();
}

extern "C" int ds41_v41_matmul_bf16(const uint16_t* w, const float* x,
                                    float* out, uint32_t rows, uint32_t k,
                                    uint32_t n, const ds41_v41_ticket* after,
                                    ds41_v41_ticket* post) {
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + kTokenTile - 1) / kTokenTile);
  if (!after && !post && n >= kBf16Tile / 4 && rows % kBf16Tile == 0 &&
      k % kBf16K == 0 && (uintptr_t)w % 16 == 0 && (uintptr_t)x % 16 == 0) {
    const dim3 tiles(1, (n + kBf16Tile - 1) / kBf16Tile);
    /* A few tokens fill too few wide blocks to keep the memory busy. */
    if (n <= kBf16Tile && k % (kBf16K * kBf16NarrowSteps) == 0)
      matmul_bf16_wmma_narrow_kernel<kBf16NarrowTokens, kBf16NarrowWaves,
                                     kBf16NarrowSteps>
          <<<dim3(rows / (16 * kBf16NarrowWaves),
                  (n + kBf16NarrowTokens - 1) / kBf16NarrowTokens),
             32 * kBf16NarrowWaves>>>(w, x, out, rows, k, n);
    else if (rows <= 512 && n < 512 && k % 64 == 0)
      matmul_bf16_wmma_narrow_kernel<32, 4, 2>
          <<<dim3(rows / 64, (n + 31) / 32), 128>>>(w, x, out, rows, k, n);
    else if (rows % 128 == 0)
      matmul_bf16_wmma_kernel<128>
          <<<dim3(rows / 128, tiles.y), 256>>>(w, x, out, rows, k, n);
    else
      matmul_bf16_wmma_kernel<64>
          <<<dim3(rows / 64, tiles.y), 256>>>(w, x, out, rows, k, n);
    return launch_ok("bf16 matmul");
  }
  if (k % 256 == 0 && (uintptr_t)w % 16 == 0 && (uintptr_t)x % 16 == 0)
    ds41_launch_steps_between(after, post, matmul_bf16_vec8_kernel,
                              dim3(grid.x, n), dim3(kThreads), w, x, out, rows,
                              k);
  else if (after || post)
    return 1;
  else
    matmul_kernel<uint16_t><<<grid, kThreads>>>(w, x, out, rows, k, n);
  return launch_ok("bf16 matmul");
}

extern "C" int ds41_v41_matmul_f16(const uint16_t* w, const float* x,
                                   float* out, uint32_t rows, uint32_t k,
                                   uint32_t n) {
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + kTokenTile - 1) / kTokenTile);
  matmul_kernel<_Float16>
      <<<grid, kThreads>>>((const _Float16*)w, x, out, rows, k, n);
  return launch_ok("f16 matmul");
}

extern "C" int ds41_v41_matmul_f32(const float* w, const float* x, float* out,
                                   uint32_t rows, uint32_t k, uint32_t n,
                                   ds41_v41_ticket* ticket) {
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + kTokenTile - 1) / kTokenTile);
  if (ticket) {
    if (n > 16 || rows % rows_per_block != 0)
      return 1;
    (void)ds41_launch_ticket(ticket, grid.x * n, matmul_f32_row_token_kernel,
                             dim3(grid.x, n), dim3(kThreads), w, x, out, rows,
                             k, ticket->done);
  } else if (n <= 16)
    matmul_f32_row_token_kernel<<<dim3(grid.x, n), kThreads>>>(w, x, out, rows,
                                                               k, nullptr);
  else
    matmul_kernel<float><<<grid, kThreads>>>(w, x, out, rows, k, n);
  return launch_ok("f32 matmul");
}

extern "C" int ds41_v41_copy_rows(float* dst, uint64_t dst_stride,
                                  const float* src, uint64_t src_stride,
                                  uint32_t rows, uint32_t cols) {
  if (rows == 0)
    return 0;
  copy_rows_kernel<<<rows, kThreads>>>(dst, dst_stride, src, src_stride, cols);
  return launch_ok("copy rows");
}

extern "C" int ds41_v41_init_hc(const float* src, float* h, float* pre,
                                uint32_t hc, uint32_t dim, uint32_t rows) {
  if (rows == 0)
    return 0;
  init_hc_kernel<<<rows, kThreads>>>(src, h, pre, hc, dim);
  return launch_ok("init hc");
}

extern "C" int ds41_v41_copy_many(const ds41_v41_copy_list* list,
                                  const ds41_v41_ticket* after) {
  if (list->count == 0)
    return 0;
  if (list->count > DS41_V41_COPY_LIST)
    return 1;
  uint32_t most = 0;
  for (uint32_t i = 0; i < list->count; i++)
    most = std::max(most, list->copy[i].count);
  const dim3 grid(std::max(1u, (most + kThreads - 1) / kThreads), list->count);
  if (after)
    (void)ds41_launch_unordered(
        copy_list_kernel, grid, dim3(kThreads), *list,
        ds41_launch_steps{after->done, after->count, nullptr});
  else
    copy_list_kernel<<<grid, kThreads>>>(*list, ds41_launch_steps{});
  return launch_ok("copy list");
}

extern "C" int ds41_v41_rms_norm(const float* x, const float* weight,
                                 float* out, uint32_t rows, uint32_t n,
                                 float eps) {
  if (rows == 0)
    return 0;
  rms_norm_kernel<<<rows, kThreads>>>(x, weight, out, n, eps);
  return launch_ok("rms norm");
}

extern "C" int ds41_v41_rope_tail(float* x, uint32_t rows, uint32_t row_dim,
                                  uint32_t rope_dim, const float* inv_freq,
                                  uint32_t pos0, uint32_t rows_per_pos,
                                  uint32_t pos_step, int inverse) {
  if (rows == 0)
    return 0;
  rope_tail_kernel<<<blocks_for((uint64_t)rows * rope_dim / 2), kThreads>>>(
      x, rows, row_dim, rope_dim, inv_freq, pos0, rows_per_pos, pos_step,
      inverse);
  return launch_ok("rope");
}

extern "C" int ds41_v41_rope_fp4(float* x, uint32_t rows, uint32_t row_dim,
                                 uint32_t rope_dim, const float* inv_freq,
                                 uint32_t pos0, uint32_t rows_per_pos,
                                 const ds41_v41_ticket* after,
                                 ds41_v41_ticket* post) {
  if (row_dim % 32 != 0 || rope_dim % 32 != 0 || rope_dim > row_dim)
    return 1;
  if (rows == 0)
    return 0;
  const uint32_t blocks = rows * (row_dim / 32);
  ds41_launch_steps_between(after, post, rope_fp4_kernel,
                            dim3(blocks_for(blocks)), dim3(kThreads), x, blocks,
                            row_dim, rope_dim, inv_freq, pos0, rows_per_pos);
  return launch_ok("rope fp4 quant");
}

extern "C" int ds41_v41_index_keys(const float* x, const float* weight,
                                   uint32_t rows, uint32_t n, float eps,
                                   uint32_t rope_dim, const float* inv_freq,
                                   uint32_t pos0, uint32_t pos_step,
                                   uint8_t* codes, uint8_t* scales,
                                   const ds41_v41_ticket* after,
                                   ds41_v41_ticket* post) {
  if (n > kQkvMaxKv || n % 32 != 0 || rope_dim % 32 != 0 || rope_dim > n)
    return 1;
  if (rows == 0)
    return 0;
  ds41_launch_steps_between(after, post, index_keys_kernel, dim3(rows),
                            dim3(kThreads), x, weight, n, eps, rope_dim,
                            inv_freq, pos0, pos_step, codes, scales);
  return launch_ok("index keys");
}

extern "C" int ds41_v41_rope_fp8(float* x, uint32_t rows, uint32_t row_dim,
                                 uint32_t rope_dim, const float* inv_freq,
                                 uint32_t pos0, uint32_t rows_per_pos,
                                 uint32_t pos_step, int inverse) {
  if (row_dim % 32 != 0 || rope_dim % 32 != 0 || rope_dim > row_dim)
    return 1;
  if (rows == 0)
    return 0;
  const uint32_t blocks = rows * (row_dim / 32);
  rope_fp8_kernel<<<blocks_for(blocks), kThreads>>>(
      x, blocks, row_dim, rope_dim, inv_freq, pos0, rows_per_pos, pos_step,
      inverse);
  return launch_ok("rope fp8 quant");
}

extern "C" int ds41_v41_q_kv_norm(const float* qa, const float* q_weight,
                                  float* qr, uint16_t* qr_half, uint32_t q_dim,
                                  const float* kv, const float* kv_weight,
                                  float* kvn, uint32_t kv_dim,
                                  uint32_t rope_dim, const float* inv_freq,
                                  uint32_t pos0, uint32_t n, float eps,
                                  ds41_v41_ticket* ticket) {
  if (kv_dim > kQkvMaxKv || kv_dim % 32 != 0 || rope_dim % 32 != 0 ||
      rope_dim > kv_dim)
    return 1;
  if (n == 0)
    return 0;
  ds41_launch_steps_on(ticket, q_kv_norm_kernel, dim3(2, n), dim3(kQkvThreads),
                       qa, q_weight, qr, reinterpret_cast<_Float16*>(qr_half),
                       q_dim, kv, kv_weight, kvn, kv_dim, rope_dim, inv_freq,
                       pos0, eps);
  return launch_ok("q kv norm");
}

extern "C" int ds41_v41_ring_rows(const ds41_v41_ring_rows_desc* desc,
                                  uint32_t pos0, uint32_t n, float eps) {
  ds41_v41_ring_rows_desc d = *desc;
  if (d.dim > kQkvMaxKv || d.dim % 32 != 0 || d.rope_dim % 32 != 0 ||
      d.rope_dim > d.dim || d.parts > DS41_V41_RING_PARTS || d.window == 0)
    return 1;
  if (n == 0 || d.parts == 0)
    return 0;
  // Only the last `window` rows stay.
  const uint32_t skip = n > d.window ? n - d.window : 0;
  d.x += (uint64_t)skip * d.dim;
  ring_rows_kernel<<<dim3(d.parts, n - skip), kQkvThreads>>>(d, pos0 + skip,
                                                             eps);
  return launch_ok("ring rows");
}

extern "C" int ds41_v41_q_kv_norm_batch(
    const float* qa, const float* q_weight, float* qr, uint16_t* qr_half,
    uint32_t q_dim, const float* kv, const float* kv_weight, float* kvn,
    uint32_t kv_dim, uint32_t rope_dim, const float* const* inv_freqs,
    const uint32_t* pos0s, uint32_t n_jobs, uint32_t rows_per_job, float eps) {
  if (kv_dim > kQkvMaxKv || kv_dim % 32 != 0 || rope_dim % 32 != 0 ||
      rope_dim > kv_dim)
    return 1;
  if (n_jobs == 0 || rows_per_job == 0)
    return 0;
  for (uint32_t j0 = 0; j0 < n_jobs; j0 += kQkvBatchMaxJobs) {
    const uint32_t chunk =
        n_jobs - j0 < kQkvBatchMaxJobs ? n_jobs - j0 : kQkvBatchMaxJobs;
    QkvNormBatch batch{};
    for (uint32_t j = 0; j < chunk; j++) {
      batch.inv_freq[j] = inv_freqs[j0 + j];
      batch.pos0[j] = pos0s[j0 + j];
    }
    const uint64_t row_off = (uint64_t)j0 * rows_per_job;
    q_kv_norm_batch_kernel<<<dim3(2, chunk * rows_per_job), kQkvThreads>>>(
        qa + row_off * q_dim, q_weight, qr + row_off * q_dim,
        qr_half ? reinterpret_cast<_Float16*>(qr_half) + row_off * q_dim
                : nullptr,
        q_dim, kv + row_off * kv_dim, kv_weight, kvn + row_off * kv_dim, kv_dim,
        rope_dim, batch, rows_per_job, eps);
    if (launch_ok("q kv norm batch") != 0)
      return 1;
  }
  return 0;
}

extern "C" int ds41_v41_fp4_fake_quant(float* x, uint32_t n, uint32_t block,
                                       int e4m3_scale) {
  if (n == 0)
    return 0;
  fp4_fake_quant_kernel<<<blocks_for(n / block), kThreads>>>(
      x, nullptr, nullptr, n / block, block, e4m3_scale);
  return launch_ok("fp4 quant");
}

extern "C" int ds41_v41_fp4_store(const float* x, uint8_t* codes,
                                  uint8_t* scales, uint32_t n, uint32_t block,
                                  int e4m3_scale) {
  if (block == 0 || n % block != 0)
    return 1;
  fp4_fake_quant_kernel<<<blocks_for(n / block), kThreads>>>(
      const_cast<float*>(x), codes, scales, n / block, block, e4m3_scale);
  return launch_ok("fp4 store");
}

extern "C" int ds41_v41_hc_mixes(const float* fn, const float* h, float* mixes,
                                 uint32_t hc, uint32_t dim, float eps,
                                 uint32_t n) {
  const uint32_t mixes_n = 2 * hc + hc * hc;
  if (n >= 16 && mixes_n == 24 && (hc * dim) % 4 == 0) {
    hc_mixes_rows_kernel<24><<<(n + kMixTokens - 1) / kMixTokens, 256>>>(
        fn, h, mixes, hc * dim, n, eps);
    return launch_ok("hc mixes");
  }
  hc_mixes_kernel<<<dim3(mixes_n, n), 1024>>>(fn, h, mixes, hc * dim, mixes_n,
                                              eps);
  return launch_ok("hc mixes");
}

extern "C" int ds41_v41_hc_mix(const float* fn, const float* h,
                               const float* scale, const float* base,
                               float* mixes, float* pre, float* post,
                               float* comb, uint32_t hc, uint32_t dim,
                               float eps, uint32_t iters, float hc_eps,
                               uint32_t n, hipStream_t stream, int unordered,
                               const ds41_v41_ticket* after) {
  if (after && (!unordered || stream || n > kMixSmallTokens))
    return 1;
  const uint32_t most = unordered && !stream ? kMixSlots : kMixSmallTokens;
  if (n <= most && hc == 4 && (hc * dim) % 4 == 0) {
    if (unordered && !stream) {
      ds41_launch_unordered(
          hc_mix_small_kernel<4>, dim3((2 * hc + hc * hc) * kMixSlices, n),
          dim3(kMixSmallThreads), fn, h, scale, base, mixes, pre, post, comb,
          hc * dim, eps, iters, hc_eps, 0u, after ? after->done : nullptr,
          after ? after->count : 0);
      return launch_ok("hc mix");
    }
    hc_mix_small_kernel<4>
        <<<dim3((2 * hc + hc * hc) * kMixSlices, n), kMixSmallThreads, 0,
           stream>>>(fn, h, scale, base, mixes, pre, post, comb, hc * dim, eps,
                     iters, hc_eps, stream ? 1u : 0u, nullptr, 0);
    return launch_ok("hc mix");
  }
  if (stream || unordered)
    return 1;
  return ds41_v41_hc_mixes(fn, h, mixes, hc, dim, eps, n) ||
         ds41_v41_hc_sinkhorn(mixes, scale, base, pre, post, comb, hc, iters,
                              hc_eps, n);
}

extern "C" int ds41_v41_hc_mix_rows(const float* fn, const float* h, float* out,
                                    uint32_t rows, uint32_t width, float eps,
                                    uint32_t n, const ds41_v41_ticket* after) {
  if (n == 0 || n > kMixSmallTokens || rows == 0 || rows > kMixMax ||
      width % 4 != 0)
    return 1;
  ds41_launch_unordered(hc_mix_rows_kernel, dim3(rows * kMixSlices, n),
                        dim3(kMixSmallThreads), fn, h, out, rows, width, eps,
                        after ? after->done : nullptr,
                        after ? after->count : 0);
  return launch_ok("hc mix rows");
}

extern "C" int ds41_v41_hc_mix_finish(const float* mixes, const float* scale,
                                      const float* base, float* pre,
                                      float* post, float* comb, uint32_t hc,
                                      uint32_t iters, float hc_eps, uint32_t n,
                                      const ds41_v41_ticket* after) {
  if (hc != 4 || n > 32)
    return 1;
  if (after)
    ds41_launch_unordered(hc_mix_finish_kernel<4>, dim3(1), dim3(32), mixes,
                          scale, base, pre, post, comb, n, iters, hc_eps,
                          after->done, after->count);
  else
    hc_mix_finish_kernel<4><<<1, 32>>>(mixes, scale, base, pre, post, comb, n,
                                       iters, hc_eps, nullptr, 0);
  return launch_ok("hc mix finish");
}

extern "C" int ds41_v41_hc_sinkhorn(const float* mixes, const float* scale,
                                    const float* base, float* pre, float* post,
                                    float* comb, uint32_t hc, uint32_t iters,
                                    float eps, uint32_t n) {
  if (hc != 4)
    return 1;
  hc_sinkhorn_kernel<4><<<blocks_for(n, 64), 64>>>(mixes, scale, base, pre,
                                                   post, comb, iters, eps, n);
  return launch_ok("hc sinkhorn");
}

extern "C" int ds41_v41_hc_state_pass(
    const float* y, const float* x, uint32_t rows, const float* post,
    const float* comb, const float* h, float* h_out, const float* pre,
    const float* norm_w, float* xn, uint16_t* xn_half, const float* fn,
    float* mixes, uint32_t hc, uint32_t dim, float eps, uint32_t n) {
  if (hc != 4 || dim % 256 != 0 || dim / 8 > 1024 || (rows && (!y || !h_out)))
    return 1;
  if (n == 0)
    return 0;
  auto* half = reinterpret_cast<_Float16*>(xn_half);
  const dim3 grid((n + kMixTokens - 1) / kMixTokens);
  if (y && rows > 0 && dim / 8 <= 640)
    hc_state_pass_moe_kernel<false>
        <<<n, dim / 8>>>(y, x, rows, post, comb, nullptr, nullptr, nullptr, h,
                         h_out, pre, norm_w, xn, half, fn, mixes, dim, n, eps);
  else if (y)
    hc_state_pass_kernel<true><<<grid, dim / 8>>>(y, x, rows, post, comb, h,
                                                  h_out, pre, norm_w, xn, half,
                                                  fn, mixes, dim, n, eps);
  else
    hc_state_pass_kernel<false><<<grid, dim / 8>>>(y, x, 0, post, comb, h,
                                                   h_out, pre, norm_w, xn, half,
                                                   fn, mixes, dim, n, eps);
  return launch_ok("hc state pass");
}

extern "C" int ds41_v41_hc_state_pass_deferred(
    const float* y0, const float* post0, const float* comb0, const float* y,
    const float* x, uint32_t rows, const float* post, const float* comb,
    float* h, const float* pre, const float* norm_w, float* xn,
    uint16_t* xn_half, const float* fn, float* mixes, uint32_t hc, uint32_t dim,
    float eps, uint32_t n) {
  if (hc != 4 || dim % 256 != 0 || dim / 8 > 640 || !y0 || !y)
    return 1;
  if (n == 0)
    return 0;
  hc_state_pass_moe_kernel<true><<<n, dim / 8>>>(
      y, x, rows, post, comb, y0, post0, comb0, h, h, pre, norm_w, xn,
      reinterpret_cast<_Float16*>(xn_half), fn, mixes, dim, n, eps);
  return launch_ok("hc deferred state pass");
}

extern "C" int ds41_v41_hc_collapse_norm(const float* h, const float* pre,
                                         const float* weight, float* out,
                                         uint32_t hc, uint32_t dim, float eps,
                                         uint32_t n, hipStream_t stream) {
  if (hc != 4 || dim > kCollapseThreads * kCollapsePer)
    return 1;
  if (n == 0)
    return 0;
  hc_collapse_norm_kernel<4>
      <<<n, kCollapseThreads, 0, stream>>>(h, pre, weight, out, dim, eps);
  return launch_ok("hc collapse norm");
}

extern "C" int ds41_v41_dspark_confidence(const float* h, const float* pre,
                                          const float* markov_x, const float* w,
                                          const float* bias, uint32_t dim,
                                          uint32_t rank, uint32_t row,
                                          float* out) {
  (void)ds41_launch_unordered(dspark_confidence_kernel, 1, kCollapseThreads, h,
                              pre, markov_x, w, bias, dim, rank, row, out);
  return launch_ok("dspark confidence");
}

extern "C" int ds41_v41_sample_row(const float* logits, uint32_t n,
                                   const ds41_v41_proposal* q,
                                   const uint32_t* mask, float temperature,
                                   double u, double u2, void* scratch,
                                   ds41_v41_sample_result* out) {
  if (!logits || !scratch || !out || n == 0 ||
      (n + kSampleBlocks - 1) / kSampleBlocks > kSampleThreads * kSamplePer ||
      !(temperature > 0.0f))
    return 1;
  auto* s = static_cast<SampleScratch*>(scratch);
  sample_max_kernel<<<kSampleBlocks, kSampleThreads>>>(logits, mask, n, s);
  sample_sum_kernel<<<kSampleBlocks, kSampleThreads>>>(logits, mask, n,
                                                       temperature, s);
  sample_pick_kernel<<<1, kSampleThreads>>>(logits, mask, n, q, temperature, u,
                                            u2, s);
  if (launch_ok("sample row") != 0)
    return 1;
  return hipMemcpy(out, &s->result, sizeof(*out), hipMemcpyDeviceToHost) ==
                 hipSuccess
             ? 0
             : 1;
}

extern "C" int ds41_v41_softmax_totals(const float* logits, uint32_t n,
                                       float temperature, void* scratch,
                                       double* maximum, double* sum) {
  if (!logits || !scratch || !maximum || !sum || n == 0 ||
      (n + kSampleBlocks - 1) / kSampleBlocks > kSampleThreads * kSamplePer ||
      !(temperature > 0.0f))
    return 1;
  auto* s = static_cast<SampleScratch*>(scratch);
  sample_max_kernel<<<kSampleBlocks, kSampleThreads>>>(logits, nullptr, n, s);
  sample_sum_kernel<<<kSampleBlocks, kSampleThreads>>>(logits, nullptr, n,
                                                       temperature, s);
  if (launch_ok("softmax totals") != 0)
    return 1;
  SampleScratch host;
  if (hipMemcpy(&host, s, sizeof(host), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  /* sample_global_max and sample_pick_kernel's total, in the same order. */
  float best = -INFINITY;
  int32_t arg = -1;
  double total = 0.0;
  for (uint32_t b = 0; b < kSampleBlocks; b++) {
    const int32_t a = host.arg[b];
    if (a >= 0 &&
        (arg < 0 || host.max[b] > best || (host.max[b] == best && a < arg)))
      best = host.max[b], arg = a;
    total += host.sum[b];
  }
  *maximum = arg < 0 ? -INFINITY : (double)best;
  *sum = total;
  return 0;
}

extern "C" int ds41_v41_hc_expand(const float* y, const float* residual,
                                  const float* post, const float* comb,
                                  float* out, uint32_t hc, uint32_t dim,
                                  uint32_t n) {
  hc_expand_kernel<<<dim3(blocks_for(dim), n), kThreads>>>(y, residual, post,
                                                           comb, out, hc, dim);
  return launch_ok("hc expand");
}

extern "C" int ds41_v41_hc_expand_sum(const float* x, const float* extra,
                                      uint32_t rows, const float* residual,
                                      const float* post, const float* comb,
                                      float* out, uint32_t hc, uint32_t dim,
                                      uint32_t n) {
  hc_expand_sum_kernel<<<dim3(blocks_for(dim), n), kThreads>>>(
      x, extra, rows, residual, post, comb, out, hc, dim);
  return launch_ok("hc expand sum");
}

extern "C" int ds41_v41_slot_sum(const float* x, const float* extra,
                                 uint32_t rows, float* out, uint32_t dim,
                                 uint32_t n) {
  if (n == 0)
    return 0;
  slot_sum_kernel<<<dim3(blocks_for(dim), n), kThreads>>>(x, extra, rows, out,
                                                          dim);
  return launch_ok("slot sum");
}

extern "C" int ds41_v41_compress_pool(const float* kv, const float* score,
                                      float* state_kv, float* state_score,
                                      uint32_t pos0, uint32_t n, uint32_t ratio,
                                      float* out, uint32_t dim) {
  compress_pool_kernel<<<blocks_for(dim), kThreads>>>(
      kv, score, state_kv, state_score, pos0, n, ratio, out, dim);
  return launch_ok("compressor pool");
}

extern "C" int ds41_v41_compress_rows(
    const float* kv, const float* score, float* state_kv, float* state_score,
    uint32_t pos0, uint32_t n, uint32_t ratio, const float* weight, float eps,
    float* latent, uint32_t dim, uint32_t rope_dim, const float* inv_freq,
    uint8_t* codes, uint8_t* scales, const ds41_v41_ticket* after,
    ds41_v41_ticket* post) {
  if (ratio == 0 || dim > kQkvMaxKv || dim % 32 != 0 || rope_dim % 32 != 0 ||
      rope_dim > dim)
    return 1;
  ds41_launch_steps_between(after, post, compress_rows_kernel, dim3(1),
                            dim3(kThreads), kv, score, state_kv, state_score,
                            pos0, n, ratio, weight, eps, latent, dim, rope_dim,
                            inv_freq, codes, scales);
  return launch_ok("compressed rows");
}

extern "C" int ds41_v41_indexer_score(const float* q, ds41_fp4_rows keys,
                                      const float* w, float w_scale,
                                      float* score, uint64_t score_stride,
                                      uint32_t pos0, uint32_t n, uint32_t ratio,
                                      uint32_t heads, uint32_t head_dim,
                                      ds41_v41_ticket* ticket, bool wide) {
  if (heads > 64)
    return 1;
  const uint32_t len = max_comp_len(pos0, n, ratio);
  if (len == 0)
    return 0;
  if (head_dim == 128 && heads == kScoreHeads && !wide &&
      n <= kScoreSmallTokens && len >= kScoreTileMinKeys) {
    const auto kernel = n == 1   ? indexer_score_tiles_kernel<false, 1>
                        : n == 2 ? indexer_score_tiles_kernel<false, 2>
                        : n == 3 ? indexer_score_tiles_kernel<false, 3>
                                 : indexer_score_tiles_kernel<false, 4>;
    ds41_launch_steps_on(ticket, kernel,
                         dim3((len + kScoreTileKeys - 1) / kScoreTileKeys),
                         dim3(32 * kScoreTileWaves), q, keys, w, w_scale, score,
                         score_stride, pos0, ratio, nullptr, 0u);
    return launch_ok("indexer score");
  }
  if (head_dim == 128 && heads == kScoreHeads && !wide &&
      n <= kScoreSmallTokens) {
    ds41_launch_steps_on(ticket, indexer_score_small_kernel<false>,
                         dim3((len + kScoreKeys - 1) / kScoreKeys, n),
                         dim3(256), q, keys, w, w_scale, score, score_stride,
                         pos0, ratio, nullptr, 0u);
    return launch_ok("indexer score");
  }
  if (ticket)
    return 1;
  if (head_dim == 128 && heads <= 32) {
    indexer_score_wmma_kernel<false>
        <<<dim3((len + kScoreWmmaRows - 1) / kScoreWmmaRows,
                (n + kScoreWmmaTokens - 1) / kScoreWmmaTokens),
           32 * kScoreWmmaWaves>>>(q, keys, w, w_scale, score, score_stride,
                                   nullptr, 0, pos0, n, ratio, heads);
    return launch_ok("indexer score");
  }
  indexer_score_kernel<<<dim3(blocks_for(len), n), kThreads,
                         heads * head_dim * sizeof(float)>>>(
      q, keys, w, w_scale, score, score_stride, pos0, ratio, heads, head_dim);
  return launch_ok("indexer score");
}

extern "C" int ds41_v41_indexer_score_masked(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, const uint32_t* mask,
    uint64_t mask_stride, uint32_t pos0, uint32_t n, uint32_t ratio,
    uint32_t heads, uint32_t head_dim, ds41_v41_ticket* ticket, bool wide) {
  if (heads > 64)
    return 1;
  const uint32_t len = max_comp_len(pos0, n, ratio);
  if (len == 0)
    return 0;
  if (head_dim == 128 && heads <= 32 && (wide || n > kScoreSmallTokens)) {
    indexer_score_wmma_kernel<true>
        <<<dim3((len + kScoreWmmaRows - 1) / kScoreWmmaRows,
                (n + kScoreWmmaTokens - 1) / kScoreWmmaTokens),
           32 * kScoreWmmaWaves>>>(q, keys, w, w_scale, score, score_stride,
                                   mask, mask_stride, pos0, n, ratio, heads);
    return launch_ok("indexer score masked");
  }
  return ds41_v41_indexer_score(q, keys, w, w_scale, score, score_stride, pos0,
                                n, ratio, heads, head_dim, ticket, wide) ||
         ds41_v41_apply_mask(score, score_stride, mask, mask_stride, pos0, n,
                             ratio, 8, ticket);
}

extern "C" int ds41_v41_indexer_score_candidates(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, const uint32_t* mask,
    uint64_t mask_stride, uint32_t* candidates, uint32_t candidate_stride,
    uint32_t pos0, uint32_t n, uint32_t ratio, ds41_v41_ticket* ticket) {
  if (n == 0 || n > kScoreSmallTokens || candidate_stride == 0)
    return 1;
  const uint32_t len = max_comp_len(pos0, n, ratio);
  const ds41_v41_ticket start = ticket ? *ticket : ds41_v41_ticket{};
  const ds41_v41_ticket* const after = ticket ? &start : nullptr;
  ds41_launch_steps_between(after, ticket, compact_candidate_blocks_kernel,
                            dim3(n), dim3(256), mask, mask_stride, candidates,
                            candidate_stride, pos0, ratio);
  ds41_launch_steps_between(after, ticket, clear_index_scores_kernel,
                            dim3(blocks_for(len), n), dim3(kThreads), score,
                            score_stride, pos0, ratio);
  const uint32_t slots = min((len + 7) / 8, candidate_stride) * 8;
  if (slots >= kScoreTileMinKeys)
    ds41_launch_steps_on(ticket, indexer_score_tiles_kernel<true, 1>,
                         dim3((slots + kScoreTileKeys - 1) / kScoreTileKeys, n),
                         dim3(32 * kScoreTileWaves), q, keys, w, w_scale, score,
                         score_stride, pos0, ratio, candidates,
                         candidate_stride);
  else
    ds41_launch_steps_on(ticket, indexer_score_small_kernel<true>,
                         dim3((slots + kScoreKeys - 1) / kScoreKeys, n),
                         dim3(256), q, keys, w, w_scale, score, score_stride,
                         pos0, ratio, candidates, candidate_stride);
  return launch_ok("candidate indexer score");
}

extern "C" int ds41_v41_topk(const float* score, uint64_t score_stride,
                             uint32_t* out, uint32_t k, uint32_t pos0,
                             uint32_t n, uint32_t ratio, uint32_t div,
                             ds41_v41_ticket* ticket) {
  if (k == 0 || k > kTopkCap || div == 0)
    return 1;
  ds41_launch_steps_on(ticket, topk_kernel, dim3(n), dim3(kTopkThreads), score,
                       score_stride, out, k, pos0, ratio, div);
  return launch_ok("topk");
}

extern "C" int ds41_v41_topk_few(const float* score, uint64_t score_stride,
                                 const uint32_t* candidates,
                                 uint32_t candidate_stride, float* scratch,
                                 uint64_t scratch_stride, uint32_t* out,
                                 uint32_t k, uint32_t pos0, uint32_t n,
                                 uint32_t ratio, ds41_v41_ticket* ticket) {
  if (!launch_topk_few(score, score_stride, candidates, candidate_stride,
                       reinterpret_cast<uint32_t*>(scratch), scratch_stride,
                       out, k, pos0, n, ratio, ticket))
    return ds41_v41_topk(score, score_stride, out, k, pos0, n, ratio, 1,
                         ticket);
  return launch_ok("topk");
}

extern "C" int ds41_v41_candidate_mask(
    const float* score, uint64_t score_stride, uint32_t* mask,
    uint64_t mask_stride, float* block_scratch, uint64_t block_stride,
    uint32_t* select_scratch, uint32_t pos0, uint32_t n, uint32_t ratio,
    uint32_t block, uint32_t topk_blocks, ds41_v41_ticket* ticket) {
  const uint32_t len = max_comp_len(pos0, n, ratio);
  if (len == 0)
    return 0;
  const uint32_t nb = (len + block - 1) / block;
  const ds41_v41_ticket start = ticket ? *ticket : ds41_v41_ticket{};
  const ds41_v41_ticket* const after = ticket ? &start : nullptr;
  ds41_launch_steps_between(after, ticket, clear_mask_kernel,
                            dim3(blocks_for((nb + 31) / 32), n), dim3(kThreads),
                            mask, mask_stride, pos0, ratio, block);
  ds41_launch_steps_between(
      after, ticket, block_max_kernel, dim3(blocks_for(nb), n), dim3(kThreads),
      score, score_stride, block_scratch, block_stride, pos0, ratio, block);
  if (launch_ok("candidate block max"))
    return 1;
  /* Every block is kept while there are at most topk_blocks of them. */
  if (ds41_v41_topk(block_scratch, block_stride, select_scratch, topk_blocks,
                    pos0, n, ratio, block, ticket))
    return 1;
  ds41_launch_steps_on(ticket, fill_mask_kernel,
                       dim3(blocks_for(topk_blocks), n), dim3(kThreads), mask,
                       mask_stride, select_scratch, topk_blocks, pos0, ratio,
                       block);
  return launch_ok("candidate mask");
}

extern "C" int ds41_v41_apply_mask(float* score, uint64_t score_stride,
                                   const uint32_t* mask, uint64_t mask_stride,
                                   uint32_t pos0, uint32_t n, uint32_t ratio,
                                   uint32_t block, ds41_v41_ticket* ticket) {
  const uint32_t len = max_comp_len(pos0, n, ratio);
  if (len == 0)
    return 0;
  ds41_launch_steps_on(ticket, apply_mask_kernel, dim3(blocks_for(len), n),
                       dim3(kThreads), score, score_stride, mask, mask_stride,
                       pos0, ratio, block);
  return launch_ok("apply mask");
}

extern "C" int ds41_v41_attention(
    float* q, const float* ring, const float* chunk, uint32_t window,
    uint32_t floor, ds41_fp4_rows comp, const uint32_t* idx, uint32_t k,
    uint32_t ratio, const float* sinks, float* out, uint16_t* out_half,
    float* partial, uint32_t pos0, uint32_t n, uint32_t heads,
    uint32_t head_dim, float scale, const float* inv_freq, uint32_t rope_dim,
    float* rope_scratch, float* ring_store, ds41_v41_ticket* ticket,
    const ds41_v41_ticket* after, uint32_t half_stride) {
  static_assert(DS41_V41_ATTN_PARTIAL_PER_HEAD == kAttnSplits * kAttnPartial,
                "partial layout");
  if (inv_freq && (rope_dim % 32 != 0 || rope_dim > head_dim))
    return 1;
  if (ring_store && (head_dim != 512 || n > window))
    return 1;
  if (half_stride && (!out_half || half_stride < heads * head_dim))
    return 1;
  /* The other forms store the ring rows after their attention. */
  const auto store = [&]() {
    if (!ring_store)
      return 0;
    store_ring_kernel<<<n, 128>>>(ring_store, chunk, window, pos0);
    return launch_ok("store ring");
  };
  /* The split form gives each row its own blocks, so every row keeps the
   * arithmetic of a single-row launch. */
  const bool split = partial && n <= DS41_V41_ATTN_SPLIT_MAX_TOKENS &&
                     head_dim == 512 && heads % kAttnSplitHeads == 0;
  /* The matrix-core form once there are enough blocks to fill the device;
   * it applies the rotations itself. */
  if (!split && n >= DS41_V41_ATTN_SPLIT_TOKENS && head_dim == 512 &&
      heads % 32 == 0 && window <= 256 && (window & (window - 1)) == 0 &&
      (ratio == 0 || k <= kAttnMaxTopk) &&
      (!inv_freq || rope_dim == kAttnRope)) {
    float2* rope = nullptr;
    if (inv_freq) {
      if (!rope_scratch)
        return 1;
      rope = reinterpret_cast<float2*>(rope_scratch);
      rope_table_kernel<<<blocks_for((uint64_t)n * rope_dim / 2), kThreads>>>(
          inv_freq, rope, rope_dim / 2, pos0, n);
    }
    attention_f16_kernel<false><<<dim3(n, heads / 32), 256>>>(
        q, ring, chunk, window, floor, comp, idx, k, ratio, sinks, out,
        reinterpret_cast<_Float16*>(out_half), pos0, heads, scale, rope,
        half_stride ? half_stride - heads * head_dim : 0);
    return launch_ok("attention") || store();
  }
  if (out_half)
    return 1;
  if (split) {
    /* The split kernel rotates q in its registers, and the combine applies
     * the output rotation and FP8 rounding itself. */
    const float* freq = inv_freq && rope_dim == kAttnRope ? inv_freq : nullptr;
    if (inv_freq && !freq &&
        ds41_v41_rope_tail(q, n * heads, head_dim, rope_dim, inv_freq, pos0,
                           heads, 1, 0))
      return 1;
    const auto split_rows = [&](auto... args) {
      const dim3 grid(heads / kAttnSplitHeads, kAttnSplits, n);
      constexpr uint32_t kSplitThreads = 32 * kAttnSplitHeads;
      const ds41_launch_steps steps{after ? after->done : nullptr,
                                    after ? after->count : 0,
                                    ticket ? ticket->done : nullptr};
      if (after)
        (void)ds41_launch_unordered(attention_split_kernel, grid,
                                    dim3(kSplitThreads), args..., steps);
      else
        attention_split_kernel<<<grid, kSplitThreads>>>(args..., steps);
    };
    split_rows(q, ring, chunk, window, floor, comp, idx, k, ratio, partial,
               pos0, heads, scale, freq);
    if (launch_ok("attention split"))
      return 1;
    if (ticket)
      ticket->count += heads / kAttnSplitHeads * kAttnSplits * n;
    ds41_launch_steps_on(ticket, attention_combine_kernel, dim3(heads, n),
                         dim3(128), partial, sinks, out, heads, freq, pos0,
                         ring_store, chunk, window);
    if (launch_ok("attention combine"))
      return 1;
    if (freq)
      return 0;
  } else {
    if (inv_freq && ds41_v41_rope_tail(q, n * heads, head_dim, rope_dim,
                                       inv_freq, pos0, heads, 1, 0))
      return 1;
    const size_t shared = (size_t)(window + (ratio ? k : 0)) * sizeof(float);
    if (shared > 60 * 1024)
      return 1;
    attention_kernel<<<dim3(heads, n), kThreads, shared>>>(
        q, ring, chunk, window, floor, comp, idx, k, ratio, sinks, out, pos0,
        heads, head_dim, scale);
    if (launch_ok("attention") || store())
      return 1;
  }
  return inv_freq ? ds41_v41_rope_fp8(out, n * heads, head_dim, rope_dim,
                                      inv_freq, pos0, heads, 1, 1)
                  : 0;
}

extern "C" int ds41_v41_attention_qrope(
    const void* q, const float* ring, const float* chunk, uint32_t window,
    uint32_t floor, ds41_fp4_rows comp, const uint32_t* idx, uint32_t k,
    uint32_t ratio, const float* sinks, float* out, uint16_t* out_half,
    uint32_t pos0, uint32_t n, uint32_t heads, uint32_t head_dim, float scale,
    const float* inv_freq, uint32_t rope_dim, float* rope_scratch,
    uint32_t half_stride) {
  if (half_stride && (!out_half || half_stride < heads * head_dim))
    return 1;
  if (n < DS41_V41_ATTN_SPLIT_TOKENS || head_dim != 512 || heads % 32 != 0 ||
      window > 256 || (window & (window - 1)) != 0 ||
      (ratio != 0 && k > kAttnMaxTopk) || (inv_freq && rope_dim != kAttnRope))
    return 1;
  float2* rope = nullptr;
  if (inv_freq) {
    if (!rope_scratch)
      return 1;
    rope = reinterpret_cast<float2*>(rope_scratch);
    rope_table_kernel<<<blocks_for((uint64_t)n * rope_dim / 2), kThreads>>>(
        inv_freq, rope, rope_dim / 2, pos0, n);
  }
  attention_f16_kernel<true><<<dim3(n, heads / 32), 256>>>(
      q, ring, chunk, window, floor, comp, idx, k, ratio, sinks, out,
      reinterpret_cast<_Float16*>(out_half), pos0, heads, scale, rope,
      half_stride ? half_stride - heads * head_dim : 0);
  return launch_ok("attention qrope");
}

extern "C" int ds41_v41_route(const float* logits, const float* bias,
                              int32_t* ids, float* weights, uint32_t n_experts,
                              uint32_t k, float route_scale, uint32_t n,
                              int32_t* ranked, uint32_t ranks,
                              ds41_v41_ticket* ticket) {
  if (n_experts == 0 || n_experts > kRouteMaxExperts || k == 0 ||
      k > kRouteMaxK || (ranked && (ranks <= k || ranks > kRouteMaxK)))
    return 1;
  const uint32_t threads = (n_experts + 31) / 32 * 32;
  if (ticket)
    (void)ds41_launch_ticket(ticket, n, route_kernel, dim3(n), dim3(threads),
                             logits, bias, ids, weights, n_experts, k,
                             route_scale, ranked, ranks, ticket->done,
                             ticket->count, nullptr);
  else
    route_kernel<<<n, threads>>>(logits, bias, ids, weights, n_experts, k,
                                 route_scale, ranked, ranks, nullptr, 0,
                                 nullptr);
  return launch_ok("route");
}

extern "C" int ds41_v41_swiglu(const float* gate, const float* up,
                               const float* weight, float* out, uint32_t rows,
                               uint32_t n, float limit) {
  swiglu_kernel<<<blocks_for((uint64_t)rows * n), kThreads>>>(
      gate, up, weight, out, rows, n, limit);
  return launch_ok("swiglu");
}

extern "C" int ds41_v41_swiglu_half(const float* gate, const float* up,
                                    uint16_t* out, uint32_t rows, uint32_t n,
                                    uint32_t stride, float limit) {
  const uint64_t count = (uint64_t)rows * n;
  if (count == 0 || count > INT32_MAX || stride < n)
    return 1;
  swiglu_half_kernel<<<blocks_for(count), kThreads>>>(
      gate, up, reinterpret_cast<_Float16*>(out), (uint32_t)count, n, stride,
      limit);
  return launch_ok("swiglu half");
}

extern "C" int ds41_v41_engram_gate(float* h, const float* kv,
                                    const float* weight, uint32_t hc,
                                    uint32_t dim, float eps, uint32_t n) {
  engram_gate_kernel<<<dim3(hc, n), 1024>>>(h, kv, weight, dim, hc, eps);
  return launch_ok("engram gate");
}

extern "C" int ds41_v41_dspark_attention(const float* q, const float* ring,
                                         uint32_t first, uint32_t n_ring,
                                         uint32_t window, const float* block_kv,
                                         uint32_t n_block, const float* sinks,
                                         float* out, uint32_t heads,
                                         uint32_t head_dim, float scale) {
  const size_t shared = (size_t)(n_ring + n_block) * sizeof(float);
  if (n_ring > window || shared > 60 * 1024)
    return 1;
  constexpr uint32_t kMaxT = 8;
  const size_t head_shared =
      ((size_t)n_block * (head_dim + n_ring + n_block) + n_block) *
      sizeof(float);
  if (n_block <= kMaxT && head_dim == 512 && head_shared <= 60 * 1024) {
    dspark_attention_head_kernel<kMaxT><<<heads, 512, head_shared>>>(
        q, ring, first, n_ring, window, block_kv, n_block, sinks, out, heads,
        head_dim, scale);
    return launch_ok("dspark attention");
  }
  dspark_attention_kernel<<<dim3(heads, n_block), kThreads, shared>>>(
      q, ring, first, n_ring, window, block_kv, n_block, sinks, out, heads,
      head_dim, scale);
  return launch_ok("dspark attention");
}

extern "C" int ds41_v41_dspark_attention_rope_batch(
    const ds41_dspark_attn_job* jobs, uint32_t n_jobs, uint32_t window,
    uint32_t n_block, const float* sinks, uint32_t heads, uint32_t head_dim,
    uint32_t rope_dim, float scale) {
  if (n_jobs == 0 || n_block == 0)
    return 0;
  constexpr uint32_t kMaxT = 8;
  if (n_block > kMaxT || head_dim != 512 || rope_dim % 32 != 0 ||
      rope_dim > head_dim)
    return 1;
  for (uint32_t j0 = 0; j0 < n_jobs; j0 += kDsparkAttnMaxJobs) {
    const uint32_t chunk =
        n_jobs - j0 < kDsparkAttnMaxJobs ? n_jobs - j0 : kDsparkAttnMaxJobs;
    DsparkAttnBatch batch{};
    uint32_t max_n_ring = 0;
    for (uint32_t j = 0; j < chunk; j++) {
      batch.jobs[j] = jobs[j0 + j];
      if (batch.jobs[j].n_ring > window)
        return 1;
      if (batch.jobs[j].n_ring > max_n_ring)
        max_n_ring = batch.jobs[j].n_ring;
    }
    const size_t head_shared =
        ((size_t)n_block * (head_dim + max_n_ring + n_block) + n_block) *
        sizeof(float);
    if (head_shared > 60 * 1024)
      return 1;
    dspark_attention_head_rope_batch_kernel<kMaxT>
        <<<dim3(heads, chunk), 512, head_shared>>>(
            batch, window, n_block, sinks, heads, head_dim, rope_dim, scale);
    if (launch_ok("dspark attention rope batch") != 0)
      return 1;
  }
  return 0;
}

extern "C" int ds41_v41_hc_mean(const float* h, float* out, uint64_t out_stride,
                                uint32_t hc, uint32_t dim, uint32_t n) {
  if (n == 0)
    return 0;
  hc_mean_kernel<<<dim3(blocks_for(dim), n), kThreads>>>(h, out, out_stride, hc,
                                                         dim);
  return launch_ok("hc mean");
}

extern "C" int ds41_v41_gather_row(const void* table, int format,
                                   const int32_t* tokens, uint32_t index,
                                   float* out, uint32_t rank) {
  gather_row_kernel<<<1, kThreads>>>(table, format, tokens, index, out, rank);
  return launch_ok("gather row");
}

extern "C" int ds41_v41_top8_bias(const float* x, const float* bias, uint32_t n,
                                  int32_t* ids, float* logits) {
  top8_bias_kernel<false>
      <<<1, 256>>>(x, bias, n, ids, logits, nullptr, 1.0f, nullptr, nullptr);
  return launch_ok("biased top8");
}

extern "C" int ds41_v41_markov_argmax(const uint16_t* w2, const float* x,
                                      const float* logits, uint32_t n,
                                      float* cand_v, int32_t* cand_i,
                                      int32_t* tokens, uint32_t index) {
  markov_select_kernel<1><<<kMarkovBlocks, 256>>>((const _Float16*)w2, x,
                                                  logits, n, cand_v, cand_i);
  argmax_bias_kernel<<<1, 1024>>>(cand_v, nullptr, kMarkovBlocks, tokens, index,
                                  cand_i);
  return launch_ok("markov argmax");
}

extern "C" int ds41_v41_markov_propose(const uint16_t* w2, const float* x,
                                       const float* logits, uint32_t n,
                                       float* cand_v, int32_t* cand_i,
                                       int32_t* ids, float* top_logits,
                                       const uint32_t* draw, float temperature,
                                       ds41_v41_proposal* proposal,
                                       int32_t* token) {
  markov_select_kernel<8><<<kMarkovBlocks, 256>>>((const _Float16*)w2, x,
                                                  logits, n, cand_v, cand_i);
  top8_bias_kernel<true><<<1, 256>>>(cand_v, nullptr, kMarkovBlocks * 8, ids,
                                     top_logits, draw, temperature, proposal,
                                     token, cand_i);
  return launch_ok("markov proposal");
}

extern "C" int ds41_v41_propose_top8(const float* x, const float* bias,
                                     uint32_t n, int32_t* ids, float* logits,
                                     const uint32_t* draw, float temperature,
                                     ds41_v41_proposal* proposal,
                                     int32_t* token) {
  top8_bias_kernel<true>
      <<<1, 256>>>(x, bias, n, ids, logits, draw, temperature, proposal, token);
  return launch_ok("top8 proposal");
}

extern "C" int ds41_v41_argmax_rows(const float* x, uint32_t n, uint32_t rows,
                                    int32_t* tokens) {
  if (rows == 0)
    return 0;
  if (rows <= kArgmaxRows)
    argmax_wide_kernel<<<dim3(kArgmaxBlocks, rows), 256>>>(x, n, tokens);
  else
    argmax_bias_kernel<<<rows, 1024>>>(x, nullptr, n, tokens, 0);
  return launch_ok("argmax rows");
}

extern "C" int ds41_v41_argmax_bias(const float* x, const float* bias,
                                    uint32_t n, int32_t* tokens,
                                    uint32_t index) {
  argmax_bias_kernel<<<1, 1024>>>(x, bias, n, tokens, index);
  return launch_ok("argmax");
}

namespace {

/* Fused decode hc_expand (+ optional MoE sum) and next half's hc_collapse_norm.
 * Computes the exact same per-stream expanded values as hc_expand_kernel /
 * hc_expand_sum_kernel, stores them to `out`, and immediately folds them into
 * the RMSNorm collapse without reading `out` back from memory. */
/* One column i of token t: the expand of the attention or summed FFN rows
 * into the four HC streams (stored to ot) and their collapse with pre, which
 * it returns. */
template<bool kSum, uint32_t kRows>
__device__ __forceinline__ float hc_expand_column(
    const float* x, const float* extra, uint32_t rows, const float* rt,
    const float (&post_t)[4], const float (&comb_t)[16],
    const float (&pre_t)[4], float* ot, uint64_t t, uint32_t dim, uint32_t i) {
  float yt;
  if constexpr (kSum) {
    yt = extra ? extra[t * dim + i] : 0.0f;
    if constexpr (kRows > 0) {
      /* All rows load before the first add, which keep their order. */
      float xr[kRows];
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++)
        xr[r] = x[(t * kRows + r) * dim + i];
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++)
        yt += xr[r];
    } else {
      for (uint32_t r = 0; r < rows; r++)
        yt += x[(t * rows + r) * dim + i];
    }
  } else {
    yt = x[t * dim + i];
  }
  float r0 = rt[i];
  float r1 = rt[(uint64_t)dim + i];
  float r2 = rt[(uint64_t)2 * dim + i];
  float r3 = rt[(uint64_t)3 * dim + i];
  float cacc = 0.0f;
  {
#pragma clang fp reassociate(off)
#pragma unroll
    for (uint32_t b = 0; b < 4; b++) {
      float acc = post_t[b] * yt;
      acc = __builtin_fmaf(comb_t[0 * 4 + b], r0, acc);
      acc = __builtin_fmaf(comb_t[1 * 4 + b], r1, acc);
      acc = __builtin_fmaf(comb_t[2 * 4 + b], r2, acc);
      acc = __builtin_fmaf(comb_t[3 * 4 + b], r3, acc);
      ot[(uint64_t)b * dim + i] = acc;
      cacc = __builtin_fmaf(pre_t[b], acc, cacc);
    }
  }
  return cacc;
}

/* Token t's post, pre and comb coefficients. */
__device__ __forceinline__ void hc_coefficients(
    const float* post, const float* pre, const float* comb, uint64_t t,
    float (&post_t)[4], float (&pre_t)[4], float (&comb_t)[16]) {
#pragma unroll
  for (uint32_t b = 0; b < 4; b++) {
    post_t[b] = post[t * 4 + b];
    pre_t[b] = pre[t * 4 + b];
  }
#pragma unroll
  for (uint32_t k = 0; k < 16; k++)
    comb_t[k] = comb[t * 16 + k];
}

/* The collapsed row's norm: thread tid's sum of squares over its columns
 * tid + j * kCollapseThreads in j order, the block sum, and the stores of
 * xn. */
__device__ __forceinline__ void hc_collapse_store(
    const float (&v)[kCollapsePer], const float* norm_w, float* xn, uint64_t t,
    uint32_t dim, float eps) {
  float ss = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kCollapsePer; j++)
    ss += v[j] * v[j];
  const float scale = rsqrtf(block_sum(ss) / (float)dim + eps);
#pragma unroll
  for (uint32_t j = 0; j < kCollapsePer; j++) {
    const uint32_t i = threadIdx.x + j * kCollapseThreads;
    if (i < dim)
      xn[t * dim + i] = norm_w[i] * (v[j] * scale);
  }
}

template<bool kSum, uint32_t kRows = 0>
__global__ void __launch_bounds__(kCollapseThreads)
    hc_expand_collapse_norm_kernel(const float* x, const float* extra,
                                   uint32_t rows, const float* residual,
                                   const float* post, const float* comb,
                                   float* out, const float* pre,
                                   const float* norm_w, float* xn, uint32_t dim,
                                   float eps) {
  const uint64_t t = blockIdx.x;
  float post_t[4], pre_t[4], comb_t[16];
  hc_coefficients(post, pre, comb, t, post_t, pre_t, comb_t);
  float v[kCollapsePer];
#pragma unroll
  for (uint32_t j = 0; j < kCollapsePer; j++) {
    const uint32_t i = threadIdx.x + j * kCollapseThreads;
    v[j] = i < dim ? hc_expand_column<kSum, kRows>(
                         x, extra, rows, residual + t * 4 * dim, post_t, comb_t,
                         pre_t, out + t * 4 * dim, t, dim, i)
                   : 0.0f;
  }
  hc_collapse_store(v, norm_w, xn, t, dim, eps);
}

/* Small batches: workgroup (j, t) expands token t's columns
 * j * kCollapseThreads + tid and leaves their collapse in g_collapse_v; the
 * token's last workgroup (g_collapse_done, which it resets) runs
 * hc_collapse_store over them, so every value matches the kernel above. */
constexpr uint32_t kCollapseSplitTokens = 16;
constexpr uint32_t kCollapseSplitDim = kCollapseThreads * kCollapsePer;
__device__ uint32_t g_collapse_done[kCollapseSplitTokens];
__device__ float g_collapse_v[kCollapseSplitTokens][kCollapseSplitDim];

template<bool kSum, uint32_t kRows = 0>
__global__ void __launch_bounds__(kCollapseThreads)
    hc_expand_collapse_norm_split_kernel(const float* x, const float* extra,
                                         uint32_t rows, const float* residual,
                                         const float* post, const float* comb,
                                         float* out, const float* pre,
                                         const float* norm_w, float* xn,
                                         uint32_t dim, float eps,
                                         uint32_t* done, uint32_t count) {
  if (done)
    ds41_ticket_wait(done, count);
  const uint64_t t = blockIdx.y;
  const uint32_t j = blockIdx.x;
  float post_t[4], pre_t[4], comb_t[16];
  hc_coefficients(post, pre, comb, t, post_t, pre_t, comb_t);
  const uint32_t i = threadIdx.x + j * kCollapseThreads;
  if (i < dim)
    g_collapse_v[t][i] = hc_expand_column<kSum, kRows>(
        x, extra, rows, residual + t * 4 * dim, post_t, comb_t, pre_t,
        out + t * 4 * dim, t, dim, i);
  __shared__ bool last;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&g_collapse_done[t], 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  float v[kCollapsePer];
#pragma unroll
  for (uint32_t c = 0; c < kCollapsePer; c++) {
    const uint32_t k = threadIdx.x + c * kCollapseThreads;
    v[c] = k < dim ? __hip_atomic_load(&g_collapse_v[t][k], __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)
                   : 0.0f;
  }
  if (threadIdx.x == 0)
    g_collapse_done[t] = 0;
  hc_collapse_store(v, norm_w, xn, t, dim, eps);
  if (done)
    ds41_ticket_post_group(done);
}

__device__ uint32_t g_router_done[1];

/* Single-token BF16 router matvec + top-k route: 128 threads (4 waves/block)
 * launches 96 blocks across all 40 CUs (instead of 32 blocks at 384 threads),
 * with nontemporal weight loads; the last block runs exact top-k over all
 * experts (4 experts/thread max for kRouteMaxExperts=512). */
__global__ void __launch_bounds__(128) router_bf16_route_single_kernel(
    const uint16_t* w, const float* x, float* logits, const float* bias,
    int32_t* ids, float* weights, uint32_t n_experts, uint32_t dim, uint32_t k,
    float route_scale, int32_t* ranked, uint32_t ranks, uint32_t* done,
    const uint32_t* after, uint32_t count, uint32_t* landed,
    ds41_read_meter meter, ds41_router_screen::View screen) {
  if (after)
    ds41_ticket_wait(after, count);
  ds41_meter_add(meter);
  constexpr uint32_t kThreads = 128;
  constexpr uint32_t kWaves = kThreads / 32;
  constexpr uint32_t kPerT = (kRouteMaxExperts + kThreads - 1u) / kThreads;
  const uint32_t wave = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row = blockIdx.x * kWaves + wave;
  if (row < n_experts && screen.rows &&
      !ds41_router_screen::contends(screen, 0, row, n_experts)) {
    if (lane == 0)
      logits[row] = -INFINITY;  // the least choice: below every contender's
  } else if (row < n_experts) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4* r = reinterpret_cast<const u32x4*>(w + (uint64_t)row * dim);
    const float4* xt = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t i = lane; i < dim / 8; i += warpSize) {
      const u32x4 packed = r[i];
      const uint32_t words[4] = {packed[0], packed[1], packed[2], packed[3]};
      float wv[8];
#pragma unroll
      for (uint32_t e = 0; e < 4; e++) {
        wv[2 * e] = __uint_as_float(words[e] << 16);
        wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
      }
      const float4 a = xt[2 * i], b = xt[2 * i + 1];
      acc = bf16_dot8_fma(acc, wv, a, b);
    }
    acc = ds41_wave_sum(acc);
    if (lane == 0)
      logits[row] = acc;
  }
  __syncthreads();
  __shared__ bool last;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&g_router_done[0], 1u) == gridDim.x - 1u;
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  if (threadIdx.x == 0)
    g_router_done[0] = 0u;

  float score[kPerT], choice[kPerT];
  uint32_t idx[kPerT];
#pragma unroll
  for (uint32_t j = 0; j < kPerT; j++) {
    const uint32_t e = threadIdx.x + j * kThreads;
    score[j] = 0.0f;
    choice[j] = -INFINITY;
    idx[j] = 0xffffffffu;
    if (e < n_experts) {
      const float lx = __hip_atomic_load(&logits[e], __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT);
      const float softplus = lx > 20.0f ? lx : log1pf(expf(lx));
      score[j] = sqrtf(softplus);
      choice[j] = score[j] + bias[e];
      idx[j] = e;
    }
  }
  __shared__ float cand_v[kWaves][kRouteMaxK];
  __shared__ float cand_s[kWaves][kRouteMaxK];
  __shared__ uint32_t cand_i[kWaves][kRouteMaxK];
  /* With ranked, `ranks` (> k) picks in the same order: the first k, and so
   * ids and weights, are unchanged. */
  const uint32_t picks = ranked ? ranks : k;
  for (uint32_t s = 0; s < picks; s++) {
    float v = -INFINITY, sc = 0.0f;
    uint32_t at = 0xffffffffu;
#pragma unroll
    for (uint32_t j = 0; j < kPerT; j++)
      if (route_better(choice[j], idx[j], v, at)) {
        v = choice[j];
        at = idx[j];
        sc = score[j];
      }
#pragma unroll
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = ds41_xor_lane(v, o);
      const uint32_t oa = ds41_xor_lane(at, o);
      const float os = ds41_xor_lane(sc, o);
      if (route_better(ov, oa, v, at)) {
        v = ov;
        at = oa;
        sc = os;
      }
    }
    if (lane == 0) {
      cand_v[wave][s] = v;
      cand_i[wave][s] = at;
      cand_s[wave][s] = sc;
    }
#pragma unroll
    for (uint32_t j = 0; j < kPerT; j++)
      if (idx[j] == at) {
        choice[j] = -INFINITY;
        idx[j] = 0xffffffffu;
      }
  }
  __syncthreads();
  if (wave != 0)
    return;
  constexpr uint32_t kPer = (kWaves * kRouteMaxK + 31u) / 32u;
  const uint32_t n_cand = kWaves * picks;
  float cv[kPer], cs[kPer];
  uint32_t ci[kPer];
#pragma unroll
  for (uint32_t j = 0; j < kPer; j++) {
    const uint32_t q = lane + 32 * j;
    cv[j] = -INFINITY;
    ci[j] = 0xffffffffu;
    cs[j] = 0.0f;
    if (q < n_cand) {
      cv[j] = cand_v[q / picks][q % picks];
      ci[j] = cand_i[q / picks][q % picks];
      cs[j] = cand_s[q / picks][q % picks];
    }
  }
  float picked[kRouteMaxK];
  for (uint32_t s = 0; s < picks; s++) {
    float v = -INFINITY, sc = 0.0f;
    uint32_t at = 0xffffffffu;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++)
      if (route_better(cv[j], ci[j], v, at)) {
        v = cv[j];
        at = ci[j];
        sc = cs[j];
      }
#pragma unroll
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = ds41_xor_lane(v, o);
      const uint32_t oa = ds41_xor_lane(at, o);
      const float os = ds41_xor_lane(sc, o);
      if (route_better(ov, oa, v, at)) {
        v = ov;
        at = oa;
        sc = os;
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++)
      if (ci[j] == at) {
        cv[j] = -INFINITY;
        ci[j] = 0xffffffffu;
      }
    if (lane == 0 && ranked)
      ranked[s] = at < n_experts ? (int32_t)at : -1;
    if (s >= k)
      continue;
    picked[s] = sc;
    if (lane == 0)
      ids[s] = (int32_t)at;
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++)
      sum += picked[s];
    for (uint32_t s = 0; s < k; s++)
      weights[s] = picked[s] / (sum + 1.0e-20f) * route_scale;
    land_routes(landed);
    if (done)
      ds41_ticket_post(done);
  }
}

/* The DS41 embedding width, whose router rows the matvec preloads. */
constexpr uint32_t kRouterDim = 5120;

/* Decode BF16 router matvec for up to kBatch tokens: each wave reads one
 * expert's BF16 row once and computes every token (preserving
 * matmul_bf16_vec8_kernel's exact dot order); route_kernel then routes each
 * token in its own block. A fused top-k in the last block routed the tokens
 * one after another, 2-2.5x the matvec's time at 4-8 tokens. */
template<uint32_t kBatch>
__global__ void __launch_bounds__(kRouteMaxExperts)
    router_bf16_logits_kernel(const uint16_t* w, const float* x,
                              float* all_logits, uint32_t n_experts,
                              uint32_t dim, uint32_t n_tokens,
                              ds41_launch_steps steps, ds41_read_meter meter,
                              ds41_router_screen::View screen) {
  ds41_steps_wait(steps);
  ds41_meter_add(meter);
  const uint32_t t0 = blockIdx.y * kBatch;
  const uint32_t nt = min(kBatch, n_tokens - t0);
  const uint32_t waves = blockDim.x / warpSize;
  const uint32_t wave = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row = blockIdx.x * waves + wave;
  bool needed = row < n_experts;
  if (needed && screen.rows) {
    needed = false;
    for (uint32_t bt = 0; bt < nt; bt++)
      needed = needed ||
               ds41_router_screen::contends(screen, t0 + bt, row, n_experts);
    if (!needed && lane == 0)
      for (uint32_t bt = 0; bt < nt; bt++)
        all_logits[(uint64_t)(t0 + bt) * n_experts + row] = -INFINITY;
  }
  if (needed) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4* r = reinterpret_cast<const u32x4*>(w + (uint64_t)row * dim);
    const float4* xt[kBatch];
    float acc[kBatch];
#pragma unroll
    for (uint32_t bt = 0; bt < kBatch; bt++) {
      const uint32_t t = min(t0 + bt, n_tokens - 1u);
      xt[bt] = reinterpret_cast<const float4*>(x + (uint64_t)t * dim);
      acc[bt] = 0.0f;
    }
    /* DS41 rows are 5120 wide: every lane's 20 weight words load before the
     * first product, which keep their order (1.7x faster at 4 tokens). */
    constexpr uint32_t kIters = kRouterDim / 8 / 32;
    u32x4 pre[kIters];
    const bool whole = dim == kRouterDim;
    if (whole) {
#pragma unroll
      for (uint32_t j = 0; j < kIters; j++)
        pre[j] = __builtin_nontemporal_load(r + lane + j * warpSize);
    }
    const auto step = [&](u32x4 packed, uint32_t i) __device__ {
      const uint32_t words[4] = {packed[0], packed[1], packed[2], packed[3]};
      float wv[8];
#pragma unroll
      for (uint32_t e = 0; e < 4; e++) {
        wv[2 * e] = __uint_as_float(words[e] << 16);
        wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
      }
#pragma unroll
      for (uint32_t bt = 0; bt < kBatch; bt++) {
        const float4 a = xt[bt][2 * i], b = xt[bt][2 * i + 1];
        acc[bt] = bf16_dot8_fma(acc[bt], wv, a, b);
      }
    };
    /* Constant indices: a computed one puts `pre` into scratch memory. */
    if (whole) {
#pragma unroll
      for (uint32_t j = 0; j < kIters; j++)
        step(pre[j], lane + j * warpSize);
    } else {
#pragma unroll 4
      for (uint32_t i = lane; i < dim / 8; i += warpSize)
        step(r[i], i);
    }
#pragma unroll
    for (uint32_t bt = 0; bt < kBatch; bt++) {
      if (bt < nt) {
        float v = acc[bt];
        v = ds41_wave_sum(v);
        if (lane == 0)
          all_logits[(uint64_t)(t0 + bt) * n_experts + row] = v;
      }
    }
  }
  ds41_steps_post(steps);
}

}  // namespace

extern "C" int ds41_v41_hc_expand_collapse_norm(
    const float* y, const float* residual, const float* post, const float* comb,
    float* out, const float* pre, const float* norm_w, float* xn, uint32_t hc,
    uint32_t dim, float eps, uint32_t n, ds41_v41_ticket* ticket) {
  if (hc != 4 || dim > kCollapseThreads * kCollapsePer ||
      (ticket && n > kCollapseSplitTokens))
    return 1;
  if (n == 0)
    return 0;
  if (ticket)
    (void)ds41_launch_ticket(
        ticket, n, hc_expand_collapse_norm_split_kernel<false>,
        dim3((dim + kCollapseThreads - 1) / kCollapseThreads, n),
        dim3(kCollapseThreads), y, nullptr, 0, residual, post, comb, out, pre,
        norm_w, xn, dim, eps, ticket->done, ticket->count);
  else if (n <= kCollapseSplitTokens)
    hc_expand_collapse_norm_split_kernel<false>
        <<<dim3((dim + kCollapseThreads - 1) / kCollapseThreads, n),
           kCollapseThreads>>>(y, nullptr, 0, residual, post, comb, out, pre,
                               norm_w, xn, dim, eps, nullptr, 0);
  else
    hc_expand_collapse_norm_kernel<false><<<n, kCollapseThreads>>>(
        y, nullptr, 0, residual, post, comb, out, pre, norm_w, xn, dim, eps);
  return launch_ok("hc expand collapse norm");
}

extern "C" int ds41_v41_hc_expand_sum_collapse_norm(
    const float* x, const float* extra, uint32_t rows, const float* residual,
    const float* post, const float* comb, float* out, const float* pre,
    const float* norm_w, float* xn, uint32_t hc, uint32_t dim, float eps,
    uint32_t n) {
  if (hc != 4 || dim > kCollapseThreads * kCollapsePer)
    return 1;
  if (n == 0)
    return 0;
  if (rows == kCollapseRows && n <= kCollapseSplitTokens)
    hc_expand_collapse_norm_split_kernel<true, kCollapseRows>
        <<<dim3((dim + kCollapseThreads - 1) / kCollapseThreads, n),
           kCollapseThreads>>>(x, extra, rows, residual, post, comb, out, pre,
                               norm_w, xn, dim, eps, nullptr, 0);
  else if (rows == kCollapseRows)
    hc_expand_collapse_norm_kernel<true, kCollapseRows>
        <<<n, kCollapseThreads>>>(x, extra, rows, residual, post, comb, out,
                                  pre, norm_w, xn, dim, eps);
  else
    hc_expand_collapse_norm_kernel<true><<<n, kCollapseThreads>>>(
        x, extra, rows, residual, post, comb, out, pre, norm_w, xn, dim, eps);
  return launch_ok("hc expand sum collapse norm");
}

extern "C" int ds41_v41_router_bf16_route(
    const uint16_t* w, const float* x, float* logits, const float* bias,
    int32_t* ids, float* weights, uint32_t n_experts, uint32_t dim, uint32_t k,
    float route_scale, uint32_t n, hipStream_t stream, int32_t* ranked,
    uint32_t ranks, ds41_v41_ticket* ticket, const ds41_v41_ticket* after,
    uint32_t* landed, void* sketch) {
  if (n == 0)
    return 0;
  if (n > DS41_V41_ROUTER_FUSED_MAX_TOKENS || n_experts == 0 ||
      n_experts > kRouteMaxExperts || k == 0 || k > kRouteMaxK ||
      (dim % 8) != 0 || (ranked && (ranks <= k || ranks > kRouteMaxK)) ||
      (ticket && stream) || (after && !ticket) || (landed && !ranked) ||
      (sketch && (n > DS41_V41_ROUTER_SKETCH_TOKENS ||
                  ds41_v41_router_sketch_bytes(n_experts, dim) == 0)))
    return 1;
  ds41_router_screen::View screen{};
  ds41_v41_ticket bounded{};
  if (sketch) {
    screen = ds41_router_screen::View(sketch, n_experts);
    if (ds41_router_screen_bounds(screen, x, bias, n_experts,
                                  ranked ? ranks : k, n, stream, ticket, after))
      return 1;
    /* The router's rows wait for the bounds instead. */
    if (ticket) {
      bounded = *ticket;
      after = &bounded;
    }
  }
  /* The rows read behind a sketch are not on the meter. */
  const auto metered = [&](uint64_t groups, uint64_t group_bytes) {
    return sketch ? ds41_read_meter{} : ds41_meter_launch(groups, group_bytes);
  };
  if (n == 1) {
    const uint32_t gx = (n_experts + 3u) / 4u;
    const ds41_read_meter meter = metered(gx, 4 * dim * sizeof(uint16_t));
    if (ticket)
      (void)ds41_launch_ticket(
          ticket, 1, router_bf16_route_single_kernel, dim3(gx), dim3(128), w, x,
          logits, bias, ids, weights, n_experts, dim, k, route_scale, ranked,
          ranks, ticket->done, after ? after->done : nullptr,
          after ? after->count : 0, landed, meter, screen);
    else
      router_bf16_route_single_kernel<<<gx, 128, 0, stream>>>(
          w, x, logits, bias, ids, weights, n_experts, dim, k, route_scale,
          ranked, ranks, nullptr, nullptr, 0, landed, meter, screen);
    return launch_ok("router bf16 route");
  }
  const uint32_t threads = (n_experts + 31u) / 32u * 32u;
  const uint32_t waves = threads / 32u;
  const uint32_t gx = (n_experts + waves - 1u) / waves;
  const uint32_t gy = n <= 4 ? 1 : (n + 7u) / 8u;
  const ds41_read_meter meter =
      metered((uint64_t)gx * gy, waves * dim * sizeof(uint16_t));
  if (ticket) {
    const auto kernel =
        n <= 4 ? router_bf16_logits_kernel<4> : router_bf16_logits_kernel<8>;
    if (!ds41_launch_ticket(
            ticket, gx * gy, kernel, dim3(gx, gy), dim3(threads), w, x, logits,
            n_experts, dim, n,
            ds41_launch_steps{after ? after->done : nullptr,
                              after ? after->count : 0, ticket->done},
            meter, screen))
      return launch_ok("router bf16 logits");
    (void)ds41_launch_ticket(ticket, n, route_kernel, dim3(n), dim3(threads),
                             logits, bias, ids, weights, n_experts, k,
                             route_scale, ranked, ranks, ticket->done,
                             ticket->count, landed);
    return launch_ok("router bf16 route");
  }
  if (n <= 4)
    router_bf16_logits_kernel<4><<<dim3(gx, gy), threads, 0, stream>>>(
        w, x, logits, n_experts, dim, n, ds41_launch_steps{}, meter, screen);
  else
    router_bf16_logits_kernel<8><<<dim3(gx, gy), threads, 0, stream>>>(
        w, x, logits, n_experts, dim, n, ds41_launch_steps{}, meter, screen);
  route_kernel<<<n, threads, 0, stream>>>(logits, bias, ids, weights, n_experts,
                                          k, route_scale, ranked, ranks,
                                          nullptr, 0, landed);
  return launch_ok("router bf16 route");
}
