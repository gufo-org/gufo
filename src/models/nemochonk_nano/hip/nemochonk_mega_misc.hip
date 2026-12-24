#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_q6k.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_waits.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

constexpr int kWave = 32;

/// Lane i receives lane (i ^ kOffset)'s value, as __shfl_xor does: a DPP
/// row_xmask or v_permlanex16 register move instead of an LDS round trip.
template<int kOffset>
__device__ inline float XorLane(float x) {
  const int v = __builtin_bit_cast(int, x);
  if constexpr (kOffset < 16)
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, v, 0x160 | kOffset, 0xF, 0xF, false));
  else
    return __builtin_bit_cast(
        float, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                            false));
}

// nemochonk_kernels.hip's WaveSum: the same butterfly, the same sums.
__device__ inline float WaveSum(float v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  v += XorLane<1>(v);
  return v;
}

__device__ inline unsigned Signal(unsigned* word) {
  return __hip_atomic_fetch_add(word, 1u, __ATOMIC_ACQ_REL,
                                __HIP_MEMORY_SCOPE_AGENT);
}

// ---- norms -----------------------------------------------------------------

/// nemochonk_kernels.hip's BlockSum.
__device__ inline float BlockSum(float v, float* red) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int waves = blockDim.x / kWave;
  v = WaveSum(v);
  __syncthreads();
  if (lane == 0)
    red[wave] = v;
  __syncthreads();
  float t = lane < waves ? red[lane] : 0.0f;
  t = WaveSum(t);
  return t;
}

/// LayerNormKernel's row (256 threads) with the row read once into
/// registers: store(i, value) for each of its kDim outputs.
template<int kDim, class Store>
__device__ __forceinline__ void LayerNormRow(const float* __restrict__ xr,
                                             const float* __restrict__ w,
                                             const float* __restrict__ b,
                                             float eps, float* red,
                                             Store store) {
  constexpr int kPer = (kDim + 255) / 256;
  float xv[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    xv[j] = i < kDim ? xr[i] : 0.0f;
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if (threadIdx.x + 256 * j < kDim)
      sum += xv[j];
  const float mean = BlockSum(sum, red) / kDim;
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if (threadIdx.x + 256 * j < kDim) {
      const float c = xv[j] - mean;
      ss = fmaf(c, c, ss);
    }
  const float var = BlockSum(ss, red) / kDim;
  const float scale = 1.0f / sqrtf(var + eps);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    if (i < kDim)
      store(i, fmaf((xv[j] - mean) * scale, w[i], b[i]));
  }
}

/// RmsNormKernel's row (256 threads) with the row in registers (xv[j] is
/// element threadIdx.x + 256 j): store(i, value) for each output.
template<int kDim, class Store>
__device__ __forceinline__ void RmsNormRegs(const float (&xv)[kDim / 256],
                                            const float* __restrict__ w,
                                            float eps, float* red,
                                            Store store) {
  constexpr int kPer = kDim / 256;
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    ss = fmaf(xv[j], xv[j], ss);
  ss = BlockSum(ss, red);
  const float scale = 1.0f / sqrtf(ss / kDim + eps);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    store(i, (xv[j] * scale) * w[i]);
  }
}

template<int kDim>
__device__ __forceinline__ void LoadRow(const float* __restrict__ xr,
                                        float (&xv)[kDim / 256]) {
#pragma unroll
  for (int j = 0; j < kDim / 256; ++j)
    xv[j] = xr[threadIdx.x + 256 * j];
}

// ---- rows of 3,072 ---------------------------------------------------------

constexpr int kRowDim = 3072;
constexpr int kRowPer = kRowDim / 256;

/// RmsNormKernel at dim 3,072 with the row read once into registers.
__global__ __launch_bounds__(256) void RmsNormRowKernel(
    const float* __restrict__ x, int ldx, const float* __restrict__ w,
    float* __restrict__ out, int ldo, float eps, int out_f16) {
  __shared__ float red[32];
  float xv[kRowPer];
#pragma unroll
  for (int j = 0; j < kRowPer; ++j)
    xv[j] =
        x[static_cast<std::size_t>(blockIdx.x) * ldx + threadIdx.x + 256 * j];
  const std::size_t at = static_cast<std::size_t>(blockIdx.x) * ldo;
  if (out_f16 != 0) {
    _Float16* o = reinterpret_cast<_Float16*>(out) + at;
    RmsNormRegs<kRowDim>(xv, w, eps, red, [&](int i, float v) {
      o[i] = static_cast<_Float16>(v);
    });
  } else {
    float* o = out + at;
    RmsNormRegs<kRowDim>(xv, w, eps, red, [&](int i, float v) { o[i] = v; });
  }
}

/// EmbedQ8Kernel at k = 3,072, every load of the row in flight at once.
__global__ __launch_bounds__(256) void EmbedRowKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int ldq,
    const std::int32_t* __restrict__ ids, float* __restrict__ streams,
    int copies) {
  const int t = blockIdx.x;
  const std::size_t row = static_cast<std::size_t>(ids[t]);
  float v[kRowPer];
#pragma unroll
  for (int j = 0; j < kRowPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    v[j] = __half2float(d[row * (kRowDim / 32) + i / 32]) *
           static_cast<float>(qs[row * ldq + i]);
  }
  float* s = streams + static_cast<std::size_t>(t) * copies * kRowDim;
  for (int c = 0; c < copies; ++c)
#pragma unroll
    for (int j = 0; j < kRowPer; ++j)
      s[c * kRowDim + threadIdx.x + 256 * j] = v[j];
}

/// EmbedQ6Kernel at k = 3,072: threadIdx.x is element index within each of
/// the 12 superblocks.
__global__ __launch_bounds__(256) void EmbedRowQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d,
    int ld_ql, const std::int32_t* __restrict__ ids,
    float* __restrict__ streams, int copies) {
  const int t = blockIdx.x;
  const std::size_t row = static_cast<std::size_t>(ids[t]);
  const std::uint8_t* ql_row = ql + row * ld_ql;
  const std::uint8_t* qh_row = qh + row * Q6QhStride(kRowDim);
  const std::int8_t* sc_row = scales + row * Q6ScStride(kRowDim);
  const __half* d_row = d + row * (kRowDim / 256);
  float v[kRowPer];
#pragma unroll
  for (int j = 0; j < kRowPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    v[j] = Q6DequantElement(ql_row, qh_row, sc_row, d_row, i);
  }
  float* s = streams + static_cast<std::size_t>(t) * copies * kRowDim;
  for (int c = 0; c < copies; ++c)
#pragma unroll
    for (int j = 0; j < kRowPer; ++j)
      s[c * kRowDim + threadIdx.x + 256 * j] = v[j];
}

// ---- MTP layer --------------------------------------------------------------

constexpr int kMtpDim = 3072;
constexpr int kMtpPer = kMtpDim / 256;

/// grid (2, rows): block (0, t) embeds token t (EmbedQ8Kernel's values, to
/// emb) and RMS-normalizes it with enorm into hid[t][0, 3072); block (1, t)
/// RMS-normalizes h[t] with hnorm into hid[t][3072, 6144).
__global__ __launch_bounds__(256) void MtpInputKernel(
    const std::int8_t* __restrict__ qs, const __half* __restrict__ d, int ldq,
    const std::int32_t* __restrict__ ids, float* __restrict__ emb,
    const float* __restrict__ h, const float* __restrict__ enorm,
    const float* __restrict__ hnorm, float* __restrict__ hid, int ld_hid,
    float eps, MtpIds args) {
  __shared__ float red[32];
  const int t = blockIdx.y;
  float* o = hid + static_cast<std::size_t>(t) * ld_hid;
  float xv[kMtpPer];
  if (blockIdx.x == 0) {
    const std::size_t row =
        static_cast<std::size_t>(ids != nullptr ? ids[t] : args.id[t]);
    float* e = emb + static_cast<std::size_t>(t) * kMtpDim;
#pragma unroll
    for (int j = 0; j < kMtpPer; ++j) {
      const int i = threadIdx.x + 256 * j;
      xv[j] = __half2float(d[row * (kMtpDim / 32) + i / 32]) *
              static_cast<float>(qs[row * ldq + i]);
      e[i] = xv[j];
    }
    RmsNormRegs<kMtpDim>(xv, enorm, eps, red,
                         [&](int i, float v) { o[i] = v; });
  } else {
    LoadRow<kMtpDim>(h + static_cast<std::size_t>(t) * kMtpDim, xv);
    RmsNormRegs<kMtpDim>(xv, hnorm, eps, red,
                         [&](int i, float v) { o[kMtpDim + i] = v; });
  }
}

/// MtpInputKernel for a Q6_K token_embd table.
__global__ __launch_bounds__(256) void MtpInputQ6Kernel(
    const std::uint8_t* __restrict__ ql, const std::uint8_t* __restrict__ qh,
    const std::int8_t* __restrict__ scales, const __half* __restrict__ d,
    int ld_ql, const std::int32_t* __restrict__ ids, float* __restrict__ emb,
    const float* __restrict__ h, const float* __restrict__ enorm,
    const float* __restrict__ hnorm, float* __restrict__ hid, int ld_hid,
    float eps, MtpIds args) {
  __shared__ float red[32];
  const int t = blockIdx.y;
  float* o = hid + static_cast<std::size_t>(t) * ld_hid;
  float xv[kMtpPer];
  if (blockIdx.x == 0) {
    const std::size_t row =
        static_cast<std::size_t>(ids != nullptr ? ids[t] : args.id[t]);
    const std::uint8_t* ql_row = ql + row * ld_ql;
    const std::uint8_t* qh_row = qh + row * Q6QhStride(kMtpDim);
    const std::int8_t* sc_row = scales + row * Q6ScStride(kMtpDim);
    const __half* d_row = d + row * (kMtpDim / 256);
    float* e = emb + static_cast<std::size_t>(t) * kMtpDim;
#pragma unroll
    for (int j = 0; j < kMtpPer; ++j) {
      const int i = threadIdx.x + 256 * j;
      xv[j] = Q6DequantElement(ql_row, qh_row, sc_row, d_row, i);
      e[i] = xv[j];
    }
    RmsNormRegs<kMtpDim>(xv, enorm, eps, red,
                         [&](int i, float v) { o[i] = v; });
  } else {
    LoadRow<kMtpDim>(h + static_cast<std::size_t>(t) * kMtpDim, xv);
    RmsNormRegs<kMtpDim>(xv, hnorm, eps, red,
                         [&](int i, float v) { o[kMtpDim + i] = v; });
  }
}

/// grid (2, rows): block (0, t) adds row t of mx and upd into res (the whole
/// padded row, as Add does) and RMS-normalizes it with w0 into out0; block
/// (1, t) RMS-normalizes mx[t] with w1 into out1.
__global__ __launch_bounds__(256) void MtpResidualNormKernel(
    const float* __restrict__ mx, const float* __restrict__ upd,
    float* __restrict__ res, int ld, const float* __restrict__ w0,
    float* __restrict__ out0, const float* __restrict__ w1,
    float* __restrict__ out1, int ldo, float eps) {
  __shared__ float red[32];
  const int t = blockIdx.y;
  const std::size_t r = static_cast<std::size_t>(t) * ld;
  float xv[kMtpPer];
  if (blockIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < kMtpPer; ++j) {
      const int i = threadIdx.x + 256 * j;
      xv[j] = mx[r + i] + upd[r + i];
      res[r + i] = xv[j];
    }
    for (int i = kMtpDim + threadIdx.x; i < ld; i += 256)
      res[r + i] = mx[r + i] + upd[r + i];
    float* o = out0 + static_cast<std::size_t>(t) * ldo;
    RmsNormRegs<kMtpDim>(xv, w0, eps, red, [&](int i, float v) { o[i] = v; });
  } else {
    LoadRow<kMtpDim>(mx + r, xv);
    float* o = out1 + static_cast<std::size_t>(t) * ldo;
    RmsNormRegs<kMtpDim>(xv, w1, eps, red, [&](int i, float v) { o[i] = v; });
  }
}

/// grid (rows): res[t] += upd[t] (whole padded rows, as Add does); the last
/// row's block also RMS-normalizes the sum with w into out (when not null).
__global__ __launch_bounds__(256) void MtpOutputKernel(
    float* __restrict__ res, const float* __restrict__ upd, int ld,
    const float* __restrict__ w, float* __restrict__ out, float eps,
    bool every_row, const float* __restrict__ ua) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const std::size_t r = static_cast<std::size_t>(t) * ld;
  float xv[kMtpPer];
#pragma unroll
  for (int j = 0; j < kMtpPer; ++j) {
    const int i = threadIdx.x + 256 * j;
    const float u = ua != nullptr ? upd[r + i] + ua[r + i] : upd[r + i];
    xv[j] = res[r + i] + u;
    res[r + i] = xv[j];
  }
  for (int i = kMtpDim + threadIdx.x; i < ld; i += 256)
    res[r + i] = res[r + i] + upd[r + i];
  if (out != nullptr && every_row)
    RmsNormRegs<kMtpDim>(xv, w, eps, red, [&](int i, float v) {
      out[static_cast<std::size_t>(t) * kMtpDim + i] = v;
    });
  else if (out != nullptr && t + 1 == static_cast<int>(gridDim.x))
    RmsNormRegs<kMtpDim>(xv, w, eps, red, [&](int i, float v) { out[i] = v; });
}

// ---- MQA projection epilogue -----------------------------------------------

constexpr int kEmbd = 3072, kIdxDim = 128, kMqaHeadDim = 256;

/// Task `task` of row t (cache position p), 256 threads: task 0 stores the
/// row's key in the cache, task 1 its value, task 2 the LayerNorm of its
/// indexer key (to the index cache), task 3 the indexer query's LayerNorm of
/// the block input.
__device__ __forceinline__ void MqaEpilogueTask(
    int task, int t, std::size_t p, const float* __restrict__ pr, int k_off,
    int v_off, int idx_off, __half* __restrict__ k_cache,
    __half* __restrict__ v_cache, __half* __restrict__ idx_cache,
    const float* __restrict__ kn_w, const float* __restrict__ kn_b,
    const float* __restrict__ xa, int ldxa, const float* __restrict__ qn_w,
    const float* __restrict__ qn_b, float* __restrict__ xq, float eps,
    float* red) {
  if (task < 2) {
    const int i = threadIdx.x;
    __half* c = task == 0 ? k_cache : v_cache;
    c[p * kMqaHeadDim + i] =
        __float2half_rn(pr[(task == 0 ? k_off : v_off) + i]);
  } else if (task == 2) {
    __half* c = idx_cache + p * kIdxDim;
    LayerNormRow<kIdxDim>(pr + idx_off, kn_w, kn_b, eps, red,
                          [&](int i, float v) { c[i] = __float2half_rn(v); });
  } else {
    float* o = xq + static_cast<std::size_t>(t) * kEmbd;
    LayerNormRow<kEmbd>(xa + static_cast<std::size_t>(t) * ldxa, qn_w, qn_b,
                        eps, red, [&](int i, float v) { o[i] = v; });
  }
}

/// grid (3 or 4, rows): MqaEpilogueTask (blockIdx.x, blockIdx.y).
__global__ __launch_bounds__(256) void MqaProjEpilogueKernel(
    const float* __restrict__ proj, int ld_proj, int k_off, int v_off,
    int idx_off, __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    __half* __restrict__ idx_cache, int pos0, const float* __restrict__ kn_w,
    const float* __restrict__ kn_b, const float* __restrict__ xa, int ldxa,
    const float* __restrict__ qn_w, const float* __restrict__ qn_b,
    float* __restrict__ xq, float eps) {
  __shared__ float red[32];
  const int task = blockIdx.x, t = blockIdx.y;
  MqaEpilogueTask(task, t, static_cast<std::size_t>(pos0 + t),
                  proj + static_cast<std::size_t>(t) * ld_proj, k_off, v_off,
                  idx_off, k_cache, v_cache, idx_cache, kn_w, kn_b, xa, ldxa,
                  qn_w, qn_b, xq, eps, red);
}

/// MqaProjEpilogueKernel over lanes: batch row blockIdx.y writes to its
/// lane's caches at the lane's position.
__global__ __launch_bounds__(256) void MqaProjEpilogueLanesKernel(
    const float* __restrict__ proj, int ld_proj, int k_off, int v_off,
    int idx_off, MqaCacheLanes lanes, const float* __restrict__ kn_w,
    const float* __restrict__ kn_b, const float* __restrict__ xa, int ldxa,
    const float* __restrict__ qn_w, const float* __restrict__ qn_b,
    float* __restrict__ xq, float eps) {
  __shared__ float red[32];
  const int task = blockIdx.x, t = blockIdx.y;
  int l = 0;
  while (l + 1 < lanes.n && lanes.lane[l + 1].row0 <= t)
    ++l;
  const MqaCacheLane& L = lanes.lane[l];
  MqaEpilogueTask(task, t, static_cast<std::size_t>(L.pos0 + t - L.row0),
                  proj + static_cast<std::size_t>(t) * ld_proj, k_off, v_off,
                  idx_off, L.k_cache, L.v_cache, L.idx_cache, kn_w, kn_b, xa,
                  ldxa, qn_w, qn_b, xq, eps, red);
}

// ---- indexer top-k ---------------------------------------------------------

constexpr int kTopKThreads = 1024;
constexpr int kTopKSmall = 4096;  // keys of a row at most
constexpr int kTopKKeys = 2048;

/// nemochonk_kernels.hip's OrderedKey: unsigned order == float order.
__device__ inline std::uint32_t OrderedKey(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// Exclusive block prefix sum of v (up to 1,024 threads), and the total.
__device__ inline std::uint32_t BlockScan(std::uint32_t v, std::uint32_t* wsum,
                                          std::uint32_t& total) {
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  std::uint32_t incl = v;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t o = __shfl_up(incl, off, kWave);
    if (lane >= off)
      incl += o;
  }
  if (lane == kWave - 1)
    wsum[wave] = incl;
  __syncthreads();
  const int waves = blockDim.x / kWave;
  std::uint32_t w = lane < waves ? wsum[lane] : 0u, wi = w;
#pragma unroll
  for (int off = 1; off < kWave; off *= 2) {
    const std::uint32_t o = __shfl_up(wi, off, kWave);
    if (lane >= off)
      wi += o;
  }
  total = __shfl(wi, kWave - 1, kWave);
  const std::uint32_t before = __shfl(wi - w, wave, kWave);
  return before + incl - v;
}

/// TopKKernel's selection for rows of at most 4,096 keys, one block a row:
/// the k-th largest key by a radix select over the row held in registers
/// (thread i holds keys p i ... p i + p - 1, p = 4096 / threads), then every
/// key above it and the lowest-index ties, written in ascending index order
/// from one prefix sum (no sort): the same ids TopKKernel writes.
struct TopKLds {
  std::uint32_t hist[256];
  std::uint32_t wsum[32];
  std::uint32_t s_prefix, s_need;
};

template<int kThreads>
__device__ __forceinline__ void TopKSmallRow(TopKLds& L, int t,
                                             const float* __restrict__ score,
                                             int ld, int pos0,
                                             std::int32_t* __restrict__ sel,
                                             std::int32_t* __restrict__ count) {
  constexpr int kTopKPer = kTopKSmall / kThreads;
  auto& hist = L.hist;
  auto& wsum = L.wsum;
  auto& s_prefix = L.s_prefix;
  auto& s_need = L.s_need;
  const int n = pos0 + t + 1;
  std::int32_t* out = sel + static_cast<std::size_t>(t) * kTopKKeys;
  if (n <= kTopKKeys) {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
      out[i] = i;
    if (threadIdx.x == 0)
      count[t] = n;
    return;
  }
  const float* sr = score + static_cast<std::size_t>(t) * ld;
  const int i0 = threadIdx.x * kTopKPer;
  std::uint32_t key[kTopKPer];
#pragma unroll
  for (int j = 0; j < kTopKPer; ++j)
    key[j] = i0 + j < n ? OrderedKey(sr[i0 + j]) : 0u;
  if (threadIdx.x == 0) {
    s_prefix = 0u;
    s_need = kTopKKeys;
  }
  std::uint32_t mask = 0u;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (threadIdx.x < 256)
      hist[threadIdx.x] = 0u;
    __syncthreads();
    const std::uint32_t prefix = s_prefix;
#pragma unroll
    for (int j = 0; j < kTopKPer; ++j)
      if (i0 + j < n && (key[j] & mask) == prefix)
        atomicAdd(&hist[(key[j] >> shift) & 255u], 1u);
    __syncthreads();
    if (threadIdx.x < kWave) {
      // Lane l: bins 255 - 8 l ... 248 - 8 l, scanned from the top.
      const int lane = threadIdx.x;
      std::uint32_t v[8], sum = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = hist[255 - 8 * lane - i];
        sum += v[i];
      }
      std::uint32_t incl = sum;
#pragma unroll
      for (int off = 1; off < kWave; off *= 2) {
        const std::uint32_t o = __shfl_up(incl, off, kWave);
        if (lane >= off)
          incl += o;
      }
      const std::uint32_t want = s_need;
      const auto reach = static_cast<std::uint32_t>(__ballot(incl >= want));
      if (reach != 0u && lane == __ffs(reach) - 1) {
        std::uint32_t acc = incl - sum;
        int b = 248 - 8 * lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (acc + v[i] >= want) {
            b = 255 - 8 * lane - i;
            break;
          }
          acc += v[i];
        }
        s_need = want - acc;
        s_prefix = prefix | (static_cast<std::uint32_t>(b) << shift);
      }
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  const std::uint32_t thr = s_prefix, need = s_need;
  std::uint32_t gt = 0u, eq = 0u;
#pragma unroll
  for (int j = 0; j < kTopKPer; ++j)
    if (i0 + j < n) {
      gt += key[j] > thr ? 1u : 0u;
      eq += key[j] == thr ? 1u : 0u;
    }
  std::uint32_t total;
  const std::uint32_t pre = BlockScan(gt | (eq << 16), wsum, total);
  std::uint32_t eq_rank = pre >> 16;
  std::uint32_t pos = (pre & 0xffffu) + min(eq_rank, need);
#pragma unroll
  for (int j = 0; j < kTopKPer; ++j)
    if (i0 + j < n) {
      if (key[j] > thr) {
        out[pos++] = i0 + j;
      } else if (key[j] == thr) {
        if (eq_rank < need)
          out[pos++] = i0 + j;
        ++eq_rank;
      }
    }
  if (threadIdx.x == 0)
    count[t] = kTopKKeys;
}

__global__ __launch_bounds__(kTopKThreads) void TopKSmallKernel(
    const float* __restrict__ score, int ld, int pos0,
    std::int32_t* __restrict__ sel, std::int32_t* __restrict__ count) {
  __shared__ TopKLds lds;
  TopKSmallRow<kTopKThreads>(lds, blockIdx.x, score, ld, pos0, sel, count);
}

/// TopKSmallKernel over lanes: block b is row b - first[l] of lane l.
__global__ __launch_bounds__(kTopKThreads) void TopKSmallLanesKernel(
    TopKLanes lanes, std::int32_t* __restrict__ sel,
    std::int32_t* __restrict__ count) {
  __shared__ TopKLds lds;
  const int b = blockIdx.x;
  int l = 0, first = 0;
  while (b >= first + lanes.lane[l].rows) {
    first += lanes.lane[l].rows;
    ++l;
  }
  const TopKLane& L = lanes.lane[l];
  TopKSmallRow<kTopKThreads>(lds, b - first, L.score, L.ld, L.pos0,
                             sel + static_cast<std::size_t>(L.row0) * kTopKKeys,
                             count + L.row0);
}

// ---- argmax ----------------------------------------------------------------

/// ArgmaxKernel without the probability, for rows of 262,144 values: 128
/// blocks a row, each thread with its 8 values in flight at once; the row's
/// last block combines the 128 parts in parallel. (value, index) pairs are
/// totally ordered (larger value, then lower index; NaN never wins), so the
/// result does not depend on the combining order.
constexpr int kArgN = 262144, kArgBlocks = 128, kArgRows = 16;
constexpr int kArgSpan = kArgN / kArgBlocks;  // 2,048
__device__ float g_argf_value[kArgRows][kArgBlocks];
__device__ int g_argf_index[kArgRows][kArgBlocks];
__device__ unsigned g_argf_done[kArgRows];

__device__ inline void ArgPick(float& bv, int& bi, float ov, int oi) {
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}

__device__ inline void ArgWave(float& bv, int& bi) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ArgPick(bv, bi, __shfl_xor(bv, o, kWave), __shfl_xor(bi, o, kWave));
}

__global__ __launch_bounds__(256) void ArgmaxFastKernel(
    const float* __restrict__ x, int ld, std::int32_t* __restrict__ out,
    float* __restrict__ value) {
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ bool last;
  const int row = blockIdx.y, part = blockIdx.x;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int i0 = part * kArgSpan + 4 * threadIdx.x;
  const float4* r = reinterpret_cast<const float4*>(
      x + static_cast<std::size_t>(row) * ld + i0);
  const float4 a = r[0], b = r[256];
  float bv = -INFINITY;
  int bi = 0x7FFFFFFF;
  ArgPick(bv, bi, a.x, i0);
  ArgPick(bv, bi, a.y, i0 + 1);
  ArgPick(bv, bi, a.z, i0 + 2);
  ArgPick(bv, bi, a.w, i0 + 3);
  ArgPick(bv, bi, b.x, i0 + 1024);
  ArgPick(bv, bi, b.y, i0 + 1025);
  ArgPick(bv, bi, b.z, i0 + 1026);
  ArgPick(bv, bi, b.w, i0 + 1027);
  ArgWave(bv, bi);
  if (lane == 0) {
    sv[wave] = bv;
    si[wave] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      ArgPick(bv, bi, sv[w], si[w]);
    g_argf_value[row][part] = bv;
    g_argf_index[row][part] = bi;
    last = Signal(&g_argf_done[row]) == kArgBlocks - 1;
  }
  __syncthreads();
  if (!last)
    return;
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  bv = -INFINITY;
  bi = 0x7FFFFFFF;
  if (threadIdx.x < kArgBlocks) {
    bv = __hip_atomic_load(&g_argf_value[row][threadIdx.x], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
    bi = __hip_atomic_load(&g_argf_index[row][threadIdx.x], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
  ArgWave(bv, bi);
  __syncthreads();
  if (lane == 0) {
    sv[wave] = bv;
    si[wave] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      ArgPick(bv, bi, sv[w], si[w]);
    out[row] = bi == 0x7FFFFFFF ? 0 : bi;
    // The winner's value is x[bi] itself (only NaNs: x[0]).
    if (value != nullptr)
      value[row] =
          bi == 0x7FFFFFFF ? x[static_cast<std::size_t>(row) * ld] : bv;
    g_argf_done[row] = 0;
  }
}

// ---- attention -------------------------------------------------------------

constexpr int kHeads = 16, kHeadDim = 256;
constexpr int kSplits = 32;     // Attention's fixed split count
constexpr int kSplitKeys = 64;  // keys of a split at <= 2,048 keys
constexpr int kTile = 16;       // the online softmax's tile
constexpr int kTiles = kSplitKeys / kTile;
constexpr int kStride = kHeadDim + 2;  // m, l, acc[256]
constexpr int kMaxRows = 16;

/// Split and combine counters a token: every launch leaves them at zero, unless
/// a wait gave up (ResetAttentionCounters).
__device__ unsigned g_attn_sync[kMaxRows][2];

constexpr int kAttnThreads = 512;
constexpr int kKeyGroups = kAttnThreads / 256;  // waves 8 g ... 8 g + 7
constexpr int kWaveKeys = kSplitKeys / kKeyGroups;
constexpr int kKeyPasses = kSplitKeys * 32 / kAttnThreads;
constexpr int kHeadsPerThread = kHeads * kHeadDim / kAttnThreads;
constexpr int kPvHeads = kHeadsPerThread / 2;  // with two dims a thread
constexpr int kCombineBlocks = kHeads / (kAttnThreads / kHeadDim);

/// The keys row t attends to, in order: its selection, or every position up
/// to its own. A tree's row 3 stands after row tree_mode - 1, so its own key
/// follows that row's: the skipped rows' keys are left out, not masked, and
/// every key falls in the split, tile and lane it has in one-token decoding.
struct RowKeys {
  const std::int32_t* ids;
  int n;     // keys
  int own;   // the row's position in its sequence
  int slot;  // its key's cache slot
  __device__ int operator[](int j) const {
    return ids != nullptr ? ids[j] : j < own ? j : slot;
  }
};

__device__ __forceinline__ RowKeys
KeysOf(int t, int pos0, const std::int32_t* __restrict__ sel,
       const std::int32_t* __restrict__ count, int sel_ld, int tree_mode) {
  const bool alternate = tree_mode != 0 && t == 3;
  const int own = pos0 + (alternate ? tree_mode : t);
  // The indexer scores the skipped rows -inf; they are selected only when
  // the row has no more keys than a selection holds, and then it takes all.
  if (sel == nullptr || (alternate && own < kSplits * kSplitKeys))
    return {nullptr, own + 1, own, pos0 + t};
  return {sel + static_cast<std::size_t>(t) * sel_ld, count[t], own, pos0 + t};
}

/// Split `sp` of token t's keys, computed by 512 threads:
/// the split's ids, then all its keys and values load at once (keys to LDS;
/// values to registers, then over the keys in LDS once the dots are done);
/// wave w takes the dots of heads 2 (w % 8), 2 (w % 8) + 1 with keys
/// 32 (w / 8) ... + 31, each one in-order chain and WaveSum.
/// The four 16-key tiles then run the online softmax: its tile
/// maxima, running maximum, corrections and exponentials (each the same expf
/// of the same operands, computed in parallel), its in-order tile sums, and
/// each output's value sum in key order (thread (g, d2) takes heads
/// 4 g ... 4 g + 3 of dims 2 d2, 2 d2 + 1).
struct AttnLds {
  __attribute__((aligned(16))) __half ks[kSplitKeys][kHeadDim + 8];
  __attribute__((aligned(16))) float scores[kHeads][kSplitKeys + 4];
  int key_s[kSplitKeys];
  float tmax[kTiles][kHeads];
  float m_run[kTiles][kHeads];
  float corr_s[kTiles][kHeads];
  float m_s[kHeads];
  float l_s[kHeads];
};

template<bool kFull>
__device__ __forceinline__ void SplitBlock(AttnLds& L, int sp, int t, int cnt,
                                           int j_begin,
                                           const float* __restrict__ q, int ldq,
                                           const __half* __restrict__ kc,
                                           const __half* __restrict__ vc,
                                           const RowKeys& keys, int rows,
                                           float* __restrict__ part) {
  auto& ks = L.ks;
  auto& scores = L.scores;
  auto& key_s = L.key_s;
  auto& tmax = L.tmax;
  auto& m_run = L.m_run;
  auto& corr_s = L.corr_s;
  auto& m_s = L.m_s;
  auto& l_s = L.l_s;

  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int tiles = kFull ? kTiles : (cnt + kTile - 1) / kTile;
  if (tid < kSplitKeys) {
    const int j = j_begin + (kFull ? tid : min(tid, cnt - 1));
    key_s[tid] = keys[j];
  }
  const int hp = wave % 8, kg = wave / 8;
  const float* qr = q + static_cast<std::size_t>(t) * ldq;
  float qv[2][8];
#pragma unroll
  for (int hi = 0; hi < 2; ++hi) {
    const float* qh = qr + (2 * hp + hi) * kHeadDim + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      qv[hi][i] = qh[i];
  }
  __syncthreads();
  const int row_k = tid / 32, col_d = (tid % 32) * 8;
  // 32-bit byte offsets from the caches' (uniform) bases.
  const auto at = [](const __half* base, int key, int col) {
    const std::uint32_t off = (static_cast<std::uint32_t>(key) * kHeadDim +
                               static_cast<std::uint32_t>(col)) *
                              static_cast<std::uint32_t>(sizeof(__half));
    return reinterpret_cast<const __half*>(reinterpret_cast<const char*>(base) +
                                           off);
  };
  uint4 kreg[kKeyPasses];
#pragma unroll
  for (int r = 0; r < kKeyPasses; ++r)
    kreg[r] = *reinterpret_cast<const uint4*>(
        at(kc, key_s[row_k + r * (kAttnThreads / 32)], col_d));
  // Values the same way: to LDS (over the keys) once the dots are done.
  uint4 vreg[kKeyPasses];
#pragma unroll
  for (int r = 0; r < kKeyPasses; ++r)
    vreg[r] = *reinterpret_cast<const uint4*>(
        at(vc, key_s[row_k + r * (kAttnThreads / 32)], col_d));
#pragma unroll
  for (int r = 0; r < kKeyPasses; ++r)
    *reinterpret_cast<uint4*>(&ks[row_k + r * (kAttnThreads / 32)][col_d]) =
        kreg[r];
  __syncthreads();

#pragma unroll 8
  for (int i = 0; i < kWaveKeys; ++i) {
    const int u = kg * kWaveKeys + i;
    const uint4 kv = *reinterpret_cast<const uint4*>(&ks[u][lane * 8]);
    const __half* kh = reinterpret_cast<const __half*>(&kv);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float kf = __half2float(kh[e]);
      d0 = fmaf(qv[0][e], kf, d0);
      d1 = fmaf(qv[1][e], kf, d1);
    }
    d0 = WaveSum(d0);
    d1 = WaveSum(d1);
    if (lane == 0) {
      scores[2 * hp][u] = d0 * (1.0f / 16.0f);
      scores[2 * hp + 1][u] = d1 * (1.0f / 16.0f);
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kKeyPasses; ++r)
    *reinterpret_cast<uint4*>(&ks[row_k + r * (kAttnThreads / 32)][col_d]) =
        vreg[r];
  // Tile maxima (fmaxf: the order does not matter).
  if (tid < kHeads * kTiles) {
    const int h = tid / kTiles, tt = tid % kTiles;
    const int u_count = kFull ? kTile : min(kTile, cnt - tt * kTile);
    float mt = -INFINITY;
    for (int u = 0; u < u_count; ++u)
      mt = fmaxf(mt, scores[h][tt * kTile + u]);
    tmax[tt][h] = mt;
  }
  __syncthreads();
  if (tid < kHeads) {
    float m_old = -INFINITY;
    for (int tt = 0; tt < tiles; ++tt) {
      const float m_new = fmaxf(m_old, tmax[tt][tid]);
      corr_s[tt][tid] = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
      m_run[tt][tid] = m_new;
      m_old = m_new;
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = tid; e < kHeads * kSplitKeys; e += kAttnThreads) {
    const int h = e / kSplitKeys, u = e % kSplitKeys;
    if (kFull || u < cnt)
      scores[h][u] = expf(scores[h][u] - m_run[u / kTile][h]);
  }
  __syncthreads();
  if (tid < kHeads) {
    float l = 0.0f;
    for (int tt = 0; tt < tiles; ++tt) {
      const int u_count = kFull ? kTile : min(kTile, cnt - tt * kTile);
      float ls = 0.0f;
      for (int u = 0; u < u_count; ++u)
        ls += scores[tid][tt * kTile + u];
      l = l * corr_s[tt][tid] + ls;
    }
    m_s[tid] = m_run[tiles - 1][tid];
    l_s[tid] = l;
  }

  // Thread (head group hg, dim pair d2): heads 4 hg ... 4 hg + 3 of dims
  // 2 d2, 2 d2 + 1, each a sum over the keys in order.
  const int d2 = tid % (kHeadDim / 2), hg = tid / (kHeadDim / 2);
  float acc[kPvHeads][2] = {};
#pragma unroll
  for (int tt = 0; tt < kTiles; ++tt) {
    if (!kFull && tt >= tiles)
      continue;
#pragma unroll
    for (int i = 0; i < kPvHeads; ++i) {
      const float c = corr_s[tt][hg * kPvHeads + i];
      acc[i][0] *= c;
      acc[i][1] *= c;
    }
#pragma unroll 4
    for (int uu = 0; uu < kTile; ++uu) {
      const int u = tt * kTile + uu;
      if (!kFull && u >= cnt)
        continue;
      const __half2 vv = *reinterpret_cast<const __half2*>(&ks[u][2 * d2]);
      const float v0 = __half2float(vv.x), v1 = __half2float(vv.y);
#pragma unroll
      for (int i = 0; i < kPvHeads; ++i) {
        const float p = scores[hg * kPvHeads + i][u];
        acc[i][0] = fmaf(p, v0, acc[i][0]);
        acc[i][1] = fmaf(p, v1, acc[i][1]);
      }
    }
  }
  __syncthreads();

  float* out_base =
      part + (static_cast<std::size_t>(sp) * rows + t) * kHeads * kStride;
  if (tid < kHeads) {
    out_base[tid * kStride] = m_s[tid];
    out_base[tid * kStride + 1] = l_s[tid];
  }
#pragma unroll
  for (int i = 0; i < kPvHeads; ++i) {
    float* o = out_base + (hg * kPvHeads + i) * kStride + 2 + 2 * d2;
    o[0] = acc[i][0];
    o[1] = acc[i][1];
  }
}

/// The splits of token t combined for heads 2 c, 2 c + 1
/// (thread (head, dim)).
__device__ __forceinline__ void CombineBlock(int c, int t,
                                             const float* __restrict__ part,
                                             int rows, float* __restrict__ out,
                                             int ldo) {
  constexpr int kBlockHeads = kAttnThreads / kHeadDim;
  __shared__ float ms[kBlockHeads][32];
  __shared__ float ls[kBlockHeads][32];
  __shared__ float ws[kBlockHeads][32];
  const int hh = threadIdx.x / kHeadDim, dd = threadIdx.x % kHeadDim;
  const int h = c * kBlockHeads + hh;
  if (dd < kSplits) {
    const float* p =
        part + (static_cast<std::size_t>(dd) * rows + t) * kHeads * kStride +
        h * kStride;
    ms[hh][dd] = p[0];
    ls[hh][dd] = p[1];
  }
  __syncthreads();
  if (dd == 0) {
    float mm = -INFINITY;
    for (int s = 0; s < kSplits; ++s)
      mm = fmaxf(mm, ms[hh][s]);
    float tot = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
      const float w = (mm == -INFINITY || ms[hh][s] == -INFINITY)
                          ? 0.0f
                          : expf(ms[hh][s] - mm);
      ws[hh][s] = w;
      tot += ls[hh][s] * w;
    }
    ms[hh][0] = tot > 0.0f ? 1.0f / tot : 0.0f;
  }
  __syncthreads();
  float acc = 0.0f;
  for (int s = 0; s < kSplits; ++s) {
    const float w = ws[hh][s];
    if (w == 0.0f)
      continue;
    const float* p =
        part + (static_cast<std::size_t>(s) * rows + t) * kHeads * kStride +
        h * kStride;
    acc = fmaf(p[2 + dd], w, acc);
  }
  out[static_cast<std::size_t>(t) * ldo + h * kHeadDim + dd] = acc * ms[hh][0];
}

/// Block b of token t (32 splits + 8 combine blocks): blocks below 32 are its
/// splits, the rest its combine blocks, which wait for the token's 32 splits
/// (lower block indices, dispatched first). The last combine block of a
/// token resets its counters.
__device__ __forceinline__ void AttnBlock(
    AttnLds& lds, int b, int t, const float* __restrict__ q, int ldq,
    const __half* __restrict__ kc, const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, int rows,
    float* __restrict__ part, float* __restrict__ out, int ldo, int tree_mode,
    unsigned* sync, WaitBound waits) {
  if (b < kSplits) {
    const RowKeys keys = KeysOf(t, pos0, sel, count, sel_ld, tree_mode);
    const int n = keys.n;
    const int chunk = max(64, (n + kSplits - 1) / kSplits);  // 64 here
    const int j_begin = b * chunk;
    const int cnt = min(n, j_begin + chunk) - j_begin;
    if (cnt <= 0) {
      float* out_base =
          part + (static_cast<std::size_t>(b) * rows + t) * kHeads * kStride;
      if (threadIdx.x < kHeads) {
        out_base[threadIdx.x * kStride] = -INFINITY;
        out_base[threadIdx.x * kStride + 1] = 0.0f;
      }
      const int d = threadIdx.x % kHeadDim, hg = threadIdx.x / kHeadDim;
#pragma unroll
      for (int i = 0; i < kHeadsPerThread; ++i)
        out_base[(hg * kHeadsPerThread + i) * kStride + 2 + d] = 0.0f;
    } else if (cnt == kSplitKeys) {
      SplitBlock<true>(lds, b, t, cnt, j_begin, q, ldq, kc, vc, keys, rows,
                       part);
    } else {
      SplitBlock<false>(lds, b, t, cnt, j_begin, q, ldq, kc, vc, keys, rows,
                        part);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
      (void)Signal(&sync[0]);
    return;
  }
  if (threadIdx.x == 0)
    WaitAtLeast<1>(&sync[0], kSplits, waits);
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  CombineBlock(b - kSplits, t, part, rows, out, ldo);
  __syncthreads();
  if (threadIdx.x == 0 && Signal(&sync[1]) == kCombineBlocks - 1) {
    sync[0] = 0;
    sync[1] = 0;
  }
}

__global__ __launch_bounds__(kAttnThreads) void AttentionSplitCombineKernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, int rows,
    float* __restrict__ part, float* __restrict__ out, int ldo, int tree_mode,
    WaitBound waits) {
  __shared__ AttnLds lds;
  // Every token's splits first, then the combine blocks (each waiting only
  // on its token's splits, all at lower block indices), so no combine block
  // holds a slot a split still needs.
  const int b = blockIdx.x, nsplit = kSplits * rows;
  const int t = b < nsplit ? b / kSplits : (b - nsplit) / kCombineBlocks;
  const int ab =
      b < nsplit ? b % kSplits : kSplits + (b - nsplit) % kCombineBlocks;
  AttnBlock(lds, ab, t, q, ldq, kc, vc, pos0, sel, count, sel_ld, rows, part,
            out, ldo, tree_mode, g_attn_sync[t], waits);
}

/// AttentionSplitCombineKernel over lanes: blocks [0, 32 rows) are the
/// splits of batch row b / 32, the rest the combine blocks of row
/// (b - 32 rows) / 8; each runs AttnBlock for its lane's operands, with the
/// lane's rows and its own part region, as the lane's launch does.
__global__ __launch_bounds__(kAttnThreads) void AttentionLanesKernel(
    const float* __restrict__ q, int ldq, AttnLanes lanes,
    const std::int32_t* __restrict__ sel,
    const std::int32_t* __restrict__ count, int sel_ld, int rows,
    float* __restrict__ part, float* __restrict__ out, int ldo,
    WaitBound waits) {
  __shared__ AttnLds lds;
  const int b = blockIdx.x, nsplit = kSplits * rows;
  const int t = b < nsplit ? b / kSplits : (b - nsplit) / kCombineBlocks;
  const int ab =
      b < nsplit ? b % kSplits : kSplits + (b - nsplit) % kCombineBlocks;
  int l = 0;
  while (l + 1 < lanes.n && lanes.lane[l + 1].row0 <= t)
    ++l;
  const AttnLane& L = lanes.lane[l];
  const std::size_t r0 = static_cast<std::size_t>(L.row0);
  AttnBlock(lds, ab, t - L.row0, q + r0 * ldq, ldq, L.k_cache, L.v_cache,
            L.pos0, L.sparse ? sel + r0 * sel_ld : nullptr,
            L.sparse ? count + r0 : nullptr, sel_ld, L.rows,
            part + r0 * kSplits * kHeads * kStride, out + r0 * ldo, ldo, 0,
            g_attn_sync[t], waits);
}

__global__ void ResetAttentionCountersKernel() {
  for (auto& token : g_attn_sync)
    for (unsigned& word : token)
      word = 0;
}

}  // namespace

void MqaProjEpilogueLanes(hipStream_t s, const float* proj, int ld_proj,
                          int k_off, int v_off, int idx_off,
                          const MqaCacheLanes& lanes, int rows,
                          const float* k_norm, const float* k_norm_b,
                          const float* xa, int ldxa, const float* q_norm,
                          const float* q_norm_b, float* xq, float eps) {
  if (rows <= 0)
    return;
  MqaProjEpilogueLanesKernel<<<dim3(xq != nullptr ? 4 : 3, rows), 256, 0, s>>>(
      proj, ld_proj, k_off, v_off, idx_off, lanes, k_norm, k_norm_b, xa, ldxa,
      q_norm, q_norm_b, xq, eps);
}

unsigned TopKSmallLanes(hipStream_t s, const TopKLanes& lanes, int k,
                        std::int32_t* sel, std::int32_t* count) {
  TopKLanes in;
  unsigned done = 0;
  int rows = 0;
  for (int l = 0; l < lanes.n; ++l) {
    const TopKLane& L = lanes.lane[l];
    if (L.rows <= 0 || k != kTopKKeys || L.pos0 + L.rows > kTopKSmall)
      continue;
    in.lane[in.n++] = L;
    done |= 1u << l;
    rows += L.rows;
  }
  if (rows > 0)
    TopKSmallLanesKernel<<<rows, kTopKThreads, 0, s>>>(in, sel, count);
  return done;
}

bool AttentionSplitCombineLanes(hipStream_t s, const float* q, int ldq,
                                const AttnLanes& lanes, const std::int32_t* sel,
                                const std::int32_t* count, int sel_ld,
                                float* out, int ldo, float* part,
                                const WaitBound& waits) {
  if (lanes.n < 1 || lanes.n > kAttnMaxLanes || part == nullptr ||
      waits.gave_up == nullptr)
    return false;
  int rows = 0;
  for (int l = 0; l < lanes.n; ++l) {
    const AttnLane& L = lanes.lane[l];
    if (L.row0 != rows || L.rows < 1 ||
        (!L.sparse && L.pos0 + L.rows > kSplits * kSplitKeys))
      return false;
    rows += L.rows;
  }
  if (rows > kMaxRows)
    return false;
  AttentionLanesKernel<<<(kSplits + kCombineBlocks) * rows, kAttnThreads, 0,
                         s>>>(q, ldq, lanes, sel, count, sel_ld, rows, part,
                              out, ldo, waits);
  return true;
}

bool RmsNormRows(hipStream_t s, const float* x, int ldx, const float* w,
                 float* out, int ldo, int dim, int rows, float eps,
                 bool out_f16) {
  if (dim != kRowDim)
    return false;
  if (rows > 0)
    RmsNormRowKernel<<<rows, 256, 0, s>>>(x, ldx, w, out, ldo, eps,
                                          out_f16 ? 1 : 0);
  return true;
}

bool EmbedRows(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
               int ldq, const std::int32_t* ids, int rows, float* streams,
               int copies) {
  if (k != kRowDim)
    return false;
  if (rows > 0)
    EmbedRowKernel<<<rows, 256, 0, s>>>(qs, d, ldq, ids, streams, copies);
  return true;
}

bool EmbedRowsQ6(hipStream_t s, const std::uint8_t* ql, const std::uint8_t* qh,
                 const std::int8_t* scales, const __half* d, int k, int ld_ql,
                 const std::int32_t* ids, int rows, float* streams,
                 int copies) {
  if (k != kRowDim)
    return false;
  if (rows > 0)
    EmbedRowQ6Kernel<<<rows, 256, 0, s>>>(ql, qh, scales, d, ld_ql, ids,
                                          streams, copies);
  return true;
}

void MtpInput(hipStream_t s, const std::int8_t* qs, const __half* d, int k,
              int ldq, const std::int32_t* ids, int rows, float* emb,
              const float* h, const float* enorm, const float* hnorm,
              float* hid, int ld_hid, float eps, const MtpIds& args) {
  if (rows <= 0)
    return;
  if (k != kMtpDim)
    throw std::invalid_argument("nemochonk: MTP input width");
  if (ids == nullptr && rows > MtpIds::kMax)
    throw std::invalid_argument("nemochonk: MTP input ids");
  MtpInputKernel<<<dim3(2, rows), 256, 0, s>>>(qs, d, ldq, ids, emb, h, enorm,
                                               hnorm, hid, ld_hid, eps, args);
}

void MtpInputQ6(hipStream_t s, const std::uint8_t* ql, const std::uint8_t* qh,
                const std::int8_t* scales, const __half* d, int k, int ld_ql,
                const std::int32_t* ids, int rows, float* emb, const float* h,
                const float* enorm, const float* hnorm, float* hid, int ld_hid,
                float eps, const MtpIds& args) {
  if (rows <= 0)
    return;
  if (k != kMtpDim)
    throw std::invalid_argument("nemochonk: MTP input width");
  if (ids == nullptr && rows > MtpIds::kMax)
    throw std::invalid_argument("nemochonk: MTP input ids");
  MtpInputQ6Kernel<<<dim3(2, rows), 256, 0, s>>>(
      ql, qh, scales, d, ld_ql, ids, emb, h, enorm, hnorm, hid, ld_hid, eps,
      args);
}

void MtpResidualNorm(hipStream_t s, const float* mx, const float* upd,
                     float* res, int ld, int rows, const float* w0, float* out0,
                     const float* w1, float* out1, int ldo, float eps) {
  if (rows > 0)
    MtpResidualNormKernel<<<dim3(w1 != nullptr ? 2 : 1, rows), 256, 0, s>>>(
        mx, upd, res, ld, w0, out0, w1, out1, ldo, eps);
}

void MtpOutput(hipStream_t s, float* res, const float* upd, int ld, int rows,
               const float* w, float* out, float eps, bool every_row,
               const float* upd_add) {
  if (rows > 0)
    MtpOutputKernel<<<rows, 256, 0, s>>>(res, upd, ld, w, out, eps, every_row,
                                         upd_add);
}

bool ArgmaxFast(hipStream_t s, const float* x, int ld, int n, int rows,
                std::int32_t* out, float* value) {
  if (n != kArgN || rows < 1 || rows > kArgRows || ld % 4 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0)
    return false;
  ArgmaxFastKernel<<<dim3(kArgBlocks, rows), 256, 0, s>>>(x, ld, out, value);
  return true;
}

bool TopKSmall(hipStream_t s, const float* score, int ld, int pos0, int rows,
               int k, std::int32_t* sel, std::int32_t* count) {
  if (rows <= 0 || k != kTopKKeys || pos0 + rows > kTopKSmall)
    return false;
  TopKSmallKernel<<<rows, kTopKThreads, 0, s>>>(score, ld, pos0, sel, count);
  return true;
}

void MqaProjEpilogue(hipStream_t s, const float* proj, int ld_proj, int k_off,
                     int v_off, int idx_off, __half* k_cache, __half* v_cache,
                     __half* idx_cache, int pos0, int rows, const float* k_norm,
                     const float* k_norm_b, const float* xa, int ldxa,
                     const float* q_norm, const float* q_norm_b, float* xq,
                     float eps) {
  if (rows <= 0)
    return;
  MqaProjEpilogueKernel<<<dim3(xq != nullptr ? 4 : 3, rows), 256, 0, s>>>(
      proj, ld_proj, k_off, v_off, idx_off, k_cache, v_cache, idx_cache, pos0,
      k_norm, k_norm_b, xa, ldxa, q_norm, q_norm_b, xq, eps);
}

bool AttentionSplitCombine(hipStream_t s, const float* q, int ldq,
                           const __half* k_cache, const __half* v_cache,
                           int pos0, int rows, const std::int32_t* sel,
                           const std::int32_t* count, int sel_ld, float* out,
                           int ldo, float* part, int tree_mode,
                           const WaitBound& waits) {
  // A split holds at most 64 keys when the token has at most 2,048: every
  // sparse selection, and dense rows up to position 2,047.
  if (rows <= 0 || rows > kMaxRows || part == nullptr ||
      waits.gave_up == nullptr)
    return false;
  if (sel == nullptr && pos0 + rows > kSplits * kSplitKeys)
    return false;
  AttentionSplitCombineKernel<<<(kSplits + kCombineBlocks) * rows, kAttnThreads,
                                0, s>>>(q, ldq, k_cache, v_cache, pos0, sel,
                                        count, sel_ld, rows, part, out, ldo,
                                        tree_mode, waits);
  return true;
}

void ResetAttentionCounters(hipStream_t s) {
  ResetAttentionCountersKernel<<<1, 1, 0, s>>>();
}

}  // namespace gufo::models::nemochonk::hipk
