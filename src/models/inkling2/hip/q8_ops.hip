// Q8_0 kernels of the Inkling 2 Mini DFlash2 drafter: the int8 WMMA GEMVs of
// its Q8_0 matrices and the target's LM head, and the target's normed token
// embedding of a block's rows (the mask row at load).
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/q8_ops.hpp"

namespace gufo::models::inkling2::q8 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 q8 ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
// Sum over a 256-thread block (red: 8 floats of LDS).
__device__ __forceinline__ float bsum256(float v, float* red) {
  v = wsum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  __syncthreads();
  if (l == 0)
    red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    t += red[i];
  return t;
}

// ---- block embedding + first norm: block per row ---------------------------
__global__ void __launch_bounds__(256)
    k_embed(const uint8_t* __restrict__ emb, const float* __restrict__ tnorm,
            const int* __restrict__ anchor, const float* __restrict__ mask,
            const float* __restrict__ w, float* x, float* h, _Float16* h16,
            float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[9], ss = 0.f;
  if (r == 0) {
    const uint8_t* row = emb + (size_t)(*anchor) * (kEmbd / 32) * 34;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      const int c = threadIdx.x + 256 * t, b = c / 32, i = c % 32;
      const uint8_t* blk = row + (size_t)b * 34;
      const float d = __half2float(*(const __half*)blk);
      v[t] = d * (float)(int8_t)blk[2 + i];
      ss += v[t] * v[t];
    }
    const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
    ss = 0.f;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      const int c = threadIdx.x + 256 * t;
      v[t] = v[t] * inv * tnorm[c];
      ss += v[t] * v[t];
    }
  } else {
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      v[t] = mask[threadIdx.x + 256 * t];
      ss += v[t] * v[t];
    }
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const size_t o = (size_t)r * kEmbd + c;
    x[o] = v[t];
    const float y = v[t] * inv * w[c];
    h[o] = y;
    h16[o] = (_Float16)y;
  }
}

struct Gemv8Set {  // up to three matrices of the same input, one launch
  const uint8_t* w[3];
  float* y[3];
  int m[3];
  int blocks[3];  // row blocks of 32 of each
  int n;
};
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i_a2 __attribute__((ext_vector_type(4), aligned(2)));

// Per-32-element Q8_0 quantization of F16 activations [nrows][K] into
// WMMA-coalesced tiles [ntiles][K/32][2][16] (v4i) and [ntiles][K/32][16]
// (f32).
__global__ void __launch_bounds__(256)
    k_quant_q8(const _Float16* __restrict__ x, int nrows, int K,
               v4i* __restrict__ qa, float* __restrict__ qs) {
  __shared__ __attribute__((aligned(16))) int8_t sb[8][32];
  const int nb = K / 32;
  const int ntiles = (nrows + 15) / 16;
  const int total_warps = ntiles * 16 * nb;
  const int wid = blockIdx.x * 8 + threadIdx.x / 32;
  const int w = threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (wid >= total_warps)
    return;
  const int b = wid % nb;
  const int row = wid / nb;
  const int tile = row / 16;
  const int r = row % 16;
  const size_t qbase = ((size_t)tile * nb + b) * 32 + r;
  const size_t sidx = ((size_t)tile * nb + b) * 16 + r;
  if (row >= nrows) {
    if (l == 0) {
      const v4i z = {0, 0, 0, 0};
      qa[qbase] = z;
      qa[qbase + 16] = z;
      qs[sidx] = 0.f;
    }
    return;
  }
  const float v = (float)x[(size_t)row * K + b * 32 + l];
  float mx = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  const float sc = mx > 0.f ? mx / 127.f : 0.f;
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  sb[w][l] = (int8_t)__float2int_rn(v * inv);
  __builtin_amdgcn_wave_barrier();
  if (l == 0) {
    qa[qbase] = *(const v4i*)&sb[w][0];
    qa[qbase + 16] = *(const v4i*)&sb[w][16];
    qs[sidx] = sc;
  }
}

// Int8 WMMA Q8_0 GEMM: 16 output rows per block, NW waves split K/32 in
// lockstep, reading each weight block once across all NTILES x 16 token rows.
// q8_rescore repeats its per-wave FMA chains and wave-order sum for NW = 4.
template<int NW, int NTILES, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_wmma(Gemv8Set set, int K, const v4i* __restrict__ qa,
                const float* __restrict__ qs, int nrows) {
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int c16 = lane & 15;
  const int half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const uint8_t* __restrict__ W = set.w[mi];
  const int M = set.m[mi];
  float* __restrict__ y = set.y[mi];
  const int r0 = by * 16;
  const int nb = K / 32;
  const size_t rb = (size_t)nb * 34;
  const uint8_t* Wrow = W + (size_t)(r0 + c16) * rb;

  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;

  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  // U blocks per wave in flight: every load of a group is issued before the
  // first product; the products keep the order b = wave, wave + NW, ...
  constexpr int U = NTILES == 1 ? 4 : 2;
  for (int b0 = wave; b0 < nb; b0 += U * NW) {
    float dw[U], sa[U][NTILES];
    v4i w0[U], w1[U], a0[U][NTILES], a1[U][NTILES];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * NW;
      if (b < nb) {
        const uint8_t* pu = Wrow + (size_t)b * 34;
        dw[u] = __half2float(*(const __half*)pu);
        w0[u] = *(const v4i_a2*)(pu + 2);
        w1[u] = *(const v4i_a2*)(pu + 18);
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
          const size_t qbase = ((size_t)t * nb + b) * 32 + c16;
          a0[u][t] = qa[qbase];
          a1[u][t] = qa[qbase + 16];
          sa[u][t] = qs[((size_t)t * nb + b) * 16 + c16];
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (b0 + u * NW >= nb)
        break;
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[u][t], true,
                                                           w0[u], z, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[u][t], true,
                                                       w1[u], c, false);
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) {
          const float s_row = __shfl(sa[u][t], 2 * i + half, 16);
          acc[t][i] += (dw[u] * s_row) * (float)c[i];
        }
      }
    }
  }

  constexpr int RPT = MAX_I * 2;
  __shared__ float red[NW][RPT][16];
  for (int t = 0; t < NTILES; ++t) {
    if (t > 0)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      red[wave][2 * i + half][c16] = acc[t][i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < MAX_I; ++i) {
        const int tr = 2 * i + half;
        const int gr = t * 16 + tr;
        if (gr < nrows && r0 + c16 < M) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w)
            sum += red[w][tr][c16];
          y[(size_t)gr * M + r0 + c16] = sum;
        }
      }
    }
  }
}


}  // namespace

void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, float eps) {
  k_embed<<<kBlock, 256, 0, s>>>(static_cast<const uint8_t*>(token_embd),
                                 tok_norm, anchor, mask, w, x, h, h16, eps);
  Chk("embed");
}
void Gemv8NQ(hipStream_t s, int n, const void* const* w, const int* m, int k,
             float* const* y, int nrows, const void* qa, const float* qs) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("inkling2 q8: gemv8 shape");
  Gemv8Set set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("inkling2 q8: gemv8 shape");
    set.w[i] = static_cast<const uint8_t*>(w[i]);
    set.y[i] = y[i];
    set.m[i] = m[i];
    set.blocks[i] = m[i] / 16;
    blocks += m[i] / 16;
  }
  const v4i* qap = static_cast<const v4i*>(qa);
  constexpr int NW = 4;
  if (nrows <= 8)
    k_gemv_wmma<NW, 1, 4><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 16)
    k_gemv_wmma<NW, 1, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 32)
    k_gemv_wmma<NW, 2, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 48)
    k_gemv_wmma<NW, 3, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else
    k_gemv_wmma<NW, 4, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  Chk("gemv8");
}
void QuantQ8(hipStream_t s, const _Float16* x, int nrows, int k, void* qa,
             float* qs) {
  const int ntiles = (nrows + 15) / 16;
  const int qwarps = ntiles * 16 * (k / 32);
  k_quant_q8<<<(qwarps + 7) / 8, 256, 0, s>>>(x, nrows, k,
                                              static_cast<v4i*>(qa), qs);
  Chk("quant q8");
}
void Gemv8(hipStream_t s, const void* w, int m, int k, const _Float16* x,
           float* y, int nrows, void* qa, float* qs) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("inkling2 q8: gemv8 shape");
  QuantQ8(s, x, nrows, k, qa, qs);
  Gemv8NQ(s, 1, &w, &m, k, &y, nrows, qa, qs);
}
__global__ void __launch_bounds__(256)
    k_to_half(const float* __restrict__ x, std::size_t n, _Float16* y) {
  const std::size_t i = (std::size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    y[i] = (_Float16)x[i];
}
void ToHalf(hipStream_t s, const float* src, std::size_t n, _Float16* dst) {
  k_to_half<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, n, dst);
  Chk("to half");
}

}  // namespace gufo::models::inkling2::q8
