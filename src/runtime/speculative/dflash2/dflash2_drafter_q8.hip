// Q8_0 kernels of the DFlash2 drafter: the int8 WMMA GEMVs of its Q8_0
// matrices and of the target's LM head.
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/runtime/speculative/dflash2/dflash2_drafter_q8.hpp"

namespace gufo::speculative::dflash2::q8 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2 q8 ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
// ---- codebook rows ----------------------------------------------------------
// Rows of Q8_0, Q4_K and Q6_K matrices dequantised to F32, item by item (IE
// consecutive values, IPB items per block of BB bytes), as llama.cpp's
// ggml-quants.c dequantises them (MIT).
__device__ __forceinline__ float f16_to_f32(uint16_t u) {
  __half_raw r;
  r.x = u;
  return __half2float(__half(r));
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}
// get_scale_min_k4 of ggml-quants.c.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q,
                                             uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}
template<int T>
struct Q;
template<>
struct Q<8> {  // Q8_0
  static constexpr int IE = 32, IPB = 1, BB = 34;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    const float d = f16_to_f32(ld16(b));
    for (int i = 0; i < 32; ++i)
      w[i] = d * static_cast<float>(static_cast<int8_t>(b[2 + i]));
  }
};
template<>
struct Q<12> {  // Q4_K
  static constexpr int IE = 32, IPB = 8, BB = 144;
  __device__ static void deq(const uint8_t* b, int s, float* w) {
    const float d = f16_to_f32(ld16(b));
    const float dmin = f16_to_f32(ld16(b + 2));
    uint8_t sc, m;
    scale_min_k4(s, b + 4, &sc, &m);
    const uint8_t* qs = b + 16 + 32 * (s / 2);
    const float d1 = d * sc, m1 = dmin * m;
    for (int l = 0; l < 32; ++l)
      w[l] =
          d1 * static_cast<float>((s & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
  }
};
template<>
struct Q<14> {  // Q6_K
  static constexpr int IE = 32, IPB = 8, BB = 210;
  __device__ static void deq(const uint8_t* b, int s, float* w) {
    const int half = s / 4, qd = s % 4;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + 128 + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half;
    const float d = f16_to_f32(ld16(b + 208));
    for (int l = 0; l < 32; ++l) {
      const int lo =
          qd < 2 ? (ql[(qd & 1) * 32 + l] & 0xF) : (ql[(qd & 1) * 32 + l] >> 4);
      const int hi = (qh[l] >> (2 * qd)) & 3;
      const int q = (lo | (hi << 4)) - 32;
      w[l] =
          d * static_cast<float>(sc[l / 16 + 2 * qd]) * static_cast<float>(q);
    }
  }
};
template<int T>
__global__ void embed_k(const uint8_t* __restrict__ W, size_t row_bytes, int K,
                        const int* __restrict__ ids, float* __restrict__ out,
                        int ldo) {
  const int t = blockIdx.x, lane = threadIdx.x;
  constexpr int IE = Q<T>::IE, IPB = Q<T>::IPB, BB = Q<T>::BB;
  const uint8_t* wr = W + static_cast<size_t>(ids[t]) * row_bytes;
  for (int it = lane; it < K / IE; it += blockDim.x) {
    float w[IE];
    Q<T>::deq(wr + static_cast<size_t>(it / IPB) * BB, it % IPB, w);
    for (int j = 0; j < IE; ++j)
      out[static_cast<size_t>(t) * ldo + it * IE + j] = w[j];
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

#if defined(__GFX12__)
typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v2i half_i8_q8(v4i v, int half) {
  return half ? v2i{v[2], v[3]} : v2i{v[0], v[1]};
}
__device__ __forceinline__ v8i wmma_i8_q8(v4i a, v4i b, v8i c, int half) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
      true, half_i8_q8(a, half), true, half_i8_q8(b, half), c, false);
}
__device__ __forceinline__ int wmma_row_q8(int i, int half) {
  return half * 8 + i;
}
#else
__device__ __forceinline__ v8i wmma_i8_q8(v4i a, v4i b, v8i c, int) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ int wmma_row_q8(int i, int half) {
  return 2 * i + half;
}
#endif

// Int8 WMMA Q8_0 GEMM: 16 output rows per block, NW waves split K/32 in
// lockstep, reading each weight block once across all NTILES x 16 token rows.
// q8_rescore repeats its per-wave FMA chains and wave-order sum for NW = 4.
template<int NW, int NTILES, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_wmma(Gemv8Set set, int K, const v4i* __restrict__ qa,
                const float* __restrict__ qs, int nrows) {
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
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

  float acc[NTILES][kEffI];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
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
        v8i c = wmma_i8_q8(a0[u][t], w0[u], z, half);
        c = wmma_i8_q8(a1[u][t], w1[u], c, half);
#pragma unroll
        for (int i = 0; i < kEffI; ++i) {
          const float s_row = __shfl(sa[u][t], wmma_row_q8(i, half), 16);
          acc[t][i] += (dw[u] * s_row) * (float)c[i];
        }
      }
    }
  }

  constexpr int RPT = kEffI * 2;
  __shared__ float red[NW][RPT][16];
  for (int t = 0; t < NTILES; ++t) {
    if (t > 0)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
      red[wave][wmma_row_q8(i, half)][c16] = acc[t][i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < kEffI; ++i) {
        const int tr = wmma_row_q8(i, half);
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

void Gemv8NQ(hipStream_t s, int n, const void* const* w, const int* m, int k,
             float* const* y, int nrows, const void* qa, const float* qs) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("dflash2 q8: gemv8 shape");
  Gemv8Set set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("dflash2 q8: gemv8 shape");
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
    throw std::runtime_error("dflash2 q8: gemv8 shape");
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

void EmbedRows(hipStream_t s, int type, const void* w, int k, const int* ids,
               int t_count, float* out, int ldo) {
  if (t_count <= 0)
    return;
  const auto* wb = static_cast<const uint8_t*>(w);
  if (type == 8 && k % 32 == 0)
    embed_k<8><<<t_count, 128, 0, s>>>(wb, k / 32 * 34, k, ids, out, ldo);
  else if (type == 12 && k % 256 == 0)
    embed_k<12><<<t_count, 128, 0, s>>>(wb, k / 256 * 144, k, ids, out, ldo);
  else if (type == 14 && k % 256 == 0)
    embed_k<14><<<t_count, 128, 0, s>>>(wb, k / 256 * 210, k, ids, out, ldo);
  else
    throw std::runtime_error("dflash2 q8: codebook rows type or shape");
  Chk("embed rows");
}

}  // namespace gufo::speculative::dflash2::q8
