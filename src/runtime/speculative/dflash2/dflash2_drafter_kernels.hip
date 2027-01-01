// Kernels of the DFlash2 drafter. The drafter only proposes tokens: the
// target verifies every one of them exactly, so these kernels are written for
// speed and plain F32 arithmetic, not for a fixed rounding order. The
// shape-dependent ones are templates of a Shape (dflash2_drafter_shape.hpp),
// instantiated at the end of this file.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/runtime/speculative/dflash2/dflash2_drafter_kernels.hpp"

namespace gufo::speculative::dflash2 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2 ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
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

__device__ __forceinline__ void act_q32(const KqOut& q, _Float16 h, int row,
                                        int b, int nb);

// ---- RMS norm: block per row ---------------------------------------------
template<class S>
__global__ void __launch_bounds__(256)
    k_rms(const float* x, const float* w, float* out, _Float16* out16,
          float eps, KqOut q) {
  constexpr int kEmbd = S::E, P = S::RmsPer;
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[P], ss = 0.f;
#pragma unroll
  for (int t = 0; t < P; ++t) {
    v[t] = x[(size_t)r * kEmbd + threadIdx.x + 256 * t];
    ss += v[t] * v[t];
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < P; ++t) {
    const int c = threadIdx.x + 256 * t;
    const float y = v[t] * inv * w[c];
    if (out)
      out[(size_t)r * kEmbd + c] = y;
    if (out16)
      out16[(size_t)r * kEmbd + c] = (_Float16)y;
    if (q.qa)
      act_q32(q, (_Float16)y, r, c / 32, kEmbd / 32);
  }
}

__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}

// ---- dynamic convolution: thread per (row, channel) ------------------------
template<class S>
__global__ void __launch_bounds__(256)
    k_dynconv(const float* x, const float* coef, const float* base, int side,
              float* out, _Float16* out16, int n, KqOut q) {
  constexpr int kEmbd = S::E, kGroups = S::Groups, kConvCoef = S::ConvCoef,
                kBlock = S::B;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * kEmbd)
    return;
  const int t = i / kEmbd, c = i % kEmbd, g = c / 16;
  const float* cf = coef + (size_t)t * kConvCoef + side * 2 * kGroups;
  const float* b = base + (size_t)side * 2 * kEmbd;
  float y = (b[c] + cf[g]) * x[i];
  if (t % kBlock != 0)
    y += (b[kEmbd + c] + cf[kGroups + g]) * x[i - kEmbd];
  if (out)
    out[i] = y;
  if (out16)
    out16[i] = (_Float16)y;
  if (q.qa)  // n * kEmbd % 256 == 0: whole waves of one row's 32-value block
    act_q32(q, (_Float16)y, t, c / 32, kEmbd / 32);
}

// x += DynConv(y, side 1); h = rms_norm(x) * w: block of E / Cpt threads per
// row (Cpt channels each), the arithmetic of k_dynconv and a residual RMS
// norm.
template<class S>
__global__ void __launch_bounds__(S::CanThreads)
    k_conv_add_norm(const float* y, const float* coef, const float* base,
                    float* x, const float* w, float* h, _Float16* h16,
                    float eps, KqOut q) {
  constexpr int kEmbd = S::E, kGroups = S::Groups, kConvCoef = S::ConvCoef,
                kBlock = S::B, kCanThreads = S::CanThreads, C = S::Cpt;
  __shared__ float red[kCanThreads / 32];
  const int r = blockIdx.x;
  const float* cf = coef + (size_t)r * kConvCoef + 2 * kGroups;
  const float* b = base + 2 * kEmbd;
  float v[C], ss = 0.f;
#pragma unroll
  for (int t = 0; t < C; ++t) {
    const int c = threadIdx.x + kCanThreads * t, g = c / 16;
    const size_t o = (size_t)r * kEmbd + c;
    float yc = (b[c] + cf[g]) * y[o];
    if (r % kBlock != 0)
      yc += (b[kEmbd + c] + cf[kGroups + g]) * y[o - kEmbd];
    v[t] = x[o] + yc;
    x[o] = v[t];
    ss += v[t] * v[t];
  }
  ss = wsum(ss);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < kCanThreads / 32; ++i)
    tot += red[i];
  const float inv = rsqrtf(tot / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < C; ++t) {
    const int c = threadIdx.x + kCanThreads * t;
    const size_t o = (size_t)r * kEmbd + c;
    const float hv = v[t] * inv * w[c];
    h[o] = hv;
    if (h16)
      h16[o] = (_Float16)hv;
    if (q.qa)
      act_q32(q, (_Float16)hv, r, c / 32, kEmbd / 32);
  }
}

template<class S>
__global__ void __launch_bounds__(256)
    k_swiglu(const float* g, const float* u, _Float16* o, int n, KqOut q) {
  constexpr int kFf = S::FF;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)  // n % 32 == 0: whole waves leave
    return;
  const float gv = g[i];
  const _Float16 y = (_Float16)(gv * sigm(gv) * u[i]);
  if (o)
    o[i] = y;
  if (q.qa)
    act_q32(q, y, i / kFf, (i % kFf) / 32, kFf / 32);
}

// Embed: block per row (B per session). Row 0 is the anchor's embedding
// (normed by tnorm when it is set), the others the mask row.
template<class S>
__global__ void __launch_bounds__(256)
    k_embed(const uint8_t* __restrict__ emb, const float* __restrict__ tnorm,
            const int* __restrict__ anchor, const float* __restrict__ mask,
            const float* __restrict__ w, float* x, float* h, _Float16* h16,
            float eps, KqOut q) {
  constexpr int kEmbd = S::E, kBlock = S::B, P = S::RmsPer;
  __shared__ float red[8];
  const int row = blockIdx.x, r = row % kBlock, g = row / kBlock;
  float v[P], ss = 0.f;
  if (r == 0) {
    const uint8_t* er = emb + (size_t)anchor[g] * (kEmbd / 32) * 34;
#pragma unroll
    for (int t = 0; t < P; ++t) {
      const int c = threadIdx.x + 256 * t, b = c / 32, i = c % 32;
      const uint8_t* blk = er + (size_t)b * 34;
      const float d = __half2float(*(const __half*)blk);
      v[t] = d * (float)(int8_t)blk[2 + i];
      ss += v[t] * v[t];
    }
    if (tnorm) {
      const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
      ss = 0.f;
#pragma unroll
      for (int t = 0; t < P; ++t) {
        const int c = threadIdx.x + 256 * t;
        v[t] = v[t] * inv * tnorm[c];
        ss += v[t] * v[t];
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < P; ++t) {
      v[t] = mask[threadIdx.x + 256 * t];
      ss += v[t] * v[t];
    }
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < P; ++t) {
    const int c = threadIdx.x + 256 * t;
    const size_t o = (size_t)row * kEmbd + c;
    x[o] = v[t];
    const float y = v[t] * inv * w[c];
    h[o] = y;
    if (h16)
      h16[o] = (_Float16)y;
    if (q.qa)
      act_q32(q, (_Float16)y, row, c / 32, kEmbd / 32);
  }
}

// QuantF32: thread per value (k % 256 == 0: whole waves of one 32-value block)
__global__ void __launch_bounds__(256)
    k_quant_f32(const float* __restrict__ x, int k, KqOut q, int row0) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  const int r = (int)(i / k), c = (int)(i % k);
  act_q32(q, (_Float16)x[i], row0 + r, c / 32, k / 32);
}

// NeoX rotation of one 128-dim head held as lane values d and d + 64.
__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p,
                                          float theta) {
  const float inv = powf(theta, -(2.f * d) / kHead);
  float sn, cs;
  sincosf(p * inv, &sn, &cs);
  const float a = x0, b = x1;
  x0 = a * cs - b * sn;
  x1 = b * cs + a * sn;
}

template<class S>
__global__ void __launch_bounds__(64)
    k_qk(float* q, float* k, const float* qn, const float* kn, const int* pos,
         float theta, float eps) {
  constexpr int kHeads = S::H, kQ = S::Q, kKV = S::KV;
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const bool isq = h < kHeads;
  float* x = isq ? q + (size_t)r * kQ + h * kHead
                 : k + (size_t)r * kKV + (h - kHeads) * kHead;
  const float* w = isq ? qn : kn;
  float x0 = x[d], x1 = x[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + eps);
  x0 = x0 * inv * w[d];
  x1 = x1 * inv * w[d + 64];
  rope_pair(x0, x1, d, *pos + r, theta);
  x[d] = x0;
  x[d + 64] = x1;
}

// The ring row of position p: positions below `sink` keep their own rows, the
// rest rotate in rows [sink, cap).
__device__ __forceinline__ int RingRow(int p, int sink, int cap) {
  if (p < sink)
    return p;
  int r = p - sink;
  const int w = cap - sink;
  if (r >= w)
    r -= w * (r / w);
  return sink + r;
}

// Context K/V store (per-head K norm, NeoX RoPE, F16 rows at RingRow) for
// layer blockIdx.z of five
template<class S>
__global__ void __launch_bounds__(64) k_kv_store5(KvStore5Args a) {
  constexpr int kKV = S::KV;
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
  const float* kr = a.k[l] + (size_t)r * a.ld + h * kHead;
  float x0 = kr[d], x1 = kr[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + a.eps);
  x0 = x0 * inv * a.knorm[l][d];
  x1 = x1 * inv * a.knorm[l][d + 64];
  const int p = a.pos0 + r;
  rope_pair(x0, x1, d, p, a.theta);
  const size_t row = (size_t)RingRow(p, a.sink, a.cap[l]) * kKV + h * kHead;
  a.kc[l][row + d] = (_Float16)x0;
  a.kc[l][row + d + 64] = (_Float16)x1;
  const float* vr = a.v[l] + (size_t)r * a.ld + h * kHead;
  a.vc[l][row + d] = (_Float16)vr[d];
  a.vc[l][row + d + 64] = (_Float16)vr[d + 64];
}

// ---- block attention ------------------------------------------------------
// Every block row attends to the context rows [lo, pos) and to all B block
// rows, per KV head (four query heads per KV head). Grid (KV head, split,
// group of 8 block rows), 256 threads. Each 32-key tile of K and V is read
// once into LDS (F16; the block's own keys rounded from F32) for the head's
// 32 query rows of the group (4 query heads x 8 block rows). Waves 0-3 take the
// scores with F16 WMMA (keys as A rows, query rows as B columns, queries in
// registers); then wave w owns rows 4w..4w+3: the online softmax per row and
// tile, lane l summing dims 4l..4l+3 of the tile's values. The next tile is
// loaded into registers while this one is used. One partial (max, sum,
// values) per query head, row and split for k_attn_combine.
typedef _Float16 v16h_t __attribute__((ext_vector_type(16)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16h_t cat16(uint4 x, uint4 y) {
  union {
    uint4 u[2];
    v16h_t v;
  } t;
  t.u[0] = x;
  t.u[1] = y;
  return t.v;
}
template<class S>
__global__ void __launch_bounds__(256) k_attn_kv(AttnArgs a) {
  constexpr int kBlock = S::B, kQ = S::Q, kKV = S::KV;
  constexpr int NQ = 8, NR = S::H / S::KVH, KP = kHead + 8;  // padded K row
  constexpr int SR = NR * NQ + 1;                            // padded score row
  const int kvh = blockIdx.x, split = blockIdx.y, qrow0 = NQ * blockIdx.z,
            t = threadIdx.x, w = t / 32, l = t % 32;
  const int pos = *a.pos;
  const int lo = max(a.first, max(0, pos - a.window));
  const int np = min(a.pinned, lo);  // pinned keys before the ring's
  const int nctx = np + pos - lo, nkeys = nctx + kBlock;
  const int nsplits = a.nsplits;
  const int per = ((nkeys + nsplits - 1) / nsplits + 31) / 32 * 32;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  constexpr float scale = 0.08838834764831845f;
  __shared__ __attribute__((aligned(16))) _Float16 sk[32][KP];
  __shared__ __attribute__((aligned(16))) _Float16 sv[32][kHead];
  __shared__ float ss[32][SR];  // [key][row] scores
  __shared__ float4 sp[8][32];  // [wave][key] -> p of rows 4w..4w+3
  const int kb = w & 1, qg = (w >> 1) & 1, j16 = l & 15;
  const int Rq = qg * 16 + j16;  // query row: head kvh * 4 + Rq / 8, row Rq % 8
  v16h_t bq[8];
  if (w < 4) {
    const float* qp =
        a.q + (size_t)(qrow0 + Rq % NQ) * kQ + (kvh * NR + Rq / NQ) * kHead;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float4* q4 = (const float4*)(qp + 16 * c);
      v16h_t v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 x = q4[i];
        v[4 * i] = (_Float16)(x.x * scale);
        v[4 * i + 1] = (_Float16)(x.y * scale);
        v[4 * i + 2] = (_Float16)(x.z * scale);
        v[4 * i + 3] = (_Float16)(x.w * scale);
      }
      bq[c] = v;
    }
  }
  // thread t loads 16 dims (16p..16p+15) of key t / 8 of a tile
  const int lk = t / 8, lp = t % 8;
  uint4 rk[2], rv[2];
  auto fetch = [&](int t0) {
    const int j = t0 + lk;
    if (j < k1 && j < nctx) {
      const int c = RingRow(j < np ? j : lo + j - np, a.sink, a.cap);
      const size_t row = (size_t)c * kKV + kvh * kHead + 16 * lp;
      rk[0] = *(const uint4*)(a.kc + row);
      rk[1] = *(const uint4*)(a.kc + row + 8);
      rv[0] = *(const uint4*)(a.vc + row);
      rv[1] = *(const uint4*)(a.vc + row + 8);
    } else if (j < k1) {
      const size_t row = (size_t)(j - nctx) * kKV + kvh * kHead + 16 * lp;
      _Float16 hk[16], hv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        hk[i] = (_Float16)a.k[row + i];
        hv[i] = (_Float16)a.v[row + i];
      }
      __builtin_memcpy(rk, hk, 32);
      __builtin_memcpy(rv, hv, 32);
    } else {
      rk[0] = rk[1] = rv[0] = rv[1] = make_uint4(0, 0, 0, 0);
    }
  };
  float m[NR], s[NR];
  float4 o[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    m[r] = -INFINITY;
    s[r] = 0.f;
    o[r] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (k0 < k1)
    fetch(k0);
  for (int t0 = k0; t0 < k1; t0 += 32) {
    __syncthreads();  // the previous tile is consumed
    *(uint4*)&sk[lk][16 * lp] = rk[0];
    *(uint4*)&sk[lk][16 * lp + 8] = rk[1];
    *(uint4*)&sv[lk][16 * lp] = rv[0];
    *(uint4*)&sv[lk][16 * lp + 8] = rv[1];
    __syncthreads();
    if (t0 + 32 < k1)
      fetch(t0 + 32);
    if (w < 4) {
      const _Float16* kr = sk[kb * 16 + j16];
      v8f_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 8; ++q)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)(kr + 16 * q),
                  *(const uint4*)(kr + 16 * q + 8)),
            bq[q], c);
      const int half = l >> 4;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ss[kb * 16 + 2 * i + half][Rq] = c[i];
    }
    __syncthreads();
    const bool valid = t0 + l < k1;
    float pr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const float x = valid ? ss[l][NR * w + r] : -INFINITY;
      float mt = x;
#pragma unroll
      for (int y = 16; y > 0; y >>= 1)
        mt = fmaxf(mt, __shfl_xor(mt, y, 32));
      const float mn = fmaxf(m[r], mt), al = __expf(m[r] - mn);
      pr[r] = __expf(x - mn);
      s[r] = s[r] * al + pr[r];
      o[r].x *= al;
      o[r].y *= al;
      o[r].z *= al;
      o[r].w *= al;
      m[r] = mn;
    }
    sp[w][l] = make_float4(pr[0], pr[1], pr[2], pr[3]);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    const int nk = min(32, k1 - t0);
#pragma unroll 8
    for (int k = 0; k < nk; ++k) {
      const uint2 raw = *(const uint2*)&sv[k][4 * l];
      const __half2* hp = (const __half2*)&raw;
      const float2 v01 = __half22float2(hp[0]), v23 = __half22float2(hp[1]);
      const float4 p = sp[w][k];
      const float pp[NR] = {p.x, p.y, p.z, p.w};
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        o[r].x += pp[r] * v01.x;
        o[r].y += pp[r] * v01.y;
        o[r].z += pp[r] * v23.x;
        o[r].w += pp[r] * v23.y;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float st = wsum(s[r]);
    const int R = NR * w + r, h = kvh * NR + R / NQ, row = qrow0 + R % NQ;
    float* e =
        a.ws + (((size_t)h * nsplits + split) * kBlock + row) * (kHead + 2);
    e[2 + 4 * l] = o[r].x;
    e[3 + 4 * l] = o[r].y;
    e[4 + 4 * l] = o[r].z;
    e[5 + 4 * l] = o[r].w;
    if (l == 0) {
      e[0] = m[r];
      e[1] = st;
    }
  }
}
static_assert(kAttnSplits <= 32, "k_attn_combine2 reduces splits in one wave");
template<class S>
__global__ void __launch_bounds__(128) k_attn_combine2(AttnArgs a) {
  constexpr int NQ = S::B, kQ = S::Q;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int nsplits = a.nsplits;
  const float* ws = a.ws + (size_t)h * nsplits * NQ * (kHead + 2);
  __shared__ float sf[kAttnSplits], ssum[kAttnSplits];
  __shared__ float smax;
  float mx = -INFINITY;
  if (d < nsplits) {
    const float* e = ws + ((size_t)d * NQ + r) * (kHead + 2);
    mx = e[0];
    ssum[d] = e[1];
  }
  float v = mx;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (d == 0)
    smax = v;
  __syncthreads();
  const float mm = smax;
  if (d < nsplits)
    sf[d] = mx == -INFINITY ? 0.f : __expf(mx - mm);
  __syncthreads();
  float ss = 0.f, oo = 0.f;
#pragma unroll 8
  for (int x = 0; x < nsplits; ++x) {
    const float f = sf[x];
    ss += ssum[x] * f;
    oo += ws[((size_t)x * NQ + r) * (kHead + 2) + 2 + d] * f;
  }
  const _Float16 y = (_Float16)(oo / ss);
  if (a.out16)
    a.out16[(size_t)r * kQ + h * kHead + d] = y;
  if (a.kq.qa)
    act_q32(a.kq, y, a.row0 + r, (h * kHead + d) / 32, kQ / 32);
}

// ---- top-16
// ------------------------------------------------------------------ Order:
// larger value first, then lower id.
__device__ __forceinline__ bool before(float v, int i, float w, int j) {
  return v > w || (v == w && i < j);
}

// ---- candidate path walk: block per session, thread per rank dim ------------
__global__ void __launch_bounds__(256) k_select(float cap, SelectBatch b) {
  __shared__ float red[8][kTopK];
  __shared__ float corr[kTopK];
  __shared__ int pred;  // the candidate chosen for the previous proposal
  const SelectSeq& q = b.seq[blockIdx.x];
  const int r = threadIdx.x, w = r / 32, l = r % 32;
  for (int j = 0; j < q.n; ++j) {
    const float* pr =
        j == 0 ? q.pa : q.pf + ((size_t)(j - 1) * kTopK + pred) * kRank;
    const float a = pr[r] * q.hid[j * kRank + r];
#pragma unroll
    for (int c = 0; c < kTopK; ++c) {
      const float v = wsum(a * q.sf[((size_t)j * kTopK + c) * kRank + r]);
      if (l == 0)
        red[w][c] = v;
    }
    __syncthreads();
    if (r < kTopK) {
      float t = 0.f;
      for (int x = 0; x < 8; ++x)
        t += red[x][r];
      corr[r] = t;
    }
    __syncthreads();
    if (r == 0) {
      float sc[kTopK], mx = -INFINITY;
      int best = 0;
      for (int c = 0; c < kTopK; ++c) {
        const float z = q.vals[j * kTopK + c] + corr[c];
        sc[c] = cap > 0.f ? cap * tanhf(z / cap) : z;
        if (sc[c] > mx) {
          mx = sc[c];
          best = c;
        }
      }
      int tok;
      float conf;
      if (q.temperature <= 0.f) {
        float z = 0.f;
        for (int c = 0; c < kTopK; ++c)
          z += __expf(sc[c] - mx);
        tok = q.ids[j * kTopK + best];
        conf = 1.f / z;
        pred = best;
      } else {
        // the target's linear draw walks tokens in id order
        int ord[kTopK];
        for (int c = 0; c < kTopK; ++c)
          ord[c] = c;
        for (int x = 1; x < kTopK; ++x)
          for (int y = x; y > 0 && q.ids[j * kTopK + ord[y]] <
                                       q.ids[j * kTopK + ord[y - 1]];
               --y) {
            const int t = ord[y];
            ord[y] = ord[y - 1];
            ord[y - 1] = t;
          }
        const float t = q.temperature;
        const float floor_ =
            q.min_p > 0.f ? mx + t * __logf(q.min_p) : -INFINITY;
        float p[kTopK], z = 0.f;
        for (int c = 0; c < kTopK; ++c) {
          p[c] = sc[c] >= floor_ ? __expf((sc[c] - mx) / t) : 0.f;
          z += p[c];
        }
        const float target = q.u[j] * z;
        float run = 0.f;
        int pick = best;
        for (int x = 0; x < kTopK; ++x) {
          const int c = ord[x];
          run += p[c];
          if (p[c] > 0.f && target < run) {
            pick = c;
            break;
          }
        }
        tok = q.ids[j * kTopK + pick];
        conf = p[pick] / z;
        pred = pick;
      }
      q.tokens[j] = tok;
      q.conf[j] = conf;
    }
    __syncthreads();
  }
}

// ---- Q4_K int8 WMMA GEMV ----------------------------------------------------
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// Per-32-element int8 quantization of F16 activations [nrows][K] into the
// WMMA tiles of the Q8_0 GEMV (q8_ops.hip) ([ntiles][K/32][2][16] v4i). The per-row
// values the K-quant GEMVs scale each product by sit where a lane reads its
// rows (2i + half) with one or two 16-byte loads: row r of tile-block tb at
// tb * 16 + (r & 1) * 8 + (r >> 1). qs: the int8 scale; xs: the block's F32
// sum (Q4_K's minimum term).
__device__ __forceinline__ size_t row_slot(size_t tb, int r) {
  return tb * 16 + (r & 1) * 8 + (r >> 1);
}
__global__ void __launch_bounds__(256)
    k_quant_act(const _Float16* __restrict__ x, int nrows, int K,
                v4i* __restrict__ qa, float* __restrict__ qs,
                float* __restrict__ xs) {
  __shared__ __attribute__((aligned(16))) int8_t sb[8][32];
  const int nb = K / 32;
  const int ntiles = (nrows + 15) / 16;
  const int wid = blockIdx.x * 8 + threadIdx.x / 32;
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (wid >= ntiles * 16 * nb)
    return;
  const int b = wid % nb, row = wid / nb, tile = row / 16, r = row % 16;
  const size_t tb = (size_t)tile * nb + b;
  const size_t qbase = tb * 32 + r;
  const size_t si = row_slot(tb, r);
  if (row >= nrows) {
    if (l == 0) {
      const v4i z = {0, 0, 0, 0};
      qa[qbase] = z;
      qa[qbase + 16] = z;
      qs[si] = 0.f;
      xs[si] = 0.f;
    }
    return;
  }
  const float v = (float)x[(size_t)row * K + b * 32 + l];
  float mx = fabsf(v), sum = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += __shfl_xor(sum, o, 32);
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  }
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  sb[w][l] = (int8_t)__float2int_rn(v * inv);
  __builtin_amdgcn_wave_barrier();
  if (l == 0) {
    qa[qbase] = *(const v4i*)&sb[w][0];
    qa[qbase + 16] = *(const v4i*)&sb[w][16];
    qs[si] = mx > 0.f ? mx / 127.f : 0.f;
    xs[si] = sum;
  }
}

// k_quant_act of one 32-value block held by a wave (lane l: value 32b + l of
// `row`; every lane active).
__device__ __forceinline__ void act_q32(const KqOut& q, _Float16 h, int row,
                                        int b, int nb) {
  const int l = threadIdx.x % 32;
  const float v = (float)h;
  float mx = fabsf(v), sum = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += __shfl_xor(sum, o, 32);
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  }
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  const size_t tb = (size_t)(row / 16) * nb + b;
  const int r = row % 16;
  int8_t* qa = (int8_t*)q.qa;
  qa[(tb * 32 + r + (l >> 4) * 16) * 16 + (l & 15)] =
      (int8_t)__float2int_rn(v * inv);
  if (l == 0) {
    const size_t si = row_slot(tb, r);
    q.qs[si] = mx > 0.f ? mx / 127.f : 0.f;
    q.xs[si] = sum;
  }
}

// The per-row values of the rows a lane's WMMA outputs hold (2i + half).
template<int MAX_I>
__device__ __forceinline__ void row_vals(const float* __restrict__ p, size_t tb,
                                         int half, float (&v)[MAX_I]) {
  const float4* q = (const float4*)(p + tb * 16 + half * 8);
  const float4 a = q[0];
  v[0] = a.x;
  v[1] = a.y;
  v[2] = a.z;
  v[3] = a.w;
  if constexpr (MAX_I == 8) {
    const float4 b = q[1];
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
  }
}

struct Q4kSet {  // up to kMaxGemvMats K-quant matrices of the same input
  const uint8_t* w[kMaxGemvMats];
  float* y[kMaxGemvMats];
  int m[kMaxGemvMats];
  int blocks[kMaxGemvMats];  // 16-row blocks of each
  int n;
};

// Sums the NW waves' accumulators and stores rows < nrows.
template<int NW, int NTILES, int MAX_I>
__device__ __forceinline__ void reduce_store(float (&acc)[NTILES][MAX_I],
                                             float* __restrict__ y, int M,
                                             int r0, int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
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
        const int tr = 2 * i + half, gr = t * 16 + tr;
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

// One block per 16 weight rows; NW waves take the 64-element halves of the
// superblocks in turn. Q4_K block (144 bytes per 256 values): d, dmin (F16),
// 12 bytes of 6-bit scales/mins of 8 sub-blocks of 32, 128 bytes of nibbles
// (byte 32p + l: low nibble = value 64p + l, high = 64p + 32 + l). The nibbles
// are int8 WMMA operands; sub-block j adds d sc_j sa (q . a) - dmin m_j sum(x).
template<int NW, int NTILES, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q4k(Q4kSet set, int K, const v4i* __restrict__ qa,
               const float* __restrict__ qs, const float* __restrict__ xs,
               int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16;
  const int nsb = K / 256, nb = K / 32, nunits = nsb * 4;
  const uint8_t* __restrict__ Wrow = set.w[mi] + (size_t)(r0 + c16) * nsb * 144;
  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x0F0F0F0F;
  for (int u = wave; u < nunits; u += NW) {
    const int sbk = u >> 2, p = u & 3;
    const uint8_t* blk = Wrow + (size_t)sbk * 144;
    const v4i hd = *(const v4i*)blk;  // d, dmin, 12 scale bytes
    const v4i q0 = *(const v4i*)(blk + 16 + 32 * p);
    const v4i q1 = *(const v4i*)(blk + 32 + 32 * p);
    const float d =
        __half2float(__ushort_as_half((unsigned short)(hd.x & 0xFFFF)));
    const float dmin =
        __half2float(__ushort_as_half((unsigned short)((unsigned)hd.x >> 16)));
    const int sw[3] = {hd.y, hd.z, hd.w};
#define SB(i) ((sw[(i) >> 2] >> (8 * ((i) & 3))) & 0xFF)
#pragma unroll(NTILES < 4 ? 2 : 1)
    for (int hi = 0; hi < 2; ++hi) {
      const int j = 2 * p + hi;
      int scj, mj;
      if (j < 4) {
        scj = SB(j) & 63;
        mj = SB(j + 4) & 63;
      } else {
        scj = (SB(j + 4) & 0xF) | ((SB(j - 4) >> 6) << 4);
        mj = (SB(j + 4) >> 4) | ((SB(j) >> 6) << 4);
      }
      const float ws = d * scj, wm = dmin * mj;
      const v4i w0 = hi ? (q0 >> 4) & mask : q0 & mask;
      const v4i w1 = hi ? (q1 >> 4) & mask : q1 & mask;
      const int b = sbk * 8 + j;
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        const size_t tb = (size_t)t * nb + b;
        v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16], true, w0, z, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16 + 16], true, w1, c, false);
        float sa[MAX_I], sx[MAX_I];
        row_vals<MAX_I>(qs, tb, half, sa);
        row_vals<MAX_I>(xs, tb, half, sx);
#pragma unroll
        for (int i = 0; i < MAX_I; ++i)
          acc[t][i] += ws * sa[i] * (float)c[i] - wm * sx[i];
      }
    }
#undef SB
  }
  reduce_store<NW, NTILES, MAX_I>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Q6_K (210 bytes per 256 values: ql[128] low nibbles, qh[64] 2-bit highs,
// 16 int8 scales, F16 d): value 128n + 32r + l (r = 0..3, l = 0..31) is
// ((ql[64n + l + 32(r & 1)] >> 4(r >> 1)) & 15 | ((qh[32n + l] >> 2r) & 3) <<
// 4) - 32 with scale sc[8n + 2r + l / 16]. Each 16 values of a 32-value block
// share one scale: one WMMA per scale, the signed 6-bit values as int8.
typedef int v4i_a2 __attribute__((ext_vector_type(4), aligned(2)));
__device__ __forceinline__ v4i q6_bytes(v4i lo, v4i hb, int r) {
  using v4u = unsigned int __attribute__((ext_vector_type(4)));
  const int m4 = 0x0F0F0F0F, m2 = 0x03030303;
  const v4i q = ((lo >> (4 * (r >> 1))) & m4) | (((hb >> (2 * r)) & m2) << 4);
  // Each byte is in [0, 63]: adding 0x60 stays in [0x60, 0x9F] (carry-free),
  // and XOR 0x80 maps [0..63] to signed [-32..31].
  return __builtin_bit_cast(
      v4i, (__builtin_bit_cast(v4u, q) + 0x60606060u) ^ 0x80808080u);
}
template<int NW, int NTILES, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q6k(Q4kSet set, int K, const v4i* __restrict__ qa,
               const float* __restrict__ qs, int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16;
  const int nsb = K / 256, nb = K / 32;
  const uint8_t* __restrict__ Wrow = set.w[mi] + (size_t)(r0 + c16) * nsb * 210;
  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  // a wave takes one 128-value half n of a superblock: 64 bytes of low
  // nibbles, 32 of high bits, 8 scales
  for (int u = wave; u < nsb * 2; u += NW) {
    const int sbk = u >> 1, n = u & 1;
    const uint8_t* blk = Wrow + (size_t)sbk * 210;
    const uint8_t* ql = blk + 64 * n;
    const uint8_t* qh = blk + 128 + 32 * n;
    v4i L[4], H[2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      L[i] = *(const v4i_a2*)(ql + 16 * i);
    H[0] = *(const v4i_a2*)qh;
    H[1] = *(const v4i_a2*)(qh + 16);
    int8_t sc[8];
    __builtin_memcpy(sc, blk + 192 + 8 * n, 8);
    const float d = __half2float(*(const __half*)(blk + 208));
    // (rolled for more than two tiles: unrolled, 33 to 64 rows spill)
#pragma unroll(NTILES <= 2 ? 4 : 1)
    for (int r = 0; r < 4; ++r) {
      const int b = sbk * 8 + 4 * n + r;
      int sc0, sc1;
      if constexpr (NTILES <= 2) {
        sc0 = sc[2 * r];
        sc1 = sc[2 * r + 1];
      } else {  // no indexed register arrays in the rolled loop
        unsigned long long sw;
        __builtin_memcpy(&sw, sc, 8);
        sc0 = (int)(signed char)(sw >> (16 * r));
        sc1 = (int)(signed char)(sw >> (16 * r + 8));
      }
      const float w0s = d * sc0, w1s = d * sc1;
      const bool odd = (r & 1) != 0;
      const v4i w0 = q6_bytes(odd ? L[2] : L[0], H[0], r),
                w1 = q6_bytes(odd ? L[3] : L[1], H[1], r);
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        const size_t tb = (size_t)t * nb + b;
        const v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16], true, w0, z, false);
        const v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16 + 16], true, w1, z, false);
        float sa[MAX_I];
        row_vals<MAX_I>(qs, tb, half, sa);
#pragma unroll
        for (int i = 0; i < MAX_I; ++i)
          acc[t][i] += sa[i] * (w0s * (float)c0[i] + w1s * (float)c1[i]);
      }
    }
  }
  reduce_store<NW, NTILES, MAX_I>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Exact rescoring of shortlisted head rows: wave per (row, candidate), the
// Q8_0 head row against the F16 hidden row (4 blocks per step, 2-byte safe).
template<class S>
__global__ void __launch_bounds__(256)
    k_rescore(const uint8_t* __restrict__ head, const _Float16* __restrict__ h,
              const int* __restrict__ ids, int per_row, int total, int vocab,
              float* __restrict__ out) {
  constexpr int kEmbd = S::E;
  constexpr int kBlocks = kEmbd / 32;
  static_assert(kBlocks % 4 == 0);
  const int wid = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (wid >= total)
    return;
  const int tok = ids[wid];
  if (tok < 0 || (vocab >= 0 && tok >= vocab)) {
    if (l == 0)
      out[wid] = -INFINITY;
    return;
  }
  const int r = wid / per_row;
  const uint8_t* w = head + static_cast<size_t>(tok) * kBlocks * 34;
  const _Float16* x = h + static_cast<size_t>(r) * kEmbd;
  float acc = 0.f;
  for (int b = 0; b < kBlocks; b += 4) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint8_t* blk = w + (b + u) * 34;
      __half dh;
      __builtin_memcpy(&dh, blk, 2);
      const float d = __half2float(dh);
      const float q = static_cast<float>(static_cast<int8_t>(blk[2 + l]));
      const float xv = static_cast<float>(x[(b + u) * 32 + l]);
      acc = fmaf(d * q, xv, acc);
    }
  }
  acc = wsum(acc);
  if (l == 0)
    out[wid] = acc == acc ? acc : -INFINITY;
}

// The 16 best of each row's `per_row` (value, id) pairs: wave per row for
// per_row <= 512, block of 256 threads for wider lists.
template<int kMaxP>
__global__ void __launch_bounds__(32)
    k_top16_of_list(const float* __restrict__ v, const int* __restrict__ id,
                    int per_row, float* vals, int* ids) {
  const int row = blockIdx.x, l = threadIdx.x;
  float cv[kMaxP];
  int ci[kMaxP];
#pragma unroll
  for (int p = 0; p < kMaxP; ++p) {
    const int idx = l + 32 * p;
    if (idx < per_row) {
      const float fv = v[static_cast<size_t>(row) * per_row + idx];
      const int fi = id[static_cast<size_t>(row) * per_row + idx];
      cv[p] = (fi >= 0 && fv == fv) ? fv : -INFINITY;
      ci[p] = (fi >= 0 && fv == fv) ? fi : 0x7fffffff;
    } else {
      cv[p] = -INFINITY;
      ci[p] = 0x7fffffff;
    }
  }
  float lv = INFINITY;
  int li = -1;
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int p = 0; p < kMaxP; ++p)
      if (before(lv, li, cv[p], ci[p]) && before(cv[p], ci[p], bv, bi)) {
        bv = cv[p];
        bi = ci[p];
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (before(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (l == 0) {
      vals[row * kTopK + k] = bv;
      ids[row * kTopK + k] = bi;
    }
    lv = bv;
    li = bi;
  }
}

__global__ void __launch_bounds__(256)
    k_top16_of_list_wide(const float* __restrict__ v,
                         const int* __restrict__ id, int per_row, float* vals,
                         int* ids) {
  __shared__ float s_v[8];
  __shared__ int s_i[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const float* rv = v + static_cast<size_t>(row) * per_row;
  const int* ri = id + static_cast<size_t>(row) * per_row;

  constexpr int kCap = 8;  // up to 2048 entries cached in registers
  float cv[kCap];
  int ci[kCap];
  const bool cached = per_row <= kCap * 256;
  if (cached) {
#pragma unroll
    for (int p = 0; p < kCap; ++p) {
      const int idx = tid + p * 256;
      if (idx < per_row) {
        const float fv = rv[idx];
        const int fi = ri[idx];
        cv[p] = (fi >= 0 && fv == fv) ? fv : -INFINITY;
        ci[p] = (fi >= 0 && fv == fv) ? fi : 0x7fffffff;
      } else {
        cv[p] = -INFINITY;
        ci[p] = 0x7fffffff;
      }
    }
  }

  float lv = INFINITY;
  int li = -1;
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (cached) {
#pragma unroll
      for (int p = 0; p < kCap; ++p)
        if (before(lv, li, cv[p], ci[p]) && before(cv[p], ci[p], bv, bi)) {
          bv = cv[p];
          bi = ci[p];
        }
    } else {
      for (int idx = tid; idx < per_row; idx += 256) {
        const float fv = rv[idx];
        const int fi = ri[idx];
        const float f = (fi >= 0 && fv == fv) ? fv : -INFINITY;
        const int i = (fi >= 0 && fv == fv) ? fi : 0x7fffffff;
        if (before(lv, li, f, i) && before(f, i, bv, bi)) {
          bv = f;
          bi = i;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (before(ov, oi, bv, bi)) {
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
      float mv = lane < 8 ? s_v[lane] : -INFINITY;
      int mi = lane < 8 ? s_i[lane] : 0x7fffffff;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_xor(mv, o, 32);
        const int oi = __shfl_xor(mi, o, 32);
        if (before(ov, oi, mv, mi)) {
          mv = ov;
          mi = oi;
        }
      }
      if (lane == 0) {
        vals[row * kTopK + k] = mv;
        ids[row * kTopK + k] = mi;
        s_v[0] = mv;
        s_i[0] = mi;
      }
    }
    __syncthreads();
    lv = s_v[0];
    li = s_i[0];
  }
}

}  // namespace

template<class S>
void RmsNorm(hipStream_t s, const float* x, const float* w, float* out,
             _Float16* out16, int n, float eps, const KqOut& q) {
  k_rms<S><<<n, 256, 0, s>>>(x, w, out, out16, eps, q);
  Chk("rms");
}
template<class S>
void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, int sessions, float eps, const KqOut& q) {
  k_embed<S><<<S::B * sessions, 256, 0, s>>>(
      static_cast<const uint8_t*>(token_embd), tok_norm, anchor, mask, w, x, h,
      h16, eps, q);
  Chk("embed");
}
void QuantF32(hipStream_t s, const float* x, int n, int k, const KqOut& q,
              int row0) {
  if (k % 256 != 0)
    throw std::runtime_error("dflash2: quant shape");
  k_quant_f32<<<(unsigned)((size_t)n * k / 256), 256, 0, s>>>(x, k, q, row0);
  Chk("quant f32");
}
template<class S>
void KvStore5(hipStream_t s, const KvStore5Args& a) {
  if (a.layers < 1 || a.layers > 5)
    throw std::runtime_error("dflash2: kv store layers");
  k_kv_store5<S><<<dim3(a.n, S::KVH, a.layers), 64, 0, s>>>(a);
  Chk("kv store");
}
template<class S>
void DynConv(hipStream_t s, const float* x, const float* coef,
             const float* base, int side, float* out, _Float16* out16, int n,
             const KqOut& q) {
  k_dynconv<S><<<(n * S::E + 255) / 256, 256, 0, s>>>(x, coef, base, side, out,
                                                      out16, n, q);
  Chk("dynconv");
}
template<class S>
void ConvAddNorm(hipStream_t s, const float* y, const float* coef,
                 const float* base, float* x, const float* w, float* h,
                 _Float16* h16, int n, float eps, const KqOut& q) {
  k_conv_add_norm<S><<<n, S::CanThreads, 0, s>>>(y, coef, base, x, w, h, h16,
                                                 eps, q);
  Chk("conv add norm");
}
template<class S>
void Swiglu(hipStream_t s, const float* g, const float* u, _Float16* out16,
            int n, const KqOut& q) {
  k_swiglu<S><<<(n + 255) / 256, 256, 0, s>>>(g, u, out16, n, q);
  Chk("swiglu");
}
template<class S>
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps) {
  k_qk<S><<<dim3(S::B, S::H + S::KVH), 64, 0, s>>>(q, k, qnorm, knorm, pos,
                                                   theta, eps);
  Chk("qk");
}
template<class S>
void Attn(hipStream_t s, const AttnArgs& a) {
  k_attn_kv<S><<<dim3(S::KVH, a.nsplits, S::B / 8), 256, 0, s>>>(a);
  k_attn_combine2<S><<<dim3(S::H, S::B), 128, 0, s>>>(a);
  Chk("attn");
}
void Select(hipStream_t s, float cap, const SelectBatch& b) {
  if (b.count < 1 || b.count > kMaxSelect)
    throw std::runtime_error("dflash2: bad selector batch");
  k_select<<<b.count, 256, 0, s>>>(cap, b);
  Chk("select");
}
__global__ void __launch_bounds__(256)
    k_to_float(const _Float16* __restrict__ x, std::size_t n, float* y) {
  const std::size_t i = (std::size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    y[i] = (float)x[i];
}
void ToFloat(hipStream_t s, const _Float16* src, std::size_t n, float* dst) {
  k_to_float<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, n, dst);
  Chk("to float");
}

}  // namespace gufo::speculative::dflash2

namespace gufo::speculative::dflash2 {
namespace {
// f.template operator()<NW, NTILES, MAX_I>() for `nrows` activation rows.
template<int NW, class F>
void LaunchRows(int nrows, F&& f) {
  if (nrows <= 8)
    f.template operator()<NW, 1, 4>();
  else if (nrows <= 16)
    f.template operator()<NW, 1, 8>();
  else if (nrows <= 32)
    f.template operator()<NW, 2, 8>();
  else if (nrows <= 48)
    f.template operator()<NW, 3, 8>();
  else
    f.template operator()<NW, 4, 8>();
}
}  // namespace
void GemvK(hipStream_t s, int type, int n, const void* const* w, const int* m,
           int k, const _Float16* x, float* const* y, int nrows, void* qa,
           float* qs, float* xs, bool quantized) {
  if (type != 12 && type != 14)
    throw std::runtime_error("dflash2: k-quant gemv type");
  if (nrows < 1 || nrows > 64 || k % 256 != 0 || n < 1 || n > kMaxGemvMats)
    throw std::runtime_error("dflash2: k-quant gemv shape");
  Q4kSet set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("dflash2: k-quant gemv shape");
    set.w[i] = static_cast<const uint8_t*>(w[i]);
    set.y[i] = y[i];
    set.m[i] = m[i];
    set.blocks[i] = m[i] / 16;
    blocks += m[i] / 16;
  }
  const int ntiles = (nrows + 15) / 16;
  const int qwarps = ntiles * 16 * (k / 32);
  v4i* qap = static_cast<v4i*>(qa);
  if (!quantized)
    k_quant_act<<<(qwarps + 7) / 8, 256, 0, s>>>(x, nrows, k, qap, qs, xs);
  // gfx1151, 8 rows: 8 waves per 16-row tile beat 2, 4 and 16, and one
  // 64-value unit in flight per wave beat 2 and 3.
  constexpr int NW = 8;
  if (type == 14) {  // Q6_K
    LaunchRows<NW>(nrows, [&]<int W, int T, int I>() {
      k_gemv_q6k<W, T, I><<<blocks, W * 32, 0, s>>>(set, k, qap, qs, nrows);
    });
    Chk("q6k gemv");
    return;
  }
  LaunchRows<NW>(nrows, [&]<int W, int T, int I>() {
    k_gemv_q4k<W, T, I><<<blocks, W * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  });
  Chk("q4k gemv");
}
}  // namespace gufo::speculative::dflash2

namespace gufo::speculative::dflash2 {
template<class S>
void Rescore(hipStream_t s, const void* head, const _Float16* h, const int* ids,
             int rows, float* out, int per_row, int vocab) {
  if (rows <= 0 || per_row <= 0)
    return;
  const int total = rows * per_row;
  k_rescore<S><<<(total + 7) / 8, 256, 0, s>>>(
      static_cast<const uint8_t*>(head), h, ids, per_row, total, vocab, out);
  Chk("rescore");
}
void Top16OfList(hipStream_t s, const float* v, const int* id, int rows,
                 float* vals, int* ids, int per_row) {
  if (rows <= 0 || per_row <= 0)
    return;
  if (per_row <= 64)
    k_top16_of_list<2><<<rows, 32, 0, s>>>(v, id, per_row, vals, ids);
  else if (per_row <= 512)
    k_top16_of_list<16><<<rows, 32, 0, s>>>(v, id, per_row, vals, ids);
  else
    k_top16_of_list_wide<<<rows, 256, 0, s>>>(v, id, per_row, vals, ids);
  Chk("top16 of list");
}

#define GUFO_DFLASH2_SHAPE(S)                                                 \
  template void RmsNorm<S>(hipStream_t, const float*, const float*, float*,   \
                           _Float16*, int, float, const KqOut&);              \
  template void Embed<S>(hipStream_t, const void*, const float*, const int*,  \
                         const float*, const float*, float*, float*,          \
                         _Float16*, int, float, const KqOut&);                \
  template void KvStore5<S>(hipStream_t, const KvStore5Args&);                \
  template void DynConv<S>(hipStream_t, const float*, const float*,           \
                           const float*, int, float*, _Float16*, int,         \
                           const KqOut&);                                     \
  template void ConvAddNorm<S>(hipStream_t, const float*, const float*,       \
                               const float*, float*, const float*, float*,    \
                               _Float16*, int, float, const KqOut&);          \
  template void Swiglu<S>(hipStream_t, const float*, const float*, _Float16*, \
                          int, const KqOut&);                                 \
  template void QkNormRope<S>(hipStream_t, float*, float*, const float*,      \
                              const float*, const int*, float, float);        \
  template void Attn<S>(hipStream_t, const AttnArgs&);                        \
  template void Rescore<S>(hipStream_t, const void*, const _Float16*,         \
                           const int*, int, float*, int, int);
GUFO_DFLASH2_SHAPE(Shape2304x8)
GUFO_DFLASH2_SHAPE(Shape2048x16)
#undef GUFO_DFLASH2_SHAPE

}  // namespace gufo::speculative::dflash2
