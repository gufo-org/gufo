// Kernels of the qwen4exp DFlash2 drafters (ported from Inkling 2 Mini's, PR
// #1527), compiled for each drafter Shape. The drafter only proposes
// tokens: the target verifies every one of them exactly, so these kernels are
// written for speed and plain F32 arithmetic, not for a fixed rounding order.
#include <hip/hip_fp16.h>

#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/families/qwen/hip_common/rope.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/q6k_planar.hpp"
#include "src/families/qwen/qwen4exp_mmq/q8_planar.hpp"

namespace gufo::models::qwen4exp::d2 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2 ") + what + ": " +
                             hipGetErrorString(e));
}

// f.template operator()<S>() at the drafter's Shape S (a kShapes entry).
template<class F, std::size_t... I>
void AtShape(const Shape& sh, F&& f, std::index_sequence<I...>) {
  if (!((sh == kShapes[I] && (f.template operator()<kShapes[I]>(), true)) ||
        ...))
    throw std::runtime_error("dflash2: no kernels for these drafter widths");
}
template<class F>
void AtShape(const Shape& sh, F&& f) {
  AtShape(sh, f, std::make_index_sequence<std::size(kShapes)>{});
}
template<class F>
void AtFormat(RowFormat fmt, F&& f) {
  switch (fmt) {
    case RowFormat::kQ8_0:
      return f.template operator()<RowFormat::kQ8_0>();
    case RowFormat::kQ6_K:
      return f.template operator()<RowFormat::kQ6_K>();
    case RowFormat::kBF16:
      return f.template operator()<RowFormat::kBF16>();
  }
  throw std::runtime_error("dflash2: row format");
}

__device__ __forceinline__ int d2_xor_lane(int v, int o) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__GFX12__)
  switch (o) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, o, 32);
}
__device__ __forceinline__ float d2_xor_lane(float v, int o) {
  return __builtin_bit_cast(float,
                            d2_xor_lane(__builtin_bit_cast(int, v), o));
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += d2_xor_lane(v, o);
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

// Value c of a target row (the head or the embedding) in the format the
// target keeps it: Q8_0 (34-byte blocks of 32), Q6_K (210-byte superblocks of
// 256: ql[128], qh[64], int8 scales[16], F16 d) or BF16. Row bytes of `k`
// values: RowBytes.
template<RowFormat F>
__host__ __device__ constexpr size_t row_bytes(int k) {
  return F == RowFormat::kQ8_0   ? (size_t)k / 32 * 34
         : F == RowFormat::kQ6_K ? (size_t)k / 256 * 210
                                 : (size_t)k * 2;
}
template<RowFormat F>
__device__ __forceinline__ float row_val(const uint8_t* __restrict__ row,
                                         int c) {
  if constexpr (F == RowFormat::kQ8_0) {
    const uint8_t* blk = row + (size_t)(c / 32) * 34;
    return __half2float(*(const __half*)blk) * (float)(int8_t)blk[2 + c % 32];
  } else if constexpr (F == RowFormat::kQ6_K) {
    const uint8_t* sb = row + (size_t)(c / 256) * 210;
    const int i = c % 256, half = i / 128, quad = (i % 128) / 32, l = i % 32;
    const uint8_t lo = sb[half * 64 + l + (quad & 1) * 32];
    const int q = ((quad < 2 ? lo & 0xF : lo >> 4) |
                   (((sb[128 + half * 32 + l] >> (2 * quad)) & 3) << 4)) -
                  32;
    const int sc = (int8_t)sb[192 + half * 8 + l / 16 + 2 * quad];
    return __half2float(*(const __half*)(sb + 208)) * (float)sc * (float)q;
  } else {
    const uint32_t bits = (uint32_t)((const uint16_t*)row)[c] << 16;
    return __uint_as_float(bits);
  }
}

// ---- RMS norm: block per row ---------------------------------------------
template<Shape S>
__global__ void __launch_bounds__(256)
    k_rms(const float* x, const float* w, float* out, _Float16* out16,
          float eps, KqOut q) {
  constexpr int kEmbd = S.embd, kE256 = kEmbd / 256;  // values per thread
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[kE256], ss = 0.f;
#pragma unroll
  for (int t = 0; t < kE256; ++t) {
    v[t] = x[(size_t)r * kEmbd + threadIdx.x + 256 * t];
    ss += v[t] * v[t];
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < kE256; ++t) {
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
template<Shape S>
__global__ void __launch_bounds__(256)
    k_dynconv(const float* x, const float* coef, const float* base, int side,
              float* out, _Float16* out16, int n, KqOut q) {
  constexpr int kEmbd = S.embd, kGroups = S.groups(), kConvCoef = S.conv_coef();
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

// x += DynConv(y, side 1); h = rms_norm(x) * w: one block per row, CanPer
// channels per thread (Inkling's 2304 took 768 x 3; 2560 takes 640 x 4, 2048
// 512 x 4), the arithmetic of k_dynconv and the residual norm.
constexpr int CanPer(int embd) {
  for (int p = 3; p < 16; ++p)
    if (embd % p == 0 && (embd / p) % 32 == 0 && embd / p <= 1024)
      return p;
  return 0;
}
static_assert([] {
  for (const Shape& s : kShapes)
    if (CanPer(s.embd) == 0)
      return false;
  return true;
}());
template<Shape S>
__global__ void __launch_bounds__(S.embd / CanPer(S.embd))
    k_conv_add_norm(const float* y, const float* coef, const float* base,
                    float* x, const float* w, float* h, _Float16* h16,
                    float eps, KqOut q) {
  constexpr int kEmbd = S.embd, kGroups = S.groups(), kConvCoef = S.conv_coef(),
                kCanPer = CanPer(kEmbd), kCanThreads = kEmbd / kCanPer;
  __shared__ float red[kCanThreads / 32];
  const int r = blockIdx.x;
  const float* cf = coef + (size_t)r * kConvCoef + 2 * kGroups;
  const float* b = base + 2 * kEmbd;
  float v[kCanPer], ss = 0.f;
#pragma unroll
  for (int t = 0; t < kCanPer; ++t) {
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
  for (int t = 0; t < kCanPer; ++t) {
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

template<Shape S>
__global__ void __launch_bounds__(256)
    k_swiglu(const float* g, const float* u, _Float16* o, int n, KqOut q) {
  constexpr int kFf = S.ff;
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

// Embed: block per row (8 per session); row 0 the anchor's embedding (row_val)
template<Shape S, RowFormat F>
__global__ void __launch_bounds__(256)
    k_embed(const uint8_t* __restrict__ emb, const int* __restrict__ anchor,
            const float* __restrict__ mask, const float* __restrict__ w,
            float* x, float* h, _Float16* h16, float eps, KqOut q) {
  constexpr int kEmbd = S.embd, kE256 = kEmbd / 256;
  __shared__ float red[8];
  const int row = blockIdx.x, r = row % kBlock, g = row / kBlock;
  float v[kE256], ss = 0.f;
  if (r == 0) {
    const uint8_t* er = emb + (size_t)anchor[g] * row_bytes<F>(kEmbd);
#pragma unroll
    for (int t = 0; t < kE256; ++t) {
      v[t] = row_val<F>(er, threadIdx.x + 256 * t);
      ss += v[t] * v[t];
    }
  } else {
#pragma unroll
    for (int t = 0; t < kE256; ++t) {
      v[t] = mask[threadIdx.x + 256 * t];
      ss += v[t] * v[t];
    }
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < kE256; ++t) {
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
template<Shape S, RowFormat F>
__global__ void __launch_bounds__(256)
    k_embed_row(const uint8_t* __restrict__ emb, const int* __restrict__ id,
                float* x) {
  constexpr int kEmbd = S.embd;
  const uint8_t* er = emb + (size_t)*id * row_bytes<F>(kEmbd);
  for (int c = threadIdx.x; c < kEmbd; c += 256)
    x[c] = row_val<F>(er, c);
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
  qwen::vision::RopeSinCos(p * inv, &sn, &cs);
  const float a = x0, b = x1;
  x0 = a * cs - b * sn;
  x1 = b * cs + a * sn;
}

template<Shape S>
__global__ void __launch_bounds__(64) k_qk(QkBatch b) {
  constexpr int kHeads = S.heads, kQ = S.q(), kKV = S.kv();
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int g = blockIdx.z;
  const bool isq = h < kHeads;
  float* x = isq ? b.q + ((size_t)g * kBlock + r) * kQ + h * kHead
                 : b.k + ((size_t)g * kBlock + r) * kKV + (h - kHeads) * kHead;
  const float* w = isq ? b.qn : b.kn;
  float x0 = x[d], x1 = x[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + b.eps);
  x0 = x0 * inv * w[d];
  x1 = x1 * inv * w[d + 64];
  rope_pair(x0, x1, d, b.pos[g] + r, b.theta);
  x[d] = x0;
  x[d + 64] = x1;
}

// the context K/V store of layer blockIdx.z of five
template<Shape S>
__global__ void __launch_bounds__(64) k_kv_store5(KvStore5Args a) {
  constexpr int kKV = S.kv();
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
  const size_t row = (size_t)(p % a.cap[l]) * kKV + h * kHead;
  a.kc[l][row + d] = (_Float16)x0;
  a.kc[l][row + d + 64] = (_Float16)x1;
  const float* vr = a.v[l] + (size_t)r * a.ld + h * kHead;
  a.vc[l][row + d] = (_Float16)vr[d];
  a.vc[l][row + d + 64] = (_Float16)vr[d + 64];
}

// ---- block attention ------------------------------------------------------
// Every block row attends to the context rows [lo, pos) and to all 8 block
// rows (a.causal: block rows 0..r), per group of four query heads that share
// a KV head ("attention KV head": Flash-Next's drafter has four query heads
// per KV head, Qwen4's eight, two groups reading the same K/V rows). Grid
// (attention KV head, split), 256 threads. Each 32-key tile of K and V
// is read once into LDS (F16; the block's own keys rounded from F32) for the
// head's 32 query rows (4 query heads x 8 block rows). Waves 0-3 take the
// scores with F16 WMMA (keys as A rows, query rows as B columns, queries in
// registers); then wave w owns rows 4w..4w+3: the online softmax per row and
// tile, lane l summing dims 4l..4l+3 of the tile's values. The next tile is
// loaded into registers while this one is used. One partial (max, sum,
// values) per query head, row and split for k_attn_combine.
typedef _Float16 v16h_t __attribute__((ext_vector_type(16)));
typedef _Float16 v8h_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
using d2_hfrag_t = v8h_t;
#else
using d2_hfrag_t = v16h_t;
#endif
__device__ __forceinline__ v16h_t cat16(uint4 x, uint4 y) {
  union {
    uint4 u[2];
    v16h_t v;
  } t;
  t.u[0] = x;
  t.u[1] = y;
  return t.v;
}
constexpr int kQPerKv = 4;  // query heads per tile
template<Shape S>
__global__ void __launch_bounds__(256) k_attn_kv(AttnBatch b) {
  constexpr int kQ = S.q(), kKV = S.kv(),
                kKvShare = S.heads / kQPerKv / S.kv_heads;  // tiles per KV head
  const AttnArgs& a = b.a[blockIdx.z];
  constexpr int NQ = kBlock, NR = kQPerKv, KP = kHead + 8;  // padded K row
  constexpr int SR = NR * NQ + 1;                           // padded score row
  const int kvh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, w = t / 32,
            l = t % 32;
  if (split >= a.nsplits)
    return;
  const int pos = *a.pos;
  const int lo = max(a.first, max(0, pos - a.window));
  const int nctx = pos - lo, nkeys = nctx + kBlock;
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
  d2_hfrag_t bq[8];
  if (w < 4) {
    const float* qp =
        a.q + (size_t)(Rq % NQ) * kQ + (kvh * NR + Rq / NQ) * kHead;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
#if defined(__GFX12__)
      const int half = l >> 4;
      const float4* q4 = (const float4*)(qp + 16 * c + half * 8);
      v8h_t v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float4 x = q4[i];
        v[4 * i] = (_Float16)(x.x * scale);
        v[4 * i + 1] = (_Float16)(x.y * scale);
        v[4 * i + 2] = (_Float16)(x.z * scale);
        v[4 * i + 3] = (_Float16)(x.w * scale);
      }
#else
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
#endif
      bq[c] = v;
    }
  }
  // thread t loads 16 dims (16p..16p+15) of key t / 8 of a tile
  const int lk = t / 8, lp = t % 8;
  const int kv_head = kvh / kKvShare;  // the KV head this tile reads
  uint4 rk[2], rv[2];
  auto fetch = [&](int t0) {
    const int j = t0 + lk;
    if (j < k1 && j < nctx) {
      int c = lo + j;
      if (c >= a.cap)
        c -= a.cap * (c / a.cap);
      const size_t row = (size_t)c * kKV + kv_head * kHead + 16 * lp;
      rk[0] = *(const uint4*)(a.kc + row);
      rk[1] = *(const uint4*)(a.kc + row + 8);
      rv[0] = *(const uint4*)(a.vc + row);
      rv[1] = *(const uint4*)(a.vc + row + 8);
    } else if (j < k1) {
      const size_t row = (size_t)(j - nctx) * kKV + kv_head * kHead + 16 * lp;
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
      const int half = l >> 4;
      v8f_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 8; ++q) {
#if defined(__GFX12__)
        union {
          uint4 u;
          v8h_t v;
        } kf;
        kf.u = *(const uint4*)(kr + 16 * q + half * 8);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf.v, bq[q], c);
#else
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)(kr + 16 * q),
                  *(const uint4*)(kr + 16 * q + 8)),
            bq[q], c);
#endif
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
#if defined(__GFX12__)
        ss[kb * 16 + half * 8 + i][Rq] = c[i];
#else
        ss[kb * 16 + 2 * i + half][Rq] = c[i];
#endif
    }
    __syncthreads();
    const int key = t0 + l;
    const bool valid = key < k1;
    float pr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      // causal: block key key - nctx comes after this row's block row
      const bool seen = valid && !(a.causal && key - nctx > (NR * w + r) % NQ);
      const float x = seen ? ss[l][NR * w + r] : -INFINITY;
      float mt = x;
#pragma unroll
      for (int y = 16; y > 0; y >>= 1)
        mt = fmaxf(mt, d2_xor_lane(mt, y));
      // a causal tile may hold no key of this row yet: m stays -inf
      const float mn = fmaxf(m[r], mt);
      const float al = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
      pr[r] = mn == -INFINITY ? 0.f : __expf(x - mn);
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
    const int R = NR * w + r, h = kvh * NR + R / NQ, row = R % NQ;
    float* e = a.ws + (((size_t)h * nsplits + split) * NQ + row) * (kHead + 2);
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
template<Shape S>
__global__ void __launch_bounds__(128) k_attn_combine2(AttnBatch b) {
  constexpr int kQ = S.q();
  const AttnArgs& a = b.a[blockIdx.z];
  constexpr int NQ = kBlock;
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
    v = fmaxf(v, d2_xor_lane(v, o));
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
// Keys ordered like the floats (larger float, larger key).
__device__ __forceinline__ uint32_t fkey(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}
// Stage 1: the key of each 32-column group's largest value, thread per group
// (float4 loads when rows are 16-byte aligned).
__global__ void __launch_bounds__(256)
    k_tk_gmax(const float* __restrict__ x, int ld, int n, int ng,
              uint32_t* __restrict__ gk) {
  const int row = blockIdx.y, g = blockIdx.x * 256 + threadIdx.x;
  if (g >= ng)
    return;
  const float4* p = (const float4*)(x + (size_t)row * ld + 32 * g);
  float m = -INFINITY;
  if (32 * g + 32 <= n && ld % 4 == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = p[i];
      m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
  } else {
    for (int c = 32 * g; c < min(n, 32 * g + 32); ++c)
      m = fmaxf(m, x[(size_t)row * ld + c]);
  }
  gk[(size_t)row * ng + g] = fkey(m);
}
// The kk-th largest key (1-based) among the keys key(i), i < count, MSB first
// in four 8-bit passes over a 256-bin LDS histogram (1024 threads); *above
// gets the number of keys larger than it.
template<class K>
__device__ uint32_t radix_kth(K key, int count, int kk, unsigned* hist,
                              int* above) {
  __shared__ uint32_t s_prefix;
  __shared__ int s_kk;
  uint32_t prefix = 0, mask = 0;
  int left = kk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (threadIdx.x < 256)
      hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
      const uint32_t x = key(i);
      if ((x & mask) == prefix)
        atomicAdd(&hist[(x >> shift) & 255], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 32) {  // wave 0: bins 8l..8l+7, from the top
      const int l = threadIdx.x;
      unsigned v[8], sum = 0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        v[b] = hist[255 - (8 * l + b)];
        sum += v[b];
      }
      unsigned inc = sum;  // inclusive scan of the lanes' sums
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned t = __shfl_up(inc, o, 32);
        if (l >= o)
          inc += t;
      }
      const unsigned before = inc - sum;
      if (before < (unsigned)left && inc >= (unsigned)left) {
        unsigned run = before;
        for (int b = 0; b < 8; ++b) {
          if (run + v[b] >= (unsigned)left) {
            s_prefix = prefix | ((uint32_t)(255 - (8 * l + b)) << shift);
            s_kk = left - (int)run;
            break;
          }
          run += v[b];
        }
      }
    }
    __syncthreads();
    prefix = s_prefix;
    left = s_kk;
    mask |= 255u << shift;
    __syncthreads();
  }
  *above = kk - left;
  return prefix;
}
// Stage 2, block of 1024 threads per row: T = the KOUT-th largest group
// maximum; every value of the top KOUT is in a group whose maximum is >= T:
// the groups above T (fewer than KOUT) and, by index, at most kTkMaxGroups of
// those equal to T (enough for the lowest ids among ties). Their values go
// to LDS; the KOUT-th largest of them V; the values above V and the lowest
// ids equal to V, ordered.
constexpr int kTkMaxGroups = 256, kTkThreads = 1024, kTkEqList = 1024;
template<int KOUT>
__global__ void __launch_bounds__(kTkThreads)
    k_tk_select(const float* __restrict__ x, int ld, int n, int ng,
                const uint32_t* __restrict__ gk, float* vals, int* ids) {
  __shared__ unsigned hist[256];
  __shared__ uint32_t ck[kTkMaxGroups * 32];
  __shared__ int glist[kTkMaxGroups];
  __shared__ int wsum[2][kTkThreads / 32];
  __shared__ int s_ngl, s_neq;
  __shared__ int eq_list[kTkEqList];
  __shared__ uint32_t sel_k[KOUT];
  __shared__ int sel_i[KOUT];
  const int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
  const uint32_t* g = gk + (size_t)row * ng;
  int gt_groups;
  const uint32_t T =
      radix_kth([&](int i) { return g[i]; }, ng, KOUT, hist, &gt_groups);
  // ordered compaction of the groups (> T first, then == T), thread t owning
  // a contiguous run of groups
  const int per = (ng + kTkThreads - 1) / kTkThreads;
  const int g0 = t * per, g1 = min(ng, g0 + per);
  int ngt = 0, neq = 0;
  for (int i = g0; i < g1; ++i) {
    const uint32_t k = g[i];
    ngt += k > T;
    neq += k == T;
  }
  int pgt = ngt, peq = neq;  // inclusive scans
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up(pgt, o, 32), b = __shfl_up(peq, o, 32);
    if (l >= o) {
      pgt += a;
      peq += b;
    }
  }
  if (l == 31) {
    wsum[0][w] = pgt;
    wsum[1][w] = peq;
  }
  __syncthreads();
  int bgt = 0, beq = 0, tgt = 0;
  for (int i = 0; i < kTkThreads / 32; ++i) {
    if (i < w) {
      bgt += wsum[0][i];
      beq += wsum[1][i];
    }
    tgt += wsum[0][i];
  }
  {
    int ogt = bgt + pgt - ngt, oeq = tgt + beq + peq - neq;
    for (int i = g0; i < g1; ++i) {
      const uint32_t k = g[i];
      if (k > T)
        glist[ogt++] = i;
      else if (k == T && oeq < kTkMaxGroups)
        glist[oeq++] = i;
    }
  }
  if (t == 0) {
    int teq = 0;
    for (int i = 0; i < kTkThreads / 32; ++i)
      teq += wsum[1][i];
    s_ngl = min(kTkMaxGroups, tgt + teq);
  }
  __syncthreads();
  const int ngl = s_ngl, nc = ngl * 32;
  for (int i = t; i < nc; i += kTkThreads) {
    const int c = glist[i / 32] * 32 + i % 32;
    ck[i] = c < n ? fkey(x[(size_t)row * ld + c]) : 0u;
  }
  __syncthreads();
  int nabove;
  const uint32_t V =
      radix_kth([&](int i) { return ck[i]; }, nc, KOUT, hist, &nabove);
  // the values above V, then the lowest ids equal to V
  if (t == 0) {
    s_ngl = 0;
    s_neq = 0;
  }
  __syncthreads();
  for (int i = t; i < nc; i += kTkThreads) {
    const uint32_t k = ck[i];
    const int c = glist[i / 32] * 32 + i % 32;
    if (k > V) {
      const int p = atomicAdd(&s_ngl, 1);
      sel_k[p] = k;
      sel_i[p] = c;
    }
  }
  __syncthreads();
  // the `need` lowest ids equal to V: ranked within a list of them (or
  // against every candidate when the list overflows)
  const int need = KOUT - nabove;  // >= 1
  for (int i = t; i < nc; i += kTkThreads)
    if (ck[i] == V) {
      const int p = atomicAdd(&s_neq, 1);
      if (p < kTkEqList)
        eq_list[p] = glist[i / 32] * 32 + i % 32;
    }
  __syncthreads();
  const int neqv = s_neq;
  if (neqv <= kTkEqList) {
    for (int e = t; e < neqv; e += kTkThreads) {
      const int id = eq_list[e];
      int r = 0;
      for (int j = 0; j < neqv; ++j)
        r += eq_list[j] < id;
      if (r < need) {
        sel_k[nabove + r] = V;
        sel_i[nabove + r] = id;
      }
    }
  } else {
    for (int i = t; i < nc; i += kTkThreads)
      if (ck[i] == V) {
        const int id = glist[i / 32] * 32 + i % 32;
        int r = 0;
        for (int j = 0; j < nc; ++j)
          r += ck[j] == V && glist[j / 32] * 32 + j % 32 < id;
        if (r < need) {
          sel_k[nabove + r] = V;
          sel_i[nabove + r] = id;
        }
      }
  }
  __syncthreads();
  if (t < KOUT) {  // rank sort: larger first, then lower id
    const uint32_t k = sel_k[t];
    const int id = sel_i[t];
    int r = 0;
    for (int j = 0; j < KOUT; ++j)
      r += sel_k[j] > k || (sel_k[j] == k && sel_i[j] < id);
    vals[(size_t)row * KOUT + r] = kfloat(k);
    ids[(size_t)row * KOUT + r] = id;
  }
}

// ---- candidate path walk: block per session, thread per rank dim ------------
// Wave 0 then scores, ranks and samples the 16 candidates one per lane
// (lanes 16-31 mirror 0-15); the order-dependent float sums still run in
// candidate (or score) order, so every value matches a serial walk.
__global__ void __launch_bounds__(256) k_select(float cap, SelectBatch b) {
  __shared__ float red[8][kTopK];
  __shared__ int pred;  // the candidate chosen for the previous proposal
  const SelectSeq& q = b.seq[blockIdx.x];
  const int r = threadIdx.x, w = r / 32, l = r % 32;
  // a proposal's successor rows and hidden value do not depend on the
  // previous pick: the next proposal's load while this one is chosen
  float sf[kTopK], hid = 0.f;
  const auto load = [&](int j) {
#pragma unroll
    for (int c = 0; c < kTopK; ++c)
      sf[c] = q.sf[((size_t)j * kTopK + c) * kRank + r];
    hid = q.hid[j * kRank + r];
  };
  if (q.n > 0)
    load(0);
  for (int j = 0; j < q.n; ++j) {
    const float* pr =
        j == 0 ? q.pa : q.pf + ((size_t)(j - 1) * kTopK + pred) * kRank;
    const float a = pr[r] * hid;
    float v[kTopK];
#pragma unroll
    for (int c = 0; c < kTopK; ++c)
      v[c] = a * sf[c];
    if (j + 1 < q.n)
      load(j + 1);
#pragma unroll
    for (int c = 0; c < kTopK; ++c) {
      const float sv = wsum(v[c]);
      if (l == 0)
        red[w][c] = sv;
    }
    __syncthreads();
    if (w == 0) {
      const int c = l % kTopK;
      float t = 0.f;
      for (int x = 0; x < 8; ++x)
        t += red[x][c];
      const float z = q.vals[j * kTopK + c] + t;
      const float sc = cap > 0.f ? cap * tanhf(z / cap) : z;
      float mx = sc;
#pragma unroll
      for (int o = 8; o > 0; o /= 2)
        mx = fmaxf(mx, d2_xor_lane(mx, o));
      // the first candidate with the best score
      const int best = __ffsll((long long)__ballot(sc == mx && l < kTopK)) - 1;
      const float e = __expf(sc - mx);
      float es = 0.f;
      for (int x = 0; x < kTopK; ++x)
        es += __shfl(e, x, 32);
      int tok;
      float conf;
      int chosen;
      if (q.temperature <= 0.f) {
        tok = q.ids[j * kTopK + best];
        conf = 1.f / es;
        chosen = best;
        // every candidate's mass: a grammar may draft another one
        // (Session::D2Constrain)
        if (l < kTopK)
          q.mass[j * kTopK + c] =
              (unsigned)fminf(e / es * (float)(1u << 24), (float)(1u << 24));
      } else {
        // rank in score order (stable: candidate index among ties)
        int rank = 0;
        for (int x = 0; x < kTopK; ++x) {
          const float o = __shfl(sc, x, 32);
          rank += o > sc || (o == sc && x < c);
        }
        const float tt = q.temperature;
        const float p = __expf((sc - mx) / tt);
        float zs = 0.f;
        for (int x = 0; x < kTopK; ++x)
          zs += __shfl(p, x, 32);
        // top-p over the score order, then min-p against the best
        const int first =
            __ffsll((long long)__ballot(rank == 0 && l < kTopK)) - 1;
        const float p_first = __shfl(p, first, 32);
        float keep_z = 0.f;
        bool cut = false;
        unsigned kept = 0;
        for (int x = 0; x < kTopK; ++x) {
          const int cx =
              __ffsll((long long)__ballot(rank == x && l < kTopK)) - 1;
          const float px = __shfl(p, cx, 32);
          if (cut || px < q.min_p * p_first)
            continue;
          kept |= 1u << cx;
          keep_z += px;
          if (keep_z >= q.top_p * zs)
            cut = true;
        }
        constexpr unsigned kUnits = 1u << 24;
        const float pk = (kept >> c) & 1u ? p : 0.f;
        unsigned m = (unsigned)floorf(pk / keep_z * (float)kUnits);
        m = min(m, kUnits);
        unsigned total = 0;
        for (int x = 0; x < kTopK; ++x)
          total += __shfl(m, x, 32);
        // the remainder (or a rounding excess) to the best candidate: the
        // masses sum to exactly 2^24
        if (c == first)
          m = total > kUnits ? m - (total - kUnits) : m + (kUnits - total);
        const unsigned draw =
            min((unsigned)(q.u[j] * (float)kUnits), kUnits - 1);
        unsigned run = 0;
        int pick = first;
        for (int x = 0; x < kTopK; ++x) {
          run += __shfl(m, x, 32);
          if (draw < run) {
            pick = x;
            break;
          }
        }
        if (l < kTopK)
          q.mass[j * kTopK + c] = m;
        tok = q.ids[j * kTopK + pick];
        conf = (float)__shfl(m, pick, 32) / (float)kUnits;
        chosen = pick;
      }
      if (l < kTopK)
        q.candidates[j * kTopK + c] = q.ids[j * kTopK + c];
      if (l == 0) {
        q.tokens[j] = tok;
        q.conf[j] = conf;
        q.head[j] = 1.f / es;
        pred = chosen;
      }
    }
    __syncthreads();
  }
}

// ---- Q4_K int8 WMMA GEMV ----------------------------------------------------
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// Per-32-element int8 quantization of F16 activations [nrows][K] into the
// WMMA tiles of the DSpark Q8_0 GEMV ([ntiles][K/32][2][16] v4i). The per-row
// values the K-quant GEMVs scale each product by sit where a lane reads its
// rows (2i + half) with one or two 16-byte loads: row r of tile-block tb at
// tb * 16 + (r & 1) * 8 + (r >> 1). qs: the int8 scale; xs: the block's F32
// sum (Q4_K's minimum term); xs16 (may be null): the two 16-value sums
// (Q2_K's), [tb][2][16] in the same order.
typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v8i wmma_iu8(v4i a, v4i b, v8i c, int half) {
#if defined(__GFX12__)
  const v2i a2 = (half == 0) ? v2i{a[0], a[1]} : v2i{a[2], a[3]};
  const v2i b2 = (half == 0) ? v2i{b[0], b[1]} : v2i{b[2], b[3]};
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c,
                                                          false);
#else
  (void)half;
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ size_t row_slot(size_t tb, int r) {
#if defined(__GFX12__)
  return tb * 16 + r;
#else
  return tb * 16 + (r & 1) * 8 + (r >> 1);
#endif
}
__global__ void __launch_bounds__(256)
    k_quant_act(const _Float16* __restrict__ x, int nrows, int K,
                v4i* __restrict__ qa, float* __restrict__ qs,
                float* __restrict__ xs, float* __restrict__ xs16) {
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
      if (xs16) {
        xs16[row_slot(2 * tb, r)] = 0.f;
        xs16[row_slot(2 * tb + 1, r)] = 0.f;
      }
    }
    return;
  }
  const float v = (float)x[(size_t)row * K + b * 32 + l];
  float mx = fabsf(v), s16 = v;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1)
    s16 += d2_xor_lane(s16, o);
  const float sum = s16 + d2_xor_lane(s16, 16);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, d2_xor_lane(mx, o));
  if (xs16 && (l & 15) == 0)
    xs16[row_slot(2 * tb + l / 16, r)] = s16;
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
  float mx = fabsf(v), s16 = v;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1)
    s16 += d2_xor_lane(s16, o);
  const float sum = s16 + d2_xor_lane(s16, 16);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, d2_xor_lane(mx, o));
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
template<int NW, int NTILES, int MAX_I, int ACC_I = MAX_I>
__device__ __forceinline__ void reduce_store(float (&acc)[NTILES][ACC_I],
                                             float* __restrict__ y, int M,
                                             int r0, int nrows, int g0 = 0) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  constexpr int RPT = MAX_I * 2;
  __shared__ float red[NW][RPT][16];
  for (int t = 0; t < NTILES; ++t) {
    if (t > 0)
      __syncthreads();
#if defined(__GFX12__)
    if constexpr (MAX_I == 4) {
      if (half == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          red[wave][i][c16] = acc[t][i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        red[wave][half * 8 + i][c16] = acc[t][i];
    }
#else
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      red[wave][2 * i + half][c16] = acc[t][i];
#endif
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < MAX_I; ++i) {
        const int tr = 2 * i + half, gr = (g0 + t) * 16 + tr;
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
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
  float acc[NTILES][kEffI];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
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
        v8i c = wmma_iu8(qa[tb * 32 + c16], w0, z, half);
        c = wmma_iu8(qa[tb * 32 + c16 + 16], w1, c, half);
        float sa[kEffI], sx[kEffI];
        row_vals<kEffI>(qs, tb, half, sa);
        row_vals<kEffI>(xs, tb, half, sx);
#pragma unroll
        for (int i = 0; i < kEffI; ++i)
          acc[t][i] += ws * sa[i] * (float)c[i] - wm * sx[i];
      }
    }
#undef SB
  }
  reduce_store<NW, NTILES, MAX_I, kEffI>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Q6_K (210 bytes per 256 values: ql[128] low nibbles, qh[64] 2-bit highs,
// 16 int8 scales, F16 d): value 128n + 32r + l (r = 0..3, l = 0..31) is
// ((ql[64n + l + 32(r & 1)] >> 4(r >> 1)) & 15 | ((qh[32n + l] >> 2r) & 3) <<
// 4) - 32 with scale sc[8n + 2r + l / 16]. Each 16 values of a 32-value block
// share one scale: one WMMA per scale, the signed 6-bit values as int8.
typedef int v4i_a2 __attribute__((ext_vector_type(4), aligned(2)));
__device__ __forceinline__ v4i q6_bytes(v4i lo, v4i hb, int r) {
  const int m4 = 0x0F0F0F0F, m2 = 0x03030303, one = 0x01010101;
  const v4i q = ((lo >> (4 * (r >> 1))) & m4) | (((hb >> (2 * r)) & m2) << 4);
  // q - 32 per byte: bit 5 set -> q & 31, else q | 0xE0
  const v4i b5 = (q >> 5) & one;
  return (q & 0x1F1F1F1F) | ((b5 ^ one) * 0xE0);
}
template<int NW, int NTILES, int MAX_I, bool kGroups = false>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q6k(Q4kSet set, int K, const v4i* __restrict__ qa,
               const float* __restrict__ qs, int nrows) {
  // -ffast-math reorders the sum differently in each instance, and a row must
  // round alike in narrow and row-invariant launches.
#pragma clang fp reassociate(off)
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16;
  const int nsb = K / 256, nb = K / 32;
  // kGroups: blockIdx.y is a group of NTILES activation tiles (a
  // row-invariant launch wider than 64 rows); each row computes as in a
  // one-group launch.
  const int g0 = kGroups ? static_cast<int>(blockIdx.y) * NTILES : 0;
  const uint8_t* __restrict__ Wrow = set.w[mi] + (size_t)(r0 + c16) * nsb * 210;
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
  float acc[NTILES][kEffI];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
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
    // (rolled for more than one tile: unrolled, 17 to 64 rows spill)
#pragma unroll(NTILES <= 1 ? 4 : 1)
    for (int r = 0; r < 4; ++r) {
      const int b = sbk * 8 + 4 * n + r;
      int sc0, sc1;
      if constexpr (NTILES <= 1) {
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
        if (kGroups && (g0 + t) * 16 >= nrows)
          continue;
        const size_t tb = (size_t)(g0 + t) * nb + b;
        const v8i c0 = wmma_iu8(qa[tb * 32 + c16], w0, z, half);
        const v8i c1 = wmma_iu8(qa[tb * 32 + c16 + 16], w1, z, half);
        float sa[kEffI];
        row_vals<kEffI>(qs, tb, half, sa);
#pragma unroll
        for (int i = 0; i < kEffI; ++i)
          acc[t][i] += sa[i] * (w0s * (float)c0[i] + w1s * (float)c1[i]);
      }
    }
  }
  reduce_store<NW, NTILES, MAX_I, kEffI>(acc, set.y[mi], set.m[mi], r0, nrows,
                                         g0);
}

// Q2_K (84 bytes per 256 values: 16 scale bytes (4-bit scale | 4-bit min << 4)
// per 16 values, 64 bytes of 2-bit values, F16 d, F16 dmin): value
// 128n + 32j + l (n < 2, j < 4, l < 32) is bits 2j of byte 32n + l, group
// (value / 16). A wave takes one 128-value half (32 bytes) of a superblock:
// its four 32-value activation blocks. Each 2-bit value times its 4-bit
// group scale (<= 45) is the int8 operand, so one chained pair of WMMAs per
// block gives sum(sc q a); the minimum term is dmin (m0 sum(x0..15) + m1
// sum(x16..31)).
// The drafter's Q2_K head is stored tiled (d2::HeadToQ2K): per 16-row block
// and superblock, 1344 bytes: the 2-bit values of half n of the 16 rows
// ([n][row][32]), their scale bytes ([n][row][8]) and d, dmin ([row][4]).
// A wave's load of one half of 16 rows reads 512 contiguous bytes.
struct Q2Tile {
  v4i q0, q1;
  int sw0, sw1, dw;
};
__device__ __forceinline__ Q2Tile q2_tile(const uint8_t* __restrict__ w,
                                          int blk16, int nsb, int sbk, int n,
                                          int c16) {
  const uint8_t* t = w + ((size_t)blk16 * nsb + sbk) * (16 * 84);
  Q2Tile r;
  r.q0 = *(const v4i*)(t + n * 512 + c16 * 32);
  r.q1 = *(const v4i*)(t + n * 512 + c16 * 32 + 16);
  const int2 sc = *(const int2*)(t + 1024 + n * 128 + c16 * 8);
  r.sw0 = sc.x;
  r.sw1 = sc.y;
  r.dw = *(const int*)(t + 1280 + c16 * 4);
  return r;
}
// Bytes (<= 3) of x times sc (<= 15) per byte: the products stay below 256,
// so 16-bit multiplies (full-rate v_pk_mul_lo_u16, two per dword) give them
// without carries. (One 8 x u16 product: per-dword bit casts miscompiled.)
typedef unsigned short v8u16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v4i q2_scaled(v4i x, int sc) {
  const v8u16 m = (unsigned short)sc;
  return __builtin_bit_cast(v4i, __builtin_bit_cast(v8u16, x) * m);
}
// acc + d * sa * c - m0 * xa - m1 * xb with its rounding spelled out:
// -ffast-math reorders the sum differently in each instance, and a row must
// round alike in narrow and row-invariant launches.
__device__ __forceinline__ float q2_add(float acc, float d, float sa, int c,
                                        float m0, float xa, float m1,
                                        float xb) {
#pragma clang fp reassociate(off) contract(off)
  const float ds = d * sa;
  acc = __builtin_fmaf(ds, (float)c, acc);
  return __builtin_fmaf(-m1, xb, __builtin_fmaf(-m0, xa, acc));
}
template<int NW, int NTILES, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q2k(Q4kSet set, int K, const v4i* __restrict__ qa,
               const float* __restrict__ qs, const float* __restrict__ xs16,
               int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16;
  const int nsb = K / 256, nb = K / 32;
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
  float acc[NTILES][kEffI];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x03030303;
  for (int u = wave; u < nsb * 2; u += NW) {
    const int sbk = u >> 1, n = u & 1;
    const Q2Tile tl = q2_tile(set.w[mi], by, nsb, sbk, n, c16);
    const v4i q0 = tl.q0, q1 = tl.q1;
    const int sw[2] = {tl.sw0, tl.sw1};
    const int dw = tl.dw;
    const float d =
        __half2float(__ushort_as_half((unsigned short)(dw & 0xFFFF)));
    const float dmin =
        __half2float(__ushort_as_half((unsigned short)((unsigned)dw >> 16)));
    // (rolled for several tiles: the unrolled loop spills there)
#pragma unroll(NTILES == 1 ? 4 : 1)
    for (int j = 0; j < 4; ++j) {
      const int sc0 = ((j < 2 ? sw[0] : sw[1]) >> (16 * (j & 1))) & 0xFF;
      const int sc1 = ((j < 2 ? sw[0] : sw[1]) >> (16 * (j & 1) + 8)) & 0xFF;
      const float m0 = dmin * (sc0 >> 4), m1 = dmin * (sc1 >> 4);
      const v4i w0 = q2_scaled((q0 >> (2 * j)) & mask, sc0 & 15);
      const v4i w1 = q2_scaled((q1 >> (2 * j)) & mask, sc1 & 15);
      const int b = sbk * 8 + 4 * n + j;
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        const size_t tb = (size_t)t * nb + b;
        v8i c = wmma_iu8(qa[tb * 32 + c16], w0, z, half);
        c = wmma_iu8(qa[tb * 32 + c16 + 16], w1, c, half);
        float sa[kEffI], xa[kEffI], xb[kEffI];
        row_vals<kEffI>(qs, tb, half, sa);
        row_vals<kEffI>(xs16, 2 * tb, half, xa);
        row_vals<kEffI>(xs16, 2 * tb + 1, half, xb);
#pragma unroll
        for (int i = 0; i < kEffI; ++i)
          acc[t][i] = q2_add(acc[t][i], d, sa[i], c[i], m0, xa[i], m1, xb[i]);
      }
    }
  }
  reduce_store<NW, NTILES, MAX_I, kEffI>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Sums the NW waves' accumulators of MT 16-row weight tiles (one activation
// tile) and stores rows < nrows.
template<int NW, int MT, int MAX_I, int ACC_I = MAX_I>
__device__ __forceinline__ void reduce_store_mt(float (&acc)[MT][ACC_I],
                                                float* __restrict__ y, int M,
                                                int r0, int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  constexpr int RPT = MAX_I * 2;
  __shared__ float red[NW][MT][RPT][16];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
#if defined(__GFX12__)
    if constexpr (MAX_I == 4) {
      if (half == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          red[wave][t][i][c16] = acc[t][i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        red[wave][t][half * 8 + i][c16] = acc[t][i];
    }
#else
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      red[wave][t][2 * i + half][c16] = acc[t][i];
#endif
  }
  __syncthreads();
  // thread -> (tile, activation row, column)
  for (int e = threadIdx.x; e < MT * RPT * 16; e += NW * 32) {
    const int t = e / (RPT * 16), tr = (e / 16) % RPT, c = e % 16;
    if (tr < nrows) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w)
        sum += red[w][t][tr][c];
      y[(size_t)tr * M + r0 + 16 * t + c] = sum;
    }
  }
}

// k_gemv_q2k for one activation tile with MT 16-row weight tiles per block:
// each wave's activation loads serve MT weight tiles. Same per-output
// summation order as k_gemv_q2k.
template<int NW, int MT, int MAX_I>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q2k_mt(Q4kSet set, int K, const v4i* __restrict__ qa,
                  const float* __restrict__ qs, const float* __restrict__ xs16,
                  int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16 * MT;
  const int nsb = K / 256;
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
  float acc[MT][kEffI];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int i = 0; i < kEffI; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x03030303;
  for (int u = wave; u < nsb * 2; u += NW) {
    const int sbk = u >> 1, n = u & 1;
    v4i q0[MT], q1[MT];
    int sw0[MT], sw1[MT], dw[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const Q2Tile tl = q2_tile(set.w[mi], r0 / 16 + t, nsb, sbk, n, c16);
      q0[t] = tl.q0;
      q1[t] = tl.q1;
      sw0[t] = tl.sw0;
      sw1[t] = tl.sw1;
      dw[t] = tl.dw;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int b = sbk * 8 + 4 * n + j;
      const v4i a0 = qa[(size_t)b * 32 + c16],
                a1 = qa[(size_t)b * 32 + c16 + 16];
      float sa[kEffI], xa[kEffI], xb[kEffI];
      row_vals<kEffI>(qs, b, half, sa);
      row_vals<kEffI>(xs16, 2 * (size_t)b, half, xa);
      row_vals<kEffI>(xs16, 2 * (size_t)b + 1, half, xb);
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int swj = j < 2 ? sw0[t] : sw1[t];
        const int sc0 = (swj >> (16 * (j & 1))) & 0xFF;
        const int sc1 = (swj >> (16 * (j & 1) + 8)) & 0xFF;
        const float d =
            __half2float(__ushort_as_half((unsigned short)(dw[t] & 0xFFFF)));
        const float dmin = __half2float(
            __ushort_as_half((unsigned short)((unsigned)dw[t] >> 16)));
        const float m0 = dmin * (sc0 >> 4), m1 = dmin * (sc1 >> 4);
        const v4i w0 = q2_scaled((q0[t] >> (2 * j)) & mask, sc0 & 15);
        const v4i w1 = q2_scaled((q1[t] >> (2 * j)) & mask, sc1 & 15);
        v8i c = wmma_iu8(a0, w0, z, half);
        c = wmma_iu8(a1, w1, c, half);
#pragma unroll
        for (int i = 0; i < kEffI; ++i)
          acc[t][i] = q2_add(acc[t][i], d, sa[i], c[i], m0, xa[i], m1, xb[i]);
      }
    }
  }
  reduce_store_mt<NW, MT, MAX_I, kEffI>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Head rows -> Q2_K, block per superblock, thread per value: group of 16 =
// value / 16 (scale (max - min) / 3, minimum -min, both 4-bit against d and
// dmin).
template<RowFormat F>
__global__ void __launch_bounds__(256)
    k_head_to_q2k(const uint8_t* __restrict__ src, int k, uint8_t* dst) {
  __shared__ float scale[16], mins[16];
  __shared__ int scq[16], mq[16];
  __shared__ float dd[2];
  __shared__ uint8_t q[256];
  const int nsb = k / 256;
  const size_t row = blockIdx.x / nsb;
  const int sb = blockIdx.x % nsb, t = threadIdx.x, g = t / 16;
  const float x = row_val<F>(src + row * row_bytes<F>(k), sb * 256 + t);
  float mn = x, mx = x;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    mn = fminf(mn, d2_xor_lane(mn, o));
    mx = fmaxf(mx, d2_xor_lane(mx, o));
  }
  mn = fminf(mn, 0.f);
  if (t % 16 == 0) {
    scale[g] = (mx - mn) / 3.f;
    mins[g] = -mn;
  }
  __syncthreads();
  if (t == 0) {
    float ms = 0.f, mm = 0.f;
    for (int i = 0; i < 16; ++i) {
      ms = fmaxf(ms, scale[i]);
      mm = fmaxf(mm, mins[i]);
    }
    const float d = ms / 15.f, dmin = mm / 15.f;
    dd[0] = d;
    dd[1] = dmin;
    for (int i = 0; i < 16; ++i) {
      scq[i] = d > 0.f ? min(15, (int)__float2int_rn(scale[i] / d)) : 0;
      mq[i] = dmin > 0.f ? min(15, (int)__float2int_rn(mins[i] / dmin)) : 0;
    }
  }
  __syncthreads();
  const __half hd = __float2half(dd[0]), hm = __float2half(dd[1]);
  const float ws = __half2float(hd) * scq[g], wm = __half2float(hm) * mq[g];
  const int v = ws > 0.f ? __float2int_rn((x + wm) / ws) : 0;
  q[t] = (uint8_t)max(0, min(3, v));
  __syncthreads();
  // the tiled layout of q2_tile
  uint8_t* o = dst + ((row / 16) * nsb + sb) * (16 * 84);
  const int rr = (int)(row % 16);
  if (t < 16)
    o[1024 + (t / 8) * 128 + rr * 8 + t % 8] = (uint8_t)(scq[t] | (mq[t] << 4));
  if (t < 64) {
    const int n = t / 32, l = t % 32;
    uint8_t byte = 0;
    for (int j = 0; j < 4; ++j)
      byte |= q[128 * n + 32 * j + l] << (2 * j);
    o[n * 512 + rr * 32 + l] = byte;
  }
  if (t == 0) {
    *(__half*)(o + 1280 + rr * 4) = hd;
    *(__half*)(o + 1280 + rr * 4 + 2) = hm;
  }
}

// A planar head row's (q8_planar.hpp, q6k_planar.hpp) products d * q of code
// l of every 32 values against x, as the stored rows' loops below form them.
template<RowFormat F, int kEmbd>
__device__ __forceinline__ float PlanarHeadDot(const uint8_t* __restrict__ head,
                                               int id,
                                               const _Float16* __restrict__ x,
                                               int l) {
  float acc = 0.f;
  if constexpr (F == RowFormat::kQ6_K) {
    static_assert(kEmbd == qwen4exp_q6p::kCols);
    const auto w = qwen4exp_q6p::RowOf(head, id);
    for (int b = 0; b < kEmbd / 32; ++b)
      acc += qwen4exp_q6p::Value(w, b * 32 + l) * (float)x[b * 32 + l];
  } else {
    const auto w = qwen4exp_q8p::RowOf(head, id, kEmbd / 32);
    for (int b = 0; b < kEmbd / 32; ++b)
      acc += __half2float(qwen4exp_q8p::Scale(qwen4exp_q8p::ScaleBits(w, b))) *
             (float)qwen4exp_q8p::CodeByte(w, b, l) * (float)x[b * 32 + l];
  }
  return acc;
}

// The planar formats of a drafter width: Q8_0 heads, and Q6_K ones of the
// planar layout's width.
template<Shape S, class F>
void AtPlanarFormat(RowFormat fmt, F&& f) {
  if constexpr (S.embd == qwen4exp_q6p::kCols) {
    if (fmt == RowFormat::kQ6_K)
      return f.template operator()<RowFormat::kQ6_K>();
  }
  if (fmt != RowFormat::kQ8_0)
    throw std::runtime_error("dflash2: planar head format");
  f.template operator()<RowFormat::kQ8_0>();
}

// Exact rescoring of shortlisted head rows: wave per (row, candidate), the
// head row against the F16 hidden row: a planar head's (PlanarHeadDot), a
// Q8_0 one's loop, other formats through row_val.
template<Shape S, RowFormat F, bool planar>
__global__ void __launch_bounds__(256)
    k_rescore(const uint8_t* __restrict__ head, const _Float16* __restrict__ h,
              const int* __restrict__ ids, int per_row, int total,
              float* __restrict__ out) {
  constexpr int kEmbd = S.embd;
  const int wid = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (wid >= total)
    return;
  const int r = wid / per_row;
  float acc;
  if constexpr (planar) {
    acc = PlanarHeadDot<F, kEmbd>(head, ids[wid], h + (size_t)r * kEmbd, l);
  } else if constexpr (F == RowFormat::kQ8_0) {
    const uint8_t* w = head + (size_t)ids[wid] * (kEmbd / 32) * 34;
    const _Float16* x = h + (size_t)r * kEmbd;
    acc = 0.f;
    for (int b = 0; b < kEmbd / 32; ++b) {
      const uint8_t* blk = w + b * 34;
      acc += __half2float(*(const __half*)blk) * (float)(int8_t)blk[2 + l] *
             (float)x[b * 32 + l];
    }
  } else {
    const uint8_t* w = head + (size_t)ids[wid] * row_bytes<F>(kEmbd);
    const _Float16* x = h + (size_t)r * kEmbd;
    acc = 0.f;
    for (int b = 0; b < kEmbd / 32; ++b)
      acc += row_val<F>(w, b * 32 + l) * (float)x[b * 32 + l];
  }
  acc = wsum(acc);
  if (l == 0)
    out[wid] = acc;
}

// The table rows' exact scores: wave per (row, table entry).
template<Shape S, RowFormat F, bool planar>
__global__ void __launch_bounds__(256)
    k_rescore_table(const uint8_t* __restrict__ head,
                    const _Float16* __restrict__ h, TableBatch tb,
                    float* __restrict__ out) {
  constexpr int kEmbd = S.embd;
  const int g = blockIdx.y, l = threadIdx.x % 32;
  const TableSeq& q = tb.seq[g];
  const int cnt = q.count_ptr ? *q.count_ptr : q.count;
  const int wid = blockIdx.x * 8 + threadIdx.x / 32;
  if (wid >= q.rows * cnt)
    return;
  const int r = q.row0 + wid / cnt, c = wid % cnt;
  float acc;
  if constexpr (planar) {
    acc = PlanarHeadDot<F, kEmbd>(head, q.ids[c], h + (size_t)r * kEmbd, l);
  } else if constexpr (F == RowFormat::kQ8_0) {
    const uint8_t* w = head + (size_t)q.ids[c] * (kEmbd / 32) * 34;
    const _Float16* x = h + (size_t)r * kEmbd;
    acc = 0.f;
    for (int b = 0; b < kEmbd / 32; ++b) {
      const uint8_t* blk = w + b * 34;
      acc += __half2float(*(const __half*)blk) * (float)(int8_t)blk[2 + l] *
             (float)x[b * 32 + l];
    }
  } else {
    const uint8_t* w = head + (size_t)q.ids[c] * row_bytes<F>(kEmbd);
    const _Float16* x = h + (size_t)r * kEmbd;
    acc = 0.f;
    for (int b = 0; b < kEmbd / 32; ++b)
      acc += row_val<F>(w, b * 32 + l) * (float)x[b * 32 + l];
  }
  acc = wsum(acc);
  if (l == 0)
    out[(size_t)r * kTableRows + c] = acc;
}

// The 16 best of each row's `kShortlist` (value, id) pairs, and of its
// table's (TableBatch: none for rows outside it): wave per row.
__global__ void __launch_bounds__(32)
    k_top16_of_list(const float* __restrict__ v, const int* __restrict__ id,
                    const float* __restrict__ tab, TableBatch tb, float* vals,
                    int* ids) {
  constexpr int P = kShortlist / 32;
  const int row = blockIdx.x, l = threadIdx.x;
  int tn = 0;
  const int* tid = nullptr;
  for (int g = 0; g < tb.count; ++g)
    if (row >= tb.seq[g].row0 && row < tb.seq[g].row0 + tb.seq[g].rows) {
      tn = tb.seq[g].count_ptr ? *tb.seq[g].count_ptr : tb.seq[g].count;
      tid = tb.seq[g].ids;
    }
  const float* tv = tab + (size_t)row * kTableRows;
  float cv[P];
  int ci[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    cv[p] = v[row * kShortlist + l + 32 * p];
    ci[p] = id[row * kShortlist + l + 32 * p];
  }
  float lv = INFINITY;
  int li = -1;
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int p = 0; p < P; ++p)
      if (before(lv, li, cv[p], ci[p]) && before(cv[p], ci[p], bv, bi)) {
        bv = cv[p];
        bi = ci[p];
      }
    for (int t = l; t < tn; t += 32) {
      const float x = tv[t];
      const int xi = tid[t];
      if (before(lv, li, x, xi) && before(x, xi, bv, bi)) {
        bv = x;
        bi = xi;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = d2_xor_lane(bv, o);
      const int oi = d2_xor_lane(bi, o);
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

}  // namespace

void RmsNorm(hipStream_t s, const Shape& sh, const float* x, const float* w,
             float* out, _Float16* out16, int n, float eps, const KqOut& q) {
  AtShape(sh, [&]<Shape S>() {
    k_rms<S><<<n, 256, 0, s>>>(x, w, out, out16, eps, q);
  });
  Chk("rms");
}
void Embed(hipStream_t s, const Shape& sh, const void* token_embd,
           RowFormat fmt, const int* anchor, const float* mask, const float* w,
           float* x, float* h, _Float16* h16, int sessions, float eps,
           const KqOut& q) {
  AtShape(sh, [&]<Shape S>() {
    AtFormat(fmt, [&]<RowFormat F>() {
      k_embed<S, F><<<kBlock * sessions, 256, 0, s>>>(
          static_cast<const uint8_t*>(token_embd), anchor, mask, w, x, h, h16,
          eps, q);
    });
  });
  Chk("embed");
}
void EmbedRow(hipStream_t s, const Shape& sh, const void* token_embd,
              RowFormat fmt, const int* id, float* x) {
  AtShape(sh, [&]<Shape S>() {
    AtFormat(fmt, [&]<RowFormat F>() {
      k_embed_row<S, F>
          <<<1, 256, 0, s>>>(static_cast<const uint8_t*>(token_embd), id, x);
    });
  });
  Chk("embed row");
}
void QuantF32(hipStream_t s, const float* x, int n, int k, const KqOut& q,
              int row0) {
  if (k % 256 != 0)
    throw std::runtime_error("dflash2: quant shape");
  k_quant_f32<<<(unsigned)((size_t)n * k / 256), 256, 0, s>>>(x, k, q, row0);
  Chk("quant f32");
}
void KvStore5(hipStream_t s, const Shape& sh, const KvStore5Args& a) {
  if (a.layers < 1 || a.layers > 5)
    throw std::runtime_error("dflash2: kv store layers");
  AtShape(sh, [&]<Shape S>() {
    k_kv_store5<S><<<dim3(a.n, S.kv_heads, a.layers), 64, 0, s>>>(a);
  });
  Chk("kv store");
}
void DynConv(hipStream_t s, const Shape& sh, const float* x, const float* coef,
             const float* base, int side, float* out, _Float16* out16, int n,
             const KqOut& q) {
  AtShape(sh, [&]<Shape S>() {
    k_dynconv<S><<<(n * S.embd + 255) / 256, 256, 0, s>>>(x, coef, base, side,
                                                          out, out16, n, q);
  });
  Chk("dynconv");
}
void ConvAddNorm(hipStream_t s, const Shape& sh, const float* y,
                 const float* coef, const float* base, float* x, const float* w,
                 float* h, _Float16* h16, int n, float eps, const KqOut& q) {
  AtShape(sh, [&]<Shape S>() {
    k_conv_add_norm<S><<<n, S.embd / CanPer(S.embd), 0, s>>>(y, coef, base, x,
                                                             w, h, h16, eps, q);
  });
  Chk("conv add norm");
}
void Swiglu(hipStream_t s, const Shape& sh, const float* g, const float* u,
            _Float16* out16, int n, const KqOut& q) {
  AtShape(sh, [&]<Shape S>() {
    k_swiglu<S><<<(n + 255) / 256, 256, 0, s>>>(g, u, out16, n, q);
  });
  Chk("swiglu");
}
void QkNormRope(hipStream_t s, const Shape& sh, float* q, float* k,
                const float* qnorm, const float* knorm, const int* pos,
                float theta, float eps, int sessions) {
  QkBatch b{q, k, qnorm, knorm, pos, theta, eps};
  AtShape(sh, [&]<Shape S>() {
    k_qk<S><<<dim3(kBlock, S.heads + S.kv_heads, sessions), 64, 0, s>>>(b);
  });
  Chk("qk");
}
void Attn(hipStream_t s, const Shape& sh, const AttnBatch& b) {
  if (b.count < 1 || b.count > kMaxSelect)
    throw std::runtime_error("dflash2: bad attention batch");
  int splits = 1;
  for (int i = 0; i < b.count; ++i)
    splits = b.a[i].nsplits > splits ? b.a[i].nsplits : splits;
  AtShape(sh, [&]<Shape S>() {
    k_attn_kv<S><<<dim3(S.heads / kQPerKv, splits, b.count), 256, 0, s>>>(b);
    k_attn_combine2<S><<<dim3(S.heads, kBlock, b.count), 128, 0, s>>>(b);
  });
  Chk("attn");
}
void TopK(hipStream_t s, const float* logits, int ld, int n, int rows,
          float* ws, float* vals, int* ids, int kout) {
  const int ng = (n + 31) / 32;
  uint32_t* gk = reinterpret_cast<uint32_t*>(ws);
  k_tk_gmax<<<dim3((ng + 255) / 256, rows), 256, 0, s>>>(logits, ld, n, ng, gk);
  if (kout == kShortlist)
    k_tk_select<kShortlist>
        <<<rows, kTkThreads, 0, s>>>(logits, ld, n, ng, gk, vals, ids);
  else
    k_tk_select<kTopK>
        <<<rows, kTkThreads, 0, s>>>(logits, ld, n, ng, gk, vals, ids);
  Chk("topk");
}
void Select(hipStream_t s, float cap, const SelectBatch& b) {
  if (b.count < 1 || b.count > kMaxSelect)
    throw std::runtime_error("dflash2: bad selector batch");
  k_select<<<b.count, 256, 0, s>>>(cap, b);
  Chk("select");
}
__global__ void __launch_bounds__(256)
    k_dequant256(int type, const uint8_t* __restrict__ w,
                 const int* __restrict__ ids, float* out) {
  const int i = blockIdx.x, t = threadIdx.x;
  float y;
  if (type == 12) {  // Q4_K: d, dmin, scales[12], qs[128]
    const uint8_t* b = w + (size_t)ids[i] * 144;
    const float d = __half2float(*(const __half*)b);
    const float dm = __half2float(*(const __half*)(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    const int j = t / 64, hi = (t % 64) / 32, l = t % 32, is = 2 * j + hi;
    int s6, m6;
    if (is < 4) {
      s6 = sc[is] & 63;
      m6 = sc[is + 4] & 63;
    } else {
      s6 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
      m6 = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
    }
    const int q = hi ? qs[32 * j + l] >> 4 : qs[32 * j + l] & 0xF;
    y = d * s6 * q - dm * m6;
  } else {  // Q6_K: ql[128], qh[64], scales[16], d
    const uint8_t* b = w + (size_t)ids[i] * 210;
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    const float d = __half2float(*(const __half*)(b + 208));
    const int n = t / 128, r = t % 128, part = r / 32, l = r % 32;
    const uint8_t* L = ql + 64 * n;
    const uint8_t* H = qh + 32 * n;
    int q;
    switch (part) {
      case 0:
        q = (L[l] & 0xF) | (((H[l] >> 0) & 3) << 4);
        break;
      case 1:
        q = (L[l + 32] & 0xF) | (((H[l] >> 2) & 3) << 4);
        break;
      case 2:
        q = (L[l] >> 4) | (((H[l] >> 4) & 3) << 4);
        break;
      default:
        q = (L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4);
        break;
    }
    y = d * sc[8 * n + l / 16 + 2 * part] * (q - 32);
  }
  out[(size_t)i * 256 + t] = y;
}
void DequantRows256(hipStream_t s, int type, const void* w, const int* ids,
                    int n, float* out) {
  if (type != 12 && type != 14)
    throw std::runtime_error("dflash2: codebook type");
  if (n <= 0)
    return;
  k_dequant256<<<n, 256, 0, s>>>(type, static_cast<const uint8_t*>(w), ids,
                                 out);
  Chk("dequant rows");
}
template<Shape S>
__global__ void __launch_bounds__(256)
    k_store_ring(const uint4* __restrict__ src, uint4* ring, int cap,
                 int pos0) {
  constexpr int kVec = S.embd * 2 / 16;  // uint4 per row
  const int r = blockIdx.x;
  uint4* dst = ring + (size_t)((pos0 + r) % cap) * kVec;
  for (int i = threadIdx.x; i < kVec; i += 256)
    dst[i] = src[(size_t)r * kVec + i];
}
void StoreRing(hipStream_t s, const Shape& sh, const _Float16* src,
               _Float16* ring, int cap, int pos0, int n) {
  if (n <= 0)
    return;
  AtShape(sh, [&]<Shape S>() {
    k_store_ring<S><<<n, 256, 0, s>>>(reinterpret_cast<const uint4*>(src),
                                      reinterpret_cast<uint4*>(ring), cap,
                                      pos0);
  });
  Chk("store ring");
}
__global__ void __launch_bounds__(256)
    k_hc_mean(const float* __restrict__ res, int hidden, int row0,
              _Float16* out, int ld, int slot) {
  const int r = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 2;  // two channels
  const float* x = res + (size_t)(row0 + r) * 4 * hidden + c;
  float2 a = *(const float2*)x;
#pragma unroll
  for (int st = 1; st < 4; ++st) {
    const float2 b = *(const float2*)(x + (size_t)st * hidden);
    a.x += b.x;
    a.y += b.y;
  }
  _Float16* o = out + (size_t)r * ld + (size_t)slot * hidden + c;
  o[0] = (_Float16)(a.x * 0.25f);
  o[1] = (_Float16)(a.y * 0.25f);
}
void HcMean(hipStream_t s, int hidden, const float* res, int row0, int n,
            _Float16* out, int ld, int slot) {
  if (n <= 0)
    return;
  if (hidden % 512 != 0)
    throw std::runtime_error("dflash2: feature width");
  k_hc_mean<<<dim3(hidden / 512, n), 256, 0, s>>>(res, hidden, row0, out, ld,
                                                  slot);
  Chk("hc mean");
}
__global__ void __launch_bounds__(256)
    k_mixed_feature(const float* __restrict__ mixed, int hidden, int row0,
                    _Float16* out, int ld, int slot) {
  const int r = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 2;  // two channels
  const float2 a = *(const float2*)(mixed + (size_t)(row0 + r) * hidden + c);
  _Float16* o = out + (size_t)r * ld + (size_t)slot * hidden + c;
  o[0] = (_Float16)a.x;
  o[1] = (_Float16)a.y;
}
void MixedFeature(hipStream_t s, int hidden, const float* mixed, int row0,
                  int n, _Float16* out, int ld, int slot) {
  if (n <= 0)
    return;
  if (hidden % 512 != 0)
    throw std::runtime_error("dflash2: feature width");
  k_mixed_feature<<<dim3(hidden / 512, n), 256, 0, s>>>(mixed, hidden, row0,
                                                        out, ld, slot);
  Chk("mixed feature");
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

}  // namespace gufo::models::qwen4exp::d2

namespace gufo::models::qwen4exp::d2 {
namespace {
// f.template operator()<NW, NTILES, MAX_I>() for `nrows` activation rows.
// k_gemv_q4k with MT 16-row weight tiles per block (each activation
// fragment serves MT tiles) over NT 16-row activation tiles: a wave loads
// its unit's weights first, and every thread shares the final sums. One
// tile of each (up to 16 rows) beats k_gemv_q4k by 5% on the drafter's
// 8-row GEMVs; more weight tiles lose (registers), and k_gemv_q4k stays
// faster from 32 rows.
template<int NW, int MT, int NT, int MAX_I, bool kGroups = false>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_q4k_mt(Q4kSet set, int K, const v4i* __restrict__ qa,
                  const float* __restrict__ qs, const float* __restrict__ xs,
                  int nrows) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c16 = lane & 15, half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const int r0 = by * 16 * MT;
  const int nsb = K / 256, nb = K / 32, nunits = nsb * 4;
  const size_t rowb = (size_t)nsb * 144;
  // kGroups: blockIdx.y is a group of NT activation tiles (a row-invariant
  // launch wider than 64 rows); each row computes as in a one-group launch.
  const int g0 = kGroups ? static_cast<int>(blockIdx.y) * NT : 0;
  const uint8_t* __restrict__ Wrow = set.w[mi] + (size_t)(r0 + c16) * rowb;
#if defined(__GFX12__)
  constexpr int kEffI = 8;
#else
  constexpr int kEffI = MAX_I;
#endif
  float acc[MT][NT][kEffI];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int a = 0; a < NT; ++a)
#pragma unroll
      for (int i = 0; i < kEffI; ++i)
        acc[t][a][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x0F0F0F0F;
  for (int u = wave; u < nunits; u += NW) {
    const int sbk = u >> 2, p = u & 3;
    v4i hd[MT], q0[MT], q1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint8_t* blk = Wrow + (size_t)t * 16 * rowb + (size_t)sbk * 144;
      hd[t] = *(const v4i*)blk;
      q0[t] = *(const v4i*)(blk + 16 + 32 * p);
      q1[t] = *(const v4i*)(blk + 32 + 32 * p);
    }
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int j = 2 * p + hi;
      const int b = sbk * 8 + j;
      float ws[MT], wm[MT];
      v4i w0[MT], w1[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const float d =
            __half2float(__ushort_as_half((unsigned short)(hd[t].x & 0xFFFF)));
        const float dmin = __half2float(
            __ushort_as_half((unsigned short)((unsigned)hd[t].x >> 16)));
        const int sw[3] = {hd[t].y, hd[t].z, hd[t].w};
#define SB(i) ((sw[(i) >> 2] >> (8 * ((i) & 3))) & 0xFF)
        int scj, mj;
        if (j < 4) {
          scj = SB(j) & 63;
          mj = SB(j + 4) & 63;
        } else {
          scj = (SB(j + 4) & 0xF) | ((SB(j - 4) >> 6) << 4);
          mj = (SB(j + 4) >> 4) | ((SB(j) >> 6) << 4);
        }
#undef SB
        ws[t] = d * scj;
        wm[t] = dmin * mj;
        w0[t] = hi ? (q0[t] >> 4) & mask : q0[t] & mask;
        w1[t] = hi ? (q1[t] >> 4) & mask : q1[t] & mask;
      }
#pragma unroll
      for (int a = 0; a < NT; ++a) {
        if (kGroups && (g0 + a) * 16 >= nrows)
          continue;
        const size_t tb = (size_t)(g0 + a) * nb + b;
        const v4i a0 = qa[tb * 32 + c16], a1 = qa[tb * 32 + c16 + 16];
        float sa[kEffI], sx[kEffI];
        row_vals<kEffI>(qs, tb, half, sa);
        row_vals<kEffI>(xs, tb, half, sx);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          v8i c = wmma_iu8(a0, w0[t], z, half);
          c = wmma_iu8(a1, w1[t], c, half);
#pragma unroll
          for (int i = 0; i < kEffI; ++i)
            // Spelled-out roundings: fast-math would contract this sum
            // differently per tile shape, and a row must round alike in
            // every launch (GemvK's row_invariant).
            acc[t][a][i] = __fmaf_rn(__fmul_rn(ws[t], sa[i]), (float)c[i],
                                     __fmaf_rn(-wm[t], sx[i], acc[t][a][i]));
        }
      }
    }
  }
  // reduce over the waves: thread -> (weight tile, activation row, column)
  constexpr int RPT = MAX_I * 2;
  __shared__ float red[NW][MT][RPT][16];
  float* y = set.y[mi];
  const int M = set.m[mi];
#pragma unroll
  for (int a = 0; a < NT; ++a) {
    if (a > 0)
      __syncthreads();
#pragma unroll
    for (int t = 0; t < MT; ++t) {
#if defined(__GFX12__)
      if constexpr (MAX_I == 4) {
        if (half == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            red[wave][t][i][c16] = acc[t][a][i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          red[wave][t][half * 8 + i][c16] = acc[t][a][i];
      }
#else
#pragma unroll
      for (int i = 0; i < MAX_I; ++i)
        red[wave][t][2 * i + half][c16] = acc[t][a][i];
#endif
    }
    __syncthreads();
    for (int e = threadIdx.x; e < MT * RPT * 16; e += NW * 32) {
      const int t = e / (RPT * 16), tr = (e / 16) % RPT, c = e % 16;
      const int gr = (g0 + a) * 16 + tr;
      if (gr < nrows) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w)
          sum += red[w][t][tr][c];
        y[(size_t)gr * M + r0 + 16 * t + c] = sum;
      }
    }
  }
}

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
// Halves every matrix's 16-row block count for MT = 2 launches; false, with
// `set` unchanged, when one has an odd count.
bool PairTiles(Q4kSet& set) {
  for (int i = 0; i < set.n; ++i)
    if (set.blocks[i] % 2 != 0)
      return false;
  for (int i = 0; i < set.n; ++i)
    set.blocks[i] /= 2;
  return true;
}
}  // namespace
void GemvK(hipStream_t s, int type, int n, const void* const* w, const int* m,
           int k, const _Float16* x, float* const* y, int nrows, void* qa,
           float* qs, float* xs, float* xs16, bool quantized,
           bool row_invariant) {
  if (type != 10 && type != 12 && type != 14)
    throw std::runtime_error("dflash2: k-quant gemv type");
  // Past 64 rows only row-invariant Q4_K / Q6_K launches (context encoding):
  // groups of four 16-row tiles along grid y, each row as in a 64-row launch.
  if (nrows < 1 || nrows > (row_invariant ? kMaxGemvRows : 64) ||
      (nrows > 64 && type == 10) || k % 256 != 0 || n < 1 || n > kMaxGemvMats)
    throw std::runtime_error("dflash2: k-quant gemv shape");
  const unsigned groups = static_cast<unsigned>((nrows + 63) / 64);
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
    k_quant_act<<<(qwarps + 7) / 8, 256, 0, s>>>(x, nrows, k, qap, qs, xs,
                                                 type == 10 ? xs16 : nullptr);
  // gfx1151, measured at K 2560 / 4096 / 7680 (cold weights): Q4_K up to 16
  // rows keeps 8 waves per 16-row tile; wider Q4_K and every Q6_K launch
  // take 4 (64 rows: gate/up 284 -> 266 us, Q6_K down 166 -> 153 us). The
  // Q2_K head's 20 128-value units per row take 4 waves up to 8 rows (6 left
  // waves with 3 or 4 units: 448 -> 392 us) and 2 beyond (56 rows: 1947 ->
  // 1589 us).
  constexpr int NW = 8, Q2NW = 4, Q2NWB = 2, NW4 = 8, NW4B = 4, NW6 = 4;
  if (type == 10) {  // Q2_K
    // up to 8 rows: two weight tiles per block (activation loads serve both;
    // more tiles cost registers)
    constexpr int Q2MT = 2;
    bool mt_ok = true;
    for (int i = 0; i < n; ++i)
      mt_ok = mt_ok && set.blocks[i] % Q2MT == 0;
    if (nrows <= 8 && mt_ok) {
      for (int i = 0; i < n; ++i)
        set.blocks[i] /= Q2MT;
      k_gemv_q2k_mt<Q2NW, Q2MT, 4>
          <<<blocks / Q2MT, Q2NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    } else if (nrows <= 8 || row_invariant)
      // four waves at every width: two would sum a row in another order
      LaunchRows<Q2NW>(nrows, [&]<int W, int T, int I>() {
        k_gemv_q2k<W, T, I>
            <<<blocks, W * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
      });
    else if (nrows <= 16)
      k_gemv_q2k<Q2NWB, 1, 8>
          <<<blocks, Q2NWB * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else if (nrows <= 32)
      k_gemv_q2k<Q2NWB, 2, 8>
          <<<blocks, Q2NWB * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else if (nrows <= 48)
      k_gemv_q2k<Q2NWB, 3, 8>
          <<<blocks, Q2NWB * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else
      k_gemv_q2k<Q2NWB, 4, 8>
          <<<blocks, Q2NWB * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    Chk("q2k gemv");
    return;
  }
  if (type == 14) {  // Q6_K
    if (groups > 1)
      k_gemv_q6k<NW6, 4, 8, true>
          <<<dim3(blocks, groups), NW6 * 32, 0, s>>>(set, k, qap, qs, nrows);
    else
      LaunchRows<NW6>(nrows, [&]<int W, int T, int I>() {
        k_gemv_q6k<W, T, I><<<blocks, W * 32, 0, s>>>(set, k, qap, qs, nrows);
      });
    Chk("q6k gemv");
    return;
  }
  if (row_invariant && nrows > 16) {
    // The eight-wave kernel over two to four 16-row activation tiles: each
    // row keeps the narrow launches' wave split and reduction order.
    if (nrows <= 32)
      k_gemv_q4k_mt<NW4, 1, 2, 8>
          <<<blocks, NW4 * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
    else if (nrows <= 48)
      k_gemv_q4k_mt<NW4, 1, 3, 8>
          <<<blocks, NW4 * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
    else if (groups > 1 && PairTiles(set))
      // Two weight tiles per block halve the activation reads of a launch
      // this wide; every output keeps its tile's arithmetic.
      k_gemv_q4k_mt<NW4, 2, 4, 8, true>
          <<<dim3(blocks / 2, groups), NW4 * 32, 0, s>>>(set, k, qap, qs, xs,
                                                         nrows);
    else if (groups > 1)
      k_gemv_q4k_mt<NW4, 1, 4, 8, true>
          <<<dim3(blocks, groups), NW4 * 32, 0, s>>>(set, k, qap, qs, xs,
                                                     nrows);
    else
      k_gemv_q4k_mt<NW4, 1, 4, 8>
          <<<blocks, NW4 * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  } else if (nrows <= 8)
    k_gemv_q4k_mt<NW4, 1, 1, 4>
        <<<blocks, NW4 * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else if (nrows <= 16)
    k_gemv_q4k_mt<NW4, 1, 1, 8>
        <<<blocks, NW4 * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else
    LaunchRows<NW4B>(nrows, [&]<int W, int T, int I>() {
      k_gemv_q4k<W, T, I><<<blocks, W * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
    });
  Chk("q4k gemv");
}
}  // namespace gufo::models::qwen4exp::d2

namespace gufo::models::qwen4exp::d2 {}  // namespace gufo::models::qwen4exp::d2

namespace gufo::models::qwen4exp::d2 {
void HeadToQ2K(hipStream_t s, const void* src, RowFormat fmt, int rows, int k,
               void* dst) {
  if (k % 256 != 0 || rows < 1 || rows % 16 != 0 || fmt == RowFormat::kBF16)
    throw std::runtime_error("dflash2: q2k requant shape");
  AtFormat(fmt, [&]<RowFormat F>() {
    k_head_to_q2k<F><<<rows*(k / 256), 256, 0, s>>>(
        static_cast<const uint8_t*>(src), k, static_cast<uint8_t*>(dst));
  });
  Chk("q2k requant");
}
void Rescore(hipStream_t s, const Shape& sh, const void* head, RowFormat fmt,
             bool planar, const _Float16* h, const int* ids, int rows,
             float* out) {
  const int total = rows * kShortlist;
  AtShape(sh, [&]<Shape S>() {
    if (planar)
      AtPlanarFormat<S>(fmt, [&]<RowFormat F>() {
        k_rescore<S, F, true><<<(total + 7) / 8, 256, 0, s>>>(
            static_cast<const uint8_t*>(head), h, ids, kShortlist, total, out);
      });
    else
      AtFormat(fmt, [&]<RowFormat F>() {
        k_rescore<S, F, false><<<(total + 7) / 8, 256, 0, s>>>(
            static_cast<const uint8_t*>(head), h, ids, kShortlist, total, out);
      });
  });
  Chk("rescore");
}
void Top16OfList(hipStream_t s, const float* v, const int* id, int rows,
                 float* vals, int* ids) {
  k_top16_of_list<<<rows, 32, 0, s>>>(v, id, nullptr, TableBatch{}, vals, ids);
  Chk("top16 of list");
}
void RescoreTable(hipStream_t s, const Shape& sh, const void* head,
                  RowFormat fmt, bool planar, const _Float16* h,
                  const TableBatch& b, float* out) {
  if (b.count < 1 || b.count > kMaxSelect)
    throw std::runtime_error("dflash2: bad table batch");
  int waves = 0;
  for (int g = 0; g < b.count; ++g) {
    if (b.seq[g].count < 0 || b.seq[g].count > kTableRows)
      throw std::runtime_error("dflash2: bad table");
    const int w = b.seq[g].rows * b.seq[g].count;
    waves = w > waves ? w : waves;
  }
  if (waves == 0)
    return;
  AtShape(sh, [&]<Shape S>() {
    if (planar)
      AtPlanarFormat<S>(fmt, [&]<RowFormat F>() {
        k_rescore_table<S, F, true>
            <<<dim3((waves + 7) / 8, b.count), 256, 0, s>>>(
                static_cast<const uint8_t*>(head), h, b, out);
      });
    else
      AtFormat(fmt, [&]<RowFormat F>() {
        k_rescore_table<S, F, false>
            <<<dim3((waves + 7) / 8, b.count), 256, 0, s>>>(
                static_cast<const uint8_t*>(head), h, b, out);
      });
  });
  Chk("rescore table");
}
void Top16OfListTable(hipStream_t s, const float* v, const int* id,
                      const float* tab, const TableBatch& b, int rows,
                      float* vals, int* ids) {
  k_top16_of_list<<<rows, 32, 0, s>>>(v, id, tab, b, vals, ids);
  Chk("top16 of list");
}
}  // namespace gufo::models::qwen4exp::d2
