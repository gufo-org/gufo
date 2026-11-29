// Kernels of the Inkling 2 Mini DSpark drafter. The drafter only proposes
// tokens: the target verifies every one of them exactly, so these kernels are
// written for speed and plain F32 arithmetic, not for a fixed rounding order.
// One exception: q8_rescore reproduces the proposal head's logits of
// k_gemv_wmma and k_lr_logits8_batch bit for bit, so a sketched greedy
// proposal picks the dense head's token; change those three together.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/dspark.hpp"

namespace gufo::models::inkling2::dsp {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark ") + what + ": " +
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
__device__ __forceinline__ float bf16f(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}

// k_quant_q8 of one 32-value block held by a wave (lane l: value l): the same
// int8 values and scale, stored at row `row` of the [ntiles][K/32][2][16] v4i
// and [ntiles][K/32][16] layout. Lets a producer quantize its own output.
__device__ __forceinline__ void quant_q8_block(_Float16 x16, int row, int b,
                                               int nb, const QuantOut& q) {
  const int l = threadIdx.x % 32;
  const float v = (float)x16;
  float mx = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  const float sc = mx > 0.f ? mx / 127.f : 0.f;
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  const int tile = row / 16, r = row % 16;
  const size_t qbase = ((size_t)tile * nb + b) * 32 + r + (l >= 16 ? 16 : 0);
  ((int8_t*)q.qa)[qbase * 16 + (l % 16)] = (int8_t)__float2int_rn(v * inv);
  if (l == 0)
    q.qs[((size_t)tile * nb + b) * 16 + r] = sc;
}

// ---- feature mixes: block per (row, j) -------------------------------------
__global__ void __launch_bounds__(256) k_mix(MixArgs a) {
  __shared__ float red[8];
  const int r = blockIdx.x, j = blockIdx.y;
  const float* f = a.feat + (size_t)r * 4 * kEmbd;
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    float x = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      x += a.alpha[j][i] * f[(size_t)i * kEmbd + c];
    v[t] = x;
    ss += x * x;
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + a.eps);
  float* o = a.out + ((size_t)r * 4 + j) * kEmbd;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const float y = v[t] * inv * a.w[j][c];
    o[c] = y;
    if (j < 3)
      a.out16[((size_t)j * (a.ld16 ? a.ld16 : a.n) + r) * kEmbd + c] =
          (_Float16)y;
  }
}

// NeoX rotation of one 128-dim head held as lane values d and d + 64
// (lanes 0..63 of a 64-thread group), position p.
__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p,
                                          float theta) {
  const float inv = powf(theta, -(2.f * d) / kHead);
  float sn, cs;
  sincosf(p * inv, &sn, &cs);
  const float a = x0, b = x1;
  x0 = a * cs - b * sn;
  x1 = b * cs + a * sn;
}

// ---- context K/V store: block per (row, kv head), 64 threads ---------------
__global__ void __launch_bounds__(64) k_kv_store(KvStoreArgs a) {
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float* kr = a.k + (size_t)r * a.ldk + h * kHead;
  float x0 = kr[d], x1 = kr[d + 64];
  float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + a.eps);
  x0 = x0 * inv * a.knorm[d];
  x1 = x1 * inv * a.knorm[d + 64];
  const int p = a.pos0 + r;
  rope_pair(x0, x1, d, p, a.theta);
  const size_t row = (size_t)(p % a.cap) * kKV + h * kHead;
  a.kc[row + d] = (_Float16)x0;
  a.kc[row + d + 64] = (_Float16)x1;
  const float* vr = a.v + (size_t)r * a.ldv + h * kHead;
  a.vc[row + d] = (_Float16)vr[d];
  a.vc[row + d + 64] = (_Float16)vr[d + 64];
}

// ---- block embedding + first norm: block per row ---------------------------
__global__ void __launch_bounds__(256)
    k_embed(const uint8_t* __restrict__ emb, const float* __restrict__ tnorm,
            const int* __restrict__ anchor, const float* __restrict__ mask,
            const float* __restrict__ w, float* x, float* h, _Float16* h16,
            float eps, QuantOut q) {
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
    if (q.qa != nullptr)
      quant_q8_block((_Float16)y, q.row0 + r, c / 32, kEmbd / 32, q);
  }
}

// ---- per-head q/k norm + rope: block per (row, head of q or k) -------------
__global__ void __launch_bounds__(64)
    k_qk(float* q, float* k, const float* qn, const float* kn, const int* pos,
         float theta, float eps) {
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

// ---- block attention
// ---------------------------------------------------------------------------
typedef _Float16 v16h_a __attribute__((ext_vector_type(16)));
typedef float v8f_a __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16h_a cat16h(uint4 x, uint4 y) {
  union {
    uint4 u[2];
    v16h_a v;
  } t;
  t.u[0] = x;
  t.u[1] = y;
  return t.v;
}
// Every block row attends to the context rows [lo, pos) and to all 8 block
// rows. Grid (KV head, split), 256 threads. Each 32-key tile of K and V is
// read once from memory into LDS (F16; the block's own keys rounded from F32)
// for the head's 24 query rows (3 query heads x 8 block rows). Waves 0-3 take
// the scores with F16 WMMA (keys as A rows, query rows as B columns, the
// queries in registers); then wave w owns rows 3w..3w+2: one max reduction
// per row and tile updates the online softmax, and lane l sums dims
// 4l..4l+3 of the tile's values. The next tile is loaded into registers
// while this one is used. Writes one partial (max, sum, values) per query
// head, row and split for k_attn_combine.
__global__ void __launch_bounds__(256) k_attn_kv(AttnArgs a) {
  constexpr int NQ = kBlock, NR = 3, KP = kHead + 8;  // padded K row (halfs)
  constexpr int SR = 3 * NQ + 1;                      // padded score row
  const int kvh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, w = t / 32,
            l = t % 32;
  const int pos = *a.pos;
  const int lo = max(a.first, a.window ? max(0, pos - a.window) : 0);
  const int nctx = pos - lo, nkeys = nctx + kBlock;
  const int nsplits = a.nsplits;
  const int per = (nkeys + nsplits - 1) / nsplits;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  constexpr float scale = 0.08838834764831845f;
  __shared__ __attribute__((aligned(16))) _Float16 sk[32][KP];
  __shared__ __attribute__((aligned(16))) _Float16 sv[32][kHead];
  __shared__ float ss[32][SR];  // [key][row] scores
  __shared__ float4 sp[8][32];  // [wave][key] -> p of rows 0..2
  // waves 0-3: key half kb of the tile, query rows 16 qg + j (j = lane % 16)
  const int kb = w & 1, qg = (w >> 1) & 1, j16 = l & 15;
  const int Rq = qg * 16 + j16;
  v16h_a bq[8];
  if (w < 4) {
    const bool ok = Rq < 3 * NQ;
    const float* qp =
        a.q + (size_t)(Rq % NQ) * kQ + (kvh * 3 + (ok ? Rq / NQ : 0)) * kHead;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      v16h_a v;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        v[i] = ok ? (_Float16)(qp[16 * c + i] * scale) : (_Float16)0.f;
      bq[c] = v;
    }
  }
  // thread t loads 16 dims (dims 16p..16p+15) of key t/8 of a tile
  const int lk = t / 8, lp = t % 8;
  uint4 rk[2], rv[2];
  auto fetch = [&](int t0) {
    const int j = t0 + lk;
    if (j < k1 && j < nctx) {
      int c = lo + j;
      if (c >= a.cap)
        c -= a.cap * (c / a.cap);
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
      v8f_a c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 8; ++q)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16h(*(const uint4*)(kr + 16 * q),
                   *(const uint4*)(kr + 16 * q + 8)),
            bq[q], c);
      if (Rq < 3 * NQ) {
        const int half = l >> 4;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          ss[kb * 16 + 2 * i + half][Rq] = c[i];
      }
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
    sp[w][l] = make_float4(pr[0], pr[1], pr[2], 0.f);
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
      const float pp[NR] = {p.x, p.y, p.z};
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
    const int R = NR * w + r, h = kvh * 3 + R / NQ, row = R % NQ;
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
static_assert(kAttnSplits <= 32,
              "k_attn_combine reduces the splits in one wave");
__global__ void __launch_bounds__(128) k_attn_combine(AttnArgs a) {
  constexpr int NQ = kBlock;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int nsplits = a.nsplits;
  const float* ws = a.ws + (size_t)h * nsplits * NQ * (kHead + 2);
  // the splits' maxima and sums, read in parallel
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
    smax = v;  // nsplits <= 32: wave 0 holds every split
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
  a.out16[(size_t)r * kQ + h * kHead + d] = y;
  if (a.quant.qa != nullptr)
    quant_q8_block(y, a.quant.row0 + r, (h * kHead + d) / 32, kQ / 32, a.quant);
}

// ---- residual + norm
// ----------------------------------------------------------
__global__ void __launch_bounds__(256)
    k_add_norm(float* x, const float* y, const float* w, float* h,
               _Float16* h16, float eps, QuantOut q) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const size_t o = (size_t)r * kEmbd + threadIdx.x + 256 * t;
    v[t] = x[o] + y[o];
    x[o] = v[t];
    ss += v[t] * v[t];
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const size_t o = (size_t)r * kEmbd + c;
    const float hv = v[t] * inv * w[c];
    h[o] = hv;
    if (h16)
      h16[o] = (_Float16)hv;
    if (q.qa != nullptr)
      quant_q8_block((_Float16)hv, q.row0 + r, c / 32, kEmbd / 32, q);
  }
}

__global__ void __launch_bounds__(256)
    k_swiglu(const float* g, const float* u, _Float16* o, int n, QuantOut q) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)  // n % 32 == 0: whole waves leave
    return;
  const float gv = g[i];
  const _Float16 y = (_Float16)(gv * sigm(gv) * u[i]);
  o[i] = y;
  if (q.qa != nullptr)
    quant_q8_block(y, q.row0 + i / kFf, (i % kFf) / 32, kFf / 32, q);
}

// ---- Markov RNN
// ---------------------------------------------------------------- joint (768
// rows of BF16 [5120]) = W_j [state, w1[prev], h_i, f] + b: the 5120 inputs
// gathered into LDS once per block, then one wave per row reading two BF16 per
// lane and step.
__global__ void __launch_bounds__(256) k_joint(MarkovArgs a) {
  __shared__ float in[kJoint];
  {
    const uint16_t* w1 = a.w1 + (size_t)(*a.prev) * kRank;
    const float* hi = a.h + (size_t)a.row * kEmbd;
    for (int c = threadIdx.x; c < kJoint; c += 256)
      in[c] = c < kRank               ? a.state[c]
              : c < 2 * kRank         ? bf16f(w1[c - kRank])
              : c < 2 * kRank + kEmbd ? hi[c - 2 * kRank]
                                      : a.f[c - 2 * kRank - kEmbd];
  }
  __syncthreads();
  const int row = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (row >= 3 * kRank)
    return;
  const uint32_t* wr =
      reinterpret_cast<const uint32_t*>(a.wj + (size_t)row * kJoint);
  float acc = 0.f;
  for (int c = l; c < kJoint / 2; c += 32) {
    const uint32_t w = wr[c];
    acc += __uint_as_float(w << 16) * in[2 * c] +
           __uint_as_float(w & 0xFFFF0000u) * in[2 * c + 1];
  }
  acc = wsum(acc);
  if (l == 0)
    a.joint[row] = acc + a.bj[row];
}
// state update (one block of 256): gate | cand | latent chunks
__global__ void __launch_bounds__(256) k_state(MarkovArgs a, float* lat) {
  const int i = threadIdx.x;
  const float g = sigm(a.joint[i]), c = tanhf(a.joint[kRank + i]);
  a.state[i] = c + g * (a.state[i] - c);
  lat[i] = tanhf(a.joint[2 * kRank + i]);
}
// ---- 8-row Q8_0 GEMV
// Block: 8 waves x 4 rows; the inputs [8][2304] of one K chunk in LDS as F16.
// A lane takes Q8 blocks lane, lane + 32, lane + 64 of the chunk, holds the 4
// rows' 32 codes as F16 pairs and accumulates every input with fdot2.
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
struct Gemv8Set {  // up to three matrices of the same input, one launch
  const uint8_t* w[3];
  float* y[3];
  int m[3];
  int blocks[3];  // row blocks of 32 of each
  int n;
};
// Row-wise squared L2 norms of BF16 [rows][256], 8 rows per 256-thread block.
__global__ void __launch_bounds__(256)
    k_row_norm_sq_bf16(const uint16_t* __restrict__ src, int rows,
                       float* __restrict__ out) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows)
    return;
  const uint16_t* p = src + (size_t)row * kRank;
  float s = 0.f;
#pragma unroll
  for (int c = l; c < kRank; c += 32) {
    const float v = bf16f(p[c]);
    s += v * v;
  }
  s = wsum(s);
  if (l == 0)
    out[row] = s;
}
// Quantize + transpose row-major BF16 [n][256] into int8 [256][n] + [n] scales.
__global__ void __launch_bounds__(256)
    k_quant_pt_bf16(const uint16_t* __restrict__ src, int n,
                    int8_t* __restrict__ q, float* __restrict__ scale) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= n)
    return;
  const uint16_t* row = src + (size_t)r * kRank;
  float mx = 0.f;
  for (int j = 0; j < kRank; ++j)
    mx = fmaxf(mx, fabsf(bf16f(row[j])));
  const float sc = mx > 0.f ? mx / 127.f : 1.f;
  const float inv = 1.f / sc;
  for (int j = 0; j < kRank; ++j)
    q[(size_t)j * n + r] = (int8_t)__float2int_rn(bf16f(row[j]) * inv);
  scale[r] = sc;
}
// int8 table with one scale per row r (over the 256 ranks)
__global__ void __launch_bounds__(256)
    k_quant_pt(const float* __restrict__ src, int n, int8_t* __restrict__ q,
               float* __restrict__ scale) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= n)
    return;
  float mx = 0.f;
  for (int j = 0; j < kRank; ++j)
    mx = fmaxf(mx, fabsf(src[(size_t)j * n + r]));
  const float sc = mx > 0.f ? mx / 127.f : 1.f;
  for (int j = 0; j < kRank; ++j)
    q[(size_t)j * n + r] = (int8_t)__float2int_rn(src[(size_t)j * n + r] / sc);
  scale[r] = sc;
}
// logits[r] = base[r] + sum_j pt[j][r] lat[j] + cb[r] from the int8 table
// (q8_rescore repeats the final `base + ps * a + cb`):
// four rows per thread, shared across NS sessions so `pt` (16 MB) is read once
// per Markov step.
template<int NS>
__global__ void __launch_bounds__(256)
    k_lr_logits8_batch(const int8_t* __restrict__ pt,
                       const float* __restrict__ ps,
                       const float* __restrict__ cb, LrBatch batch, int n) {
  __shared__ float sl[NS][kRank];
#pragma unroll
  for (int s = 0; s < NS; ++s)
    if (s < batch.count)
      sl[s][threadIdx.x] = batch.lat[s][threadIdx.x];
  __syncthreads();
  const int r = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (r >= n)
    return;
  if constexpr (NS == 1) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 16
    for (int j = 0; j < kRank; ++j) {
      const char4 p = *(const char4*)(pt + (size_t)j * n + r);
      const float l = sl[0][j];
      a[0] += (float)p.x * l;
      a[1] += (float)p.y * l;
      a[2] += (float)p.z * l;
      a[3] += (float)p.w * l;
    }
    const float* b = batch.base[0];
    float* o = batch.out[0];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      o[r + i] = b[r + i] + ps[r + i] * a[i] + cb[r + i];
    if (batch.acc[0] != nullptr)
      *(float4*)(batch.acc[0] + r) = make_float4(a[0], a[1], a[2], a[3]);
    return;
  }
  float a[NS][4];
#pragma unroll
  for (int s = 0; s < NS; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      a[s][i] = 0.f;
#pragma unroll 8
  for (int j = 0; j < kRank; ++j) {
    const char4 p = *(const char4*)(pt + (size_t)j * n + r);
    const float p0 = (float)p.x, p1 = (float)p.y, p2 = (float)p.z,
                p3 = (float)p.w;
#pragma unroll
    for (int s = 0; s < NS; ++s)
      if (s < batch.count) {
        const float l = sl[s][j];
        a[s][0] += p0 * l;
        a[s][1] += p1 * l;
        a[s][2] += p2 * l;
        a[s][3] += p3 * l;
      }
  }
  const float4 psv = *(const float4*)(ps + r);
  const float4 cbv = *(const float4*)(cb + r);
#pragma unroll
  for (int s = 0; s < NS; ++s)
    if (s < batch.count) {
      const float* b = batch.base[s] + r;
      float* o = batch.out[s] + r;
      o[0] = b[0] + psv.x * a[s][0] + cbv.x;
      o[1] = b[1] + psv.y * a[s][1] + cbv.y;
      o[2] = b[2] + psv.z * a[s][2] + cbv.z;
      o[3] = b[3] + psv.w * a[s][3] + cbv.w;
      if (batch.acc[s] != nullptr)
        *(float4*)(batch.acc[s] + r) =
            make_float4(a[s][0], a[s][1], a[s][2], a[s][3]);
    }
}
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

// ---- coupled sampling over contiguous chunks
// --------------------------------------
constexpr int kCsBlocks = 128;
__device__ __forceinline__ float softcapf(float x, float c) {
  return c > 0.f ? c * tanhf(x / c) : x;
}
// pass 1: block maxima of the capped logits (contiguous chunks)
__global__ void __launch_bounds__(256)
    k_cs_max(const float* x, int n, float cap, float* ws) {
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float v = -INFINITY;
  for (int i = lo + threadIdx.x; i < hi; i += 256)
    v = fmaxf(v, softcapf(x[i], cap));
  __shared__ float red[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      v = fmaxf(v, red[w]);
    ws[blockIdx.x] = v;
  }
}
// pass 2: block sums of the weights
__device__ __forceinline__ float cs_weight(float l, float cap, float m, float t,
                                           float floor_) {
  const float c = softcapf(l, cap);
  return c >= floor_ ? __expf((c - m) / t) : 0.f;
}
__global__ void __launch_bounds__(256)
    k_cs_sum(const float* x, int n, float cap, float t, float min_p,
             float* ws) {
  __shared__ float red[8];
  __shared__ float mx;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int b = 0; b < kCsBlocks; ++b)
      m = fmaxf(m, ws[b]);
    mx = m;
  }
  __syncthreads();
  const float m = mx;
  const float floor_ = min_p > 0.f ? m + t * __logf(min_p) : -INFINITY;
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float z = 0.f;
  for (int i = lo + threadIdx.x; i < hi; i += 256)
    z += cs_weight(x[i], cap, m, t, floor_);
  z = wsum(z);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int w = 0; w < 8; ++w)
      s += red[w];
    ws[kCsBlocks + blockIdx.x] = s;
    if (blockIdx.x == 0)
      ws[3 * kCsBlocks] = m;
  }
}
// pass 3 (one block): the chunk where the running sum passes u * Z, then the
// token inside it
__global__ void __launch_bounds__(256)
    k_cs_pick(const float* x, int n, const int* map, float cap, float t,
              float min_p, float u, const float* ws, int* tokens, int row,
              int* prev, float* conf) {
  __shared__ int chunk;
  __shared__ float before, total;
  __shared__ float part[256];
  const float m = ws[3 * kCsBlocks];
  const float floor_ = min_p > 0.f ? m + t * __logf(min_p) : -INFINITY;
  if (threadIdx.x == 0) {
    float z = 0.f;
    for (int b = 0; b < kCsBlocks; ++b)
      z += ws[kCsBlocks + b];
    const float target = u * z;
    float run = 0.f;
    int c = kCsBlocks - 1;
    for (int b = 0; b < kCsBlocks; ++b) {
      const float nxt = run + ws[kCsBlocks + b];
      if (target < nxt) {
        c = b;
        break;
      }
      run = nxt;
    }
    chunk = c;
    before = run;
    total = z;
  }
  __syncthreads();
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = chunk * per, hi = min(n, lo + per);
  // each thread sums its slice of the chunk, then thread 0 walks the slices
  const int len = hi - lo, sl = (len + 255) / 256;
  const int a0 = lo + threadIdx.x * sl, a1 = min(hi, a0 + sl);
  float s = 0.f;
  for (int i = a0; i < a1; ++i)
    s += cs_weight(x[i], cap, m, t, floor_);
  part[threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float target = u * total;
    float run = before;
    int tok = hi - 1;
    for (int th = 0; th < 256; ++th) {
      if (target < run + part[th]) {
        const int b0 = lo + th * sl, b1 = min(hi, b0 + sl);
        for (int i = b0; i < b1; ++i) {
          const float w = cs_weight(x[i], cap, m, t, floor_);
          run += w;
          if (target < run) {
            tok = i;
            break;
          }
        }
        break;
      }
      run += part[th];
    }
    const int id = map ? map[tok] : tok;
    tokens[row] = id;
    *prev = id;
    conf[row] = cs_weight(x[tok], cap, m, t, floor_) / total;
  }
}

// ---- argmax (first maximum) and its softmax probability
// ----------------------
__global__ void __launch_bounds__(256)
    k_argmax1(const float* x, int n, float* ws) {
  __shared__ float bv[8], bz[8];
  __shared__ int bi[8];
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float y = x[i];
    if (y > v) {
      v = y;
      ix = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(ix, o, 32);
    if (ov > v || (ov == v && oi < ix)) {
      v = ov;
      ix = oi;
    }
  }
  const int w = threadIdx.x / 32;
  if (threadIdx.x % 32 == 0) {
    bv[w] = v;
    bi[w] = ix;
  }
  __syncthreads();
  float bm = bv[0];
  int bx = bi[0];
  for (int i = 1; i < 8; ++i)
    if (bv[i] > bm || (bv[i] == bm && bi[i] < bx)) {
      bm = bv[i];
      bx = bi[i];
    }
  // sum of exp(x - bm) over this block's elements
  float z = 0.f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
    z += __expf(x[i] - bm);
  z = wsum(z);
  if (threadIdx.x % 32 == 0)
    bz[w] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int i = 0; i < 8; ++i)
      t += bz[i];
    ws[3 * blockIdx.x] = bm;
    ws[3 * blockIdx.x + 1] = __int_as_float(bx);
    ws[3 * blockIdx.x + 2] = t;
  }
}
__global__ void k_argmax2(const float* ws, int nb, const int* map, int* tokens,
                          int row, int* prev, float* conf) {
  if (threadIdx.x != 0)
    return;
  float v = -INFINITY;
  int ix = 0;
  for (int b = 0; b < nb; ++b) {
    const float y = ws[3 * b];
    const int i = __float_as_int(ws[3 * b + 1]);
    if (y > v || (y == v && i < ix)) {
      v = y;
      ix = i;
    }
  }
  float z = 0.f;
  for (int b = 0; b < nb; ++b)
    z += ws[3 * b + 2] * __expf(ws[3 * b] - v);
  const int tok = map ? map[ix] : ix;
  tokens[row] = tok;
  *prev = tok;
  conf[row] = 1.f / z;
}

// ---- two-bit sketch of the Q8_0 proposal head
// ----------------------------------
// Layout (kSkNb = 72 groups of 32 weights per 2304-weight row, 16-row tiles):
//   codes  [m/16][72][16] uint2: weight k = 4j + b of a 16-weight half at bits
//          8b + 2j of that half's dword; level (2c - 3) * hr * 2^(-e/16)
//   scales [m/16][72][16] uint8 e
//   hr     [m] float: half of the row's largest group scale
constexpr int kSkNb = kEmbd / 32;
constexpr uint32_t kSkLut = 0x0301FFFDu;  // bytes -3, -1, 1, 3

__device__ __forceinline__ float q8_weight(const uint8_t* blk, int k) {
  return __half2float(*(const __half*)blk) * (float)(int8_t)blk[2 + k];
}
// The least-squares level step of each (row, group): levels (c - 1.5) s.
__global__ void __launch_bounds__(256)
    k_sketch_scale(const uint8_t* __restrict__ w, int m,
                   float* __restrict__ s) {
  const int gi = blockIdx.x * 256 + threadIdx.x;
  if (gi >= m * kSkNb)
    return;
  const uint8_t* blk = w + (size_t)gi * 34;
  float v[32], amax = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    v[k] = q8_weight(blk, k);
    amax = fmaxf(amax, fabsf(v[k]));
  }
  float best = 0.f, best_err = INFINITY;
  for (int t = 0; t < 32 && amax > 0.f; ++t) {
    const float st = amax * (0.30f + 0.02f * (float)t);
    float err = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float c = fminf(fmaxf(rintf(v[k] / st + 1.5f), 0.f), 3.f);
      const float d = v[k] - (c - 1.5f) * st;
      err += d * d;
    }
    if (err < best_err) {
      best_err = err;
      best = st;
    }
  }
  s[gi] = best;
}
// Block per row: the row's largest step, then each group's log scale and
// codes for its stored step.
__global__ void __launch_bounds__(128)
    k_sketch_pack(const uint8_t* __restrict__ w, const float* __restrict__ s,
                  int m, uint2* __restrict__ codes,
                  uint8_t* __restrict__ scales, float* __restrict__ hr) {
  const int r = blockIdx.x;
  const int g = threadIdx.x;
  __shared__ float red[4];
  float mx = g < kSkNb ? s[(size_t)r * kSkNb + g] : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  if (g == 0)
    hr[r] = 0.5f * mx;
  if (g >= kSkNb)
    return;
  const float sg = s[(size_t)r * kSkNb + g];
  int e = 255;
  if (sg > 0.f && mx > 0.f)
    e = min(255, max(0, (int)rintf(-16.f * log2f(sg / mx))));
  const float st = mx * exp2f(-(float)e * 0.0625f);
  const uint8_t* blk = w + ((size_t)r * kSkNb + g) * 34;
  uint32_t p[2] = {0u, 0u};
  for (int k = 0; k < 32; ++k) {
    const float v = q8_weight(blk, k);
    const int c =
        st > 0.f ? (int)fminf(fmaxf(rintf(v / st + 1.5f), 0.f), 3.f) : 1;
    const int h = k / 16, kk = k % 16;
    p[h] |= (uint32_t)c << (8 * (kk % 4) + 2 * (kk / 4));
  }
  const size_t o = ((size_t)(r / 16) * kSkNb + g) * 16 + r % 16;
  codes[o] = make_uint2(p[0], p[1]);
  scales[o] = (uint8_t)e;
}

__device__ __forceinline__ v4i sk_unpack(uint32_t p) {
  v4i o;
  o.x = (int)__builtin_amdgcn_perm(0u, kSkLut, p & 0x03030303u);
  o.y = (int)__builtin_amdgcn_perm(0u, kSkLut, (p >> 2) & 0x03030303u);
  o.z = (int)__builtin_amdgcn_perm(0u, kSkLut, (p >> 4) & 0x03030303u);
  o.w = (int)__builtin_amdgcn_perm(0u, kSkLut, (p >> 6) & 0x03030303u);
  return o;
}
// k_gemv_wmma over the sketch (K = 2304): 16 rows per block, 4 waves.
template<int NTILES, int MAX_I>
__global__ void __launch_bounds__(128)
    k_sketch_gemv(const uint2* __restrict__ codes,
                  const uint8_t* __restrict__ scales,
                  const float* __restrict__ hr, int M, float* __restrict__ y,
                  const v4i* __restrict__ qa, const float* __restrict__ qs,
                  int nrows) {
  constexpr int NW = 4;
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int c16 = lane & 15;
  const int half = lane >> 4;
  const int by = blockIdx.x;
  const int r0 = by * 16;
  constexpr int nb = kSkNb;
  const uint2* C = codes + (size_t)by * nb * 16 + c16;
  const uint8_t* E = scales + (size_t)by * nb * 16 + c16;
  const float h = hr[r0 + c16];
  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  constexpr int U = NTILES == 1 ? 6 : 2;  // nb / NW = 18 iterations
  for (int b0 = wave; b0 < nb; b0 += U * NW) {
    uint2 p[U];
    uint8_t e[U];
    float sa[U][NTILES];
    v4i a0[U][NTILES], a1[U][NTILES];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int b = b0 + u * NW;
      if (b < nb) {
        p[u] = C[(size_t)b * 16];
        e[u] = E[(size_t)b * 16];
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
      const float dw = h * exp2f(-(float)e[u] * 0.0625f);
      const v4i w0 = sk_unpack(p[u].x), w1 = sk_unpack(p[u].y);
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0[u][t], true,
                                                           w0, z, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1[u][t], true, w1,
                                                       c, false);
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) {
          const float s_row = __shfl(sa[u][t], 2 * i + half, 16);
          acc[t][i] += (dw * s_row) * (float)c[i];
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
        const int gr = t * 16 + 2 * i + half;
        if (gr < nrows && r0 + c16 < M)
          y[(size_t)gr * M + r0 + c16] =
              red[0][2 * i + half][c16] + red[1][2 * i + half][c16] +
              red[2][2 * i + half][c16] + red[3][2 * i + half][c16];
      }
    }
  }
}

// Block maxima of the sketched logits (k_argmax1's element order).
__global__ void __launch_bounds__(256)
    k_block_max(const float* x, int n, float* wsm) {
  __shared__ float red[8];
  float v = -INFINITY;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
    v = fmaxf(v, x[i]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      v = fmaxf(v, red[w]);
    wsm[blockIdx.x] = v;
  }
}

// The dense head's logit of row r for input row gr: k_gemv_wmma's per-wave
// FMA chains over the groups b = w (mod 4), summed in wave order from zero,
// then k_lr_logits8_batch's `base + ps * a + cb` with its saved Markov sum a.
// One wave per candidate; `sp`/`si` are that wave's 72-entry LDS scratch.
// Returns the logit in every lane.
__device__ float q8_rescore(const uint8_t* __restrict__ w, int r, int gr,
                            const v4i* __restrict__ qa,
                            const float* __restrict__ qs, float a, float ps,
                            float cb, float* sp, int* si) {
  const int lane = threadIdx.x % 32;
  const int t = gr / 16, rr = gr % 16;
  const uint8_t* row = w + (size_t)r * kSkNb * 34;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int b = lane + 32 * j;
    if (b < kSkNb) {
      const uint8_t* pu = row + (size_t)b * 34;
      const float dw = __half2float(*(const __half*)pu);
      const size_t qbase = ((size_t)t * kSkNb + b) * 32 + rr;
      const v4i a0 = qa[qbase], a1 = qa[qbase + 16];
      const float sa = qs[((size_t)t * kSkNb + b) * 16 + rr];
      int c = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int wq0, wq1;
        __builtin_memcpy(&wq0, pu + 2 + 4 * q, 4);
        __builtin_memcpy(&wq1, pu + 18 + 4 * q, 4);
        c = __builtin_amdgcn_sudot4(true, a0[q], true, wq0, c, false);
        c = __builtin_amdgcn_sudot4(true, a1[q], true, wq1, c, false);
      }
      sp[b] = dw * sa;
      si[b] = c;
    }
  }
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
  float acc = 0.f;
  if (lane < 4)
    for (int b = lane; b < kSkNb; b += 4)
      acc = __builtin_fmaf(sp[b], (float)si[b], acc);
  const float a0 = __shfl(acc, 0, 32), a1 = __shfl(acc, 1, 32),
              a2 = __shfl(acc, 2, 32), a3 = __shfl(acc, 3, 32);
  float base = 0.f;
  base += a0;
  base += a1;
  base += a2;
  base += a3;
  return __builtin_fmaf(ps, a, base) + cb;
}

// In place: every logit within `margin` of the largest sketched logit gets
// the dense head's value, then k_argmax1 over the result. 8 waves per block
// share the block's candidates.
__global__ void __launch_bounds__(256)
    k_rescore_argmax1(float* x, int n, const float* wsm, float margin,
                      const uint8_t* __restrict__ w, int gr,
                      const v4i* __restrict__ qa, const float* __restrict__ qs,
                      const float* __restrict__ lra,
                      const float* __restrict__ ps,
                      const float* __restrict__ cb, float* ws) {
  __shared__ float sp[8][kSkNb];
  __shared__ int si[8][kSkNb];
  __shared__ int cand[256];
  __shared__ int ncand;
  __shared__ float bv[8], bz[8];
  __shared__ int bi[8];
  __shared__ float gmax;
  if (threadIdx.x < 32) {
    float m = -INFINITY;
    for (int b = threadIdx.x; b < gridDim.x; b += 32)
      m = fmaxf(m, wsm[b]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      m = fmaxf(m, __shfl_xor(m, o, 32));
    if (threadIdx.x == 0) {
      gmax = m;
      ncand = 0;
    }
  }
  __syncthreads();
  const float lim = gmax - margin;
  const int wv = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int base = blockIdx.x * 256; base < n; base += gridDim.x * 256) {
    const int i = base + threadIdx.x;
    if (i < n && x[i] >= lim)
      cand[atomicAdd(&ncand, 1)] = i;
    __syncthreads();
    const int nc = ncand;
    for (int c = wv; c < nc; c += 8) {
      const int r = cand[c];
      const float v =
          q8_rescore(w, r, gr, qa, qs, lra[r], ps[r], cb[r], sp[wv], si[wv]);
      if (lane == 0)
        x[r] = v;
      __builtin_amdgcn_wave_barrier();
    }
    __syncthreads();
    if (threadIdx.x == 0)
      ncand = 0;
    __syncthreads();
  }
  __threadfence_block();
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float y = x[i];
    if (y > v) {
      v = y;
      ix = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(ix, o, 32);
    if (ov > v || (ov == v && oi < ix)) {
      v = ov;
      ix = oi;
    }
  }
  if (lane == 0) {
    bv[wv] = v;
    bi[wv] = ix;
  }
  __syncthreads();
  float bm = bv[0];
  int bx = bi[0];
  for (int i = 1; i < 8; ++i)
    if (bv[i] > bm || (bv[i] == bm && bi[i] < bx)) {
      bm = bv[i];
      bx = bi[i];
    }
  float z = 0.f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
    z += __expf(x[i] - bm);
  z = wsum(z);
  if (lane == 0)
    bz[wv] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int i = 0; i < 8; ++i)
      t += bz[i];
    ws[3 * blockIdx.x] = bm;
    ws[3 * blockIdx.x + 1] = __int_as_float(bx);
    ws[3 * blockIdx.x + 2] = t;
  }
}

__global__ void __launch_bounds__(256)
    k_gather_q8(const uint8_t* src, const int* ids, int n, uint8_t* dst) {
  constexpr int RB = (kEmbd / 32) * 34;  // 2448 bytes per row
  const int r = blockIdx.x;
  if (r >= n)
    return;
  const uint8_t* s = src + (size_t)ids[r] * RB;
  uint8_t* d = dst + (size_t)r * RB;
  for (int i = threadIdx.x; i < RB; i += 256)
    d[i] = s[i];
}

}  // namespace

void Mix(hipStream_t s, const MixArgs& a) {
  k_mix<<<dim3(a.n, 4), 256, 0, s>>>(a);
  Chk("mix");
}
void KvStore(hipStream_t s, const KvStoreArgs& a) {
  k_kv_store<<<dim3(a.n, kKvHeads), 64, 0, s>>>(a);
  Chk("kv_store");
}
void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, float eps, const QuantOut& q) {
  k_embed<<<kBlock, 256, 0, s>>>(static_cast<const uint8_t*>(token_embd),
                                 tok_norm, anchor, mask, w, x, h, h16, eps, q);
  Chk("embed");
}
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps) {
  k_qk<<<dim3(kBlock, kHeads + kKvHeads), 64, 0, s>>>(q, k, qnorm, knorm, pos,
                                                      theta, eps);
  Chk("qk");
}
void Attn(hipStream_t s, const AttnArgs& a) {
  k_attn_kv<<<dim3(kKvHeads, a.nsplits), 256, 0, s>>>(a);
  k_attn_combine<<<dim3(kHeads, kBlock), 128, 0, s>>>(a);
  Chk("attn");
}
void AddNorm(hipStream_t s, float* x, const float* y, const float* w, float* h,
             _Float16* h16, int n, float eps, const QuantOut& q) {
  k_add_norm<<<n, 256, 0, s>>>(x, y, w, h, h16, eps, q);
  Chk("add_norm");
}
void Swiglu(hipStream_t s, const float* g, const float* u, _Float16* out16,
            int n, const QuantOut& q) {
  k_swiglu<<<(n + 255) / 256, 256, 0, s>>>(g, u, out16, n, q);
  Chk("swiglu");
}
void MarkovStep(hipStream_t s, const MarkovArgs& a) {
  // lat lives right after the joint rows
  float* lat = a.joint + 3 * kRank;
  k_joint<<<3 * kRank / 8, 256, 0, s>>>(a);
  k_state<<<1, 256, 0, s>>>(a, lat);
  Chk("markov");
}
void QuantPt(hipStream_t s, const float* src, int n, int8_t* q, float* scale) {
  k_quant_pt<<<(n + 255) / 256, 256, 0, s>>>(src, n, q, scale);
  Chk("quant pt");
}
void RowNormSqBf16(hipStream_t s, const uint16_t* src, int rows, float* out) {
  k_row_norm_sq_bf16<<<(rows + 7) / 8, 256, 0, s>>>(src, rows, out);
  Chk("row norm");
}
void QuantPtBf16(hipStream_t s, const uint16_t* src, int n, int8_t* q,
                 float* scale) {
  k_quant_pt_bf16<<<(n + 255) / 256, 256, 0, s>>>(src, n, q, scale);
  Chk("quant pt bf16");
}
void LrLogits8Batch(hipStream_t s, const int8_t* pt, const float* ps,
                    const float* cb, const LrBatch& batch, int n) {
  const int grid = (n / 4 + 255) / 256;
  if (batch.count <= 1)
    k_lr_logits8_batch<1><<<grid, 256, 0, s>>>(pt, ps, cb, batch, n);
  else if (batch.count <= 2)
    k_lr_logits8_batch<2><<<grid, 256, 0, s>>>(pt, ps, cb, batch, n);
  else if (batch.count <= 4)
    k_lr_logits8_batch<4><<<grid, 256, 0, s>>>(pt, ps, cb, batch, n);
  else
    k_lr_logits8_batch<8><<<grid, 256, 0, s>>>(pt, ps, cb, batch, n);
  Chk("lr logits");
}
void LrLogits8(hipStream_t s, const int8_t* pt, const float* ps,
               const float* cb, const float* base, const float* lat,
               float* logits, int n) {
  LrBatch b{};
  b.base[0] = base;
  b.lat[0] = lat;
  b.out[0] = logits;
  b.count = 1;
  LrLogits8Batch(s, pt, ps, cb, b, n);
}
void Argmax(hipStream_t s, const float* logits, int n, const int* map,
            float* ws, int* tokens, int row, int* prev, float* conf) {
  constexpr int nb = 128;
  k_argmax1<<<nb, 256, 0, s>>>(logits, n, ws);
  k_argmax2<<<1, 32, 0, s>>>(ws, nb, map, tokens, row, prev, conf);
  Chk("argmax");
}
void Gemv8NQ(hipStream_t s, int n, const void* const* w, const int* m, int k,
             float* const* y, int nrows, const void* qa, const float* qs) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("inkling2 dspark: gemv8 shape");
  Gemv8Set set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("inkling2 dspark: gemv8 shape");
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
void Gemv8N(hipStream_t s, int n, const void* const* w, const int* m, int k,
            const _Float16* x, float* const* y, int nrows, void* qa,
            float* qs) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("inkling2 dspark: gemv8 shape");
  QuantQ8(s, x, nrows, k, qa, qs);
  Gemv8NQ(s, n, w, m, k, y, nrows, qa, qs);
}
void Gemv8(hipStream_t s, const void* w, int m, int k, const _Float16* x,
           float* y, int nrows, void* qa, float* qs) {
  Gemv8N(s, 1, &w, &m, k, x, &y, nrows, qa, qs);
}
void CoupledSample(hipStream_t s, const float* logits, int n, const int* map,
                   float softcap, float temperature, float min_p, float u,
                   float* ws, int* tokens, int row, int* prev, float* conf) {
  k_cs_max<<<kCsBlocks, 256, 0, s>>>(logits, n, softcap, ws);
  k_cs_sum<<<kCsBlocks, 256, 0, s>>>(logits, n, softcap, temperature, min_p,
                                     ws);
  k_cs_pick<<<1, 256, 0, s>>>(logits, n, map, softcap, temperature, min_p, u,
                              ws, tokens, row, prev, conf);
  Chk("coupled sample");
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
std::size_t Sketch2Bytes(int m) {
  return (std::size_t)m * kSkNb * 9 + (std::size_t)m * 4;
}
void BuildSketch2(hipStream_t s, const void* q8, int m, void* out) {
  if (m % 16)
    throw std::runtime_error("inkling2 dspark: sketch rows");
  float* steps = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&steps),
                (std::size_t)m * kSkNb * sizeof(float)) != hipSuccess)
    throw std::runtime_error("inkling2 dspark: sketch scratch");
  auto* w = static_cast<const uint8_t*>(q8);
  auto* codes = static_cast<uint2*>(out);
  auto* scales = reinterpret_cast<uint8_t*>(codes + (std::size_t)m * kSkNb);
  auto* hr = reinterpret_cast<float*>(scales + (std::size_t)m * kSkNb);
  k_sketch_scale<<<(m * kSkNb + 255) / 256, 256, 0, s>>>(w, m, steps);
  k_sketch_pack<<<m, 128, 0, s>>>(w, steps, m, codes, scales, hr);
  Chk("sketch build");
  (void)hipStreamSynchronize(s);
  (void)hipFree(steps);
}
void SketchGemvQ(hipStream_t s, const void* sketch, int m, float* y, int nrows,
                 const void* qa, const float* qs) {
  if (nrows < 1 || nrows > 64 || m % 16)
    throw std::runtime_error("inkling2 dspark: sketch gemv shape");
  const v4i* qap = static_cast<const v4i*>(qa);
  auto* codes = static_cast<const uint2*>(sketch);
  auto* scales =
      reinterpret_cast<const uint8_t*>(codes + (std::size_t)m * kSkNb);
  auto* hr = reinterpret_cast<const float*>(scales + (std::size_t)m * kSkNb);
  const int blocks = m / 16;
  if (nrows <= 8)
    k_sketch_gemv<1, 4>
        <<<blocks, 128, 0, s>>>(codes, scales, hr, m, y, qap, qs, nrows);
  else if (nrows <= 16)
    k_sketch_gemv<1, 8>
        <<<blocks, 128, 0, s>>>(codes, scales, hr, m, y, qap, qs, nrows);
  else if (nrows <= 32)
    k_sketch_gemv<2, 8>
        <<<blocks, 128, 0, s>>>(codes, scales, hr, m, y, qap, qs, nrows);
  else if (nrows <= 48)
    k_sketch_gemv<3, 8>
        <<<blocks, 128, 0, s>>>(codes, scales, hr, m, y, qap, qs, nrows);
  else
    k_sketch_gemv<4, 8>
        <<<blocks, 128, 0, s>>>(codes, scales, hr, m, y, qap, qs, nrows);
  Chk("sketch gemv");
}
void SketchGemv(hipStream_t s, const void* sketch, int m, const _Float16* x,
                float* y, int nrows, void* qa, float* qs) {
  if (nrows < 1 || nrows > 64 || m % 16)
    throw std::runtime_error("inkling2 dspark: sketch gemv shape");
  QuantQ8(s, x, nrows, kEmbd, qa, qs);
  SketchGemvQ(s, sketch, m, y, nrows, qa, qs);
}
void RescoreArgmax(hipStream_t s, float* logits, int n, const void* head,
                   int row, const void* qa, const float* qs, const float* lra,
                   const float* ps, const float* cb, float margin, float* wsm,
                   const int* map, float* ws, int* tokens, int slot, int* prev,
                   float* conf) {
  constexpr int nb = 128;
  k_block_max<<<nb, 256, 0, s>>>(logits, n, wsm);
  k_rescore_argmax1<<<nb, 256, 0, s>>>(
      logits, n, wsm, margin, static_cast<const uint8_t*>(head), row,
      static_cast<const v4i*>(qa), qs, lra, ps, cb, ws);
  k_argmax2<<<1, 32, 0, s>>>(ws, nb, map, tokens, slot, prev, conf);
  Chk("rescore argmax");
}
void GatherQ8Rows(hipStream_t s, const void* src, const int* ids, int n,
                  void* dst) {
  k_gather_q8<<<n, 256, 0, s>>>(static_cast<const uint8_t*>(src), ids, n,
                                static_cast<uint8_t*>(dst));
  Chk("gather");
}

}  // namespace gufo::models::inkling2::dsp
