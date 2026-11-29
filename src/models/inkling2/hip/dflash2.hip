// Kernels of the Inkling 2 Mini DFlash2 drafter. The drafter only proposes
// tokens: the target verifies every one of them exactly, so these kernels are
// written for speed and plain F32 arithmetic, not for a fixed rounding order.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/dflash2.hpp"

namespace gufo::models::inkling2::d2 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dflash2 ") + what + ": " +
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

// ---- RMS norm: block per row ---------------------------------------------
__global__ void __launch_bounds__(256)
    k_rms(const float* x, const float* w, float* out, _Float16* out16,
          float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    v[t] = x[(size_t)r * kEmbd + threadIdx.x + 256 * t];
    ss += v[t] * v[t];
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const float y = v[t] * inv * w[c];
    if (out)
      out[(size_t)r * kEmbd + c] = y;
    if (out16)
      out16[(size_t)r * kEmbd + c] = (_Float16)y;
  }
}

// ---- dynamic convolution: thread per (row, channel) ------------------------
__global__ void __launch_bounds__(256)
    k_dynconv(const float* x, const float* coef, const float* base, int side,
              float* out, _Float16* out16, int n) {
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

// ---- block attention (as the DSpark drafter's, 32 query heads) -------------
__global__ void __launch_bounds__(256) k_attn(AttnArgs a) {
  constexpr int NQ = kBlock;
  const int h = blockIdx.x, kvh = h / (kHeads / kKvHeads), split = blockIdx.y,
            w = threadIdx.x / 32, l = threadIdx.x % 32;
  const int pos = *a.pos;
  const int lo = max(a.first, max(0, pos - a.window));
  const int nctx = pos - lo, nkeys = nctx + kBlock;
  const int nsplits = a.nsplits;
  const int per = (nkeys + nsplits - 1) / nsplits;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  float4 qv[NQ];
#pragma unroll
  for (int r = 0; r < NQ; ++r)
    qv[r] = ((const float4*)(a.q + (size_t)r * kQ + h * kHead))[l];
  constexpr float scale = 0.08838834764831845f;
  float m[NQ], s[NQ];
  float4 o[NQ];
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
    m[r] = -INFINITY;
    s[r] = 0.f;
    o[r] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (int j = k0 + w; j < k1; j += 8) {
    float4 kk, vv;
    if (j < nctx) {
      const size_t row = (size_t)((lo + j) % a.cap) * kKV + kvh * kHead + 4 * l;
      const __half2* kp = (const __half2*)(a.kc + row);
      const __half2* vp = (const __half2*)(a.vc + row);
      const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
      const float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
      kk = make_float4(k01.x, k01.y, k23.x, k23.y);
      vv = make_float4(v01.x, v01.y, v23.x, v23.y);
    } else {
      const int b = j - nctx;
      kk = ((const float4*)(a.k + (size_t)b * kKV + kvh * kHead))[l];
      vv = ((const float4*)(a.v + (size_t)b * kKV + kvh * kHead))[l];
    }
#pragma unroll
    for (int r = 0; r < NQ; ++r) {
      const float sc = wsum(qv[r].x * kk.x + qv[r].y * kk.y + qv[r].z * kk.z +
                            qv[r].w * kk.w) *
                       scale;
      const float mn = fmaxf(m[r], sc), al = __expf(m[r] - mn),
                  p = __expf(sc - mn);
      s[r] = s[r] * al + p;
      o[r].x = o[r].x * al + p * vv.x;
      o[r].y = o[r].y * al + p * vv.y;
      o[r].z = o[r].z * al + p * vv.z;
      o[r].w = o[r].w * al + p * vv.w;
      m[r] = mn;
    }
  }
  __shared__ float sm[8][NQ][2];
  __shared__ float so[8][4][kHead];
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
    if (l == 0) {
      sm[w][r][0] = m[r];
      sm[w][r][1] = s[r];
    }
  }
  float* ws = a.ws + ((size_t)h * nsplits + split) * NQ * (kHead + 2);
  for (int half = 0; half < 2; ++half) {
    if (half > 0)
      __syncthreads();
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = half * 4 + ri;
      so[w][ri][4 * l] = o[r].x;
      so[w][ri][4 * l + 1] = o[r].y;
      so[w][ri][4 * l + 2] = o[r].z;
      so[w][ri][4 * l + 3] = o[r].w;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 4 * kHead; e += 256) {
      const int ri = e / kHead, r = half * 4 + ri, d = e % kHead;
      float mm = -INFINITY;
      for (int x = 0; x < 8; ++x)
        mm = fmaxf(mm, sm[x][r][0]);
      float ss = 0.f, oo = 0.f;
      if (mm > -INFINITY)
        for (int x = 0; x < 8; ++x) {
          const float f = __expf(sm[x][r][0] - mm);
          ss += sm[x][r][1] * f;
          oo += so[x][ri][d] * f;
        }
      ws[(size_t)r * (kHead + 2) + 2 + d] = oo;
      if (d == 0) {
        ws[(size_t)r * (kHead + 2)] = mm;
        ws[(size_t)r * (kHead + 2) + 1] = ss;
      }
    }
  }
}
__global__ void __launch_bounds__(128) k_attn_combine(AttnArgs a) {
  constexpr int NQ = kBlock;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int nsplits = a.nsplits;
  const float* ws = a.ws + (size_t)h * nsplits * NQ * (kHead + 2);
  float mm = -INFINITY;
  for (int x = 0; x < nsplits; ++x)
    mm = fmaxf(mm, ws[((size_t)x * NQ + r) * (kHead + 2)]);
  float ss = 0.f, oo = 0.f;
  for (int x = 0; x < nsplits; ++x) {
    const float* e = ws + ((size_t)x * NQ + r) * (kHead + 2);
    if (e[0] == -INFINITY)
      continue;
    const float f = __expf(e[0] - mm);
    ss += e[1] * f;
    oo += e[2 + d] * f;
  }
  a.out16[(size_t)r * kQ + h * kHead + d] = (_Float16)(oo / ss);
}

// ---- top-16
// ------------------------------------------------------------------ Order:
// larger value first, then lower id.
__device__ __forceinline__ bool before(float v, int i, float w, int j) {
  return v > w || (v == w && i < j);
}
// The best (value, id) of a 256-thread block; red: 16 slots.
__device__ __forceinline__ void bbest(float& v, int& i, float* rv, int* ri) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(i, o, 32);
    if (before(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
  __syncthreads();
  if (threadIdx.x % 32 == 0) {
    rv[threadIdx.x / 32] = v;
    ri[threadIdx.x / 32] = i;
  }
  __syncthreads();
  v = rv[0];
  i = ri[0];
  for (int w = 1; w < 8; ++w)
    if (before(rv[w], ri[w], v, i)) {
      v = rv[w];
      i = ri[w];
    }
}
constexpr int kTkBlocks = 64;
// Stage 1: grid (kTkBlocks, rows): the top 16 of a contiguous slice, by 16
// rounds that each take the best element after the previous one. Each thread
// keeps its (at most kTkPer) elements of the slice in registers.
constexpr int kTkPer = 13;  // 64 blocks x 256 threads x 13 >= 200064 columns
__global__ void __launch_bounds__(256)
    k_topk1(const float* x, int ld, int n, float* ws) {
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int row = blockIdx.y;
  const float* xr = x + (size_t)row * ld;
  const int per = (n + kTkBlocks - 1) / kTkBlocks;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float xv[kTkPer];
#pragma unroll
  for (int e = 0; e < kTkPer; ++e) {
    const int c = lo + threadIdx.x + 256 * e;
    xv[e] = c < hi ? xr[c] : -INFINITY;
  }
  float lv = INFINITY;
  int li = -1;
  float* out = ws + ((size_t)row * kTkBlocks + blockIdx.x) * 2 * kTopK;
  for (int k = 0; k < kTopK; ++k) {
    float v = -INFINITY;
    int i = 0x7fffffff;
#pragma unroll
    for (int e = 0; e < kTkPer; ++e) {
      const int c = lo + threadIdx.x + 256 * e;
      if (c < hi && before(lv, li, xv[e], c) && before(xv[e], c, v, i)) {
        v = xv[e];
        i = c;
      }
    }
    bbest(v, i, rv, ri);
    if (threadIdx.x == 0) {
      out[k] = v;
      out[kTopK + k] = __int_as_float(i);
    }
    lv = v;
    li = i;
  }
}
// Stage 2: block per row over the kTkBlocks x 16 candidates.
template<int KOUT>
__global__ void __launch_bounds__(256)
    k_topk2(const float* ws, int n, float* vals, int* ids) {
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int row = blockIdx.x;
  const float* w = ws + (size_t)row * kTkBlocks * 2 * kTopK;
  constexpr int N = kTkBlocks * kTopK;
  float cv[N / 256];
  int ci[N / 256];
#pragma unroll
  for (int t = 0; t < N / 256; ++t) {
    const int e = threadIdx.x + 256 * t, b = e / kTopK, k = e % kTopK;
    cv[t] = w[(size_t)b * 2 * kTopK + k];
    ci[t] = __float_as_int(w[(size_t)b * 2 * kTopK + kTopK + k]);
  }
  float lv = INFINITY;
  int li = -1;
  for (int k = 0; k < KOUT; ++k) {
    float v = -INFINITY;
    int i = 0x7fffffff;
#pragma unroll
    for (int t = 0; t < N / 256; ++t)
      if (before(lv, li, cv[t], ci[t]) && before(cv[t], ci[t], v, i)) {
        v = cv[t];
        i = ci[t];
      }
    bbest(v, i, rv, ri);
    if (threadIdx.x == 0) {
      const int c = i < n ? i : 0;
      vals[row * KOUT + k] = v;
      ids[row * KOUT + k] = c;
    }
    lv = v;
    li = i;
  }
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
// WMMA tiles of the DSpark Q8_0 GEMV ([ntiles][K/32][2][16] v4i). The per-row
// values the K-quant GEMVs scale each product by sit where a lane reads its
// rows (2i + half) with one or two 16-byte loads: row r of tile-block tb at
// tb * 16 + (r & 1) * 8 + (r >> 1). qs: the int8 scale; xs: the block's F32
// sum (Q4_K's minimum term); xs16 (may be null): the two 16-value sums
// (Q2_K's), [tb][2][16] in the same order.
__device__ __forceinline__ size_t row_slot(size_t tb, int r) {
  return tb * 16 + (r & 1) * 8 + (r >> 1);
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
    s16 += __shfl_xor(s16, o, 32);
  const float sum = s16 + __shfl_xor(s16, 16, 32);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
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

struct Q4kSet {  // up to three K-quant matrices of the same input
  const uint8_t* w[3];
  float* y[3];
  int m[3];
  int blocks[3];  // 16-row blocks of each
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
  const int m4 = 0x0F0F0F0F, m2 = 0x03030303, one = 0x01010101;
  const v4i q = ((lo >> (4 * (r >> 1))) & m4) | (((hb >> (2 * r)) & m2) << 4);
  // q - 32 per byte: bit 5 set -> q & 31, else q | 0xE0
  const v4i b5 = (q >> 5) & one;
  return (q & 0x1F1F1F1F) | ((b5 ^ one) * 0xE0);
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
  for (int b = wave; b < nb; b += NW) {
    const int sbk = b >> 3, g = b & 7, n = g >> 2, r = g & 3;
    const uint8_t* blk = Wrow + (size_t)sbk * 210;
    const uint8_t* ql = blk + 64 * n + 32 * (r & 1);
    const uint8_t* qh = blk + 128 + 32 * n;
    const v4i l0 = *(const v4i_a2*)ql, l1 = *(const v4i_a2*)(ql + 16);
    const v4i h0 = *(const v4i_a2*)qh, h1 = *(const v4i_a2*)(qh + 16);
    const float d = __half2float(*(const __half*)(blk + 208));
    const int8_t* sc = (const int8_t*)(blk + 192) + 8 * n + 2 * r;
    const float w0s = d * sc[0], w1s = d * sc[1];
    const v4i w0 = q6_bytes(l0, h0, r), w1 = q6_bytes(l1, h1, r);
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
  reduce_store<NW, NTILES, MAX_I>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Q2_K (84 bytes per 256 values: 16 scale bytes (4-bit scale | 4-bit min << 4)
// per 16 values, 64 bytes of 2-bit values, F16 d, F16 dmin): value
// 128n + 32j + l (n < 2, j < 4, l < 32) is bits 2j of byte 32n + l, group
// (value / 16). A wave takes one 128-value half (32 bytes) of a superblock:
// its four 32-value activation blocks. Each 2-bit value times its 4-bit
// group scale (<= 45) is the int8 operand, so one chained pair of WMMAs per
// block gives sum(sc q a); the minimum term is dmin (m0 sum(x0..15) + m1
// sum(x16..31)).
typedef int v4i_a4 __attribute__((ext_vector_type(4), aligned(4)));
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
  const uint8_t* __restrict__ Wrow = set.w[mi] + (size_t)(r0 + c16) * nsb * 84;
  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  const int mask = 0x03030303;
  for (int u = wave; u < nsb * 2; u += NW) {
    const int sbk = u >> 1, n = u & 1;
    const uint8_t* blk = Wrow + (size_t)sbk * 84;
    const v4i q0 = *(const v4i_a4*)(blk + 16 + 32 * n);
    const v4i q1 = *(const v4i_a4*)(blk + 32 + 32 * n);
    // scale bytes 8n..8n+7 (84-byte blocks: dword aligned)
    const int sw[2] = {*(const int*)(blk + 8 * n),
                       *(const int*)(blk + 8 * n + 4)};
    const int dw = *(const int*)(blk + 80);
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
      const v4i w0 = ((q0 >> (2 * j)) & mask) * (sc0 & 15);
      const v4i w1 = ((q1 >> (2 * j)) & mask) * (sc1 & 15);
      const int b = sbk * 8 + 4 * n + j;
#pragma unroll
      for (int t = 0; t < NTILES; ++t) {
        const size_t tb = (size_t)t * nb + b;
        v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16], true, w0, z, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, qa[tb * 32 + c16 + 16], true, w1, c, false);
        float sa[MAX_I], xa[MAX_I], xb[MAX_I];
        row_vals<MAX_I>(qs, tb, half, sa);
        row_vals<MAX_I>(xs16, 2 * tb, half, xa);
        row_vals<MAX_I>(xs16, 2 * tb + 1, half, xb);
#pragma unroll
        for (int i = 0; i < MAX_I; ++i)
          acc[t][i] += d * sa[i] * (float)c[i] - (m0 * xa[i] + m1 * xb[i]);
      }
    }
  }
  reduce_store<NW, NTILES, MAX_I>(acc, set.y[mi], set.m[mi], r0, nrows);
}

// Q8_0 -> Q2_K, block per superblock, thread per value: group of 16 = value /
// 16 (scale (max - min) / 3, minimum -min, both 4-bit against d and dmin).
__global__ void __launch_bounds__(256)
    k_q8_to_q2k(const uint8_t* __restrict__ src, int k, uint8_t* dst) {
  __shared__ float scale[16], mins[16];
  __shared__ int scq[16], mq[16];
  __shared__ float dd[2];
  __shared__ uint8_t q[256];
  const int nsb = k / 256;
  const size_t row = blockIdx.x / nsb;
  const int sb = blockIdx.x % nsb, t = threadIdx.x, g = t / 16;
  const uint8_t* b8 = src + (row * (k / 32) + sb * 8 + t / 32) * 34;
  const float x =
      __half2float(*(const __half*)b8) * (float)(int8_t)b8[2 + t % 32];
  float mn = x, mx = x;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    mn = fminf(mn, __shfl_xor(mn, o, 32));
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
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
  uint8_t* o = dst + (row * nsb + sb) * 84;
  if (t < 16)
    o[t] = (uint8_t)(scq[t] | (mq[t] << 4));
  if (t < 64) {
    const int n = t / 32, l = t % 32;
    uint8_t byte = 0;
    for (int j = 0; j < 4; ++j)
      byte |= q[128 * n + 32 * j + l] << (2 * j);
    o[16 + t] = byte;
  }
  if (t == 0) {
    *(__half*)(o + 80) = hd;
    *(__half*)(o + 82) = hm;
  }
}

// Exact rescoring of shortlisted head rows: wave per (row, candidate), the
// Q8_0 head row against the F16 hidden row.
__global__ void __launch_bounds__(256)
    k_rescore(const uint8_t* __restrict__ head, const _Float16* __restrict__ h,
              const int* __restrict__ ids, int per_row, int total,
              float* __restrict__ out) {
  const int wid = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (wid >= total)
    return;
  const int r = wid / per_row;
  const uint8_t* w = head + (size_t)ids[wid] * (kEmbd / 32) * 34;
  const _Float16* x = h + (size_t)r * kEmbd;
  float acc = 0.f;
  for (int b = 0; b < kEmbd / 32; ++b) {
    const uint8_t* blk = w + b * 34;
    acc += __half2float(*(const __half*)blk) * (float)(int8_t)blk[2 + l] *
           (float)x[b * 32 + l];
  }
  acc = wsum(acc);
  if (l == 0)
    out[wid] = acc;
}

// The 16 best of each row's `kShortlist` (value, id) pairs: wave per row.
__global__ void __launch_bounds__(32)
    k_top16_of_list(const float* __restrict__ v, const int* __restrict__ id,
                    float* vals, int* ids) {
  constexpr int P = kShortlist / 32;
  const int row = blockIdx.x, l = threadIdx.x;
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

}  // namespace

void RmsNorm(hipStream_t s, const float* x, const float* w, float* out,
             _Float16* out16, int n, float eps) {
  k_rms<<<n, 256, 0, s>>>(x, w, out, out16, eps);
  Chk("rms");
}
void DynConv(hipStream_t s, const float* x, const float* coef,
             const float* base, int side, float* out, _Float16* out16, int n) {
  k_dynconv<<<(n * kEmbd + 255) / 256, 256, 0, s>>>(x, coef, base, side, out,
                                                    out16, n);
  Chk("dynconv");
}
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps) {
  k_qk<<<dim3(kBlock, kHeads + kKvHeads), 64, 0, s>>>(q, k, qnorm, knorm, pos,
                                                      theta, eps);
  Chk("qk");
}
void Attn(hipStream_t s, const AttnArgs& a) {
  k_attn<<<dim3(kHeads, a.nsplits), 256, 0, s>>>(a);
  k_attn_combine<<<dim3(kHeads, kBlock), 128, 0, s>>>(a);
  Chk("attn");
}
void TopK(hipStream_t s, const float* logits, int ld, int n, int rows,
          float* ws, float* vals, int* ids, int kout) {
  if (n > kTkBlocks * 256 * kTkPer)
    throw std::runtime_error("inkling2 dflash2: top-k row too long");
  k_topk1<<<dim3(kTkBlocks, rows), 256, 0, s>>>(logits, ld, n, ws);
  if (kout == kShortlist)
    k_topk2<kShortlist><<<rows, 256, 0, s>>>(ws, n, vals, ids);
  else
    k_topk2<kTopK><<<rows, 256, 0, s>>>(ws, n, vals, ids);
  Chk("topk");
}
void Select(hipStream_t s, float cap, const SelectBatch& b) {
  if (b.count < 1 || b.count > kMaxSelect)
    throw std::runtime_error("inkling2 dflash2: bad selector batch");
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

}  // namespace gufo::models::inkling2::d2

namespace gufo::models::inkling2::d2 {
void GemvK(hipStream_t s, int type, int n, const void* const* w, const int* m,
           int k, const _Float16* x, float* const* y, int nrows, void* qa,
           float* qs, float* xs, float* xs16) {
  if (type != 10 && type != 12 && type != 14)
    throw std::runtime_error("inkling2 dflash2: k-quant gemv type");
  if (nrows < 1 || nrows > 64 || k % 256 != 0 || n < 1 || n > 3)
    throw std::runtime_error("inkling2 dflash2: k-quant gemv shape");
  Q4kSet set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("inkling2 dflash2: k-quant gemv shape");
    set.w[i] = static_cast<const uint8_t*>(w[i]);
    set.y[i] = y[i];
    set.m[i] = m[i];
    set.blocks[i] = m[i] / 16;
    blocks += m[i] / 16;
  }
  const int ntiles = (nrows + 15) / 16;
  const int qwarps = ntiles * 16 * (k / 32);
  v4i* qap = static_cast<v4i*>(qa);
  k_quant_act<<<(qwarps + 7) / 8, 256, 0, s>>>(x, nrows, k, qap, qs, xs,
                                               type == 10 ? xs16 : nullptr);
  // gfx1151, 8 rows: 8 waves per 16-row tile beat 2, 4 and 16, and one
  // 64-value unit in flight per wave beat 2 and 3.
  constexpr int NW = 8;
  if (type == 10) {  // Q2_K
    if (nrows <= 8)
      k_gemv_q2k<NW, 1, 4>
          <<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else if (nrows <= 16)
      k_gemv_q2k<NW, 1, 8>
          <<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else if (nrows <= 32)
      k_gemv_q2k<NW, 2, 8>
          <<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else if (nrows <= 48)
      k_gemv_q2k<NW, 3, 8>
          <<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    else
      k_gemv_q2k<NW, 4, 8>
          <<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs16, nrows);
    Chk("q2k gemv");
    return;
  }
  if (type == 14) {  // Q6_K
    if (nrows <= 8)
      k_gemv_q6k<NW, 1, 4><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
    else if (nrows <= 16)
      k_gemv_q6k<NW, 1, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
    else if (nrows <= 32)
      k_gemv_q6k<NW, 2, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
    else if (nrows <= 48)
      k_gemv_q6k<NW, 3, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
    else
      k_gemv_q6k<NW, 4, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
    Chk("q6k gemv");
    return;
  }
  if (nrows <= 8)
    k_gemv_q4k<NW, 1, 4><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else if (nrows <= 16)
    k_gemv_q4k<NW, 1, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else if (nrows <= 32)
    k_gemv_q4k<NW, 2, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else if (nrows <= 48)
    k_gemv_q4k<NW, 3, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  else
    k_gemv_q4k<NW, 4, 8><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, xs, nrows);
  Chk("q4k gemv");
}
}  // namespace gufo::models::inkling2::d2

namespace gufo::models::inkling2::d2 {}  // namespace gufo::models::inkling2::d2

namespace gufo::models::inkling2::d2 {
void Q8ToQ2K(hipStream_t s, const void* src, int rows, int k, void* dst) {
  if (k % 256 != 0 || rows < 1)
    throw std::runtime_error("inkling2 dflash2: q2k requant shape");
  k_q8_to_q2k<<<rows*(k / 256), 256, 0, s>>>(static_cast<const uint8_t*>(src),
                                             k, static_cast<uint8_t*>(dst));
  Chk("q2k requant");
}
void Rescore(hipStream_t s, const void* head, const _Float16* h, const int* ids,
             int rows, float* out) {
  const int total = rows * kShortlist;
  k_rescore<<<(total + 7) / 8, 256, 0, s>>>(static_cast<const uint8_t*>(head),
                                            h, ids, kShortlist, total, out);
  Chk("rescore");
}
void Top16OfList(hipStream_t s, const float* v, const int* id, int rows,
                 float* vals, int* ids) {
  k_top16_of_list<<<rows, 32, 0, s>>>(v, id, vals, ids);
  Chk("top16 of list");
}
}  // namespace gufo::models::inkling2::d2
