// rr_gemm.hpp: batch-invariant bf16 WMMA GEMM for the reranker, with its fused
// epilogues (the GEMM behind k::Gemm and friends).
//
//   y[tok][n] = sum_k x[tok][k] * w[n][k]
//   x, w: bf16 bits (uint16); y: fp32
//   rr::Gemm(w, x, y, tokens, n, k, ldw, ldx, ldy, stream)
//
// Requirements: n % 128 == 0, k % 32 == 0, ldw and ldx >= k and multiples of
// 8 elements (16 B rows), ldy >= n. Row pitch matters for speed: a pitch that
// is an exact multiple of 2 KB (k = 1024/2048/3072 with ld == k) aliases in
// the memory system and costs ~20%; use ldx = k + 64 for activations the
// caller produces and ldw = k + 64 for repacked weights.
//
// Exactness: every output element is accumulated over k in strictly
// increasing 16-wide WMMA steps from zero, in fp32, with no split-K,
// independent of tile shape, `tokens`, row position and neighbouring rows.
// Speed changes are checked with the byte gate (internal README, "Numerical
// contract").
//
// Structure: token operand direct from global memory to VGPRs (prefetch depth
// D), weights through an LDS double buffer (one barrier per K stage),
// fragments exchanged across the half-waves with lane^16, grouped raster so
// concurrent blocks share operand tiles in L2/MALL. Derived from Gufo's
// BlockedBf16Wmma (tools/bench/bf16_gemm_bench.hip): same WMMA math and
// fragment-order staging; the pipeline and the epilogues are new.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/qwen3_reranker/hip/rr_rope.hpp"
#include "src/models/qwen3_reranker/q8.hpp"
namespace gufo::models::qwen3_reranker::rr {
namespace gemm_detail {
using v16s = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
__device__ __forceinline__ v8f Wmma(v16s a, v16s b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
// Fragment = 16 contiguous bf16 of one staged row. Each lane reads its
// half-wave's 16 B and gets the other 16 B from lane^16 (WMMA wants the same 32
// B in both half-waves).
__device__ __forceinline__ v16s LoadFragH(const short* p, int hi) {
  const uint4 own = *reinterpret_cast<const uint4*>(p + hi * 8);
  uint4 peer;
  peer.x = __builtin_amdgcn_permlanex16(own.x, own.x, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.y = __builtin_amdgcn_permlanex16(own.y, own.y, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.z = __builtin_amdgcn_permlanex16(own.z, own.z, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.w = __builtin_amdgcn_permlanex16(own.w, own.w, 0x76543210u, 0xfedcba98u,
                                        false, false);
  union {
    v16s f;
    uint4 u[2];
  } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}
// C fragment: element l of lane (sl = lane % 16, hi = lane / 16) is token
// 2l+hi, feature sl of the 16 x 16 tile.
struct EpiF32 {
  static constexpr bool kBlock = false, kPost = false;  // y fp32 [tokens][ldy]
  float* y;
  int ldy;
  template<int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0,
                                             int feat0, int lane, int M) const {
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int j = 0; j < TF; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          if (t < M)
            y[(size_t)t * ldy + feat0 + j * 16 + sl] = acc[i][j][l];
        }
  }
};

// Weight-row maps: logical row L (0 .. n-1) of the GEMM -> physical row of w.
struct RowMapId {
  __device__ __forceinline__ int operator()(int L) const { return L; }
};
// gate_up fusion: w = [gate rows 0..I-1 ; up rows I..2I-1]. Logical rows
// alternate 16 gate / 16 up so one wave holds both halves of the same 16
// intermediate features in one lane (SiluMul fuses in the epilogue). n = 2*I, I
// % 16 == 0.
struct RowMapGateUp {
  int inter;
  __device__ __forceinline__ int operator()(int L) const {
    return (((L >> 4) & 1) ? inter : 0) + ((L >> 5) << 4) + (L & 15);
  }
};
// resid[t][n] += acc (fp32). Bit-identical to y = Gemm(...); resid += y (one
// fp32 add of the same fp32 sum).
struct EpiResid {
  static constexpr bool kBlock = false, kPost = false;
  float* resid;
  int ldr;
  template<int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0,
                                             int feat0, int lane, int M) const {
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int j = 0; j < TF; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          if (t < M) {
            float* p = resid + (size_t)t * ldr + feat0 + j * 16 + sl;
            *p = *p + acc[i][j][l];
          }
        }
  }
};
__device__ __forceinline__ uint16_t F2BfE(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float BfToF(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
// resid += acc as EpiResid, then (kPost) the RMSNorm of the finished rows into
// a bf16 buffer, done by the last of a token tile's feature-tile blocks to
// arrive (per-tile arrival counter, reset by the last block). The normalisation
// is the arithmetic of the separate row-norm kernel (a 256-thread block per
// row: thread T sums its elements T + 256 i with fma in order i = 0..3, a xor
// butterfly over each 32-lane wave, then the 8 wave sums added in order),
// mapped onto one wave per row below.
struct EpiResidNorm : EpiResid {
  static constexpr bool kPost = true;
  int* cnt;
  const uint16_t* nw;
  uint16_t* nout;
  int ldn;
  float eps;
  __device__ __forceinline__ void post(int tile, int t_base, int nrows,
                                       int nfeat_blocks, int tid,
                                       int* flag) const {
    __threadfence();
    __syncthreads();
    if (tid == 0)
      *flag = (atomicAdd(cnt + tile, 1) == nfeat_blocks - 1);
    __syncthreads();
    if (!*flag)
      return;
    __threadfence();
    if (tid == 0)
      cnt[tile] = 0;
    // Mapping of the same arithmetic onto one wave per row: thread T = 4q + j
    // (q = 0..63, j = 0..3) owns elements T + 256 i, i = 0..3, i.e. a float4 at
    // 256 i + 4 q holds the i-th element of the chains 4q..4q+3. A lane takes q
    // = lane (chains of w = 0..3) and q = lane + 32 (w = 4..7). The bits of q %
    // 8 are bits 4..2 of the thread's lane-in-wave L = T % 32 and j are
    // bits 1..0, so the xor butterfly o = 16, 8, 4 is a lane xor 4, 2, 1 and o
    // = 2, 1 is a register add; every add pairs the same two values as before.
    const int wave = tid >> 5, lane = tid & 31;
#pragma unroll 2
    for (int r = wave; r < nrows; r += 8) {
      const float* x = resid + (size_t)(t_base + r) * ldr;
      float4 v[2][4];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v[h][i] = *reinterpret_cast<const float4*>(x + 256 * i +
                                                     4 * (lane + 32 * h));
      float sw[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float c[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float a = 0.0F;
          a = fmaf(v[h][0][j], v[h][0][j], a);
          a = fmaf(v[h][1][j], v[h][1][j], a);
          a = fmaf(v[h][2][j], v[h][2][j], a);
          a = fmaf(v[h][3][j], v[h][3][j], a);
          c[j] = a;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          c[j] += __shfl_xor(c[j], 4);
          c[j] += __shfl_xor(c[j], 2);
          c[j] += __shfl_xor(c[j], 1);
        }
        c[0] += c[2];
        c[1] += c[3];         // o = 2: j xor 2
        sw[h] = c[0] + c[1];  // o = 1: j xor 1
      }
      // lane group g (8 lanes) of half h holds s_w, w = 4h + g
      float t = __shfl(sw[0], 0);
      t += __shfl(sw[0], 8);
      t += __shfl(sw[0], 16);
      t += __shfl(sw[0], 24);
      t += __shfl(sw[1], 0);
      t += __shfl(sw[1], 8);
      t += __shfl(sw[1], 16);
      t += __shfl(sw[1], 24);
      // fmaf, not a*b+c: AddNormK rounds this exactly the same way whatever
      // the compiler would contract (trimmed == untrimmed depends on it).
      const float inv = 1.0F / sqrtf(fmaf(t, 1.0F / 1024, eps));
      uint16_t* o = nout + (size_t)(t_base + r) * ldn;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = 256 * i + 4 * (lane + 32 * h);
          const uint2 wv = *reinterpret_cast<const uint2*>(nw + idx);
          const uint16_t w4[4] = {
              (uint16_t)(wv.x & 0xffffu), (uint16_t)(wv.x >> 16),
              (uint16_t)(wv.y & 0xffffu), (uint16_t)(wv.y >> 16)};
          uint32_t q[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            q[j] = F2BfE((v[h][i][j] * inv) * BfToF(w4[j]));
          *reinterpret_cast<uint2*>(o + idx) =
              make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
        }
    }
  }
};
// out[t][f] = bf16( (g / (1 + expf(-g))) * u ), g/u = gate/up accumulators of
// intermediate feature f. Use with RowMapGateUp. Same expression as the
// baseline SiluMul kernel -> bit-identical to Gemm + SiluMul.
struct EpiSiluMul {
  static constexpr bool kBlock = false, kPost = false;
  uint16_t* out;
  int ldo;
  template<int TT, int TF>
  __device__ __forceinline__ void operator()(const v8f (&acc)[TT][TF], int tok0,
                                             int feat0, int lane, int M) const {
    static_assert(TF % 2 == 0);
    const int sl = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int m = 0; m < TF / 2; ++m)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int t = tok0 + i * 16 + 2 * l + hi;
          const float g = acc[i][2 * m][l], u = acc[i][2 * m + 1][l];
          const float sg = g / (1.0F + expf(-g));
          if (t < M)
            out[(size_t)t * ldo + (feat0 >> 1) + m * 16 + sl] = F2BfE(sg * u);
        }
  }
};

// qkv GEMM (n = 4096 = [q 2048 | k 1024 | v 1024], one 128-feature tile = one
// head) with qk-norm + RoPE (+ f16 rounding) fused:
//   heads 0..15  -> Q: qk-norm + RoPE, fp32 into q_out[row][head*128 + d]
//                   (row stride ldq)
//   heads 16..23 -> K: qk-norm + RoPE, rounded to f16, into the attention
//                   fragment layout (all slots of the row)
//   heads 24..31 -> V: rounded to f16, into the fragment layout
// Per (token, head) it runs rrc::NormRope arithmetic in the same lane order
// (lane owns d = lane + 32 i), so the results are bit-identical to Gemm(fp32)
// followed by a separate qk-norm + RoPE pass and the f16 packing into the
// fragment layouts. The tile is staged through LDS 32 tokens at a time.
struct EpiQkvPrep {
  static constexpr bool kBlock = true, kPost = false;
  const int32_t*
      pos;  // RoPE position of each row (Q and K rows use the same row index)
  const uint16_t* q_norm;
  const uint16_t* k_norm;
  const float* inv_freq;
  float eps;
  float* q_out;
  int ldq;  // q_out fp32, or (if q16_out != nullptr) f16(q * 1/sqrt(128))
            // written to q16_out [row][2048] instead
  float* dbg_k =
      nullptr;  // optional: fp32 K after norm+RoPE [row][1024] (debug/tests)
  const int32_t* row_slot_off;
  const int32_t* row_slots;
  uint16_t* kf;
  uint16_t* vf;
  uint32_t nkt;
  uint16_t* q16_out = nullptr;
  uint16_t* qf_out = nullptr;
  const int32_t* q_row_slot =
      nullptr;  // if qf_out: f16(q*scale) in the attention's tile fragment
                // layout (needs q_row_slot from the plan)
  template<int TT, int TF>
  __device__ __forceinline__ void block(const v8f (&acc)[TT][TF], int head,
                                        int t_base, int wf, int wt, int nwt,
                                        int lane, int tid, int M,
                                        float* lds) const {
    const int sl = lane & 15, hi = lane >> 4, wave = tid >> 5;
    for (int p = 0; p < nwt; ++p) {
      if (p)
        __syncthreads();
      if (wt == p) {
#pragma unroll
        for (int i = 0; i < TT; ++i)
#pragma unroll
          for (int j = 0; j < TF; ++j)
#pragma unroll
            for (int l = 0; l < 8; ++l)
              lds[(i * 16 + 2 * l + hi) * 128 + wf * (TF * 16) + j * 16 + sl] =
                  acc[i][j][l];
      }
      __syncthreads();
      for (int r = wave; r < TT * 16; r += 8) {
        const int row = t_base + p * (TT * 16) + r;
        if (row >= M)
          continue;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          x[i] = lds[r * 128 + lane + 32 * i];
        if (head < 16) {
          rrc::NormRope(x, q_norm, pos[row], inv_freq, eps, lane);
          if (qf_out) {
            const int qs = q_row_slot[row];
            if (qs >= 0) {
              const uint32_t tile = (uint32_t)qs >> 4, qi = (uint32_t)qs & 15;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                float qv = x[i] * 0.08838834764831845f;
                asm volatile("" : "+v"(qv));
                const uint32_t d = lane + 32 * i;
                qf_out[((size_t)((tile * 16 + head) * 8 + (d >> 4))) * 256 +
                       qi * 16 + (d & 15)] =
                    __half_as_ushort(__float2half_rn(qv));
              }
            }
          } else if (q16_out) {
            uint16_t* d16 = q16_out + (size_t)row * ldq + head * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              float qs = x[i] * 0.08838834764831845f;
              asm volatile("" : "+v"(qs));
              d16[lane + 32 * i] = __half_as_ushort(__float2half_rn(qs));
            }
          } else {
            float* dst = q_out + (size_t)row * ldq + head * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i)
              dst[lane + 32 * i] = x[i];
          }
        } else {
          const int s0 = row_slot_off[row], s1 = row_slot_off[row + 1];
          if (s0 == s1)
            continue;
          const uint32_t h = head < 24 ? head - 16 : head - 24;
          if (head < 24)
            rrc::NormRope(x, k_norm, pos[row], inv_freq, eps, lane);
          if (dbg_k && head < 24) {
            for (int i = 0; i < 4; ++i)
              dbg_k[(size_t)row * 1024 + h * 128 + lane + 32 * i] = x[i];
          }
          uint16_t hv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            asm volatile(
                ""
                : "+v"(
                    x[i]));  // keep the fp32 value: without this the compiler
                             // fuses the last FMA into a mixed-precision f16
                             // FMA (single rounding) and K differs by 1 ulp
                             // from the fp32-then-f16 reference
            hv[i] = __half_as_ushort(__float2half_rn(x[i]));
          }
          for (int s = s0; s < s1; ++s) {
            const uint32_t slot = (uint32_t)row_slots[s];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t d = lane + 32 * i;
              if (head < 24)
                kf[((size_t)((h * nkt + (slot >> 4)) * 8 + (d >> 4))) * 256 +
                   (slot & 15) * 16 + (d & 15)] = hv[i];
              else {
                const uint32_t key = slot & 15,
                               m = (key & 1) ? 8 + (key >> 1) : (key >> 1);
                vf[((size_t)((h * 8 + (d >> 4)) * nkt + (slot >> 4))) * 256 +
                   (d & 15) * 16 + m] = hv[i];
              }
            }
          }
        }
      }
    }
  }
};

// ============================================================================
// rr kernel: token operand (WMMA A) direct global -> VGPR, weights (WMMA B)
// through LDS only.
//   block = (WF*TF*16 features) x (WT*TT*16 tokens), WF*WT waves, wave tile
//   TF x TT WMMA tiles (TT*TF accumulators).
//   main config: WF=1 WT=8 TF=4 TT=4 -> 64 features x 512 tokens,
//     16 accumulators (64x64 wave tile)
//   qkv config:  WF=2 WT=4 TF=4 TT=4 -> 128 features x 256 tokens (one head
//     per block for the fused qkv epilogue)
//   fallback:    WF=1 WT=8 TF=2 TT=4 -> 32 features x 512 tokens,
//     8 accumulators
// Every output element is still one fp32 chain over k in increasing 16-wide
// WMMA steps from zero (same as rr::Gemm).
// ============================================================================
// SKIPIDLE (template flag): waves whose tokens are all >= M skip their A loads
// and WMMAs (used when there are few token tiles).
__device__ __forceinline__ v16s FragFromReg(uint4 own, int hi) {
  uint4 peer;
  peer.x = __builtin_amdgcn_permlanex16(own.x, own.x, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.y = __builtin_amdgcn_permlanex16(own.y, own.y, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.z = __builtin_amdgcn_permlanex16(own.z, own.z, 0x76543210u, 0xfedcba98u,
                                        false, false);
  peer.w = __builtin_amdgcn_permlanex16(own.w, own.w, 0x76543210u, 0xfedcba98u,
                                        false, false);
  union {
    v16s f;
    uint4 u[2];
  } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}

template<class Epi, class RowMap, int WF, int WT, int TF, int TT, int KB, int D,
         bool SKIPIDLE>
__launch_bounds__(WF * WT * 32) __global__
    void Gemm2Kernel(const short* __restrict__ w, const short* __restrict__ x,
                     int M, int N, int K, int ldw, int ldx, Epi epi,
                     RowMap rmap, int grp) {
  constexpr int NT = WF * WT * 32, BM = WF * TF * 16, BN = WT * TT * 16,
                RF = WF * TF, CPR = KB * 2, KST = 16 * KB;
  constexpr int PW = BM * CPR / NT;
  static_assert((BM * CPR) % NT == 0, "staging must divide evenly");
  static_assert(D >= 1 && D < KB, "prefetch depth must be in [1, KB-1]");
  __shared__ __align__(16) short s_w[2][KB][RF][16][16];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sl = lane & 15,
            hi = lane >> 4;
  const int wf = wave / WT, wt = wave % WT;
  const int nTok = (M + BN - 1) / BN, nFeat = N / BM;
  const int pid = blockIdx.x, gsz0 = grp * nTok, g = pid / gsz0, ff = g * grp;
  const int gsz = min(grp, nFeat - ff), loc = pid - g * gsz0;
  const int f_base = (ff + loc % gsz) * BM, t_base = (loc / gsz) * BN;
  const int nst = K / KST;
  const int tok_w = t_base + wt * TT * 16;
  const bool active = !SKIPIDLE || tok_w < M;  // wave-uniform
  const short* xr[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) {
    const int t = tok_w + i * 16 + sl;
    xr[i] = x + (size_t)(t < M ? t : M - 1) * ldx + hi * 8;
  }
  const short* wp[PW];
#pragma unroll
  for (int p = 0; p < PW; ++p) {
    const int c = p * NT + tid;
    wp[p] = w + (size_t)rmap(f_base + c / CPR) * ldw + (c % CPR) * 8;
  }
  uint4 ra[KB][TT], rw[PW];
#define RR2_AISSUE(ST, KSV, SLOT)                                \
  do {                                                           \
    const size_t ko_ = (size_t)(ST) * KST + (size_t)(KSV) * 16;  \
    _Pragma("unroll") for (int i = 0; i < TT; ++i) ra[SLOT][i] = \
        *reinterpret_cast<const uint4*>(xr[i] + ko_);            \
  } while (0)
#define RR2_BGLOAD(S)                                      \
  do {                                                     \
    const size_t ko_ = (size_t)(S) * KST;                  \
    _Pragma("unroll") for (int p = 0; p < PW; ++p) rw[p] = \
        *reinterpret_cast<const uint4*>(wp[p] + ko_);      \
  } while (0)
#define RR2_BSTORE(B)                                              \
  do {                                                             \
    _Pragma("unroll") for (int p = 0; p < PW; ++p) {               \
      const int c = p * NT + tid, r = c / CPR, kk = c % CPR;       \
      *reinterpret_cast<uint4*>(                                   \
          &s_w[B][kk >> 1][r >> 4][r & 15][(kk & 1) * 8]) = rw[p]; \
    }                                                              \
  } while (0)
  v8f acc[TT][TF] = {};
  RR2_BGLOAD(0);
  RR2_BSTORE(0);
  __syncthreads();
  if (active) {
#pragma unroll
    for (int d = 0; d < D; ++d)
      RR2_AISSUE(0, d, d);
  }
  for (int s = 0; s < nst; ++s) {
    RR2_BGLOAD(min(
        s + 1,
        nst - 1));  // branch-free: the last iteration re-reads the final stage
    const short* sb = &s_w[s & 1][0][0][0][0];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < KB; ++ks) {
        RR2_AISSUE(min(s + ((ks + D) >= KB ? 1 : 0), nst - 1), (ks + D) % KB,
                   (ks + D) % KB);
        v16s a[TT];
#pragma unroll
        for (int i = 0; i < TT; ++i)
          a[i] = FragFromReg(ra[ks][i], hi);
#pragma unroll
        for (int j = 0; j < TF; ++j) {
          const v16s bj =
              LoadFragH(sb + ((ks * RF + wf * TF + j) * 16 + sl) * 16, hi);
#pragma unroll
          for (int i = 0; i < TT; ++i)
            acc[i][j] = Wmma(a[i], bj, acc[i][j]);
        }
      }
    }
    if (s & 1)
      RR2_BSTORE(0);
    else
      RR2_BSTORE(1);
    __syncthreads();
  }
#undef RR2_AISSUE
#undef RR2_BGLOAD
#undef RR2_BSTORE
  if constexpr (Epi::kBlock) {
    __syncthreads();
    epi.block(acc, f_base / 128, t_base, wf, wt, WT, lane, tid, M,
              reinterpret_cast<float*>(&s_w[0][0][0][0][0]));
  } else {
    epi(acc, tok_w, f_base + wf * TF * 16, lane, M);
    if constexpr (Epi::kPost) {
      __shared__ int s_flag;
      epi.post(t_base / BN, t_base, min(BN, M - t_base), nFeat, tid, &s_flag);
    }
  }
}

// Raster group: the feature tiles that run together over all token tiles. A
// group's weight tiles (group x 128 rows x k x 2 B) should stay resident in the
// cache while the token tiles stream past, and a larger group reads each token
// tile (A operand) from memory fewer times: 8 MiB of weights per group (32
// feature tiles at k = 1024; the group is cut at the feature count of the
// GEMM), never fewer than 8. Measured at 40 x 1,070: group 8 1.29 s, 16 1.26 s,
// 32 1.25 s, 48 1.25 s. The group never changes which products one output sums.
inline int GemmGroup(int k) {
  const int g = (8 << 20) / (256 * (k > 0 ? k : 1));
  return g < 8 ? 8 : (g > 48 ? 48 : g);
}
template<int WF, int WT, int TF, int TT, int KB, int D, bool SKIPIDLE,
         class Epi, class RowMap = RowMapId>
inline void LaunchCfg(const uint16_t* w, const uint16_t* x, int tokens, int n,
                      int k, int ldw, int ldx, Epi epi, hipStream_t st = 0,
                      RowMap rmap = RowMap{}) {
  constexpr int BM = WF * TF * 16, BN = WT * TT * 16;
  if (tokens <= 0)
    return;
  const int blocks = ((tokens + BN - 1) / BN) * (n / BM);
  Gemm2Kernel<Epi, RowMap, WF, WT, TF, TT, KB, D, SKIPIDLE>
      <<<blocks, WF * WT * 32, 0, st>>>(
          reinterpret_cast<const short*>(w), reinterpret_cast<const short*>(x),
          tokens, n, k, ldw, ldx, epi, rmap, GemmGroup(k));
}
// Default config (all epilogues, all shapes, all M): 128 features x 256 tokens,
// 2 x 4 waves, 64 x 64 wave tile (16 accumulators), K stage 64, A direct from
// global (prefetch depth D), weights through a 32 KB LDS double buffer.
// Requirements: n % 128 == 0, k % 32 == 0 (k % 64 == 0 takes the K-stage-64
// path, otherwise a 128 x 128 / K-stage-32 fallback), ldw / ldx multiples of 8
// elements. The prefetch depth is picked per (k, tokens) on the host; it never
// changes a bit of the output (invariance tests).
// The qkv block and residual-norm epilogues (kBlock, kPost) take D = 3 and skip
// idle waves at every M: without the idle-wave skip they keep registers in
// scratch, and D = 2 is slower for them. The other epilogues take D = 2: with
// D = 3 they keep registers in scratch.
template<class Epi>
constexpr int Depth() {
  return (Epi::kBlock || Epi::kPost) ? 3 : 2;
}
}  // namespace gemm_detail

template<class Epi, class RowMap = gemm_detail::RowMapId>
inline void GemmEpi(const uint16_t* w, const uint16_t* x, int tokens, int n,
                    int k, int ldw, int ldx, Epi epi, hipStream_t st = 0,
                    RowMap rmap = RowMap{}) {
  using namespace gemm_detail;
  constexpr int kD = Depth<Epi>();
  const bool small = tokens < 1024;  // few token tiles: let waves whose tokens
                                     // are all >= M skip their loads and WMMAs
  if (k % 64 == 0) {
    if constexpr (Epi::kBlock || Epi::kPost)
      LaunchCfg<2, 4, 4, 4, 4, kD, true>(w, x, tokens, n, k, ldw, ldx, epi, st,
                                         rmap);
    else if (small)
      LaunchCfg<2, 4, 4, 4, 4, kD, true>(w, x, tokens, n, k, ldw, ldx, epi, st,
                                         rmap);
    else
      LaunchCfg<2, 4, 4, 4, 4, kD, false>(w, x, tokens, n, k, ldw, ldx, epi, st,
                                          rmap);
  } else if constexpr (!Epi::kPost) {
    LaunchCfg<2, 4, 4, 2, 2, 1, true>(w, x, tokens, n, k, ldw, ldx, epi, st,
                                      rmap);
  } else {
    // A post epilogue (residual add and norm) has no kernel for this k:
    // skipping it would silently drop the residual. SupportedShape pins k
    // today.
    throw std::logic_error("GemmEpi: no post-epilogue kernel for this k");
  }
}
inline void GemmResid(const uint16_t* w, const uint16_t* x, float* resid,
                      int tokens, int n, int k, int ldw, int ldx, int ldr,
                      hipStream_t st = 0) {
  GemmEpi(w, x, tokens, n, k, ldw, ldx, gemm_detail::EpiResid{resid, ldr}, st);
}
// GemmResid, then nout[t][:] = bf16 RMSNorm(resid[t]) * nw for every row (n =
// 1024, k % 64 == 0): bit-identical to GemmResid followed by the row-norm
// kernel. cnt: one int per 256-token tile, zero on entry (it is left zero).
inline void GemmResidNorm(const uint16_t* w, const uint16_t* x, float* resid,
                          int tokens, int n, int k, int ldw, int ldx, int ldr,
                          int* cnt, const uint16_t* nw, uint16_t* nout, int ldn,
                          float eps, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, n, k, ldw, ldx,
          gemm_detail::EpiResidNorm{{resid, ldr}, cnt, nw, nout, ldn, eps}, st);
}
inline void GemmGateUpSilu(const uint16_t* w, const uint16_t* x, uint16_t* out,
                           int tokens, int inter, int k, int ldw, int ldx,
                           int ldo, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, 2 * inter, k, ldw, ldx,
          gemm_detail::EpiSiluMul{out, ldo}, st,
          gemm_detail::RowMapGateUp{inter});
}
inline void GemmQkvPrep(const uint16_t* w, const uint16_t* x, int tokens, int k,
                        int ldw, int ldx, const gemm_detail::EpiQkvPrep& epi,
                        hipStream_t st = 0) {
  GemmEpi(w, x, tokens, 4096, k, ldw, ldx, epi, st);
}
inline void Gemm(const uint16_t* w, const uint16_t* x, float* y, int tokens,
                 int n, int k, int ldw, int ldx, int ldy, hipStream_t st = 0) {
  GemmEpi(w, x, tokens, n, k, ldw, ldx, gemm_detail::EpiF32{y, ldy}, st);
}

// ============================================================================
// Q8_0 weight path: the same pipeline as Gemm2Kernel above, but the B operand
// is read from packed block_q8_0 rows (34 bytes per 32 K, row stride
// row_bytes = (K / 32) * 34) and decoded to bf16 into the same LDS staging.
// The A prefetch, the WMMA loop and every epilogue are shared unchanged, so
// the only numerical difference to the BF16 path is the weight values
// themselves: fp32(d) * qs with d read as fp16 (the shared decode in
// q8.hpp, matching gufo::quant::DequantizeQ8_0 and
// gufo::hip::DecodeQuantSub16's Q8_0 branch) rounded to bf16 on stage-in.
// Reading d as bf16 instead does not merely lose precision: it collapses
// true scales of order 1e-4 to 1e-2 toward 1e-27, zeroes every weight, and
// makes all layers identity. The packed weights stay
// resident; nothing is expanded to BF16.
//
// One thread owns exactly one 34-byte block per K stage: a stage covers 64 K
// (2 blocks) per row and BM is 128 rows, so 256 blocks for 256 threads
// (rr = tid / 2, b = tid % 2). Shapes outside n % 128 == 0 / k % 64 == 0 are
// rejected on the host; this model only uses K = 1024/2048/3072.
// ============================================================================
namespace gemm_detail {
template<class Epi, class RowMap, int WF, int WT, int TF, int TT, int KB, int D,
         bool SKIPIDLE>
__launch_bounds__(WF * WT * 32) __global__
    void Gemm2KernelQ8(const uint8_t* __restrict__ w,
                       const short* __restrict__ x, int M, int N, int K,
                       size_t row_bytes, int ldx, Epi epi, RowMap rmap,
                       int grp) {
  constexpr int BM = WF * TF * 16, BN = WT * TT * 16, RF = WF * TF,
                KST = 16 * KB;
  static_assert(BM == 128, "Q8 path stages BM == 128 rows");
  static_assert(D >= 1 && D < KB, "prefetch depth must be in [1, KB-1]");
  __shared__ __align__(16) short s_w[2][KB][RF][16][16];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sl = lane & 15,
            hi = lane >> 4;
  const int wf = wave / WT, wt = wave % WT;
  const int nTok = (M + BN - 1) / BN, nFeat = N / BM;
  const int pid = blockIdx.x, gsz0 = grp * nTok, g = pid / gsz0, ff = g * grp;
  const int gsz = min(grp, nFeat - ff), loc = pid - g * gsz0;
  const int f_base = (ff + loc % gsz) * BM, t_base = (loc / gsz) * BN;
  const int nst = K / KST;
  const int tok_w = t_base + wt * TT * 16;
  const bool active = !SKIPIDLE || tok_w < M;  // wave-uniform
  const short* xr[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) {
    const int t = tok_w + i * 16 + sl;
    xr[i] = x + (size_t)(t < M ? t : M - 1) * ldx + hi * 8;
  }
  // Q8 block owned by this thread for the current stage: row rr of the
  // feature tile, K-slice half b of the 64-wide stage.
  const int rr = tid / 2, b = tid % 2;
  const uint8_t* w_row = w + (size_t)rmap(f_base + rr) * row_bytes;
  uint4 ra[KB][TT];
  uint8_t qb_raw[34];
#define RR2Q8_AISSUE(ST, KSV, SLOT)                              \
  do {                                                           \
    const size_t ko_ = (size_t)(ST) * KST + (size_t)(KSV) * 16;  \
    _Pragma("unroll") for (int i = 0; i < TT; ++i) ra[SLOT][i] = \
        *reinterpret_cast<const uint4*>(xr[i] + ko_);            \
  } while (0)
#define RR2Q8_BFETCH(S)                                               \
  do {                                                                \
    const uint8_t* blk = w_row + ((size_t)(S) * 2 + b) * 34;          \
    __builtin_memcpy(qb_raw, blk, 34); /* unaligned-safe 34 B load */ \
  } while (0)
#define RR2Q8_BSTORE(B)                                                  \
  do {                                                                   \
    const uint16_t d_bits =                                              \
        static_cast<uint16_t>(qb_raw[0] | (qb_raw[1] << 8));             \
    /* fp16 scale: reading d as bf16 zeroes every weight (see above). */ \
    const float d = q8::Q8ScaleToFp32(d_bits);                           \
    _Pragma("unroll") for (int i = 0; i < 32; ++i) {                     \
      const float wv =                                                   \
          d * static_cast<float>(static_cast<int8_t>(qb_raw[2 + i]));    \
      const int p = b * 32 + i, kk = p >> 3, o = p & 7;                  \
      s_w[B][kk >> 1][rr >> 4][rr & 15][((kk & 1) << 3) + o] =           \
          static_cast<short>(F2BfE(wv));                                 \
    }                                                                    \
  } while (0)
  v8f acc[TT][TF] = {};
  RR2Q8_BFETCH(0);
  RR2Q8_BSTORE(0);
  __syncthreads();
  if (active) {
#pragma unroll
    for (int d = 0; d < D; ++d)
      RR2Q8_AISSUE(0, d, d);
  }
  for (int s = 0; s < nst; ++s) {
    RR2Q8_BFETCH(min(s + 1,
                     nst - 1));  // branch-free: the last iteration re-reads the
                                 // final stage, like the BF16 path
    const short* sb = &s_w[s & 1][0][0][0][0];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < KB; ++ks) {
        RR2Q8_AISSUE(min(s + ((ks + D) >= KB ? 1 : 0), nst - 1), (ks + D) % KB,
                     (ks + D) % KB);
        v16s a[TT];
#pragma unroll
        for (int i = 0; i < TT; ++i)
          a[i] = FragFromReg(ra[ks][i], hi);
#pragma unroll
        for (int j = 0; j < TF; ++j) {
          const v16s bj =
              LoadFragH(sb + ((ks * RF + wf * TF + j) * 16 + sl) * 16, hi);
#pragma unroll
          for (int i = 0; i < TT; ++i)
            acc[i][j] = Wmma(a[i], bj, acc[i][j]);
        }
      }
    }
    if (s & 1)
      RR2Q8_BSTORE(0);
    else
      RR2Q8_BSTORE(1);
    __syncthreads();
  }
#undef RR2Q8_AISSUE
#undef RR2Q8_BFETCH
#undef RR2Q8_BSTORE
  if constexpr (Epi::kBlock) {
    __syncthreads();
    epi.block(acc, f_base / 128, t_base, wf, wt, WT, lane, tid, M,
              reinterpret_cast<float*>(&s_w[0][0][0][0][0]));
  } else {
    epi(acc, tok_w, f_base + wf * TF * 16, lane, M);
    if constexpr (Epi::kPost) {
      __shared__ int s_flag;
      epi.post(t_base / BN, t_base, min(BN, M - t_base), nFeat, tid, &s_flag);
    }
  }
}
}  // namespace gemm_detail

template<int WF, int WT, int TF, int TT, int KB, int D, bool SKIPIDLE,
         class Epi, class RowMap = gemm_detail::RowMapId>
inline void LaunchCfgQ8(const uint8_t* w, const uint16_t* x, int tokens, int n,
                        int k, size_t row_bytes, int ldx, Epi epi,
                        hipStream_t st = 0, RowMap rmap = RowMap{}) {
  constexpr int BM = WF * TF * 16, BN = WT * TT * 16;
  if (tokens <= 0)
    return;
  const int blocks = ((tokens + BN - 1) / BN) * (n / BM);
  gemm_detail::Gemm2KernelQ8<Epi, RowMap, WF, WT, TF, TT, KB, D, SKIPIDLE>
      <<<blocks, WF * WT * 32, 0, st>>>(w, reinterpret_cast<const short*>(x),
                                        tokens, n, k, row_bytes, ldx, epi, rmap,
                                        gemm_detail::GemmGroup(k));
}

// Q8 analog of GemmEpi: same configs, same epilogues, packed weights. Only
// the K-stage-64 path exists (every K of this model is a multiple of 64);
// anything else is a host-side error, never a silent fallback.
template<class Epi, class RowMap = gemm_detail::RowMapId>
inline void GemmEpiQ8(const uint8_t* w, const uint16_t* x, int tokens, int n,
                      int k, size_t row_bytes, int ldx, Epi epi,
                      hipStream_t st = 0, RowMap rmap = RowMap{}) {
  using namespace gemm_detail;
  if (n % 128 != 0 || k % 64 != 0 || k % 32 != 0 ||
      row_bytes != static_cast<size_t>(k / 32) * 34) {
    throw std::logic_error(
        "GemmEpiQ8: needs n % 128 == 0, k % 64 == 0 and packed row_bytes");
  }
  constexpr int kD = Depth<Epi>();
  const bool small = tokens < 1024;
  if constexpr (Epi::kBlock || Epi::kPost)
    LaunchCfgQ8<2, 4, 4, 4, 4, kD, true>(w, x, tokens, n, k, row_bytes, ldx,
                                         epi, st, rmap);
  else if (small)
    LaunchCfgQ8<2, 4, 4, 4, 4, kD, true>(w, x, tokens, n, k, row_bytes, ldx,
                                         epi, st, rmap);
  else
    LaunchCfgQ8<2, 4, 4, 4, 4, kD, false>(w, x, tokens, n, k, row_bytes, ldx,
                                          epi, st, rmap);
}
inline void GemmQ8(const uint8_t* w, const uint16_t* x, float* y, int tokens,
                   int n, int k, size_t row_bytes, int ldx, int ldy,
                   hipStream_t st = 0) {
  GemmEpiQ8(w, x, tokens, n, k, row_bytes, ldx, gemm_detail::EpiF32{y, ldy},
            st);
}
inline void GemmResidQ8(const uint8_t* w, const uint16_t* x, float* resid,
                        int tokens, int n, int k, size_t row_bytes, int ldx,
                        int ldr, hipStream_t st = 0) {
  GemmEpiQ8(w, x, tokens, n, k, row_bytes, ldx,
            gemm_detail::EpiResid{resid, ldr}, st);
}
inline void GemmResidNormQ8(const uint8_t* w, const uint16_t* x, float* resid,
                            int tokens, int n, int k, size_t row_bytes, int ldx,
                            int ldr, int* cnt, const uint16_t* nw,
                            uint16_t* nout, int ldn, float eps,
                            hipStream_t st = 0) {
  GemmEpiQ8(w, x, tokens, n, k, row_bytes, ldx,
            gemm_detail::EpiResidNorm{{resid, ldr}, cnt, nw, nout, ldn, eps},
            st);
}
inline void GemmGateUpSiluQ8(const uint8_t* w, const uint16_t* x, uint16_t* out,
                             int tokens, int inter, int k, size_t row_bytes,
                             int ldx, int ldo, hipStream_t st = 0) {
  GemmEpiQ8(w, x, tokens, 2 * inter, k, row_bytes, ldx,
            gemm_detail::EpiSiluMul{out, ldo}, st,
            gemm_detail::RowMapGateUp{inter});
}
inline void GemmQkvPrepQ8(const uint8_t* w, const uint16_t* x, int tokens,
                          int k, size_t row_bytes, int ldx,
                          const gemm_detail::EpiQkvPrep& epi,
                          hipStream_t st = 0) {
  GemmEpiQ8(w, x, tokens, 4096, k, row_bytes, ldx, epi, st);
}
}  // namespace gufo::models::qwen3_reranker::rr
