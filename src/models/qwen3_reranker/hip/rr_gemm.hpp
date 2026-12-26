// rr_gemm.hpp: batch-invariant bf16 WMMA GEMM for the reranker, with its fused
// epilogues (the GEMM behind k::Gemm and friends).
//
//   y[tok][n] = sum_k x[tok][k] * w[n][k]
//   x, w: bf16 bits (uint16); y: fp32
//   rr::Gemm(w, x, y, tokens, n, k, ldw, ldx, ldy, stream)
//
// Requirements: n % 128 == 0, k % 32 == 0, ldw and ldx >= k and multiples of
// 8 elements (16 B rows), ldy >= n, x readable up to the next multiple of 64
// rows (kRowPad; what those rows hold does not matter), w and x under 4 GiB.
// Row pitch matters for speed: a pitch that is an exact multiple of 2 KB (k =
// 1024/2048/3072 with ld == k) aliases in the memory system and costs ~20%; use
// ldx = k + 64 for activations the caller produces and ldw = k + 64 for
// repacked weights.
//
// Exactness: every output element is accumulated over k in strictly
// increasing 16-wide WMMA steps from zero, in fp32, with no split-K,
// independent of tile shape, `tokens`, row position and neighbouring rows.
// Speed changes are checked with the byte gate (internal README, "Numerical
// contract").
//
// Structure: token operand direct from global memory to VGPRs, one K stage
// ahead, two K steps per operand register block with one exchange across the
// half-waves (LoadPair); weights through an LDS double buffer (one barrier per
// K stage), read whole by both half-waves; grouped raster so concurrent blocks
// share operand tiles in L2/MALL. Derived from Gufo's BlockedBf16Wmma
// (tools/bench/bf16_gemm_bench.hip): same WMMA math and fragment-order staging;
// the pipeline and the epilogues are new.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "src/models/qwen3_reranker/hip/rr_rope.hpp"
namespace gufo::models::qwen3_reranker::rr {
namespace gemm_detail {
using v16s = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v4u = __attribute__((__vector_size__(16))) uint32_t;
__device__ __forceinline__ v8f Wmma(v16s a, v16s b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
// The value of lane ^ 16. Every lane is active at each use; `fi` saves a copy
// of the unused old value.
__device__ __forceinline__ uint32_t Peer16(uint32_t v) {
  return __builtin_amdgcn_permlanex16(0U, v, 0x76543210u, 0xfedcba98u, true,
                                      false);
}
// Fragment = 16 contiguous bf16 of one staged row, whole in both half-waves
// (the WMMA reads its B operand from both). Two LDS loads are cheaper than one
// load with an exchange and eight selects.
__device__ __forceinline__ v16s LoadFrag(const short* p) {
  union {
    v16s f;
    uint4 u[2];
  } c;
  c.u[0] = *reinterpret_cast<const uint4*>(p);
  c.u[1] = *reinterpret_cast<const uint4*>(p + 8);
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
    float* p0 = resid + (size_t)(tok0 + hi) * ldr + feat0 + sl;
    if (tok0 + TT * 16 <= M) {
      // A full tile (wave-uniform): the 32 loads of 16 rows are in flight
      // together. With a branch per element each load is waited for alone.
#pragma unroll
      for (int i = 0; i < TT; ++i) {
        float r[TF][8];
#pragma unroll
        for (int j = 0; j < TF; ++j)
#pragma unroll
          for (int l = 0; l < 8; ++l)
            r[j][l] = p0[(size_t)(i * 16 + 2 * l) * ldr + j * 16];
#pragma unroll
        for (int j = 0; j < TF; ++j)
#pragma unroll
          for (int l = 0; l < 8; ++l)
            p0[(size_t)(i * 16 + 2 * l) * ldr + j * 16] =
                r[j][l] + acc[i][j][l];
      }
      return;
    }
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
      for (int l = 0; l < 8; ++l)
        if (tok0 + i * 16 + 2 * l + hi < M) {
          float* p = p0 + (size_t)(i * 16 + 2 * l) * ldr;
#pragma unroll
          for (int j = 0; j < TF; ++j)
            p[j * 16] = p[j * 16] + acc[i][j][l];
        }
  }
};
__device__ __forceinline__ uint16_t F2BfE(float f) {
  uint32_t u = __float_as_uint(f);
  const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  // a select, not a branch per value
  return (uint16_t)(__builtin_unpredictable((u & 0x7fffffffu) > 0x7f800000u)
                        ? ((u >> 16) | 0x40u)
                        : r);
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
    const int waves = 128 / (TF * 16) * nwt;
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
      for (int r = wave; r < TT * 16; r += waves) {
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
              uint16_t* f = qf_out +
                            (size_t)((tile * 16 + head) * 8 + hi) * 256 +
                            qi * 16 + sl;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                float qv = x[i] * 0.08838834764831845f;
                asm volatile("" : "+v"(qv));
                f[i * 512] = __half_as_ushort(__float2half_rn(qv));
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
            const uint32_t key = slot & 15, tile = slot >> 4;
            if (head < 24) {
              uint16_t* f = kf + (size_t)((h * nkt + tile) * 8 + hi) * 256 +
                            key * 16 + sl;
#pragma unroll
              for (int i = 0; i < 4; ++i)
                f[i * 512] = hv[i];
            } else {
              const uint32_t m = (key & 1) ? 8 + (key >> 1) : (key >> 1);
              uint16_t* f =
                  vf + (size_t)((h * 8 + hi) * nkt + tile) * 256 + sl * 16 + m;
#pragma unroll
              for (int i = 0; i < 4; ++i)
                f[(size_t)i * 512 * nkt] = hv[i];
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
// N x 16 B at a uniform base plus a lane's byte offset. The empty asms keep the
// base in scalar registers and the 32-bit offset unwidened, so the load takes
// both as they are; folded together, every operand row would hold a 64-bit
// pointer per lane.
template<int N>
__device__ __forceinline__ void LoadAt(const char* base, uint32_t offset,
                                       uint4* out) {
  using Global = const __attribute__((address_space(1))) char*;
  using GlobalQuad = const __attribute__((address_space(1))) v4u*;
  Global g = (Global)base;
  asm("" : "+s"(g));
  asm("" : "+v"(offset));
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const v4u v = *(GlobalQuad)(g + offset + 16 * i);
    out[i] = make_uint4(v[0], v[1], v[2], v[3]);
  }
}
// A WMMA reads row r of its A operand from one half-wave only: an even row from
// lane r, an odd row from lane r + 16 (the golden margins move if that does not
// hold). So a pair of K steps shares one operand register block: the lane that
// is read holds the row's 32 B of the first step, its partner lane^16 those of
// the second, and one exchange in place moves the second step into position.
__device__ __forceinline__ int TokenStep(int sl, int hi) {
  return (sl ^ hi) & 1;
}
__device__ __forceinline__ v16s LoadPair(const char* base, uint32_t offset) {
  union {
    v16s f;
    uint4 u[2];
  } c;
  LoadAt<2>(base, offset, c.u);
  return c.f;
}
__device__ __forceinline__ v16s SwapPair(v16s v) {
  union {
    v16s f;
    uint32_t u[8];
  } c;
  c.f = v;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    c.u[i] = Peer16(c.u[i]);
  return c.f;
}

template<class Epi, class RowMap, int WF, int WT, int TF, int TT, int KB>
__launch_bounds__(WF * WT * 32) __global__
    void Gemm2Kernel(const short* __restrict__ w, const short* __restrict__ x,
                     int M, int N, int K, int ldw, int ldx, Epi epi,
                     RowMap rmap, int grp) {
  constexpr int NT = WF * WT * 32, BM = WF * TF * 16, BN = WT * TT * 16,
                RF = WF * TF, CPR = KB * 2, KST = 16 * KB;
  constexpr int PW = BM * CPR / NT;
  static_assert((BM * CPR) % NT == 0, "staging must divide evenly");
  static_assert(KB % 2 == 0, "K steps come in pairs");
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
  const bool active = tok_w < M;  // wave-uniform
  // One 32-bit byte offset per lane and operand; what is uniform (the K step,
  // the tile row i, the staging part p) stays in the scalar base. A pointer per
  // row costs 14 more VGPRs, which the residual-norm and qkv kernels spill.
  const uint32_t xo =
      2 * ((uint32_t)(tok_w + sl) * ldx + TokenStep(sl, hi) * 16);
  const uint32_t wo =
      2 * ((uint32_t)rmap(f_base + tid / CPR) * ldw + (tid % CPR) * 8);
  const char* xb = reinterpret_cast<const char*>(x);
  const char* wb = reinterpret_cast<const char*>(w);
  const size_t xs = (size_t)16 * ldx * 2;
  // Staging part p starts p * NT / CPR logical rows after the first one. Every
  // row map adds up over that (f_base is a multiple of 32, a part of 16).
  static_assert(PW == 1 || NT / CPR % 16 == 0 ||
                std::is_same_v<RowMap, RowMapId>);
  constexpr int KP = KB / 2;  // pairs of K steps per stage
  v16s ra[KP][TT];
  uint4 rw[PW];
#define RR2_AISSUE(ST, KPV, SLOT)                                \
  do {                                                           \
    const size_t ko_ = ((size_t)(ST) * KST + (KPV) * 32) * 2;    \
    _Pragma("unroll") for (int i = 0; i < TT; ++i) ra[SLOT][i] = \
        LoadPair(xb + ko_ + i * xs, xo);                         \
  } while (0)
#define RR2_BGLOAD(S)                                                   \
  do {                                                                  \
    const size_t ko_ = (size_t)(S) * KST * 2;                           \
    _Pragma("unroll") for (int p = 0; p < PW; ++p) LoadAt<1>(           \
        wb + ko_ + (size_t)rmap(p * (NT / CPR)) * ldw * 2, wo, &rw[p]); \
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
    for (int kp = 0; kp < KP; ++kp)
      RR2_AISSUE(0, kp, kp);
  }
  for (int s = 0; s < nst; ++s) {
    RR2_BGLOAD(min(
        s + 1,
        nst - 1));  // branch-free: the last iteration re-reads the final stage
    const short* sb = &s_w[s & 1][0][0][0][0];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < KB; ++ks) {
        const int kp = ks / 2;
        if (ks & 1) {
#pragma unroll
          for (int i = 0; i < TT; ++i)
            ra[kp][i] = SwapPair(ra[kp][i]);
        }
#pragma unroll
        for (int j = 0; j < TF; ++j) {
          const v16s bj =
              LoadFrag(sb + ((ks * RF + wf * TF + j) * 16 + sl) * 16);
#pragma unroll
          for (int i = 0; i < TT; ++i)
            acc[i][j] = Wmma(ra[kp][i], bj, acc[i][j]);
        }
        if (ks & 1) {  // the pair is used up: the same registers take that
                       // pair of the next stage
          RR2_AISSUE(min(s + 1, nst - 1), kp, kp);
          // Without the fence the compiler sinks these loads to their use.
          __builtin_amdgcn_sched_barrier(0);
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
template<int WF, int WT, int TF, int TT, int KB, class Epi,
         class RowMap = RowMapId>
inline void LaunchCfg(const uint16_t* w, const uint16_t* x, int tokens, int n,
                      int k, int ldw, int ldx, Epi epi, hipStream_t st = 0,
                      RowMap rmap = RowMap{}) {
  constexpr int BM = WF * TF * 16, BN = WT * TT * 16;
  if (tokens <= 0)
    return;
  const int blocks = ((tokens + BN - 1) / BN) * (n / BM);
  Gemm2Kernel<Epi, RowMap, WF, WT, TF, TT, KB><<<blocks, WF * WT * 32, 0, st>>>(
      reinterpret_cast<const short*>(w), reinterpret_cast<const short*>(x),
      tokens, n, k, ldw, ldx, epi, rmap, GemmGroup(k));
}
// Default config (all epilogues, all shapes, all M): 128 features x 256 tokens,
// 2 x 4 waves, 64 x 64 wave tile (16 accumulators), K stage 64, tokens direct
// from global memory one stage ahead, weights through a 32 KB LDS double
// buffer. Requirements: n % 128 == 0, k % 32 == 0 (k % 64 == 0 takes the
// K-stage-64 path, otherwise a 128 x 128 / K-stage-32 fallback), ldw / ldx
// multiples of 8 elements.
}  // namespace gemm_detail

template<class Epi, class RowMap = gemm_detail::RowMapId>
inline void GemmEpi(const uint16_t* w, const uint16_t* x, int tokens, int n,
                    int k, int ldw, int ldx, Epi epi, hipStream_t st = 0,
                    RowMap rmap = RowMap{}) {
  using namespace gemm_detail;
  if (k % 64 == 0) {
    LaunchCfg<2, 4, 4, 4, 4>(w, x, tokens, n, k, ldw, ldx, epi, st, rmap);
  } else if constexpr (!Epi::kPost) {
    LaunchCfg<2, 4, 4, 2, 2>(w, x, tokens, n, k, ldw, ldx, epi, st, rmap);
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
// The GEMMs of short batches: blocks of WF x 64 features and WT x 64 tokens
// (WF x WT waves), k % 64 == 0. The same WMMA steps per output, so the same
// bits. Faster while all blocks run at once, slower when they queue: each block
// reads its token rows again.
template<int WF, int WT>
inline void GemmResidShort(const uint16_t* w, const uint16_t* x, float* resid,
                           int tokens, int n, int k, int ldw, int ldx, int ldr,
                           hipStream_t st = 0) {
  gemm_detail::LaunchCfg<WF, WT, 4, 4, 4>(
      w, x, tokens, n, k, ldw, ldx, gemm_detail::EpiResid{resid, ldr}, st);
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
template<int WF, int WT>
inline void GemmGateUpSiluShort(const uint16_t* w, const uint16_t* x,
                                uint16_t* out, int tokens, int inter, int k,
                                int ldw, int ldx, int ldo, hipStream_t st = 0) {
  gemm_detail::LaunchCfg<WF, WT, 4, 4, 4>(w, x, tokens, 2 * inter, k, ldw, ldx,
                                          gemm_detail::EpiSiluMul{out, ldo}, st,
                                          gemm_detail::RowMapGateUp{inter});
}
// WF = 2: a block is one head.
template<int WT>
inline void GemmQkvPrepShort(const uint16_t* w, const uint16_t* x, int tokens,
                             int k, int ldw, int ldx,
                             const gemm_detail::EpiQkvPrep& epi,
                             hipStream_t st = 0) {
  gemm_detail::LaunchCfg<2, WT, 4, 4, 4>(w, x, tokens, 4096, k, ldw, ldx, epi,
                                         st);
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
}  // namespace gufo::models::qwen3_reranker::rr
