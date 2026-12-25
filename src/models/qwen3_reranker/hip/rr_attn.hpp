// rr_attn.hpp: packed varlen causal GQA attention for the reranker, d = 128,
// 16 q heads / 8 kv heads, gfx1151 WMMA.
//
// Contract (all dtypes f16 unless stated; fp32 accumulation; bf16 output):
//
//   Q   [rows][16][128] fp32 queries (RoPE applied); the kernel multiplies
//       by 1/sqrt(128) and rounds to f16 once.
//   Kf  fragment layout, per kv head h and 16-key tile kt (kt = slot / 16):
//       Kf[((h*NKT + kt)*8 + c)*256 + key*16 + dd]
//         = K[slot = 16*kt + key][h][16*c + dd]
//       (c = 16-wide d chunk, 512 B per (kt, c) fragment)
//   Vf  fragment layout (V transposed):
//       Vf[((h*8 + dt)*NKT + kt)*256 + dd*16 + m]
//         = V[slot = 16*kt + key(m)][h][16*dt + dd]
//       key(m) = 2m for m < 8, 2(m-8)+1 for m >= 8 (even keys first, then odd
//       keys; matches the lane^16 probability exchange)
//   O   [rows][ldo] bf16 context (heads at head*128; ldo defaults to 2048,
//       pass 2112 for a padded GEMM input); fp32 O / fp32 sum, rounded RNE.
//
// Sequences live in KV "slots": each sequence owns slots
// [slot_base, slot_base + 32*ceil(len/32)), slot_base % 32 == 0. Pad slots of
// V MUST be zero (finite); pad K slots may be anything finite. Key positions
// are sequence-relative (position p of a sequence is slot slot_base + p), so a
// sequence's result is independent of where it sits in the pack. A shared
// prefix is handled by the caller copying the prefix K/V slots into the head
// of each pair's slot range.
//
// Query work is a table of tiles: {q_begin, q_count (1..16), slot_base,
// pos0}; query i of a tile is token q_begin + i at sequence position pos0 + i
// and sees positions 0..pos0 + i. Tiles are independent; order the table
// heavy-first.
//
// Exactness: per query row the key order is chunks of 32 keys from the
// sequence start; masked / pad keys contribute exact zeros (p == 0 against
// zero or finite V); softmax stats are updated per chunk in a fixed order ->
// bit-identical results for any packing, any offset, any neighbours. No
// atomics. WMMA key steps are 16-aligned in slot space.
#pragma once
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace gufo::models::qwen3_reranker::rra {
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
#if defined(__GFX12__)
using v8h = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
__device__ __forceinline__ v8h LoadF12(const uint16_t* p) {
  v8h f;
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  __builtin_memcpy(&f, &u, sizeof(f));
  return f;
}
#endif
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
struct Tile {
  uint32_t q_begin, q_count, slot_base, pos0;
};
__device__ __forceinline__ v16h LoadF(const uint16_t* p) {
  union {
    v16h f;
    uint4 u[2];
  } c;
  c.u[0] = *reinterpret_cast<const uint4*>(p);
  c.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return c.f;
}
__device__ __forceinline__ uint16_t F2Bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float Swap16(float v) {
  return __uint_as_float(
      __builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v),
                                   0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ uint32_t Swap16u(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false,
                                      false);
}
constexpr float kLog2e = 1.4426950408889634f;

// ---- LDS-staged variant: the block's 4 waves (2 tiles x 2 q heads of one kv
// head) share each 32-key chunk through LDS ------ K/V chunks are staged global
// -> registers -> LDS with a double buffer (one barrier per chunk), so no wave
// ever waits on a global load that was issued just before its use. Tiles come
// in pairs inside one sequence (BuildPlan pads odd counts with q_count == 0).
__device__ __forceinline__ v16h
LoadFH(const uint16_t* p,
       int hi) {  // 16 B per lane + lane^16 exchange (half the LDS traffic)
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
    v16h f;
    uint4 u[2];
  } c;
  c.u[0] = hi ? peer : own;
  c.u[1] = hi ? own : peer;
  return c.f;
}
template<int TPB, int QM>  // QM 0: fp32 Q rows, 1: f16 pre-scaled Q rows, 2:
                           // f16 pre-scaled Q in the tile fragment layout
__global__ __launch_bounds__(64 * TPB) void AttnKernelL(
    const float* __restrict__ q, const uint16_t* __restrict__ q16,
    const uint16_t* __restrict__ kf, const uint16_t* __restrict__ vf,
    uint16_t* __restrict__ out, const Tile* __restrict__ tiles, uint32_t ntiles,
    uint32_t nkt, uint32_t ldo) {
  __shared__ __align__(16)
      uint16_t sk[2][2 * 8 * 256];  // [buf][h(2)][c(8)][key16][dd16]
  __shared__ __align__(16)
      uint16_t sv[2][8 * 2 * 256];  // [buf][dt(8)][h(2)][dd16][m16]
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, sl = lane & 15,
            hi = lane >> 4;
  const uint32_t kvh = blockIdx.y, head = kvh * 2 + (wave & 1);
  constexpr int NT = 64 * TPB,
                NL =
                    512 /
                    NT;  // threads; 16 B loads per thread per operand per chunk
  const Tile t0 = tiles[blockIdx.x * TPB];
  const Tile t = tiles[blockIdx.x * TPB + (wave >> 1)];
  int nch = 0;
#pragma unroll
  for (int i = 0; i < TPB; ++i) {
    const Tile ti = tiles[blockIdx.x * TPB + i];
    nch = max(nch, ti.q_count ? (int)((ti.pos0 + ti.q_count - 1) >> 5) + 1 : 0);
  }
  const int mynch = t.q_count ? (int)((t.pos0 + t.q_count - 1) >> 5) + 1 : 0;
  const uint32_t kt0 = t0.slot_base >> 4;
  const bool qvalid = (uint32_t)sl < t.q_count;
  const int qpos = (int)t.pos0 + sl;
  v8f o[8] = {};
  float mx = -INFINITY, sum = 0.f;
  uint4 rk[NL], rv[NL];
#define RRA_GLOAD(J)                                                    \
  do {                                                                  \
    const uint16_t* ks_ =                                               \
        kf + ((size_t)(kvh * nkt + kt0 + 2 * (J)) * 8) * 256;           \
    _Pragma("unroll") for (int i = 0; i < NL; ++i) rk[i] =              \
        *reinterpret_cast<const uint4*>(ks_ + (tid + NT * i) * 8);      \
    _Pragma("unroll") for (int i = 0; i < NL; ++i) {                    \
      const int idx = tid + NT * i, dt = idx >> 6, o8 = idx & 63;       \
      rv[i] = *reinterpret_cast<const uint4*>(                          \
          vf + ((size_t)((kvh * 8 + dt) * nkt + kt0 + 2 * (J))) * 256 + \
          o8 * 8);                                                      \
    }                                                                   \
  } while (0)
#define RRA_LSTORE(B)                                                 \
  do {                                                                \
    _Pragma("unroll") for (int i = 0; i < NL; ++i) *                  \
        reinterpret_cast<uint4*>(&sk[B][(tid + NT * i) * 8]) = rk[i]; \
    _Pragma("unroll") for (int i = 0; i < NL; ++i) {                  \
      const int idx = tid + NT * i, dt = idx >> 6, o8 = idx & 63;     \
      *reinterpret_cast<uint4*>(&sv[B][dt * 512 + o8 * 8]) = rv[i];   \
    }                                                                 \
  } while (0)
  RRA_GLOAD(0);  // the chunk-0 loads are in flight while Q is read
#if defined(__GFX12__)
  v8h qf[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    if constexpr (QM == 2) {
      qf[c] = LoadF12(
          q16 +
          ((size_t)((blockIdx.x * TPB + (wave >> 1)) * 16 + head) * 8 + c) *
              256 +
          sl * 16 + hi * 8);
    } else if constexpr (QM == 1) {
      qf[c] = qvalid
                  ? LoadF12(q16 + ((size_t)(t.q_begin + sl) * 16 + head) * 128 +
                            c * 16 + hi * 8)
                  : (v8h){};
    } else if (qvalid) {
      const float4* qp = reinterpret_cast<const float4*>(
          q + ((size_t)(t.q_begin + sl) * 16 + head) * 128 + c * 16 + hi * 8);
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const float4 f = qp[v];
        qf[c][4 * v + 0] = (_Float16)(f.x * 0.08838834764831845f);
        qf[c][4 * v + 1] = (_Float16)(f.y * 0.08838834764831845f);
        qf[c][4 * v + 2] = (_Float16)(f.z * 0.08838834764831845f);
        qf[c][4 * v + 3] = (_Float16)(f.w * 0.08838834764831845f);
      }
    } else
      qf[c] = (v8h){};
  }
#else
  v16h qf[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    if constexpr (QM ==
                  2) {  // fragment layout: Qf[((tile*16 + head)*8 + c)*256 +
                        // i*16 + dd], tile = index into the plan's tile table;
                        // 512 B contiguous per fragment
      qf[c] = LoadF(
          q16 +
          ((size_t)((blockIdx.x * TPB + (wave >> 1)) * 16 + head) * 8 + c) *
              256 +
          sl * 16);
    } else if constexpr (QM == 1) {  // Q already f16 and pre-scaled: x = f16(q
                                     // * 1/sqrt(128)) -- bit-identical to the
                                     // fp32 path, half the bytes
      qf[c] = qvalid
                  ? LoadF(q16 + ((size_t)(t.q_begin + sl) * 16 + head) * 128 +
                          c * 16)
                  : (v16h){};
    } else if (qvalid) {
      const float4* qp = reinterpret_cast<const float4*>(
          q + ((size_t)(t.q_begin + sl) * 16 + head) * 128 + c * 16);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float4 f = qp[v];
        qf[c][4 * v + 0] = (_Float16)(f.x * 0.08838834764831845f);
        qf[c][4 * v + 1] = (_Float16)(f.y * 0.08838834764831845f);
        qf[c][4 * v + 2] = (_Float16)(f.z * 0.08838834764831845f);
        qf[c][4 * v + 3] = (_Float16)(f.w * 0.08838834764831845f);
      }
    } else
      qf[c] = (v16h){};
  }
#endif
#pragma unroll
  for (int c = 0; c < 8; ++c)
    asm volatile(""
                 : "+v"(qf[c]));  // pin the Q loads before the first barrier
                                  // (otherwise the compiler sinks them to the
                                  // first QK^T and exposes their latency)
  RRA_LSTORE(0);
  __syncthreads();
  for (int j = 0; j < nch; ++j) {
    const int cur = j & 1;
    RRA_GLOAD(min(j + 1, nch - 1));  // branch-free (arrays under a conditional
                                     // were demoted to scratch)
    if (j < mynch) {
      v8f s[2] = {};
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 8; ++c)
#if defined(__GFX12__)
          s[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
              LoadF12(&sk[cur][(h * 8 + c) * 256 + sl * 16 + hi * 8]), qf[c],
              s[h]);
#else
          s[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              ((c & 1) == 0)
                  ? LoadF(&sk[cur][(h * 8 + c) * 256 + sl * 16])
                  : LoadFH(&sk[cur][(h * 8 + c) * 256 + sl * 16], hi),
              qf[c], s[h]);
#endif
      float tot[16], nmx = mx;
      // wave-uniform (scalar) condition: only the chunks that reach the tile's
      // diagonal, or a partial tile, need the mask
      const bool masked =
          (uint32_t)(j * 32 + 31) > __builtin_amdgcn_readfirstlane(t.pos0) ||
          __builtin_amdgcn_readfirstlane(t.q_count) < 16;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int l = 0; l < 8; ++l)
          tot[h * 8 + l] = s[h][l] * kLog2e;
      if (masked) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int l = 0; l < 8; ++l) {
#if defined(__GFX12__)
            const int kpos = j * 32 + h * 16 + hi * 8 + l;
#else
            const int kpos = j * 32 + h * 16 + 2 * l + hi;
#endif
            if (kpos > qpos || !qvalid)
              tot[h * 8 + l] = -INFINITY;
          }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i)
        nmx = fmaxf(nmx, tot[i]);
      nmx = fmaxf(nmx, Swap16(nmx));
      const float shifted = nmx == -INFINITY ? 0.f : nmx;
      const float corr = __builtin_amdgcn_exp2f(mx - shifted);
      float sub = 0.f;
#if defined(__GFX12__)
      v8h pf[2];
#else
      v16h pf[2];
#endif
      const bool dj = qvalid && (qpos >> 5) == j && (qpos & 15) != 15;
      const bool anyd = __any(dj);
      v16h pd = {};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t own[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          _Float16 a = (_Float16)__builtin_amdgcn_exp2f(tot[h * 8 + 2 * m] -
                                                        shifted),
                   b = (_Float16)__builtin_amdgcn_exp2f(tot[h * 8 + 2 * m + 1] -
                                                        shifted);
          sub += (float)a + (float)b;
          union {
            _Float16 hh[2];
            uint32_t u;
          } pk;
          pk.hh[0] = a;
          pk.hh[1] = b;
          own[m] = pk.u;
        }
        const bool isd = dj && (((qpos >> 4) & 1) == h);
#if defined(__GFX12__)
        union {
          v8h f;
          uint32_t u[4];
        } pu8;
#pragma unroll
        for (int m = 0; m < 4; ++m)
          pu8.u[m] = own[m];
        pf[h] = isd ? (v8h){} : pu8.f;
        if (anyd) {
          uint32_t peer[4];
#pragma unroll
          for (int m = 0; m < 4; ++m)
            peer[m] = Swap16u(own[m]);
          if (isd) {
            union {
              v16h f;
              uint32_t u[8];
            } pu16;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              pu16.u[m] = hi ? peer[m] : own[m];
              pu16.u[4 + m] = hi ? own[m] : peer[m];
            }
            pd = pu16.f;
          }
        }
#else
        uint32_t peer[4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
          peer[m] = Swap16u(own[m]);
        union {
          v16h f;
          uint32_t u[8];
        } pu;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          pu.u[m] = hi ? peer[m] : own[m];
          pu.u[4 + m] = hi ? own[m] : peer[m];
        }
        pf[h] = isd ? (v16h){} : pu.f;
        if (isd)
          pd = pu.f;
#endif
      }
      sub += Swap16(sub);
      sum = sum * corr + sub;
      mx = nmx;
      // o *= corr is the identity when corr is exactly 1 (the row maximum did
      // not move); lanes without a query are never stored.
      if (!__all(corr == 1.0f || !qvalid)) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            o[dt][e] *= corr;
      }
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#if defined(__GFX12__)
          o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
              LoadF12(&sv[cur][(dt * 2 + h) * 256 + sl * 16 + hi * 8]), pf[h],
              o[dt]);
#else
          o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              LoadF(&sv[cur][(dt * 2 + h) * 256 + sl * 16]), pf[h], o[dt]);
#endif
        if (anyd) {  // diagonal group on the VALU: O[d] += sum_kk P[kk] *
                     // V[kk][d] in fixed kk order (pd is zero for lanes without
                     // one)
          const int hd = (qpos >> 4) & 1;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
#if defined(__GFX12__)
            const int d_loc = hi * 8 + e;
#else
            const int d_loc = 2 * e + hi;
#endif
            const uint4* vp = reinterpret_cast<const uint4*>(
                &sv[cur][(dt * 2 + hd) * 256 + d_loc * 16]);
            union {
              uint4 u[2];
              _Float16 f[16];
            } vv;
            vv.u[0] = vp[0];
            vv.u[1] = vp[1];
            float acc = o[dt][e];
#pragma unroll
            for (int kk = 0; kk < 16; ++kk)
              acc = __builtin_fmaf((float)pd[kk], (float)vv.f[kk], acc);
            o[dt][e] = acc;
          }
        }
      }
    }
    if (cur)
      RRA_LSTORE(0);
    else
      RRA_LSTORE(1);
    __syncthreads();
  }
#undef RRA_GLOAD
#undef RRA_LSTORE
  if (qvalid) {
    const float inv = 1.0f / sum;
    uint16_t* op =
        out + (size_t)(t.q_begin + sl) * ldo +
        head * 128;  // ldo: output row pitch in elements (>= 2048); use 2048+64
                     // so the O GEMM reads a padded pitch
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      uint32_t bf[8];
#pragma unroll
      for (int l = 0; l < 8; ++l)
        bf[l] = F2Bf(o[dt][l] * inv);
#if defined(__GFX12__)
      // On gfx12 lane (sl, hi) already holds 8 consecutive d = hi * 8 + l.
      uint32_t w[4];
#pragma unroll
      for (int m = 0; m < 4; ++m)
        w[m] = bf[2 * m] | (bf[2 * m + 1] << 16);
      *reinterpret_cast<uint4*>(op + dt * 16 + hi * 8) =
          make_uint4(w[0], w[1], w[2], w[3]);
#else
      // lane (sl, hi) holds d = 2l + hi of this 16-wide tile, l = 0..7.
      // Exchange so each lane owns 8 consecutive d: half 0 -> d 0..7, half 1 ->
      // d 8..15.
      uint32_t send[2], recv[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {  // hi=0 sends l = 4..7 (even d), hi=1 sends
                                     // l = 0..3 (odd d), two bf16 per word
        const uint32_t a0 = hi ? bf[2 * m] : bf[4 + 2 * m],
                       a1 = hi ? bf[2 * m + 1] : bf[4 + 2 * m + 1];
        send[m] = a0 | (a1 << 16);
        recv[m] = Swap16u(send[m]);
      }
      uint32_t w[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t pr = (recv[m >> 1] >> ((m & 1) * 16)) &
                            0xffffu;  // partner's value for pair l (= m in half
                                      // 0, 4 + m in half 1)
        w[m] = hi ? (pr | (bf[4 + m] << 16)) : (bf[m] | (pr << 16));
      }
      *reinterpret_cast<uint4*>(op + dt * 16 + hi * 8) =
          make_uint4(w[0], w[1], w[2], w[3]);
#endif
    }
  }
}

constexpr int kTilesPerBlock =
    2;  // tiles (16 queries each) per block; 4 measured no faster
template<int TPB = kTilesPerBlock>
inline void LaunchAttnL(const float* q, const uint16_t* kf, const uint16_t* vf,
                        uint16_t* out, const Tile* tiles_dev, uint32_t ntiles,
                        uint32_t nkt, hipStream_t st = 0,
                        const uint16_t* q16 = nullptr, bool q_is_frag = false,
                        uint32_t ldo = 2048) {
  if (q16 != nullptr && q_is_frag)
    AttnKernelL<TPB, 2><<<dim3(ntiles / TPB, 8), 64 * TPB, 0, st>>>(
        q, q16, kf, vf, out, tiles_dev, ntiles, nkt, ldo);
  else if (q16 != nullptr)
    AttnKernelL<TPB, 1><<<dim3(ntiles / TPB, 8), 64 * TPB, 0, st>>>(
        q, q16, kf, vf, out, tiles_dev, ntiles, nkt, ldo);
  else
    AttnKernelL<TPB, 0><<<dim3(ntiles / TPB, 8), 64 * TPB, 0, st>>>(
        q, q16, kf, vf, out, tiles_dev, ntiles, nkt, ldo);
}

}  // namespace gufo::models::qwen3_reranker::rra

// ---- host plan: sequences -> slot space, tile table, slot->row map
// ------------------------------------------------------
#include <algorithm>
#include <vector>
namespace gufo::models::qwen3_reranker::rra {
// One sequence of the packed batch. Query rows q_row0 .. q_row0+q_count-1 hold
// positions first_pos .. first_pos+q_count-1. Key position p (0 .. total_len-1)
// lives in packed K/V row pre_row0 + p when p < pre_len (the pair's own prefix
// rows, or the shared prefix stored once at rows 0..pre_len-1), else in row
// own_row + (p - pre_len). total_len = first_pos + q_count. (A prefix-only
// sequence: pre_len = 0, own_row = 0.)
struct SeqSpec {
  int q_row0, q_count, first_pos, pre_len, own_row;
  int pre_row0 = 0;
};
struct Plan {
  std::vector<Tile> tiles;
  std::vector<int32_t> slot_row;
  uint32_t nkt = 0;
  std::vector<int32_t>
      q_row_slot; /* query row -> tile*16 + i (Q fragment layout), -1 if none */
};
inline Plan BuildPlan(const std::vector<SeqSpec>& seqs,
                      int tiles_per_block = kTilesPerBlock) {
  Plan pl;
  uint32_t slot = 0;
  for (const auto& s : seqs) {
    const int total = s.first_pos + s.q_count;
    const uint32_t span = ((total + 31) / 32) * 32;
    pl.slot_row.resize(slot + span, -1);
    for (int p = 0; p < total; ++p)
      pl.slot_row[slot + p] =
          p < s.pre_len ? s.pre_row0 + p : s.own_row + (p - s.pre_len);
    const size_t first = pl.tiles.size();
    for (int i0 = 0; i0 < s.q_count; i0 += 16)
      pl.tiles.push_back({(uint32_t)(s.q_row0 + i0),
                          (uint32_t)std::min(16, s.q_count - i0), slot,
                          (uint32_t)(s.first_pos + i0)});
    while ((pl.tiles.size() - first) % tiles_per_block)
      pl.tiles.push_back(
          {(uint32_t)s.q_row0, 0u, slot,
           (uint32_t)s.first_pos});  // pad: the staged kernel works on groups
                                     // of tiles_per_block tiles of one sequence
    std::reverse(pl.tiles.begin() + first,
                 pl.tiles.end());  // sequence-major (L2 locality), heavy-first
                                   // inside a sequence
    slot += span;
  }
  pl.nkt = slot / 16;
  int maxq = 0;
  for (const auto& s : seqs)
    maxq = std::max(maxq, s.q_row0 + s.q_count);
  pl.q_row_slot.assign(maxq, -1);
  for (size_t t = 0; t < pl.tiles.size(); ++t)
    for (uint32_t i = 0; i < pl.tiles[t].q_count; ++i)
      pl.q_row_slot[pl.tiles[t].q_begin + i] = (int32_t)(t * 16 + i);
  return pl;
}
}  // namespace gufo::models::qwen3_reranker::rra
