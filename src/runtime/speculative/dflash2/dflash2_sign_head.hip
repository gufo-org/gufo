// Bitwise 3-bit activation x 1-bit weight draft-head shortlist kernels for the
// DFlash2 drafter (dflash2_sign_head.hpp).
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/runtime/speculative/dflash2/dflash2_sign_head.hpp"

namespace gufo::speculative::dflash2 {
namespace {

constexpr int kWave = 32;
constexpr int kThreads = 256;
constexpr int kWavesPerBlk = kThreads / kWave;  // 8
constexpr int kRowsPerWave = 256;
constexpr int kRowsPerThr = kRowsPerWave / kWave;  // 8
constexpr int kRowsPerBlk = kWavesPerBlk * kRowsPerWave;
constexpr int kBits = 3;

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2 sign_head ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

// Sanitize an F16 activation value to a finite F32 in [-65504, 65504].
// For all finite F16 values, v^2 * E <= 65504^2 * 2304 ~ 9.9e12 << F32 max,
// and min F16 subnormal (2^-24)^2 / 2304 ~ 1.5e-18 >> F32 min normal.
__device__ __forceinline__ float sanitize_f16(_Float16 h) {
  const float v = static_cast<float>(h);
  if (isnan(v))
    return 0.0f;
  if (isinf(v))
    return copysignf(65504.0f, v);
  return v;
}

// Canonicalize approximate scores before wave-local comparisons:
// NaN -> -INFINITY, -0.0f -> +0.0f (bit-level so -O3 cannot fold it away).
__device__ __forceinline__ float canon_score(float v) {
  if (isnan(v))
    return -INFINITY;
  return (__float_as_uint(v) == 0x80000000u) ? 0.0f : v;
}

// ---- BuildSignHead: 1 wave per padded vocab slot ---------------------------
// Bijection between vocab ID `orig` and table slot `slot`:
//   slot = w * 256 + local  (w in [0, n_waves), local in [0, 256))
//   orig = local * n_waves + w
// Word-major layout: bitplanes at [wi * v_pad + slot] so all 8 waves of a
// workgroup stream 8 KiB contiguously per word without power-of-2 channel
// aliasing, followed by scales at [kWords * v_pad + slot].
template<class S>
__global__ void __launch_bounds__(kThreads)
    k_build_sign_head(const uint8_t* __restrict__ q8_head, int vocab,
                      int n_waves, int v_pad, uint32_t* __restrict__ table) {
  constexpr int kWords = S::E / 32;
  const int slot = blockIdx.x * kWavesPerBlk + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (slot >= v_pad)
    return;

  const int w = slot / kRowsPerWave;
  const int local = slot % kRowsPerWave;
  const int orig = local * n_waves + w;

  if (orig >= vocab) {
    for (int wi = lane; wi < kWords; wi += kWave)
      table[static_cast<std::size_t>(wi) * v_pad + slot] = 0u;
    if (lane == 0)
      table[static_cast<std::size_t>(kWords) * v_pad + slot] = 0u;
    return;
  }

  // Q8_0 row: kWords blocks of 34 bytes (2-byte __half d + 32 int8 qs).
  // 34 is even (not 4-byte aligned), so load __half and bytes safely.
  const uint8_t* row_ptr =
      q8_head + static_cast<std::size_t>(orig) * kWords * 34;
  float sum_abs = 0.0f;

#pragma unroll 1
  for (int wi = 0; wi < kWords; ++wi) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(wi) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    const float val = d * static_cast<float>(q);
    if (isfinite(val))
      sum_abs += fabsf(val);
    const uint32_t bits = static_cast<uint32_t>(__ballot(val >= 0.0f));
    if (lane == 0)
      table[static_cast<std::size_t>(wi) * v_pad + slot] = bits;
  }

  sum_abs = wsum(sum_abs);
  if (lane == 0) {
    float mean_abs = sum_abs * (1.0f / static_cast<float>(S::E));
    if (!isfinite(mean_abs) || mean_abs <= 0.0f)
      mean_abs = 0.0f;
    table[static_cast<std::size_t>(kWords) * v_pad + slot] =
        __float_as_uint(mean_abs);
  }
}

// ---- Bit-slice quantization helper (bit-identical across all kR) -----------
// Each wave quantizes 1 row at a time with an identical 32-lane reduction over
// wi = 0..kWords-1, storing pre-inverted bitplanes (~p0, ~p1, ~p2) into LDS:
//   s_nxb[(wi * kR + r) * 3 + b]
// and per-row unbiased quantization unit q_unit = 3 * rms / 8 into s_q_unit[r].
template<int kWords, int kR>
__device__ __forceinline__ void quantize_rows_to_lds(
    const _Float16* __restrict__ h16, int rows, int wave, int lane,
    uint32_t* __restrict__ s_nxb, float* __restrict__ s_q_unit) {
  constexpr int kEmbd = kWords * 32;
  for (int r = wave; r < kR; r += kWavesPerBlk) {
    if (r >= rows) {
      if (lane == 0)
        s_q_unit[r] = 0.0f;
      for (int wi = lane; wi < kWords; wi += kWave) {
        const int base = (wi * kR + r) * kBits;
        s_nxb[base + 0] = 0xFFFFFFFFu;
        s_nxb[base + 1] = 0xFFFFFFFFu;
        s_nxb[base + 2] = 0xFFFFFFFFu;
      }
      continue;
    }

    const _Float16* xp = h16 + static_cast<std::size_t>(r) * kEmbd;
    float ss = 0.0f;
#pragma unroll 1
    for (int wi = 0; wi < kWords; ++wi) {
      const float v = sanitize_f16(xp[wi * 32 + lane]);
      ss = fmaf(v, v, ss);
    }
    ss = wsum(ss);

    float inv_clip = 0.0f;
    float q_unit = 0.0f;
    if (isfinite(ss) && ss > 0.0f) {
      const float rms = sqrtf(ss * (1.0f / static_cast<float>(kEmbd)));
      if (rms > 0.0f) {
        inv_clip = 4.0f / (3.0f * rms);
        q_unit = 0.375f * rms;
      }
    }
    if (lane == 0)
      s_q_unit[r] = q_unit;

#pragma unroll 1
    for (int wi = 0; wi < kWords; ++wi) {
      const float v = sanitize_f16(xp[wi * 32 + lane]);
      const float u = floorf(v * inv_clip + 4.0f);
      const int k = (u < 0.0f) ? 0 : ((u > 7.0f) ? 7 : static_cast<int>(u));
      const uint32_t p0 = static_cast<uint32_t>(__ballot((k & 1) != 0));
      const uint32_t p1 = static_cast<uint32_t>(__ballot((k & 2) != 0));
      const uint32_t p2 = static_cast<uint32_t>(__ballot((k & 4) != 0));
      if (lane == 0) {
        const int base = (wi * kR + r) * kBits;
        s_nxb[base + 0] = ~p0;
        s_nxb[base + 1] = ~p1;
        s_nxb[base + 2] = ~p2;
      }
    }
  }
}

// ---- Stage 1 (production vocabularies: n_waves >= 128, kPerWave == 2) ------
// Unified sub-tiled kernel for kR in {1, 2, 4, 8, 16}.
// Each wave owns 256 vocab rows (8 rows/lane), split into kNumTiles tiles of
// kTileRows contiguous 128B cache-line slices so the accumulator array
// acc[kTileRows][kR] stays in <= 64 VGPRs with 0 spills on both gfx1151 and
// gfx1150 while reading each sign-table cache line once across all kR query
// tokens. Activation bitplanes are wave-uniform and promoted to SGPRs via
// readfirstlane.
template<int kWords, int kR, int kTileRows>
__global__ void __launch_bounds__(kThreads, 2)
    k_sign_shortlist_tiled(const uint32_t* __restrict__ table, int vocab,
                           int n_waves, int v_pad,
                           const _Float16* __restrict__ h16, int rows,
                           int* __restrict__ out_i) {
  constexpr int kPerWave = 2;
  constexpr int kNumTiles = kRowsPerThr / kTileRows;
  constexpr int kBias = kWords * 32 * 7;
  static_assert(kRowsPerThr % kTileRows == 0, "kTileRows must divide 8");

  __shared__ uint32_t s_nxb[kWords * kR * kBits];
  __shared__ float s_q_unit[kR];
  // Only used when kNumTiles > 1; size 1 placeholder when kNumTiles == 1.
  __shared__ float s_top_v[kNumTiles > 1 ? kWavesPerBlk : 1]
                          [kNumTiles > 1 ? kR : 1][kPerWave];
  __shared__ int s_top_i[kNumTiles > 1 ? kWavesPerBlk : 1]
                        [kNumTiles > 1 ? kR : 1][kPerWave];

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int r0 = blockIdx.x * kR;
  const int tile_rows = min(kR, rows - r0);
  if (tile_rows <= 0)
    return;

  const _Float16* h_tile = h16 + static_cast<std::size_t>(r0) * kWords * 32;
  quantize_rows_to_lds<kWords, kR>(h_tile, tile_rows, wave, lane, s_nxb,
                                   s_q_unit);
  __syncthreads();

  const int wave_global = blockIdx.y * kWavesPerBlk + wave;
  if (wave_global >= n_waves)
    return;

  const float* scale = reinterpret_cast<const float*>(
      table + static_cast<std::size_t>(kWords) * v_pad);
  const int ld_out = n_waves * kPerWave;
  int* oi_tile = out_i + static_cast<std::size_t>(r0) * ld_out;
  const int wbase = wave_global * kRowsPerWave + lane;

  if constexpr (kNumTiles > 1) {
    if (lane == 0) {
      for (int r = 0; r < tile_rows; ++r) {
#pragma unroll
        for (int rd = 0; rd < kPerWave; ++rd) {
          s_top_v[wave][r][rd] = -INFINITY;
          s_top_i[wave][r][rd] = 0x7fffffff;
        }
      }
    }
  }

#pragma unroll 1
  for (int u_tile = 0; u_tile < kNumTiles; ++u_tile) {
    const int u_base = u_tile * kTileRows;
    int acc[kTileRows][kR];
#pragma unroll
    for (int u = 0; u < kTileRows; ++u) {
#pragma unroll
      for (int r = 0; r < kR; ++r)
        acc[u][r] = 0;
    }

#pragma unroll 1
    for (int wi = 0; wi < kWords; ++wi) {
      const uint32_t* tp =
          table + static_cast<std::size_t>(wi) * v_pad + wbase + u_base * kWave;
      uint32_t wreg[kTileRows];
#pragma unroll
      for (int u = 0; u < kTileRows; ++u)
        wreg[u] = tp[u * kWave];

#pragma unroll
      for (int r = 0; r < kR; ++r) {
        const int base = (wi * kR + r) * kBits;
        const uint32_t nxb0 = __builtin_amdgcn_readfirstlane(s_nxb[base + 0]);
        const uint32_t nxb1 = __builtin_amdgcn_readfirstlane(s_nxb[base + 1]);
        const uint32_t nxb2 = __builtin_amdgcn_readfirstlane(s_nxb[base + 2]);
#pragma unroll
        for (int u = 0; u < kTileRows; ++u) {
          const uint32_t wd = wreg[u];
          acc[u][r] += __popc(wd ^ nxb0) + (__popc(wd ^ nxb1) << 1) +
                       (__popc(wd ^ nxb2) << 2);
        }
      }
    }

    float sc[kTileRows];
    int orig[kTileRows];
#pragma unroll
    for (int u = 0; u < kTileRows; ++u) {
      const int local = (u_base + u) * kWave + lane;
      orig[u] = local * n_waves + wave_global;
      sc[u] = (orig[u] < vocab) ? scale[wbase + (u_base + u) * kWave] : 0.0f;
    }

#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (r < tile_rows) {
        const float q_unit = s_q_unit[r];
        float vals[kTileRows];
        int cur_id[kTileRows];
#pragma unroll
        for (int u = 0; u < kTileRows; ++u) {
          if (orig[u] < vocab) {
            const float v =
                (static_cast<float>(2 * acc[u][r] - kBias) * sc[u]) * q_unit;
            vals[u] = canon_score(v);
            cur_id[u] = orig[u];
          } else {
            vals[u] = -INFINITY;
            cur_id[u] = 0x7fffffff;
          }
        }

#pragma unroll
        for (int rd = 0; rd < kPerWave; ++rd) {
          float bv = vals[0];
          int bi = cur_id[0];
#pragma unroll
          for (int u = 1; u < kTileRows; ++u) {
            if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
              bv = vals[u];
              bi = cur_id[u];
            }
          }
#pragma unroll
          for (int o = kWave / 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, kWave);
            const int oi = __shfl_xor(bi, o, kWave);
            if (ov > bv || (ov == bv && oi < bi)) {
              bv = ov;
              bi = oi;
            }
          }
          if constexpr (kNumTiles == 1) {
            if (lane == 0) {
              const std::size_t pos = static_cast<std::size_t>(r) * ld_out +
                                      wave_global * kPerWave + rd;
              oi_tile[pos] = (bi < vocab) ? bi : -1;
            }
          } else {
            if (lane == 0 && bi < vocab) {
              const float v0 = s_top_v[wave][r][0];
              const int i0 = s_top_i[wave][r][0];
              const float v1 = s_top_v[wave][r][1];
              const int i1 = s_top_i[wave][r][1];
              if (bv > v0 || (bv == v0 && bi < i0)) {
                s_top_v[wave][r][1] = v0;
                s_top_i[wave][r][1] = i0;
                s_top_v[wave][r][0] = bv;
                s_top_i[wave][r][0] = bi;
              } else if (bv > v1 || (bv == v1 && bi < i1)) {
                s_top_v[wave][r][1] = bv;
                s_top_i[wave][r][1] = bi;
              }
            }
          }
          if (rd + 1 < kPerWave) {
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if (cur_id[u] == bi) {
                vals[u] = -INFINITY;
                cur_id[u] = 0x7fffffff;
              }
            }
          }
        }
      }
    }
  }

  if constexpr (kNumTiles > 1) {
    if (lane == 0) {
      for (int r = 0; r < tile_rows; ++r) {
#pragma unroll
        for (int rd = 0; rd < kPerWave; ++rd) {
          const int bi = s_top_i[wave][r][rd];
          const std::size_t pos = static_cast<std::size_t>(r) * ld_out +
                                  wave_global * kPerWave + rd;
          oi_tile[pos] = (bi < vocab) ? bi : -1;
        }
      }
    }
  }
}

// ---- Stage 1 (small vocabularies: n_waves < 128, kPerWave in {16, 256}) ----
// Keeps kPerWave > 2 out of the hot production kernels while preserving exact
// bit-identity (kR = 1 per block row).
template<int kWords>
__global__ void __launch_bounds__(kThreads)
    k_sign_shortlist_small(const uint32_t* __restrict__ table, int vocab,
                           int n_waves, int v_pad, int k_per_wave,
                           const _Float16* __restrict__ h16, int rows,
                           int* __restrict__ out_i) {
  constexpr int kBias = kWords * 32 * 7;
  __shared__ uint32_t s_nxb[kWords * kBits];
  __shared__ float s_q_unit[1];

  const int row = blockIdx.y;
  if (row >= rows)
    return;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;

  quantize_rows_to_lds<kWords, 1>(
      h16 + static_cast<std::size_t>(row) * kWords * 32, 1, wave, lane, s_nxb,
      s_q_unit);
  __syncthreads();

  const int wave_global = blockIdx.x * kWavesPerBlk + wave;
  if (wave_global >= n_waves)
    return;

  const float* scale = reinterpret_cast<const float*>(
      table + static_cast<std::size_t>(kWords) * v_pad);
  const int wbase = wave_global * kRowsPerWave + lane;
  const float q_unit = s_q_unit[0];

  int acc[kRowsPerThr];
#pragma unroll
  for (int u = 0; u < kRowsPerThr; ++u)
    acc[u] = 0;

#pragma unroll 1
  for (int wi = 0; wi < kWords; ++wi) {
    const uint32_t* tp = table + static_cast<std::size_t>(wi) * v_pad + wbase;
    const uint32_t nxb0 = __builtin_amdgcn_readfirstlane(s_nxb[wi * kBits + 0]);
    const uint32_t nxb1 = __builtin_amdgcn_readfirstlane(s_nxb[wi * kBits + 1]);
    const uint32_t nxb2 = __builtin_amdgcn_readfirstlane(s_nxb[wi * kBits + 2]);
#pragma unroll
    for (int u = 0; u < kRowsPerThr; ++u) {
      const uint32_t wd = tp[u * kWave];
      acc[u] += __popc(wd ^ nxb0) + (__popc(wd ^ nxb1) << 1) +
                (__popc(wd ^ nxb2) << 2);
    }
  }

  float vals[kRowsPerThr];
  int cur_id[kRowsPerThr];
#pragma unroll
  for (int u = 0; u < kRowsPerThr; ++u) {
    const int local = u * kWave + lane;
    const int orig = local * n_waves + wave_global;
    if (orig < vocab) {
      const float v =
          (static_cast<float>(2 * acc[u] - kBias) * scale[wbase + u * kWave]) *
          q_unit;
      vals[u] = canon_score(v);
      cur_id[u] = orig;
    } else {
      vals[u] = -INFINITY;
      cur_id[u] = 0x7fffffff;
    }
  }

  const std::size_t row_base =
      static_cast<std::size_t>(row) * n_waves * k_per_wave +
      static_cast<std::size_t>(wave_global) * k_per_wave;
  if (k_per_wave == kRowsPerWave) {
#pragma unroll
    for (int u = 0; u < kRowsPerThr; ++u) {
      const int local = u * kWave + lane;
      out_i[row_base + local] = (cur_id[u] < vocab) ? cur_id[u] : -1;
    }
    return;
  }

  for (int rd = 0; rd < k_per_wave; ++rd) {
    float bv = vals[0];
    int bi = cur_id[0];
#pragma unroll
    for (int u = 1; u < kRowsPerThr; ++u) {
      if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
        bv = vals[u];
        bi = cur_id[u];
      }
    }
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, kWave);
      const int oi = __shfl_xor(bi, o, kWave);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0)
      out_i[row_base + rd] = (bi < vocab) ? bi : -1;
#pragma unroll
    for (int u = 0; u < kRowsPerThr; ++u) {
      if (cur_id[u] == bi) {
        vals[u] = -INFINITY;
        cur_id[u] = 0x7fffffff;
      }
    }
  }
}

}  // namespace

template<class S>
void BuildSignHead(hipStream_t s, const void* q8_head, int vocab,
                   std::uint32_t* table) {
  if (vocab <= 0 || q8_head == nullptr || table == nullptr)
    throw std::runtime_error("dflash2 sign_head: bad build args");
  const int n_waves = SignHeadWaves(vocab);
  const int v_pad = n_waves * kRowsPerWave;
  const int blocks = (v_pad + kWavesPerBlk - 1) / kWavesPerBlk;
  k_build_sign_head<S><<<blocks, kThreads, 0, s>>>(
      static_cast<const uint8_t*>(q8_head), vocab, n_waves, v_pad, table);
  Chk("build");
}

template<class S>
void SignShortlist(hipStream_t s, const SignHead& head, const _Float16* h16,
                   int rows, int* out_i) {
  constexpr int kWords = S::E / 32;
  if (rows <= 0)
    return;
  if (h16 == nullptr || out_i == nullptr)
    throw std::runtime_error("dflash2 sign_head: null shortlist buffer");
  if (head.table == nullptr || head.vocab <= 0 || head.embd != S::E ||
      head.n_words != kWords || head.n_waves != SignHeadWaves(head.vocab) ||
      head.v_pad != head.n_waves * kRowsPerWave)
    throw std::runtime_error("dflash2 sign_head: invalid SignHead descriptor");

  const int k_per_wave = SignHeadKPerWave(head.vocab);
  const int num_chunks = (head.v_pad + kRowsPerBlk - 1) / kRowsPerBlk;
  if (k_per_wave != 2) {
    k_sign_shortlist_small<kWords><<<dim3(num_chunks, rows), kThreads, 0, s>>>(
        head.table, head.vocab, head.n_waves, head.v_pad, k_per_wave, h16, rows,
        out_i);
    Chk("shortlist small");
    return;
  }

  // Single launch with grid = dim3(n_row_tiles, num_chunks): blockIdx.x varies
  // fastest so all row tiles for the same chunk hit L2/MALL simultaneously.
  if (rows > 8) {
    const int n_row_tiles = (rows + 15) / 16;
    k_sign_shortlist_tiled<kWords, 16, 4>
        <<<dim3(n_row_tiles, num_chunks), kThreads, 0, s>>>(
            head.table, head.vocab, head.n_waves, head.v_pad, h16, rows, out_i);
  } else if (rows > 4) {
    k_sign_shortlist_tiled<kWords, 8, 4>
        <<<dim3(1, num_chunks), kThreads, 0, s>>>(
            head.table, head.vocab, head.n_waves, head.v_pad, h16, rows, out_i);
  } else if (rows > 2) {
    k_sign_shortlist_tiled<kWords, 4, 8>
        <<<dim3(1, num_chunks), kThreads, 0, s>>>(
            head.table, head.vocab, head.n_waves, head.v_pad, h16, rows, out_i);
  } else if (rows == 2) {
    k_sign_shortlist_tiled<kWords, 2, 8>
        <<<dim3(1, num_chunks), kThreads, 0, s>>>(
            head.table, head.vocab, head.n_waves, head.v_pad, h16, 2, out_i);
  } else {
    k_sign_shortlist_tiled<kWords, 1, 8>
        <<<dim3(1, num_chunks), kThreads, 0, s>>>(
            head.table, head.vocab, head.n_waves, head.v_pad, h16, 1, out_i);
  }
  Chk("shortlist");
}

#define GUFO_DFLASH2_SIGN_SHAPE(S)                              \
  template void BuildSignHead<S>(hipStream_t, const void*, int, \
                                 std::uint32_t*);               \
  template void SignShortlist<S>(hipStream_t, const SignHead&,  \
                                 const _Float16*, int, int*);
GUFO_DFLASH2_SIGN_SHAPE(Shape2304x8)
GUFO_DFLASH2_SIGN_SHAPE(Shape2048x16)
#undef GUFO_DFLASH2_SIGN_SHAPE

}  // namespace gufo::speculative::dflash2
