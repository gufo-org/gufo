#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_regw_launch.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_ssm_boundary.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_tile_order.hip.hpp"
#include "src/families/qwen/qwen4exp_mmq/q8_planar.hpp"

// qwen4exp kernels: the dense and small projections (W8A8, F16, BF16)
// and their tile plans. They follow the layouts and operator formulas in
// reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// True when pass row `tok` is one of the three raw rows before an in-pass
/// checkpoint, which its convolution history copies.
__device__ __forceinline__ bool CheckpointHistoryRow(const PassCheckpoints& c,
                                                     std::size_t tok) {
  for (std::uint32_t i = 0; i < c.count; ++i)
    if (tok < c.tokens[i] && tok + 3 >= c.tokens[i])
      return true;
  return false;
}

using v16bf = __attribute__((ext_vector_type(16))) short;
using v8bf = __attribute__((ext_vector_type(8))) short;

#if defined(__GFX12__)
__device__ __forceinline__ v8f WmmaBf16(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
      __builtin_bit_cast(v8bf, a), __builtin_bit_cast(v8bf, b), c);
}
#else
__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}
#endif

/// W8A8TailKernel limits: tokens past the last full tile and K width.
constexpr std::size_t kW8A8TailMaxTokens = 16;

constexpr std::size_t kW8A8TailMaxK = 10240;

using int32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

#if defined(__GFX12__)
__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c, int half_id) {
  const int32x2_t a2 =
      half_id == 0 ? int32x2_t{a[0], a[1]} : int32x2_t{a[2], a[3]};
  const int32x2_t b2 =
      half_id == 0 ? int32x2_t{b[0], b[1]} : int32x2_t{b[2], b[3]};
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c,
                                                          true);
}
#else
__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c, int) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}
#endif

/// Bits of 1.5 * 2^23: an integer sum below 2^22 accumulated onto them leaves
/// the bits of 1.5 * 2^23 + sum, whose bias one subtraction takes off exactly.
/// Unlike the conversion it replaces, the subtraction dual-issues.
constexpr int kFloatBias = 0x4B400000;

/// float(sum) of a K32 block's integer sum (at most 32 * 128 * 128)
/// accumulated onto kFloatBias.
__device__ __forceinline__ float UnbiasedSum(int biased) {
#pragma clang fp reassociate(off) contract(off)
  return __builtin_bit_cast(float, biased) - 12582912.0F;
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
/// kRowsFastest orders the grid (row blocks, token blocks), so the row
/// blocks of one activation tile run back to back and share it in L2.
/// kPlanar weights are a planar Q8_0 head (q8_planar.hpp): the same codes and
/// scales, so the same products.
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false,
         bool kRowsFastest = false, bool kPlanar = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // kRowsFastest launches keep their (row blocks, token blocks) grid; the
  // others take the grouped raster order.
  const RasterTile tile =
      GroupedRasterTile<BN>(RasterGroupTokens(batch, m, k, 34));
  const std::size_t r_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.x : tile.row_tile) * BM;
  const std::size_t t_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.y : tile.token_tile) *
      BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  // A planar head stages its raw planes and scale bits instead, unpacked
  // when committed, so the loads stay in flight over the stage's WMMAs.
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  std::uint16_t r_scale[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  qwen4exp_q8p::Row p_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    if constexpr (kPlanar)
      p_row[p] =
          qwen4exp_q8p::RowOf(w, r_clamped, static_cast<int>(num_blocks));
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      if constexpr (kPlanar) {
        r_q0[p] = *reinterpret_cast<const int32x4_t*>(
            qwen4exp_q8p::HiAt(p_row[p], kb_clamped));
        r_q1[p] = *reinterpret_cast<const int32x4_t*>(
            qwen4exp_q8p::LoAt(p_row[p], kb_clamped));
        r_scale[p] = qwen4exp_q8p::ScaleBits(p_row[p], kb_clamped);
        r_dw[p] = (kb < num_kb) ? row_live[p] : 0.0F;
      } else {
        const Q8_0Block& blk = w_row[p][kb_clamped];
        __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
        __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
        r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
      }
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  // Neighbouring lanes write the same row of every K block's plane, all in
  // one bank; moving each plane's rows spreads the lanes served together.
  const auto code_swizzle = [](int kb) {
    return ((kb & 1) << 1) | ((kb & 2) << 2);
  };
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      if constexpr (kPlanar) {
        const int32x4_t hi = r_q0[p];
        const int32x4_t lo = r_q1[p];
        int32x4_t q0;
        int32x4_t q1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          q0[m] = qwen4exp_q8p::Codes(static_cast<std::uint32_t>(hi[m]),
                                      static_cast<std::uint32_t>(lo[m]), false);
          q1[m] = qwen4exp_q8p::Codes(static_cast<std::uint32_t>(hi[m]),
                                      static_cast<std::uint32_t>(lo[m]), true);
        }
        s_a[kk][rs][rl ^ code_swizzle(kk)] = q0;
        s_a[kk][rs][16 + (rl ^ code_swizzle(kk))] = q1;
#if defined(__GFX12__)
        s_dw[kk][rs][rl] =
            __half2float(qwen4exp_q8p::Scale(r_scale[p])) * r_dw[p];
#else
        s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] =
            __half2float(qwen4exp_q8p::Scale(r_scale[p])) * r_dw[p];
#endif
      } else {
        s_a[kk][rs][rl ^ code_swizzle(kk)] = r_q0[p];
        s_a[kk][rs][16 + (rl ^ code_swizzle(kk))] = r_q1[p];
#if defined(__GFX12__)
        s_dw[kk][rs][rl] = r_dw[p];
#else
        s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
#endif
      }
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane ^ code_swizzle(kb)];
        a1[i] = s_a[kb][rs][16 + (sub_lane ^ code_swizzle(kb))];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {kFloatBias, kFloatBias, kFloatBias, kFloatBias,
                         kFloatBias, kFloatBias, kFloatBias, kFloatBias};
          c = WmmaI8(a0[i], b0, c, half_id);
          c = WmmaI8(a1[i], b1, c, half_id);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The order fast-math compiled (dw * dx) * c to, written out
            // so W8A8TailKernel can repeat it: (dx * c), then one FMA.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, UnbiasedSum(c[l])), dw[i][l],
                                     acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
#if defined(__GFX12__)
        tile_scratch[(sub_lane * kOutputStride) + (half_id * 8) + l] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (half_id * 8) + l] =
            acc[i + 1][j][l];
#else
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
#endif
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

}  // namespace

/// Tokens [first, batch) of a W8A8 GEMM with W8A8BlockedWmmaGEMMKernel's
/// arithmetic, one wave per output: lanes form the exact integer dot and
/// dx * c of every 32-wide K block, then the K blocks' FMAs run in order
/// through lane reads. A few tokens past the last full 128-token tile
/// otherwise cost the tiled kernel a second wave of blocks.
template<bool kHcDown, bool kPlanar = false>
__launch_bounds__(256) __global__ void W8A8TailKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t first, std::size_t m, std::size_t k) {
  constexpr int kMaxSteps = kW8A8TailMaxK / 32 / 32;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * 8) + (threadIdx.x >> 5u);
  const std::size_t tok = first + blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  if (row >= m) {
    return;
  }
  const int num_kb = static_cast<int>(k / 32);
  const auto* w_row = static_cast<const Q8_0Block*>(w) + (row * num_kb);
  const std::size_t tl = tok % kQ8ActTileTokens;
  float t[kMaxSteps];
  float dw[kMaxSteps];
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
    const int kb = (s * 32) + lane;
    t[s] = 0.0F;
    dw[s] = 0.0F;
    if (kb < num_kb) {
      const Q8_0Block& blk = w_row[kb];
      int qs[8];
      if constexpr (kPlanar)
        qwen4exp_q8p::CodeBlock(
            qwen4exp_q8p::RowOf(w, static_cast<int>(row), num_kb), kb, qs);
      else
        __builtin_memcpy(qs, blk.qs, sizeof(qs));
      const auto* tile =
          static_cast<const std::int8_t*>(x_blocks) +
          ((((tok / kQ8ActTileTokens) * num_kb) + kb) * kQ8ActTileBytes);
      const auto lo = *reinterpret_cast<const int4*>(tile + (tl * 16));
      const auto hi = *reinterpret_cast<const int4*>(tile + 256 + (tl * 16));
      const int xs[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int c = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        c = __builtin_amdgcn_sudot4(true, qs[q], true, xs[q], c, false);
      }
      const float dx = *reinterpret_cast<const float*>(
          tile + kQ8ActScaleOffset + (tl * sizeof(float)));
      t[s] = __fmul_rn(dx, static_cast<float>(c));
      if constexpr (kPlanar)
        dw[s] = __half2float(qwen4exp_q8p::Scale(qwen4exp_q8p::ScaleBits(
            qwen4exp_q8p::RowOf(w, static_cast<int>(row), num_kb), kb)));
      else
        dw[s] = __half2float(blk.d);
    }
  }
  float acc = Materialize(0.0F);
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      if ((s * 32) + l < num_kb) {
        const float ts = __builtin_bit_cast(
            float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, t[s]), l));
        const float ws = __builtin_bit_cast(
            float,
            __builtin_amdgcn_readlane(__builtin_bit_cast(int, dw[s]), l));
        acc = __fmaf_rn(ts, ws, acc);
      }
    }
  }
  if (lane == 0) {
    if constexpr (kHcDown) {
      y[(tok * m) + row] = __float2half_rn(HcScaledSilu(acc));
    } else {
      y[(tok * m) + row] = acc;
    }
  }
}

/// Largest batch the mixer down's 32-row W8A8 tiles take.
constexpr std::size_t kW8A8NarrowMaxTokens = 1024;

/// Splits a 128-token-tiled W8A8 launch: the tail past the last full tile
/// goes to W8A8TailKernel when it is short. Returns the tiled token count.
std::size_t W8A8TailSplit(std::size_t batch, std::size_t k) {
  const std::size_t tail = batch % 128;
  return batch > 128 && tail != 0 && tail <= kW8A8TailMaxTokens &&
                 k <= kW8A8TailMaxK
             ? batch - tail
             : batch;
}

template<bool kHcDown, bool kPlanar = false>
void LaunchW8A8Tail(const void* w, const void* x_tiled,
                    std::conditional_t<kHcDown, __half, float>* out,
                    std::size_t first, std::size_t batch, std::size_t m,
                    std::size_t k, hipStream_t stream) {
  if (first < batch) {
    hipLaunchKernelGGL((W8A8TailKernel<kHcDown, kPlanar>),
                       dim3(static_cast<unsigned>((m + 7) / 8),
                            static_cast<unsigned>(batch - first)),
                       dim3(kThreads), 0, stream, w, x_tiled, out, first, m, k);
  }
}

bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, std::uint32_t rank,
                   std::uint32_t hc_dim, hipStream_t stream) {
  // Flash-Next [320, 10240], Qwen4-35B-A3B [256, 8192]: whole 64-row tiles.
  if (n_tokens < 96 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      rank == 0 || rank % 64 != 0 || hc_dim % 32 != 0 || hc_dim > kW8A8TailMaxK)
    return false;
  const std::size_t tiled = W8A8TailSplit(n_tokens, hc_dim);
  if (tiled <= kW8A8NarrowMaxTokens) {
    hipLaunchKernelGGL(
        (W8A8BlockedWmmaGEMMKernel<32, 128, 8, 1, 8, true, true>),
        dim3(rank / 32, (tiled + 127) / 128), dim3(kThreads), 0, stream, w,
        x_tiled, out, tiled, rank, hc_dim);
  } else {
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true>),
                       dim3((tiled + 127) / 128, rank / 64), dim3(kThreads), 0,
                       stream, w, x_tiled, out, tiled, rank, hc_dim);
  }
  LaunchW8A8Tail<true>(w, x_tiled, out, tiled, n_tokens, rank, hc_dim, stream);
  return true;
}

template<bool kPlanar>
bool W8A8GemmImpl(const void* w, const void* x_tiled, float* out,
                  std::size_t batch, std::size_t m, std::size_t k,
                  hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  // Qwen's wave64 matrix kernel with four row groups improves the model's
  // large output projections while preserving every K32 accumulator update.
  if (!kPlanar && batch >= 1024 && m == 2560 && k == 6144) {
    W8A8GemmWave64(w, x_tiled, out, batch, m, k, stream);
    return true;
  }
  // A 128-token macro tile is the throughput configuration; short chunks
  // would leave most of it idle and take the 64-token variant. A narrow
  // projection (the 320-row mixer down over K = 10240) gets 64-row tiles so
  // it still fills the device.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kNarrowBM, kBN, 4, 2, 4,
                                                  false, false, kPlanar>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, tiled,
                       m, k);
    LaunchW8A8Tail<false, kPlanar>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else if (batch >= (kPlanar ? 65 : 96)) {
    // A planar head takes the 128-token tile from two 64-token tiles up.
    constexpr int kBN = 128;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel < kBM, kBN, kPlanar ? 4 : 2,
                        4, 2, false, false, kPlanar >),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, tiled,
                       m, k);
    LaunchW8A8Tail<false, kPlanar>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else if (kPlanar && batch == 1 && k <= kW8A8TailMaxK) {
    // One row: the tail kernel's waves stream a planar row's lines.
    LaunchW8A8Tail<false, kPlanar>(w, x_tiled, out, 0, batch, m, k, stream);
  } else if (kPlanar && batch <= 64 && batch > 32) {
    // A planar head's rows stream whole lines in eight-block stages.
    constexpr int kBN = 64;
    const dim3 grid(1, static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL(
        (W8A8BlockedWmmaGEMMKernel<kBM, kBN, 8, 4, 2, false, false, kPlanar>),
        grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  } else if (kPlanar) {
    // Narrower row tiles keep more planar loads in flight.
    constexpr int kBN = 64;
    constexpr int kPlanarBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kPlanarBM - 1) / kPlanarBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kPlanarBM, kBN, 4, 2, 4,
                                                  false, false, kPlanar>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch,
                       m, k);
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL(
        (W8A8BlockedWmmaGEMMKernel<kBM, kBN, 4, 4, 2, false, false, kPlanar>),
        grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  return W8A8GemmImpl<false>(w, x_tiled, out, batch, m, k, stream);
}

bool W8A8GemmPlanar(const void* w, const void* x_tiled, float* out,
                    std::size_t batch, std::size_t m, std::size_t k,
                    hipStream_t stream) {
  if (k % 256 != 0 || reinterpret_cast<std::uintptr_t>(w) % 128 != 0)
    return false;
  return W8A8GemmImpl<true>(w, x_tiled, out, batch, m, k, stream);
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
  YarnRope yarn;
  /// KV heads of the projection: both, or a TP2 rank's one.
  unsigned kv_heads = 2;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. SSM waves retain their
/// decoded Q8_0 rows in registers instead of staging them in LDS; F16 weights
/// skip decoding, stage through LDS on every route and use the same ordered
/// K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false, bool kStrided = false,
         bool kYarn = false, bool kF16Weights = false, bool kC12 = false>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const __half* xn = nullptr, __half* mixed_half = nullptr,
    void* mixed_q8 = nullptr, const float* conv_w = nullptr,
    float* conv_out = nullptr, AttentionProjectionOutput attention = {},
    PassCheckpoints checkpoint_rows = {}, std::size_t input_stride = 0,
    std::uint32_t first_row_tile = 0, std::uint32_t conv_channels = 0,
    std::size_t mixed_stride = 0, std::size_t xn_pad = 0,
    __half* peer_mixed_half = nullptr) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(!(kBf16 && kHalfWeights));
  static_assert(!(kF16Weights && (kBf16 || kHalfWeights)));
  // 16-bit weight rows staged as they are: F16, or BF16 with BF16
  // activations. kF16Weights: F16 projection rows (a BF16 projection
  // uploaded as F16) on the Q8_0 routes, with the same single K16 chain.
  constexpr bool kRawWeights = kHalfWeights || kBf16 || kF16Weights;
  // F16 rows stage through LDS: in registers, their prefetch spills.
  // kC12: the same F16 rows read from their 12.25-bit copy
  // (DeviceTensor::c12), decoded as they are committed like Q8_0 codes; the
  // escaped blocks' F16 rows follow the copy's rows.
  static_assert(!(kC12 && (kRawWeights || kHcMix)));
  constexpr int kWeightBlockBytes =
      kRawWeights ? 64 : (kC12 ? static_cast<int>(kC12BlockBytes) : 34);
  constexpr bool kRegisterWeights = kSsmConv && !kF16Weights && !kC12;
  // Register-held rows are decoded Q8_0 codes only.
  static_assert(!(kRegisterWeights && kRawWeights));
  static_assert(!kRegisterWeights ||
                (BM == 256 && BK == 2 && WM == 8 && WN == 1));
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * ((kRegisterWeights ? 0 : BM) + BN) * 4;
  constexpr int kTransposeChunks = 8 *
                                   (kSsmConv ? kSsmProjectionTileTokens : 16) *
                                   36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(
      s_lds + (kRegisterWeights ? 0 : BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Group row tiles for the narrow HC up projection. The tile grid's row
  // count is divisible by kRowGroup; every dot product keeps its K order.
  const RasterTile tile =
      GroupedRasterTile<BN>(RasterGroupTokens(batch, m, k, kWeightBlockBytes));
  const unsigned row_group = tile.row_tile / kRowGroup;
  const unsigned within =
      (tile.row_tile % kRowGroup) * tile.group_width + tile.group_tile;
  const int r_block =
      (first_row_tile + row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block =
      (tile.token_tile - tile.group_tile + within / kRowGroup) * BN;
  const auto token_of = [&](int local) { return t_block + local; };

  // SSM thread tid owns row tid and K block p of the stage. Other paths
  // use row (p*256+tid)/BK and K block (p*256+tid)%BK; rows past m read
  // the last row with a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (kRegisterWeights ? tid : idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] =
        w_bytes + static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                      static_cast<std::size_t>(num_kb) * kWeightBlockBytes;
  }
  const std::size_t x_stride = input_stride != 0 ? input_stride : k;
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = token_of(idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * x_stride)
                   : nullptr;
  }
  uint4 a_codes[kAPer][2];
  // F16 rows of one-block stages (attention, the wide 1 x 4 x 2
  // tiles) are read at commit: prefetching their 64 bytes per unit across
  // the matrix work spills those tiles (attention 12.0 -> 8.4 ms at 4,096
  // tokens). Two-block stages keep the prefetch (2048 x 4096: 6.7 -> 2.7 ms).
  constexpr bool kCommitLoad = kF16Weights && BK == 1;
  uint4 a_half[kRawWeights && !kCommitLoad ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 c12_n[kC12 ? kAPer : 1];  // the unit's 32 exponent codes
  // A C12 chunk holds min(k, 2048) weights: their sign and mantissa bytes,
  // exponent codes and per-block bases.
  const int c12_chunk_blocks = min(num_kb, static_cast<int>(kC12ChunkK / 32));
  // Keep each 16-byte activation load in registers through the LDS store.
  // HIP uint4 aggregate copies can leave a private array on gfx1151.
  using BVector = unsigned int __attribute__((ext_vector_type(4)));
  BVector b_data[kBPer][4];
  int a_kb0 = 0;  // the stage fetch_stage last addressed

  const auto fetch_stage = [&](int kb0) {
    a_kb0 = kb0;
#pragma unroll
    for (int p = 0; p < (kCommitLoad ? 0 : kAPer); ++p) {
      const int kb = kb0 + (kRegisterWeights ? p : (((p * 256) + tid) % BK));
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kRawWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(kb) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else if constexpr (kC12) {
        const int kb_c = live ? kb : 0;
        const int j = kb_c % c12_chunk_blocks;
        const std::uint8_t* chunk =
            a_ptr[p] + (static_cast<std::size_t>(kb_c - j) * kC12BlockBytes);
        const auto* mant = reinterpret_cast<const uint4*>(
            chunk + (static_cast<std::size_t>(j) * 32));
        a_codes[p][0] = mant[0];
        a_codes[p][1] = mant[1];
        c12_n[p] = *reinterpret_cast<const uint4*>(
            chunk + (static_cast<std::size_t>(c12_chunk_blocks) * 32) +
            (j * 16));
        // 0x100: a unit past the rows or K, committed as zeros.
        a_d[p] = live ? chunk[(c12_chunk_blocks * 48) + j] : 0x100U;
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = __builtin_bit_cast(BVector, src[c]);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = BVector{};
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  // Preserve this stage's rounded fragments before prefetch overwrites
  // the raw Q8 codes. Each SSM wave owns both of its 16-row output tiles.
  v16h own_a_lo[BK];
  v16h own_a_hi[BK];
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kCommitLoad) {
        const int kb = a_kb0 + kk;
        const bool live = a_live[p] && kb < num_kb;
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(live ? kb : 0) * 64);
        uint4 v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          v[c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = v[c];
      } else if constexpr (kRawWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else if constexpr (kC12) {
        uint4 v[4];
        if (a_d[p] == 0x100U) {
#pragma unroll
          for (int c = 0; c < 4; ++c)
            v[c] = make_uint4(0u, 0u, 0u, 0u);
        } else if (a_d[p] == 0U) [[unlikely]] {
          // An escaped block: its index in the first four code bytes.
          const auto* side = reinterpret_cast<const uint4*>(
              w_bytes + (static_cast<std::size_t>(m_i) *
                         static_cast<std::size_t>(num_kb) * kC12BlockBytes));
#pragma unroll
          for (int c = 0; c < 4; ++c)
            v[c] = side[(static_cast<std::size_t>(a_codes[p][0].x) * 4) + c];
        } else {
          const std::uint32_t mw[8] = {a_codes[p][0].x, a_codes[p][0].y,
                                       a_codes[p][0].z, a_codes[p][0].w,
                                       a_codes[p][1].x, a_codes[p][1].y,
                                       a_codes[p][1].z, a_codes[p][1].w};
          const std::uint32_t nw[4] = {c12_n[p].x, c12_n[p].y, c12_n[p].z,
                                       c12_n[p].w};
#pragma unroll
          for (int c = 0; c < 4; ++c)
            v[c] = C12Decode8(mw[2 * c], mw[(2 * c) + 1], nw[c], a_d[p]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = v[c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
        if constexpr (kRegisterWeights) {
          __builtin_memcpy(&own_a_lo[p], &h[0], 32);
          __builtin_memcpy(&own_a_hi[p], &h[8], 32);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint4 v;
            __builtin_memcpy(&v, &h[4 * c], 16);
            s_a[kk][row][swizzle(row, c)] = v;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = __builtin_bit_cast(uint4, b_data[p][c]);
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[kHalfWeights ? kWaveRowTiles : 1]
              [kHalfWeights ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // Keep full tiles free of per-K bounds branches. The wide SSM paths can
  // omit whole 16-token subtiles in their final partial tile while retaining
  // the original WMMA order for every live output. One launch preserves
  // weight reuse between neighboring token tiles.
  const auto accumulate = [&]<bool partial>() {
    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_stage();
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_stage(kb0 + BK);
      }
      // Keeps the next stage's loads ahead of the matrix work: scheduled
      // freely, the compiler sinks them below it and the commit waits on
      // the full memory latency.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        WmmaHalfFrag a_lo[kWaveRowTiles];
        WmmaHalfFrag a_hi[kWaveRowTiles];
        if constexpr (kRegisterWeights) {
#if defined(__GFX12__)
          using v4u = __attribute__((__vector_size__(16))) std::uint32_t;
          v4u lo0, lo1, hi0, hi1;
          __builtin_memcpy(&lo0, &own_a_lo[kb], 16);
          __builtin_memcpy(
              &lo1, reinterpret_cast<const char*>(&own_a_lo[kb]) + 16, 16);
          __builtin_memcpy(&hi0, &own_a_hi[kb], 16);
          __builtin_memcpy(
              &hi1, reinterpret_cast<const char*>(&own_a_hi[kb]) + 16, 16);
          const v4u send_lo = half_id == 0 ? lo1 : lo0;
          const v4u send_hi = half_id == 0 ? hi1 : hi0;
          v4u recv_lo, recv_hi;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            recv_lo[q] = XorLane(send_lo[q], 16);
            recv_hi[q] = XorLane(send_hi[q], 16);
          }
          a_lo[0] = __builtin_bit_cast(v8h, half_id == 0 ? lo0 : recv_lo);
          a_lo[1] = __builtin_bit_cast(v8h, half_id == 0 ? recv_lo : lo1);
          a_hi[0] = __builtin_bit_cast(v8h, half_id == 0 ? hi0 : recv_hi);
          a_hi[1] = __builtin_bit_cast(v8h, half_id == 0 ? recv_hi : hi1);
#else
          using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
          const v8u own_lo = __builtin_bit_cast(v8u, own_a_lo[kb]);
          const v8u own_hi = __builtin_bit_cast(v8u, own_a_hi[kb]);
          v8u peer_lo;
          v8u peer_hi;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            peer_lo[q] = XorLane(own_lo[q], 16);
            peer_hi[q] = XorLane(own_hi[q], 16);
          }
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            a_lo[i] = __builtin_bit_cast(v16h, half_id == i ? own_lo : peer_lo);
            a_hi[i] = __builtin_bit_cast(v16h, half_id == i ? own_hi : peer_hi);
          }
#endif
        } else {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
#if defined(__GFX12__)
            const uint4 c_lo = s_a[kb][row][swizzle(row, half_id)];
            const uint4 c_hi = s_a[kb][row][swizzle(row, 2 + half_id)];
            __builtin_memcpy(&a_lo[i], &c_lo, 16);
            __builtin_memcpy(&a_hi[i], &c_hi, 16);
#else
            uint4 c[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              c[q] = s_a[kb][row][swizzle(row, q)];
            }
            __builtin_memcpy(&a_lo[i], &c[0], 32);
            __builtin_memcpy(&a_hi[i], &c[2], 32);
#endif
          }
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          if constexpr (partial) {
            if (token_of(((wave_tok * kWaveTokTiles) + j) * 16) >= batch)
              continue;
          }
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
#if defined(__GFX12__)
          const uint4 c_lo = s_b[kb][t][swizzle(t, half_id)];
          const uint4 c_hi = s_b[kb][t][swizzle(t, 2 + half_id)];
          v8h b_lo;
          v8h b_hi;
          __builtin_memcpy(&b_lo, &c_lo, 16);
          __builtin_memcpy(&b_hi, &c_hi, 16);
#else
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_b[kb][t][swizzle(t, q)];
          }
          v16h b_lo;
          v16h b_hi;
          __builtin_memcpy(&b_lo, &c[0], 32);
          __builtin_memcpy(&b_hi, &c[2], 32);
#endif
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            if constexpr (kBf16) {
              // One K16 chain in K order for every token.
              acc[i][j] = WmmaBf16(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = WmmaBf16(a_hi[i], b_hi, acc[i][j]);
            } else if constexpr (kHalfWeights) {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
            } else {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
            }
          }
        }
      }
      __syncthreads();
    }
  };
  if constexpr (kSsmConv || kStrided) {
    if (t_block + BN <= batch)
      accumulate.template operator()<false>();
    else
      accumulate.template operator()<true>();
  } else {
    accumulate.template operator()<false>();
  }

  if constexpr (kHalfWeights) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv);
    // Rows: [query | gate] per query head, then the key and the value heads.
    constexpr unsigned stride = 36, dim = 256;
    const unsigned kv_heads = attention.kv_heads;
    const unsigned kvwidth = kv_heads * dim;
    const unsigned gated_rows = static_cast<unsigned>(m / dim) - 2 * kv_heads;
    const unsigned width = gated_rows / 2 * dim;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query =
        projection_head < gated_rows && (projection_head % 2) == 0;
    const bool key = projection_head >= gated_rows &&
                     projection_head < gated_rows + kv_heads;
    const bool gate =
        projection_head < gated_rows && (projection_head % 2) == 1;
    const unsigned head = projection_head < gated_rows
                              ? projection_head / 2
                              : (projection_head - gated_rows) % kv_heads;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
#if defined(__GFX12__)
        tile[sub_lane * stride + half_id * 8 + l] = acc[0][j][l];
        tile[sub_lane * stride + 16 + half_id * 8 + l] = acc[1][j][l];
#else
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
#endif
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            float freq = powf(attention.theta,
                              -2.0F * static_cast<float>(lane_id) / 64.0F);
            if constexpr (kYarn)
              freq = YarnFrequency(freq, lane_id, attention.yarn);
            float sn = 0.0F, cs = 0.0F;
            qwen::vision::RopeSinCos(
                qwen::vision::RopePosition(attention.rope,
                                           *attention.position + tok, lane_id) *
                    freq,
                &sn, &cs);
            if constexpr (kYarn)
              YarnScale(sn, cs, attention.yarn);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM == 4 && WN == 2);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
    // A half-wave writes one token per step; its xn rows load a step ahead.
    const unsigned token_in_tile = tid / (kHiddenTile / 4);
    const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
    const std::size_t h = r_block / 4 + h_local;
    const auto step_token = [&](int step) {
      return t_block + ((step % WN) * kWaveTokTiles + step / WN) * 16 +
             token_in_tile;
    };
    const auto load_xn = [&](int step, uint2(&raw)[4]) {
      const std::size_t token = step_token(step);
      if (token >= batch)
        return;
#pragma unroll
      for (unsigned stream = 0; stream < 4; ++stream)
        raw[stream] = *reinterpret_cast<const uint2*>(
            xn + token * (m + xn_pad) + stream * hidden + h);
    };
    uint2 xn_next[4] = {};
    load_xn(0, xn_next);
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        const int step = j * WN + token_group;
        uint2 xn_raw[4];
        __builtin_memcpy(xn_raw, xn_next, sizeof(xn_raw));
        if (step + 1 < kWaveTokTiles * WN)
          load_xn(step + 1, xn_next);
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
#if defined(__GFX12__)
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + half_id * 8 + l;
#else
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
#endif
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        // Stream planes are padded against the transpose's bank conflicts.
        const std::size_t token = step_token(step);
        if (token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v = Unpack4(xn_raw[stream]);
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          if (y != nullptr)
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            __half* half_row = mixed_half + token * mixed_stride + h;
            const __half2 h0 = __floats2half2_rn(value.x, value.y);
            const __half2 h1 = __floats2half2_rn(value.z, value.w);
            uint2 packed;
            __builtin_memcpy(&packed.x, &h0, sizeof(h0));
            __builtin_memcpy(&packed.y, &h1, sizeof(h1));
            *reinterpret_cast<uint2*>(half_row) = packed;
            if (peer_mixed_half != nullptr) {
              *reinterpret_cast<uint2*>(peer_mixed_half + token * mixed_stride +
                                        h) = packed;
            }
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, XorLane(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
#if defined(__GFX12__)
          tile_scratch[((sub_lane + group * 16) * kOutputStride) +
                       (half_id * 8) + l] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (half_id * 8) + l] = acc[i + 1][j + group][l];
#else
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                       half_id] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (2 * l) + half_id] = acc[i + 1][j + group][l];
#endif
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 = static_cast<std::size_t>(
          token_of(((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if constexpr (kSsmConv) {
          static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 &&
                        WN == 1);
          static_assert(!kHcMix);
          // The convolved q|k|v rows; the z rows after them pass through.
          const std::uint32_t channels = conv_channels;
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + row_l + v * 4;
              if (row >= m)
                continue;
              const float4 current = src[v];
              if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                  tok + 3 >= batch ||
                  CheckpointHistoryRow(checkpoint_rows, tok)) {
                *reinterpret_cast<float4*>(y + tok * m + row) = current;
              }
              if (row < channels && tok_l >= 3) {
                const float4 x0 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                const float4 x1 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                const float4 x2 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                const float4 value{
                    SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                    SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                    SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                    SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                    value;
              }
            }
          }
        } else {
          if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
            auto* dst = reinterpret_cast<float4*>(
                y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[q] = src[q];
            }
          } else if (tok < batch) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
              if (r < m) {
                y[(tok * m) + r] =
                    tile_scratch[(tok_l * kOutputStride) + row_l + q];
              }
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// DenseF16GEMMKernel over Q8_0 codes (false) or F16 projection rows (true).
template<int kW, int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false, bool kStrided = false,
         bool kYarn = false>
constexpr auto DenseKernel =
    &DenseF16GEMMKernel<BM, BN, BK, WM, WN, kRowGroup, kHcMix, kSsmConv,
                        kAttention, kHalfWeights, kBf16, kStrided, kYarn,
                        kW == 1, kW == 2>;

/// Launches a DenseKernel instantiation with the kernel's trailing
/// defaults (a function pointer does not carry them).
template<auto kKernel>
void LaunchDense(dim3 grid, dim3 block, hipStream_t stream, const void* w,
                 const __half* x, float* y, std::size_t batch, std::size_t m,
                 std::size_t k, const __half* xn = nullptr,
                 __half* mixed_half = nullptr, void* mixed_q8 = nullptr,
                 const float* conv_w = nullptr, float* conv_out = nullptr,
                 AttentionProjectionOutput attention = {},
                 PassCheckpoints checkpoint_rows = {},
                 std::size_t input_stride = 0, std::uint32_t first_row_tile = 0,
                 std::uint32_t conv_channels = 0, std::size_t mixed_stride = 0,
                 std::size_t xn_pad = 0, __half* peer_mixed_half = nullptr) {
  hipLaunchKernelGGL(kKernel, grid, block, 0, stream, w, x, y, batch, m, k, xn,
                     mixed_half, mixed_q8, conv_w, conv_out, attention,
                     checkpoint_rows, input_stride, first_row_tile,
                     conv_channels, mixed_stride, xn_pad, peer_mixed_half);
}

/// Runs `launch.template operator()<kW>()` for the weight rows' storage: 0
/// Q8_0 codes, 1 F16 rows, 2 their 12.25-bit copy.
template<typename Launch>
bool WithDenseWeights(DenseWeights weights_format, Launch&& launch) {
  switch (weights_format) {
    case DenseWeights::kF16:
      return launch.template operator()<1>();
    case DenseWeights::kC12:
      return launch.template operator()<2>();
    case DenseWeights::kQ8_0:
      break;
  }
  return launch.template operator()<0>();
}

template<int kW>
bool AttentionF16GemmImpl(
    const void* weights, const __half* input, const float* q_gamma,
    const float* k_gamma, float* query, float* gate, __half* keys,
    __half* values, std::uint32_t n_tokens, const std::uint32_t* position,
    float theta, float eps, std::uint32_t heads, std::uint32_t hidden,
    hipStream_t stream, const qwen::vision::DeviceRope* rope,
    const YarnRope& yarn, std::uint32_t kv_heads, std::size_t input_stride) {
  // Every query head with both KV heads, or a TP2 rank's half with one.
  if (!AnyKnownGeometry([&](const Geometry& g) {
        return (kv_heads == 2 && heads == g.heads) ||
               (kv_heads == 1 && 2 * heads == g.heads);
      }) ||
      hidden % 32 != 0 || n_tokens == 0 || weights == nullptr ||
      input == nullptr || q_gamma == nullptr || k_gamma == nullptr ||
      query == nullptr || gate == nullptr || keys == nullptr ||
      values == nullptr || position == nullptr)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma, query,    gate,
                                         keys,    values,  position, theta,
                                         eps,     rope,    yarn,     kv_heads};
  // One 256-row tile per query, gate, key or value head (52; 26 on a TP2
  // rank). Four row tiles per token tile in launch order share each
  // activation tile's read (8.8 to 7.9 ms at 4,096 tokens); the group must
  // divide the tile count, so a TP2 rank pairs them. One K block per LDS
  // stage halves the stage to 24 KB, so three blocks share a WGP instead of
  // two (7.8 to 7.3 ms); the K order is unchanged.
  // Query and gate rows per head, then the key and the value heads.
  const unsigned row_tiles = 2 * (heads + kv_heads);
  const std::size_t rows = std::size_t{row_tiles} * 256;
  const dim3 grid((n_tokens + 127) / 128, row_tiles);
  const bool quads = row_tiles % 4 == 0;
  if (yarn.enabled != 0) {
    if (quads) {
      LaunchDense<DenseKernel<kW, 256, 128, kW != 0 ? 2 : 1, 8, 1, 4, false,
                              false, true, false, false, false, true>>(
          grid, dim3(kThreads), stream, weights, input, nullptr, n_tokens, rows,
          hidden, nullptr, nullptr, nullptr, nullptr, nullptr, output,
          PassCheckpoints{}, input_stride);
    } else {
      LaunchDense<DenseKernel<kW, 256, 128, kW != 0 ? 2 : 1, 8, 1, 2, false,
                              false, true, false, false, false, true>>(
          grid, dim3(kThreads), stream, weights, input, nullptr, n_tokens, rows,
          hidden, nullptr, nullptr, nullptr, nullptr, nullptr, output,
          PassCheckpoints{}, input_stride);
    }
    return true;
  }
  if (quads) {
    LaunchDense<DenseKernel<kW, 256, 128, kW != 0 ? 2 : 1, 8, 1, 4, false,
                            false, true>>(
        grid, dim3(kThreads), stream, weights, input, nullptr, n_tokens, rows,
        hidden, nullptr, nullptr, nullptr, nullptr, nullptr, output,
        PassCheckpoints{}, input_stride);
  } else {
    LaunchDense<DenseKernel<kW, 256, 128, kW != 0 ? 2 : 1, 8, 1, 2, false,
                            false, true>>(
        grid, dim3(kThreads), stream, weights, input, nullptr, n_tokens, rows,
        hidden, nullptr, nullptr, nullptr, nullptr, nullptr, output,
        PassCheckpoints{}, input_stride);
  }
  return true;
}

bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, std::uint32_t heads,
                      std::uint32_t hidden, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope,
                      const YarnRope& yarn, std::uint32_t kv_heads,
                      std::size_t input_stride) {
  return AttentionF16GemmImpl<0>(weights, input, q_gamma, k_gamma, query, gate,
                                 keys, values, n_tokens, position, theta, eps,
                                 heads, hidden, stream, rope, yarn, kv_heads,
                                 input_stride);
}

bool AttentionF16Gemm(DenseWeights weights_format, const void* weights,
                      const __half* input, const float* q_gamma,
                      const float* k_gamma, float* query, float* gate,
                      __half* keys, __half* values, std::uint32_t n_tokens,
                      const std::uint32_t* position, float theta, float eps,
                      std::uint32_t heads, std::uint32_t hidden,
                      hipStream_t stream, const qwen::vision::DeviceRope* rope,
                      const YarnRope& yarn, std::uint32_t kv_heads,
                      std::size_t input_stride) {
  return WithDenseWeights(weights_format, [&]<int kW>() {
    return AttentionF16GemmImpl<kW>(weights, input, q_gamma, k_gamma, query,
                                    gate, keys, values, n_tokens, position,
                                    theta, eps, heads, hidden, stream, rope,
                                    yarn, kv_heads, input_stride);
  });
}

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::size_t half_stride, std::size_t xn_pad,
                  __half* peer_mixed_half) {
  half_stride = half_stride != 0 ? half_stride : hidden;
  if (n_tokens < 96 || hidden == 0 || hidden % 64 != 0 || rank == 0 ||
      rank % 32 != 0 || up == nullptr || low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  if (grid.y == 32) {
    // Qwen4-35B-A3B's 8192 rows: all 32 row tiles of a token tile in launch
    // order share its activation tile. Only the launch order changes.
    LaunchDense<DenseKernel<0, 256, 128, 1, 4, 2, 32, true>>(
        grid, dim3(kThreads), stream, up, low_rank, mixed, n_tokens, 4 * hidden,
        rank, xn, mixed_half, mixed_q8, nullptr, nullptr,
        AttentionProjectionOutput{}, PassCheckpoints{}, 0, 0, 0, half_stride,
        xn_pad, peer_mixed_half);
  } else {
    LaunchDense<DenseKernel<0, 256, 128, 1, 4, 2, 8, true>>(
        grid, dim3(kThreads), stream, up, low_rank, mixed, n_tokens, 4 * hidden,
        rank, xn, mixed_half, mixed_q8, nullptr, nullptr,
        AttentionProjectionOutput{}, PassCheckpoints{}, 0, 0, 0, half_stride,
        xn_pad, peer_mixed_half);
  }
  if (inject_w != nullptr) {
    const dim3 inject_grid(HcInjectPartsVec4(hidden), n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(kThreads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden,
                       std::size_t{0}, xn_pad);
  }
  return true;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t input_stride) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  // Wide batches reuse each staged fragment across twice the rows and
  // tokens (router 0.61 to 0.52 ms, GDN alpha/beta 0.14 to 0.09 ms at 4,096
  // tokens). Every output keeps its two K16 chains in K order.
  if (batch >= 1024) {
    LaunchDense<
        DenseKernel<0, 128, 128, 2, 2, 4, 1, false, false, false, true>>(
        dim3((batch + 127) / 128, (m + 127) / 128), dim3(kThreads), stream, w,
        x, out, batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
        AttentionProjectionOutput{}, PassCheckpoints{}, input_stride);
    return true;
  }
  LaunchDense<DenseKernel<0, 64, 64, 2, 2, 4, 1, false, false, false, true>>(
      dim3((batch + 63) / 64, (m + 63) / 64), dim3(kThreads), stream, w, x, out,
      batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
      AttentionProjectionOutput{}, PassCheckpoints{}, input_stride);
  return true;
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  if (m >= 1024 && m % 512 == 0) {
    // Wide BF16 projections (PLE key and value): keep one K order across
    // every batch width so chunking stays bit-identical. Row tiles are
    // grouped in pairs, so the 256-row tile count must be even.
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 2, false, false,
                                           false, false, true>),
                       dim3((batch + 127) / 128, (m + 255) / 256),
                       dim3(kThreads), 0, stream, w,
                       static_cast<const __half*>(x), out, batch, m, k);
    return true;
  }
  if (m % 32 == 0 && m <= 512 && k > 4096) {
    // The hyper-connection down projection [rank, 4 x hidden] over a whole
    // prompt: 32-row tiles give its 8 rank tiles and the whole batch enough
    // blocks to fill the device (64-row tiles left 64 blocks at 2,048
    // tokens, 1.6 waves on 40 CUs).
    hipLaunchKernelGGL((DenseF16GEMMKernel<32, 128, 2, 1, 8, 1, false, false,
                                           false, false, true>),
                       dim3((batch + 127) / 128, (m + 31) / 32), dim3(kThreads),
                       0, stream, w, static_cast<const __half*>(x), out, batch,
                       m, k);
    return true;
  }
  hipLaunchKernelGGL((DenseF16GEMMKernel<64, 128, 2, 2, 4, 1, false, false,
                                         false, false, true>),
                     dim3((batch + 127) / 128, (m + 63) / 64), dim3(kThreads),
                     0, stream, w, static_cast<const __half*>(x), out, batch, m,
                     k);
  return true;
}

/// LaunchDense of a plain projection whose rows lie `stride` halves apart.
template<auto kKernel>
void LaunchDenseRows(dim3 grid, hipStream_t stream, const void* w,
                     const __half* x, float* out, std::size_t batch,
                     std::size_t m, std::size_t k, std::size_t stride) {
  LaunchDense<kKernel>(grid, dim3(kThreads), stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, PassCheckpoints{}, stride);
}

/// The SSM output GEMM ([hidden, 4096 or 6144]), walking all row tiles of a
/// token tile first (hidden / 512 of them): the activations are 50 MB at
/// 4,096 Flash-Next tokens, and in grid order the resident blocks each walk a
/// different token tile of them (5.7 to 3.4 ms). Only the launch order
/// changes. The register-weight tiles are slower here: at these K a block's
/// rows span 2.6 MB, and three blocks a WGP outrun the address translation.
template<bool kStrided, int kW>
bool SsmOutGemm(const void* w, const __half* x, float* out, std::size_t batch,
                std::size_t m, std::size_t k, std::size_t stride,
                hipStream_t stream) {
  const dim3 grid((batch + 127) / 128, (m + 255) / 256);
  switch (m / 512) {
    case 5:
      LaunchDenseRows<DenseKernel<kW, 256, 128, 2, 8, 1, 5, false, false, false,
                                  false, false, kStrided>>(
          grid, stream, w, x, out, batch, m, k, stride);
      return true;
    case 4:
      LaunchDenseRows<DenseKernel<kW, 256, 128, 2, 8, 1, 4, false, false, false,
                                  false, false, kStrided>>(
          grid, stream, w, x, out, batch, m, k, stride);
      return true;
    default:
      return false;
  }
}

template<int kW>
constexpr DenseWeights kWeightsFormat = kW == 0   ? DenseWeights::kQ8_0
                                        : kW == 1 ? DenseWeights::kF16
                                                  : DenseWeights::kC12;

/// Widest K of the register-weight tiles (SsmOutGemm).
constexpr std::size_t kRegWMaxK = 2560;

template<int kW>
bool DenseF16GemmImpl(const void* w, const __half* x, float* out,
                      std::size_t batch, std::size_t m, std::size_t k,
                      hipStream_t stream, std::size_t input_stride) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  const std::size_t stride = input_stride != 0 ? input_stride : k;
  if (stride < k || stride % 8 != 0)
    return false;
  const auto tiles = [&](std::size_t bn, std::size_t bm) {
    return dim3(static_cast<unsigned>((batch + bn - 1) / bn),
                static_cast<unsigned>((m + bm - 1) / bm));
  };
  if (stride != k && batch >= 1024 && IsTpSsmOutShape(m, k)) {
    // A TP2 rank's half: two row tiles per token tile on 4 x 2 waves.
    LaunchDenseRows<DenseKernel<kW, 256, 128, kW != 0 ? 2 : 1, 4, 2, 2, false,
                                false, false, false, false, true>>(
        tiles(128, 256), stream, w, x, out, batch, m, k, stride);
    return true;
  }
  if (batch >= 1024 && IsSsmOutShape(m, k)) {
    return stride != k
               ? SsmOutGemm<true, kW>(w, x, out, batch, m, k, stride, stream)
               : SsmOutGemm<false, kW>(w, x, out, batch, m, k, stride, stream);
  }
  if (batch >= 96 && m % 256 == 0 && k % 64 == 0 && k <= kRegWMaxK) {
    RegWArgs args;
    args.w = w;
    args.x = x;
    args.y = out;
    args.batch = batch;
    args.m = m;
    args.k = k;
    args.stride = stride;
    // Pairs of row tiles share each token tile's reads.
    args.row_group = m % 512 == 0 ? 2 : 1;
    LaunchRegWGemm(kWeightsFormat<kW>, RegWOut::kPlain, args,
                   static_cast<unsigned>(m / 256), stream);
    return true;
  }
  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  if (batch < 96) {
    LaunchDenseRows<DenseKernel<kW, 128, 64, 4, 4, 2>>(
        tiles(64, 128), stream, w, x, out, batch, m, k, stride);
  } else if (m <= 512) {
    LaunchDenseRows<DenseKernel<kW, 64, 128, 2, 2, 4>>(
        tiles(128, 64), stream, w, x, out, batch, m, k, stride);
  } else {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    LaunchDenseRows<DenseKernel<kW, 256, 128, 1, 4, 2>>(
        tiles(128, 256), stream, w, x, out, batch, m, k, stride);
  }
  return true;
}

std::size_t DenseF16PaddedStride(std::size_t batch, std::size_t m,
                                 std::size_t k) {
  // NarrowActivationRows needs k and the stride in multiples of 4.
  const bool shape = IsSsmOutShape(m, k) || IsTpSsmOutShape(m, k);
  return batch >= 1024 && shape && k % 4 == 0 ? k + 32 : 0;
}

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride) {
  return DenseF16GemmImpl<0>(w, x, out, batch, m, k, stream, input_stride);
}

bool DenseF16Gemm(DenseWeights weights_format, const void* w, const __half* x,
                  float* out, std::size_t batch, std::size_t m, std::size_t k,
                  hipStream_t stream, std::size_t input_stride) {
  return WithDenseWeights(weights_format, [&]<int kW>() {
    return DenseF16GemmImpl<kW>(w, x, out, batch, m, k, stream, input_stride);
  });
}

template<int kW>
bool DenseF16SsmGemmImpl(const void* w, const __half* x, const float* conv_w,
                         const float* history, float* qkvz, float* convolved,
                         std::uint32_t n_tokens, std::uint32_t m,
                         std::uint32_t k, std::uint32_t channels,
                         std::uint32_t kernel, hipStream_t stream,
                         PassCheckpoints checkpoints, hipStream_t z_stream,
                         hipEvent_t z_start, std::size_t input_stride) {
  // Flash-Next [16384 = 10240 qkv + 6144 z, 2560], Qwen4-35B-A3B
  // [12288 = 8192 + 4096, 2048]; a TP2 rank holds half of the heads
  // (Flash-Next [8192 = 5120 + 3072, 2560]).
  const bool geometry = AnyKnownGeometry([&](const Geometry& g) {
    for (const std::uint32_t ranks : {1U, 2U}) {
      const std::uint32_t v = g.ssm_v_heads / ranks * 128;
      const std::uint32_t conv = 2 * 2048 / ranks + v;
      if (k == g.hidden && channels == conv && m == conv + v)
        return true;
    }
    return false;
  });
  if (n_tokens == 0 || !geometry || kernel != kSsmConvTaps) {
    return false;
  }
  RegWArgs args;
  args.w = w;
  args.x = x;
  args.y = qkvz;
  args.batch = n_tokens;
  args.m = m;
  args.k = k;
  args.stride = input_stride != 0 ? input_stride : k;
  args.conv_w = conv_w;
  args.conv_out = convolved;
  args.conv_channels = channels;
  args.checkpoints = checkpoints;
  args.row_group = 2;
  const unsigned qkv_tiles = z_stream != nullptr ? channels / 256 : m / 256;
  LaunchRegWGemm(kWeightsFormat<kW>, RegWOut::kSsm, args, qkv_tiles, stream);
  if (z_stream != nullptr) {
    // Start after the QKV tiles: both GEMMs are compute bound, the
    // recurrence that follows them is not. If the fork cannot be ordered,
    // the Z tiles stay on `stream`.
    if (hipEventRecord(z_start, stream) != hipSuccess ||
        hipStreamWaitEvent(z_stream, z_start, 0) != hipSuccess)
      z_stream = stream;
    args.first_row_tile = qkv_tiles;
    LaunchRegWGemm(kWeightsFormat<kW>, RegWOut::kSsm, args, m / 256 - qkv_tiles,
                   z_stream);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, PassCheckpoints checkpoints,
                     hipStream_t z_stream, hipEvent_t z_start,
                     std::size_t input_stride) {
  return DenseF16SsmGemmImpl<0>(w, x, conv_w, history, qkvz, convolved,
                                n_tokens, m, k, channels, kernel, stream,
                                checkpoints, z_stream, z_start, input_stride);
}

bool DenseF16SsmGemm(DenseWeights weights_format, const void* w,
                     const __half* x, const float* conv_w, const float* history,
                     float* qkvz, float* convolved, std::uint32_t n_tokens,
                     std::uint32_t m, std::uint32_t k, std::uint32_t channels,
                     std::uint32_t kernel, hipStream_t stream,
                     PassCheckpoints checkpoints, hipStream_t z_stream,
                     hipEvent_t z_start, std::size_t input_stride) {
  return WithDenseWeights(weights_format, [&]<int kW>() {
    return DenseF16SsmGemmImpl<kW>(
        w, x, conv_w, history, qkvz, convolved, n_tokens, m, k, channels,
        kernel, stream, checkpoints, z_stream, z_start, input_stride);
  });
}

}  // namespace gufo::models::qwen4exp::rocm
