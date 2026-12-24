#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_Q8_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_Q8_HIP_HPP_

// The Q8_0 routed gate/up pair that kernels_routed_gemm.hip.cpp launches
// (RoutedGatedF16Gemm). Private to that unit, like kernels_common.hip.hpp.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

// The paired gate/up projection for Q8_0 experts (the Q8_0 checkpoint and
// llama.cpp's own Q8_0 conversion): the same 128-token tiles, kRowTiles
// tiles of eight gate rows and their matching up rows per wave (sharing each
// token tile's LDS fragments), the same two-K16-WMMA chain per K32 block from
// zero in K order, and the same SwiGLU rounding as the K-quant pairs, so a
// row matches the separate gate and up projections.
//
// grid (ceil(m / (64 * kRowTiles)), tiles): `tiles[y]` is expert |
// (128-token tile << 16).
template<int kRowTiles>
__launch_bounds__(256) __global__
    void RoutedPairQ8F16Kernel(const void* __restrict__ w_gate,
                               const void* __restrict__ w_up,
                               const __half* __restrict__ x,
                               const std::int32_t* __restrict__ tiles,
                               const std::int32_t* __restrict__ pad_bounds,
                               const std::int32_t* __restrict__ rows_in,
                               const std::int32_t* __restrict__ rows_out,
                               __half* __restrict__ out, std::size_t m,
                               std::size_t k, std::size_t x_stride) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  // Output rows (gate/up pairs) per block: kRowTiles eight-row tiles per
  // wave share each token tile's LDS fragments.
  constexpr int kRows = 64 * kRowTiles;
  constexpr std::size_t kBlockBytes = 34;
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kPairStride = kRows + 2;
  constexpr int kEpilogueBytes = BN * kPairStride * 2;
  constexpr int kLdsBytes =
      kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 32) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
  bool row_live[kRowTiles];
  const std::uint8_t* w_row[kRowTiles];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
    const int row = r_block + ((wave_id * kRowTiles + rt) * 8) + (sub_lane % 8);
    row_live[rt] = row < m_i;
    w_row[rt] = static_cast<const std::uint8_t*>(sub_lane < 8 ? w_gate : w_up) +
                (static_cast<std::size_t>(expert) * m +
                 static_cast<std::size_t>(row_live[rt] ? row : m_i - 1)) *
                    row_bytes;
  }
#if defined(__GFX12__)
  const int f_c = half_id;
#else
  const int f_c = half_id ^ (sub_lane & 1);
#endif

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0
                   ? x + (static_cast<std::size_t>(src) * x_stride) + (sub * 8)
                   : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  uint4 w_codes[2][kRowTiles][BK];
  std::uint32_t w_head[2][kRowTiles][BK];  ///< Q8_0: the block's FP16 scale
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        const std::uint8_t* blk = w_row[rt] + ((kb0 + b) * kBlockBytes);
        w_head[S][rt][b] =
            row_live[rt] ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&w_codes[S][rt][b], blk + 2 + (16 * f_c), 16);
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  v8f acc[kRowTiles][kTokTiles];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
      acc[rt][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  const auto compute_stage = [&]<int S>(int) {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      WmmaHalfFrag a_lo[kRowTiles];
      WmmaHalfFrag a_hi[kRowTiles];
#pragma unroll
      for (int rt = 0; rt < kRowTiles; ++rt) {
        const __half2 scale2 = __half2half2(__builtin_bit_cast(
            __half, static_cast<std::uint16_t>(w_head[S][rt][kb])));
        const uint4 c = w_codes[S][rt][kb];
        const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
        __half2 h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          // Q8_0 codes are signed; flipping the sign bit carries q + 128,
          // which the 1152 magic takes back out.
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
#if defined(__GFX12__)
        using v4u = __attribute__((__vector_size__(16))) std::uint32_t;
        v4u own0;
        v4u own1;
        __builtin_memcpy(&own0, &h[0], 16);
        __builtin_memcpy(&own1, &h[4], 16);
        const v4u send = half_id == 0 ? own1 : own0;
        v4u recv;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          recv[i] = SwapHalves(send[i]);
        a_lo[rt] = __builtin_bit_cast(v8h, half_id == 0 ? own0 : recv);
        a_hi[rt] = __builtin_bit_cast(v8h, half_id == 0 ? recv : own1);
#else
        using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
        v8u own;
        __builtin_memcpy(&own, &h[0], 32);
        v8u peer;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          peer[i] = SwapHalves(own[i]);
        a_lo[rt] = __builtin_bit_cast(v16h, own);
        a_hi[rt] = __builtin_bit_cast(v16h, peer);
#endif
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
#if defined(__GFX12__)
        const v8h b_lo = __builtin_bit_cast(v8h, frag[half_id * kActStride]);
        const v8h b_hi =
            __builtin_bit_cast(v8h, frag[(2 + half_id) * kActStride]);
#else
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#endif
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
          acc[rt][j] = Wmma(a_lo[rt], b_lo, acc[rt][j]);
          acc[rt][j] = Wmma(a_hi[rt], b_hi, acc[rt][j]);
        }
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    __builtin_amdgcn_sched_barrier(0);
    compute_stage.template operator()<S>(kb0);
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (token n, rows 2l + half) holds gate rows in acc[j][l] and the
  // matching up rows in acc[j][l + 4]. SwiGLU in registers, then all F16
  // results are staged once so stores cover the full 64-column output row.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
#if defined(__GFX12__)
      // On gfx12, half_id 0 holds all 8 gate rows (0..7) and half_id 1 holds
      // all 8 matching up rows (8..15). Exchange across half-waves.
      float vals[8];
      __builtin_memcpy(vals, &acc[rt][j], sizeof(vals));
      float peers[8];
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        peers[l] = XorLane(vals[l], 16);
      }
      if (half_id == 0) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float product = peers[l] * vals[l];
          asm volatile("" : "+v"(product));
          float value = product * SigmoidF(vals[l]);
          asm volatile("" : "+v"(value));
          scratch[(j * 16 + sub_lane) * kPairStride +
                  (wave_id * kRowTiles + rt) * 8 + l] = __float2half(value);
        }
      }
#else
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        float product = acc[rt][j][l + 4] * acc[rt][j][l];
        asm volatile("" : "+v"(product));
        float value = product * SigmoidF(acc[rt][j][l]);
        asm volatile("" : "+v"(value));
        scratch[(j * 16 + sub_lane) * kPairStride +
                (wave_id * kRowTiles + rt) * 8 + 2 * l + half_id] =
            __float2half(value);
      }
#endif
    }
  }
  __syncthreads();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 2;
    const int t = t_local + flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows && r < m_i) {
      const std::int32_t dst =
          rows_out != nullptr ? rows_out[bucket_begin + t] : 0;
      if (dst >= 0) {
        const auto offset = rows_out != nullptr
                                ? static_cast<std::size_t>(dst) * m + r
                                : RoutedPanelAt(bucket_begin, bucket_rows,
                                                t_local, t - t_local, r, m);
        const int src = (flat / kRows) * kPairStride + flat % kRows;
        if (m % 2 == 0 && r + 1 < m_i) {
          *reinterpret_cast<__half2*>(out + offset) =
              *reinterpret_cast<const __half2*>(scratch + src);
        } else {
          out[offset] = scratch[src];
          if (r + 1 < m_i)
            out[offset + 1] = scratch[src + 1];
        }
      }
    }
  }
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_Q8_HIP_HPP_
