// The Q4_K routed experts of a prompt pass with the integer arithmetic of the
// mmq tiles: Q8_1 activations (qwen4exp_mmq_quantize_rows) against the 4-bit
// codes, two int8 WMMAs per K32 block.
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;

/// A quantized row: per 128 values four pairs of FP16 (step, step * sum of
/// the codes) and the codes.
constexpr std::size_t kActBlockBytes = 144;

__device__ __forceinline__ v8i WmmaInt8(v4i a, v4i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

/// Six-bit scale and minimum `i` of a Q4_K superblock.
struct Q4KScales {
  std::uint32_t scale;
  std::uint32_t minimum;
};
__device__ __forceinline__ Q4KScales UnpackQ4KScales(uint4 head, int i) {
  // head: d and dmin, then the twelve bytes of ggml's packing.
  const int shift = 8 * (i & 3);
  const std::uint32_t low = head.y >> shift;
  const std::uint32_t middle = head.z >> shift;
  const std::uint32_t high = head.w >> shift;
  if (i < 4)
    return {low & 63U, middle & 63U};
  return {(high & 15U) | (((low >> 6) & 3U) << 4),
          ((high >> 4) & 15U) | (((middle >> 6) & 3U) << 4)};
}

/// Up to 128 tokens of one expert against 32 weight rows per wave. A pair holds
/// 16 gate rows and the matching up rows and writes SwiGLU; a single projection
/// holds 32 rows of `w`. Codes stay in registers, activations are the only LDS
/// stage (K64: the two nibble halves of 32 code bytes).
///
/// Every sum is the chain of the mmq tiles as compiled, from zero in K order
/// with the scales rounded to FP16. Per K32 block that is the minimum's term
/// and then (step * scale) * products, except in the first 16 columns of an
/// mmq tile: there (step * products) * scale comes first. A tile here is a
/// whole number of mmq tiles of 16 * kMmqTiles columns, so every column's
/// order is known at compile time.
///
/// grid (m / rows per block, tiles): `tiles[y]` is expert | (tile << 16).
/// bounds, rows_in and rows_out are qwen4exp_mmq_routed_rows' map.
template<bool kPair, int kMmqTiles>
__launch_bounds__(256) __global__
    void RoutedInt8Q4KKernel(const void* __restrict__ w,
                             const void* __restrict__ w_up,
                             const std::uint8_t* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             float* __restrict__ out, std::size_t m,
                             std::size_t k) {
  constexpr int BN = 8 / kMmqTiles * kMmqTiles * 16;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr int kRowTiles = 2;  // 16-row weight tiles of a wave
  constexpr int kRows = 8 * 16 * (kPair ? 1 : kRowTiles);
  constexpr int kStride = BN + 1;  // odd: neighbouring rows, other banks
  constexpr int kCodeUnits = (BK * 2 * BN + 255) / 256;
  __shared__ __attribute__((aligned(16))) uint4 s_act[BK * 2 * kStride];
  // Step and sum per token, the eight tokens of a lane's half side by side.
  __shared__ __attribute__((aligned(16))) float2 s_scale[BK][kTokTiles][2][8];
  __shared__ std::int32_t s_dst[BN];

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = bounds[expert];
  const int bucket_rows = bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_sb = static_cast<int>(k / 256);
  const std::size_t x_row_bytes = k / 128 * kActBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  int first_row[kRowTiles];
  const Q4KBlock* w_row[kRowTiles];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
    first_row[rt] = r_block + (kPair ? wave_id : wave_id * kRowTiles + rt) * 16;
    w_row[rt] = static_cast<const Q4KBlock*>(kPair && rt == 1 ? w_up : w) +
                (static_cast<std::size_t>(expert) * m +
                 static_cast<std::size_t>(first_row[rt] + sub_lane)) *
                    num_sb;
  }

  const auto token_row = [&](int t) {
    const int row = t_local + t;
    return row < bucket_rows ? rows_in[bucket_begin + row] : -1;
  };
  // Code unit i: token t, bytes [16 q, 16 q + 16) of the stage's 64.
  const std::uint8_t* code_src[kCodeUnits];
  int code_slot[kCodeUnits];
#pragma unroll
  for (int i = 0; i < kCodeUnits; ++i) {
    const int unit = tid + i * 256;
    const int t = unit / (BK * 2);
    const int q = unit % (BK * 2);
    const std::int32_t src = t < BN ? token_row(t) : -1;
    code_src[i] = src >= 0
                      ? x + static_cast<std::size_t>(src) * x_row_bytes + 16 * q
                      : nullptr;
    code_slot[i] = t < BN ? q * kStride + t : -1;
  }
  const int scale_token = tid / BK;
  const int scale_kb = tid % BK;
  const std::uint8_t* scale_src = nullptr;
  if (scale_token < BN) {
    const std::int32_t src = token_row(scale_token);
    if (src >= 0)
      scale_src = x + static_cast<std::size_t>(src) * x_row_bytes +
                  4 * static_cast<std::size_t>(scale_kb);
  }
  float2* scale_slot = &s_scale[scale_kb][scale_token / 16][scale_token & 1]
                               [(scale_token % 16) / 2];

  uint4 codes[2][kRowTiles][2];
  uint4 a_data[kCodeUnits];
  std::uint32_t a_scale = 0;
#pragma unroll
  for (int i = 0; i < kCodeUnits; ++i)
    a_data[i] = make_uint4(0U, 0U, 0U, 0U);
  // Stage `s` is K64 group s.
  const auto fetch_stage = [&]<int S>(int s) {
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
      const auto* qs =
          reinterpret_cast<const uint4*>(w_row[rt][s / 4].qs) + (s % 4) * 2;
      codes[S][rt][0] = qs[0];
      codes[S][rt][1] = qs[1];
    }
    const std::size_t block = static_cast<std::size_t>(s / 2) * kActBlockBytes;
#pragma unroll
    for (int i = 0; i < kCodeUnits; ++i) {
      if (code_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(code_src[i] + block + 16 +
                                                    (s % 2) * 64);
    }
    if (scale_src != nullptr)
      a_scale = *reinterpret_cast<const std::uint32_t*>(scale_src + block +
                                                        (s % 2) * 8);
  };

  float acc[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
#pragma unroll
      for (int l = 0; l < 8; ++l)
        acc[rt][j][l] = 0.0F;

  uint4 head[kRowTiles];
  const auto compute_stage = [&]<int S>(int s) {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v4i w_lo[kRowTiles];
      v4i w_hi[kRowTiles];
      float scale[kRowTiles];
      float minimum[kRowTiles];
#pragma unroll
      for (int rt = 0; rt < kRowTiles; ++rt) {
        const auto nibbles = [&](uint4 c) {
          const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
          v4i v;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            v[i] = static_cast<int>((words[i] >> (4 * kb)) & 0x0F0F0F0FU);
          return v;
        };
        w_lo[rt] = nibbles(codes[S][rt][0]);
        w_hi[rt] = nibbles(codes[S][rt][1]);
        const Q4KScales packed = UnpackQ4KScales(head[rt], (s % 4) * 2 + kb);
        const float2 d =
            __half22float2(__builtin_bit_cast(__half2, head[rt].x));
        scale[rt] =
            __half2float(__float2half(d.x * static_cast<float>(packed.scale)));
        minimum[rt] = -__half2float(
            __float2half(d.y * static_cast<float>(packed.minimum)));
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS reads live at a time (a compiler barrier only).
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag = s_act + kb * 2 * kStride + j * 16 + sub_lane;
        const v4i a_lo = __builtin_bit_cast(v4i, frag[0]);
        const v4i a_hi = __builtin_bit_cast(v4i, frag[kStride]);
        float4 act[4];
        const auto* act_src =
            reinterpret_cast<const float4*>(s_scale[kb][j][half_id]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          act[i] = act_src[i];
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
          v8i c = WmmaInt8(a_lo, w_lo[rt], v8i{0, 0, 0, 0, 0, 0, 0, 0});
          c = WmmaInt8(a_hi, w_hi[rt], c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const float4 pair = act[l / 2];
            const float step = l % 2 == 0 ? pair.x : pair.z;
            const float sum = l % 2 == 0 ? pair.y : pair.w;
            const auto products = static_cast<float>(c[l]);
            float& value = acc[rt][j][l];
            // The empty statement keeps fast math from regrouping the factors.
            if (j % kMmqTiles == 0) {
              float scaled = step * products;
              asm("" : "+v"(scaled));
              value = __builtin_fmaf(scaled, scale[rt], value);
              value = __builtin_fmaf(sum, minimum[rt], value);
            } else {
              value = __builtin_fmaf(sum, minimum[rt], value);
              value = __builtin_fmaf(step * scale[rt], products, value);
            }
          }
        }
      }
    }
  };

  const auto run_stage = [&]<int S>(int s) {
#pragma unroll
    for (int i = 0; i < kCodeUnits; ++i) {
      if (code_slot[i] >= 0)
        s_act[code_slot[i]] = a_data[i];
    }
    if (scale_token < BN)
      *scale_slot = __half22float2(__builtin_bit_cast(__half2, a_scale));
    __syncthreads();
    if (s % 4 == 0) {
#pragma unroll
      for (int rt = 0; rt < kRowTiles; ++rt)
        head[rt] = *reinterpret_cast<const uint4*>(&w_row[rt][s / 4]);
    }
    if (s + 1 < num_sb * 4)
      fetch_stage.template operator()<1 - S>(s + 1);
    __builtin_amdgcn_sched_barrier(0);
    compute_stage.template operator()<S>(s);
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int s = 0; s < num_sb * 4; s += 2) {
    run_stage.template operator()<0>(s);
    run_stage.template operator()<1>(s + 1);
  }

  if (tid < BN) {
    const int row = t_local + tid;
    s_dst[tid] = row < bucket_rows ? rows_out[bucket_begin + row] : -1;
  }
  __syncthreads();
  // Lane (half, weight row) holds the tokens 2 l + half of a tile.
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const std::int32_t dst = s_dst[j * 16 + 2 * l + half_id];
      if (dst < 0)
        continue;
      float* row = out + static_cast<std::size_t>(dst) * m + sub_lane;
      if constexpr (kPair) {
        // SwigluKernel's products, in its order.
        float product = acc[1][j][l] * acc[0][j][l];
        asm volatile("" : "+v"(product));
        row[first_row[0]] = product * SigmoidF(acc[0][j][l]);
      } else {
        row[first_row[0]] = acc[0][j][l];
        row[first_row[1]] = acc[1][j][l];
      }
    }
  }
}

}  // namespace

std::uint32_t RoutedInt8TileRows(std::uint32_t mmq_cols) {
  return 128 / mmq_cols * mmq_cols;
}

bool RoutedInt8Q4K(const void* w, const void* w_up, const void* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   const std::int32_t* bounds, const std::int32_t* rows_in,
                   const std::int32_t* rows_out, float* out, std::size_t m,
                   std::size_t k, std::uint32_t mmq_cols, hipStream_t stream) {
  const std::size_t rows = w_up != nullptr ? 128 : 256;
  if (m == 0 || m % rows != 0 || k == 0 || k % 256 != 0 || n_tiles == 0 ||
      mmq_cols == 0 || mmq_cols > 80 || mmq_cols % 16 != 0)
    return false;
  const auto launch = [&]<int kMmqTiles>() {
    auto* kernel = w_up != nullptr ? RoutedInt8Q4KKernel<true, kMmqTiles>
                                   : RoutedInt8Q4KKernel<false, kMmqTiles>;
    hipLaunchKernelGGL(
        kernel, dim3(static_cast<unsigned int>(m / rows), n_tiles), dim3(256),
        0, stream, w, w_up, static_cast<const std::uint8_t*>(x), tiles, bounds,
        rows_in, rows_out, out, m, k);
  };
  switch (mmq_cols / 16) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    default:
      launch.template operator()<5>();
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
