#include "src/families/qwen/qwen4exp_engine/rocm/kernels_regw.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_regw_launch.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_tile_order.hip.hpp"

// qwen4exp kernels: the wide prefill projections whose waves hold their
// weight fragments in registers.

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Swaps the half-waves of each fragment pair, so that every lane holds the
/// 16 token rows of its own channel in token order: acc[f][0][e] is row 2 e +
/// half of channel lane, acc[f][1][e] the same row of channel lane ^ 16.
template<int NA>
__device__ __forceinline__ void TokensOfChannel(v8f (&acc)[NA][2], int half) {
#pragma unroll
  for (int f = 0; f < NA; ++f) {
#if defined(__GFX12__)
    // On gfx12, acc[f][0] holds channel (lane & ~16) and acc[f][1] holds
    // channel (lane | 16), with tokens half*8..half*8+7 in each half-wave.
    // Exchange the half owned by the other half-wave so every lane holds all
    // 16 tokens of its own channel in acc[f][0][0..7] (0..7) and
    // acc[f][1][0..7] (8..15).
    float r[16];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float own = half != 0 ? acc[f][1][e] : acc[f][0][e];
      const float sent = half != 0 ? acc[f][0][e] : acc[f][1][e];
      const float other = __builtin_bit_cast(
          float, SwapHalves(__builtin_bit_cast(std::uint32_t, sent)));
      r[e] = half != 0 ? other : own;
      r[8 + e] = half != 0 ? own : other;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      asm("" : "+v"(r[i]));
      acc[f][i / 8][i % 8] = r[i];
    }
#else
    float r[16];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      // (a vector element is no operand of a bit cast: clang reads the first)
      const float own = acc[f][0][e], sent = acc[f][1][e];
      const float other = __builtin_bit_cast(
          float, SwapHalves(__builtin_bit_cast(std::uint32_t, sent)));
      r[2 * e] = half != 0 ? other : own;
      r[2 * e + 1] = half != 0 ? own : other;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      asm("" : "+v"(r[i]));  // one fragment's temporaries at a time
      acc[f][i / 8][i % 8] = r[i];
    }
#endif
  }
}

/// f(i) for the rows i of [first, last) in fragment `fragment`'s sixteen: one
/// uniform test when all are, so their stores issue back to back.
template<typename F>
__device__ __forceinline__ void FragmentTokens(int fragment, int first,
                                               int last, F f) {
  if (16 * fragment >= first && 16 * fragment + 16 <= last) {
#pragma unroll
    for (int i = 0; i < 16; ++i)
      f(i);
    return;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (16 * fragment + i >= first && 16 * fragment + i < last)
      f(i);
}

/// The SSM projection's rows: Z channels as they are; a convolved channel's
/// tokens 3.. of the tile through the four taps, its raw rows only where
/// SsmConvBoundaryKernel or the rolling history reads them.
template<int NA>
__device__ __forceinline__ void SsmEpilogue(const RegWArgs& g,
                                            v8f (&acc)[NA][2], int t0,
                                            int count, unsigned channel,
                                            int half) {
  TokensOfChannel(acc, half);
  const auto row_of = [&](float* base, int t, std::size_t stride) {
    return UniformBase(base + static_cast<std::size_t>(t0 + t) * stride);
  };
  unsigned offset = channel * sizeof(float);
  if (channel >= g.conv_channels) {
#pragma unroll
    for (int f = 0; f < NA; ++f) {
      asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
      FragmentTokens(f, 0, count, [&](int i) {
        row_of(g.y, 16 * f + i, g.m).Store(offset, acc[f][i / 8][i % 8]);
      });
    }
    return;
  }
  bool all = false;  // an in-pass checkpoint's history rows lie in this tile
  for (std::uint32_t i = 0; i < g.checkpoints.count; ++i) {
    const int end = static_cast<int>(g.checkpoints.tokens[i]) - t0;
    all = all || (end > 0 && end - 3 < count);
  }
  const int tail = min(count, static_cast<int>(g.batch) - 3 - t0);
#pragma unroll
  for (int t = 0; t < 16 * NA; ++t) {
    if (t < count && (all || t < 3 || t >= kRegWTileTokens - 3 || t >= tail)) {
      const float raw = acc[t / 16][t % 16 / 8][t % 8];
      row_of(g.y, t, g.m).Store(offset, raw);
    }
  }
  const float4 w = *reinterpret_cast<const float4*>(g.conv_w + channel * 4);
  float h[3] = {};
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
    float x[19];
#pragma unroll
    for (int i = 0; i < 19; ++i)
      x[i] = i < 3 ? h[i % 3] : acc[f][(i - 3) / 8 % 2][(i - 3) % 8];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      h[i] = x[16 + i];
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = SsmConv4Value(w, x[i], x[i + 1], x[i + 2], x[i + 3]);
      asm("" : "+v"(v[i]));
    }
    FragmentTokens(f, 3, count, [&](int i) {
      row_of(g.conv_out, 16 * f + i, g.conv_channels).Store(offset, v[i]);
    });
  }
}

/// Dense F16 GEMM of 128-token by 256-row tiles with the weights in
/// registers. An F16 WMMA computes the even token rows in lanes 0-15 and the
/// odd ones in lanes 16-31, each half from its own copy of the weight
/// fragment, and reads an activation row from one lane only. So the half-waves
/// decode different weight rows, a lane its own one, and each fragment serves
/// two products: as decoded (acc[f][0]: the lane's own row) and with the
/// half-waves exchanged (acc[f][1]: lane ^ 16's row). Weight blocks load
/// straight from memory one block ahead; activations are staged in LDS per 64
/// values, double buffered. Every output is one F32 chain of K16 products in K
/// order over weights rounded once to F16, as DenseF16GEMMKernel computes it.
template<int kW, RegWOut kOut, int NA>
__device__ __forceinline__ void RegWTile(const RegWArgs& g, int t0, int r0,
                                         int count, uint4* lds) {
  constexpr int kStage = 64;           // values per stage
  constexpr int kChunks = kStage / 8;  // 16-byte chunks per token
  constexpr int kUnits = kRegWTileTokens * kChunks / static_cast<int>(kThreads);
  const int tid = threadIdx.x, lane = tid % 32;
  const int sub = lane & 15, half = lane >> 4;
  const int num_kb = static_cast<int>(g.k / 32);
  const int stages = num_kb / 2;
  const unsigned channel = r0 + tid;

  // A thread loads and stages `kUnits` chunks of the tile's tokens.
  unsigned x_offset[kUnits];
  int x_slot[kUnits];
#pragma unroll
  for (int p = 0; p < kUnits; ++p) {
    const int unit = tid + p * static_cast<int>(kThreads);
    const int token = unit / kChunks, chunk = unit % kChunks;
    x_offset[p] = static_cast<unsigned>(
        ((t0 + min(token, count - 1)) * g.stride + chunk * 8) * sizeof(__half));
    // Neighbouring tokens' chunks are permuted across the LDS banks.
    x_slot[p] = token * kChunks + (chunk ^ (token & 7));
  }
  RegWords4 xv[kUnits];
  const auto load_x = [&](int stage) {
    const UniformBase base(
        g.x + static_cast<std::size_t>(min(stage, stages - 1)) * kStage);
#pragma unroll
    for (int p = 0; p < kUnits; ++p)
      xv[p] = base.Load<RegWords4>(x_offset[p]);
  };
  const auto stage_x = [&](int buffer) {
#pragma unroll
    for (int p = 0; p < kUnits; ++p)
      *reinterpret_cast<RegWords4*>(
          &lds[buffer * kRegWTileTokens * kChunks + x_slot[p]]) = xv[p];
  };

  v8f acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[f][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  RegWRow<kW> row(g.w, channel, g.m, num_kb);
  const auto multiply = [&](int buffer, int kb, const RegWBlock<kW>& block) {
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      // Opaque: this step's decode and loads stay behind the previous step's
      // products (their registers end there).
#pragma unroll
      for (int f = 0; f < NA; ++f)
        asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
#if defined(__GFX12__)
      const v16h decoded = row.Decode(block, part);
      RegWords4 own_lo, own_hi;
      __builtin_memcpy(&own_lo, &decoded, 16);
      __builtin_memcpy(&own_hi, reinterpret_cast<const char*>(&decoded) + 16,
                       16);
      const RegWords4 send = half == 0 ? own_hi : own_lo;
      RegWords4 recv;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        recv[i] = SwapHalves(send[i]);
      const v8h b0 = __builtin_bit_cast(v8h, half == 0 ? own_lo : recv);
      const v8h b1 = __builtin_bit_cast(v8h, half == 0 ? recv : own_hi);
      const int chunk = kb * 4 + part * 2 + half;
      const int slot = sub * kChunks + (chunk ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const uint4* tokens =
            lds + (buffer * kRegWTileTokens + 16 * f) * kChunks;
        const RegWords4 v = *reinterpret_cast<const RegWords4*>(tokens + slot);
        const v8h a = __builtin_bit_cast(v8h, v);
        acc[f][0] = Wmma(a, b0, acc[f][0]);
        acc[f][1] = Wmma(a, b1, acc[f][1]);
      }
#else
      Fragment own, other;
      own.v = row.Decode(block, part);
      other.v = SwapHalves(own.v);
      const int chunk = kb * 4 + part * 2;
      const int first = sub * kChunks + (chunk ^ (sub & 7));
      const int second = sub * kChunks + ((chunk + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const uint4* tokens =
            lds + (buffer * kRegWTileTokens + 16 * f) * kChunks;
        RegWords4 v[2];
        v[0] = *reinterpret_cast<const RegWords4*>(tokens + first);
        v[1] = *reinterpret_cast<const RegWords4*>(tokens + second);
        Fragment a;
        __builtin_memcpy(&a.v, v, 32);
        acc[f][0] = Wmma(a.v, own.v, acc[f][0]);
        acc[f][1] = Wmma(a.v, other.v, acc[f][1]);
      }
#endif
    }
  };

  RegWBlock<kW> block0, block1;
  row.Load(0, block0);
  row.Load(1, block1);
  load_x(0);
  stage_x(0);
  SyncLds();
  for (int stage = 0; stage < stages; ++stage) {
    load_x(stage + 1);
    multiply(stage & 1, 0, block0);
    row.Load(2 * stage + 2, block0);
    multiply(stage & 1, 1, block1);
    row.Load(2 * stage + 3, block1);
    stage_x((stage + 1) & 1);
    SyncLds();
  }

  if constexpr (kOut == RegWOut::kSsm) {
    SsmEpilogue<NA>(g, acc, t0, count, channel, half);
  } else {
#if defined(__GFX12__)
    const unsigned base_channel = channel & ~16U;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      unsigned offset = static_cast<unsigned>(
          ((half * 8) * g.m + base_channel + (16U * j)) * sizeof(float));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        asm volatile("" : "+v"(acc[f][j]));
        const bool whole = 16 * f + 16 <= count;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const UniformBase out(
              g.y + static_cast<std::size_t>(t0 + 16 * f + e) * g.m);
          if (whole || 16 * f + half * 8 + e < count)
            out.Store(offset, static_cast<float>(acc[f][j][e]));
        }
      }
    }
#else
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      unsigned offset = static_cast<unsigned>(
          (half * g.m + (channel ^ (16U * j))) * sizeof(float));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        asm volatile("" : "+v"(acc[f][j]));
        const bool whole = 16 * f + 16 <= count;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const UniformBase out(
              g.y + static_cast<std::size_t>(t0 + 16 * f + 2 * e) * g.m);
          if (whole || 16 * f + 2 * e + half < count)
            out.Store(offset, static_cast<float>(acc[f][j][e]));
        }
      }
    }
#endif
  }
}

template<int kW, RegWOut kOut>
__global__ __launch_bounds__(256) __attribute__((
    amdgpu_waves_per_eu(kRegWWaves))) void RegWGemmKernel(RegWArgs g) {
  __shared__ __attribute__((aligned(16))) uint4 s_lds[2 * kRegWTileTokens * 8];
  const RasterTile tile = GroupedRasterTile<kRegWTileTokens>(g.group_tokens);
  // `row_group` neighbouring row tiles of a token tile run back to back.
  const unsigned rows = g.row_group;
  const unsigned within =
      (tile.row_tile % rows) * tile.group_width + tile.group_tile;
  const int r0 = static_cast<int>(g.first_row_tile +
                                  tile.row_tile / rows * rows + within % rows) *
                 static_cast<int>(kThreads);
  const int t0 =
      static_cast<int>(tile.token_tile - tile.group_tile + within / rows) *
      kRegWTileTokens;
  const int count = min(kRegWTileTokens, static_cast<int>(g.batch) - t0);
  if (count > 64)
    RegWTile<kW, kOut, 8>(g, t0, r0, count, s_lds);
  else if (count > 32)
    RegWTile<kW, kOut, 4>(g, t0, r0, count, s_lds);
  else
    RegWTile<kW, kOut, 2>(g, t0, r0, count, s_lds);
}

template<RegWOut kOut>
void Launch(DenseWeights weights, const RegWArgs& g, unsigned row_tiles,
            hipStream_t stream) {
  const dim3 grid(
      static_cast<unsigned>((g.batch + kRegWTileTokens - 1) / kRegWTileTokens),
      row_tiles);
  const dim3 block(kThreads);
  switch (weights) {
    case DenseWeights::kQ8_0:
      hipLaunchKernelGGL((RegWGemmKernel<0, kOut>), grid, block, 0, stream, g);
      return;
    case DenseWeights::kF16:
      hipLaunchKernelGGL((RegWGemmKernel<1, kOut>), grid, block, 0, stream, g);
      return;
    case DenseWeights::kC12:
      hipLaunchKernelGGL((RegWGemmKernel<2, kOut>), grid, block, 0, stream, g);
      return;
  }
}

}  // namespace

void LaunchRegWGemm(DenseWeights weights, RegWOut out, RegWArgs g,
                    unsigned row_tiles, hipStream_t stream) {
  const unsigned block_bytes =
      weights == DenseWeights::kQ8_0
          ? 34U
          : (weights == DenseWeights::kF16
                 ? 64U
                 : static_cast<unsigned>(kC12BlockBytes));
  g.group_tokens = RasterGroupTokens(g.batch, g.m, g.k, block_bytes);
  if (out == RegWOut::kSsm)
    Launch<RegWOut::kSsm>(weights, g, row_tiles, stream);
  else
    Launch<RegWOut::kPlain>(weights, g, row_tiles, stream);
}

}  // namespace gufo::models::qwen4exp::rocm
