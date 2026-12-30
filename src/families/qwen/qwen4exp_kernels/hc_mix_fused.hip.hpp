#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_

// The qwen4exp decode mixer in one launch (HcMixQ8Fused), templated on the
// model Geometry. Device code: include it only from a HIP translation unit,
// which instantiates the geometries it launches (DefaultOps<G>). The helpers
// below repeat the model kernels' lane mappings bit for bit; they live in
// hc_fused_detail so they never collide with a model's own copies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/steering_device.hpp>

#include "src/families/qwen/qwen4exp_kernels/hc_mix.hpp"
#include "src/families/qwen/qwen4exp_kernels/step_mark.hip.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace hc_fused_detail {

inline constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}

/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On RDNA 3.5 (gfx1151 Strix Halo, gfx1150 Strix Point) it
/// is a DPP row_xmask (offsets below 16) or v_permlanex16 (16): a register
/// move instead of an LDS crossbar round trip (ds_bpermute). Only the
/// transport differs, so reductions stay bitwise; every lane must be active,
/// as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = make_half2(d, d * sumq);
  }
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
__device__ inline float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = Materialize(total + shared[w]);
  }
  return total;
}

/// Up to kMaxParts inject partials held in registers: every load issues
/// before the first add (indices clamped, so none waits behind a branch),
/// and Sum adds parts[0] + ... + parts[n - 1] in order from zero.
struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// A decode batch's mixer in one launch (HcMixQ8Fused). Its five kernels,
// HcCombineKernel with Q8_1 rows, qwen4exp_q8_hc_down_kernel,
// SiluScaleQ8Kernel, mul_mat_vec_q8 and HcMixEpilogueKernel<4>, each cost a
// replayed graph ~1.9 us of idle gap. Here every phase is a list of items the
// running blocks take from a counter, starting a phase once the previous one's
// done count is complete. Only a running block ever holds an item, so the
// launch neither needs co-resident blocks nor can deadlock behind other
// work, and the last block to exit zeroes every counter for the next
// launch or graph replay. Each item repeats its kernel's lane mapping,
// rounded products, FMA operands and reduction order.
constexpr std::uint32_t kFusedHidden = kMaxKnownHidden;
constexpr std::uint32_t kFusedStreams = 4;
constexpr std::uint32_t kFusedRank = kMaxKnownHcRank;
constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
constexpr std::uint32_t kFusedWaves = kThreads / 32;
/// Down tiles of one row per wave, and mix units of one 32-element block of
/// all four streams (an epilogue wave of one inject part).
constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
constexpr std::uint32_t kFusedMaxTokens = 12;
/// Most routed slots the fused MoE epilogue sums: 10 is the widest known
/// geometry, so a 16-slot unroll would only cost registers.
constexpr std::uint32_t kFusedMoeSlots = 10;

struct HcFusedState {
  unsigned taken[5];  ///< items taken: combine rows, down tiles, mix units,
                      ///< next-weight chunks, MoE epilogue chunks
  unsigned done[3];   ///< combine rows, down tiles and MoE epilogue chunks
                      ///< finished
  unsigned exited;    ///< blocks finished
  unsigned loading;   ///< down tiles whose weight loads are issued
  unsigned parts[kFusedParts];  ///< mix units finished per inject part
  float down[kFusedMaxTokens * kFusedRank];  ///< down projection outputs
  /// Epilogue wave sums [t][o][unit], totalled per part of eight units.
  float dots[kFusedMaxTokens * kFusedStreams * kFusedUnits];
};

/// The next item of a phase, for the whole block.
__device__ __forceinline__ unsigned FusedTake(unsigned* counter,
                                              unsigned* item) {
  __syncthreads();  // readers of the previous item
  if (threadIdx.x == 0) {
    *item = atomicAdd(counter, 1u);
  }
  __syncthreads();
  return *item;
}

/// Publishes the block's writes, then counts its item done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done items, then reads their writes from L2.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// mmq's scatter_reduce_sum (the warp_reduce_sum<32> pairs and operands;
/// lane l finishes sum l >> (5 - levels)).
template<int kOffset, int kCount>
__device__ __forceinline__ void FusedScatterLevel(float* s, int lane) {
  const bool upper = (lane & kOffset) != 0;
#pragma unroll
  for (int i = 0; i < kCount / 2; ++i) {
    const float keep = upper ? s[kCount / 2 + i] : s[i];
    const float send = upper ? s[i] : s[kCount / 2 + i];
    s[i] = keep + XorLane(send, kOffset);
  }
}

constexpr int FusedScatterLevels(int n) {
  return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
}

template<int kN>
__device__ __forceinline__ float FusedScatterSum(const float (&v)[kN],
                                                 int lane) {
  constexpr int kLevels = FusedScatterLevels(kN);
  float s[1 << kLevels];
#pragma unroll
  for (int j = 0; j < (1 << kLevels); ++j) {
    s[j] = j < kN ? v[j] : 0.0f;
  }
  if constexpr (kLevels == 3) {
    FusedScatterLevel<16, 8>(s, lane);
    FusedScatterLevel<8, 4>(s, lane);
    FusedScatterLevel<4, 2>(s, lane);
  } else if constexpr (kLevels == 2) {
    FusedScatterLevel<16, 4>(s, lane);
    FusedScatterLevel<8, 2>(s, lane);
    s[0] += XorLane(s[0], 4);
  } else {
    FusedScatterLevel<16, 2>(s, lane);
    s[0] += XorLane(s[0], 8);
    s[0] += XorLane(s[0], 4);
  }
  s[0] += XorLane(s[0], 2);
  s[0] += XorLane(s[0], 1);
  return s[0];
}

/// Two consecutive ints of a Q8 block's codes (get_int_b2/b4).
__device__ __forceinline__ void FusedCodes(const std::int8_t* qs, int i,
                                           int (&v)[2]) {
  __builtin_memcpy(v, qs + 4 * i, sizeof(v));
}

/// HcMixWeights::kC12 rows.
constexpr std::uint32_t kC12Chunk = 2048;
constexpr std::uint32_t kC12Bytes = 49;  // per 32 weights

/// Two BF16 weights of a block with base `base`: `select` picks their code
/// bytes and the exponent codes (a byte each in `n`).
__device__ __forceinline__ std::uint32_t C12Pair(std::uint32_t codes,
                                                 std::uint32_t n,
                                                 std::uint32_t base,
                                                 std::uint32_t select) {
  const std::uint32_t g = __builtin_amdgcn_perm(n, codes, select);
  return (g >> 1 & 0x07ff07ffu) + base * 0x00800080u +
         ((g & 0x00010001u) << 15);
}

/// Two consecutive 128-weight steps of a row in one wave: a lane multiplies
/// weights 4 lane .. 4 lane + 3 of each (SmallGemm's lanes). The nibbles of
/// both steps are one 128-byte line: a lane loads one word of them and takes
/// its own weights' word, lane 16 p + lane / 2's for step p, at the decode.
struct C12Steps {
  std::uint32_t codes[2];
  std::uint32_t nibbles;

  /// Steps `s` (even) and s + 1 of a chunk of `cols` weights.
  __device__ __forceinline__ void Load(const std::uint8_t* chunk,
                                       std::uint32_t cols, unsigned s,
                                       unsigned lane) {
    const auto word = [&](std::uint32_t at) {
      return *reinterpret_cast<const std::uint32_t*>(chunk + at + 4 * lane);
    };
    codes[0] = word(128 * s);
    codes[1] = word(128 * s + 128);
    nibbles = word(cols + 64 * s);
  }
  /// Step s + p; `bases` holds the bases of its four blocks.
  template<int p>
  __device__ __forceinline__ uint2 Decode(std::uint32_t bases, const void* side,
                                          unsigned lane) const {
    const std::uint32_t base = bases >> (lane / 8 * 8) & 0xffu;
    if (base == 0) [[unlikely]] {
      // The block's eight lanes are all here; the first one has the index.
      const std::uint32_t index = __builtin_amdgcn_mov_dpp8(codes[p], 0);
      uint2 v =
          static_cast<const uint2*>(side)[std::size_t{index} * 8 + (lane & 7u)];
      // Wait here, not for every load in flight where the paths join.
      asm volatile("" : "+v"(v.x), "+v"(v.y));
      return v;
    }
    const std::uint32_t near = __builtin_amdgcn_permlane16(
        nibbles, nibbles, p == 0 ? 0x33221100u : 0xbbaa9988u,
        p == 0 ? 0x77665544u : 0xffeeddccu, true, false);
    const std::uint32_t far = __builtin_amdgcn_permlanex16(
        nibbles, nibbles, p == 0 ? 0xbbaa9988u : 0x33221100u,
        p == 0 ? 0xffeeddccu : 0x77665544u, true, false);
    const std::uint32_t word = (lane / 16 == p) ? near : far;
    const std::uint32_t n = word >> (4 * (lane & 1u)) & 0x0f0f0f0fu;
    return make_uint2(C12Pair(codes[p], n, base, 0x05010400u),
                      C12Pair(codes[p], n, base, 0x07030602u));
  }
};

/// Weights 8 lane .. 8 lane + 7 of two such steps, for a decode into LDS:
/// every lane has its own nibbles.
struct C12Eight {
  uint2 codes;
  std::uint32_t nibbles;

  __device__ __forceinline__ void Load(const std::uint8_t* chunk, unsigned s,
                                       unsigned lane) {
    codes = *reinterpret_cast<const uint2*>(chunk + 128 * s + 8 * lane);
    nibbles = *reinterpret_cast<const std::uint32_t*>(chunk + kC12Chunk +
                                                      64 * s + 4 * lane);
  }
  /// `bases0` and `bases1` hold the block bases of steps s and s + 1.
  __device__ __forceinline__ uint4 Decode(std::uint32_t bases0,
                                          std::uint32_t bases1,
                                          const void* side,
                                          unsigned lane) const {
    const std::uint32_t bases = lane < 16 ? bases0 : bases1;
    const std::uint32_t base = bases >> (lane / 4 % 4 * 8) & 0xffu;
    if (base == 0) [[unlikely]] {
      // Four lanes hold a block: the first one's word is its index.
      const std::uint32_t index = __builtin_amdgcn_mov_dpp8(codes.x, 0x924000);
      uint4 v =
          static_cast<const uint4*>(side)[std::size_t{index} * 4 + lane % 4];
      asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
      return v;
    }
    const std::uint32_t lo = nibbles & 0x0f0f0f0fu;
    const std::uint32_t hi = nibbles >> 4 & 0x0f0f0f0fu;
    return make_uint4(C12Pair(codes.x, lo, base, 0x05010400u),
                      C12Pair(codes.x, lo, base, 0x07030602u),
                      C12Pair(codes.y, hi, base, 0x05010400u),
                      C12Pair(codes.y, hi, base, 0x07030602u));
  }
};

/// SmallGemm's products of a step's four weights, in order.
__device__ __forceinline__ float C12Fma(uint2 w, const float4& x, float acc) {
  acc = __builtin_fmaf(__builtin_bit_cast(float, w.x << 16), x.x, acc);
  acc = __builtin_fmaf(__builtin_bit_cast(float, w.x & 0xffff0000u), x.y, acc);
  acc = __builtin_fmaf(__builtin_bit_cast(float, w.y << 16), x.z, acc);
  acc = __builtin_fmaf(__builtin_bit_cast(float, w.y & 0xffff0000u), x.w, acc);
  return Materialize(acc);
}

/// Most tokens whose kC12 down rows take a wave each (FusedDownC12Waves).
constexpr unsigned kC12RowWaves = 4;

/// Steps of a kC12 down tile's stage: its eight rows' decoded weights in LDS.
constexpr unsigned C12StageSteps(unsigned tokens) {
  return tokens <= 8 ? 8 : 4;
}
/// 16-byte words of a kC12 down tile's stages: two of every token's inputs,
/// or its rows' weights.
constexpr unsigned C12StageWords(unsigned tokens) {
  return tokens <= kC12RowWaves ? 2 * tokens * kThreads
                                : C12StageSteps(tokens) * kThreads / 2;
}

/// Down tile `tile` (a row per wave) over kC12 weights: SmallGemm's products
/// and sums, so a row's outputs are the unfused projection's at every width.
/// Wave w streams row w's weights through registers and
/// decodes them into LDS a stage at a time; wave t multiplies all eight rows
/// with tokens t and t + 8, whose inputs it loads as far ahead. The up
/// rows' weights wait until the tile has requested its own: an input read
/// behind them, cached or not, would arrive only after them.
template<int kTokens, std::uint32_t kDim, std::uint32_t kRank>
__device__ __forceinline__ void FusedDownC12(const HcFusedMix& a,
                                             HcFusedState* st, unsigned tile,
                                             uint4* stage,
                                             unsigned combine_rows) {
  constexpr unsigned kChunks = kDim / kC12Chunk;
  constexpr unsigned kSteps = kC12Chunk / 128;  // per chunk
  constexpr std::size_t kChunkBytes = kC12Chunk / 32 * kC12Bytes;
  constexpr unsigned kStage = C12StageSteps(kTokens);
  // The registers hold two stages, one pass of the loop below, of a row's
  // weights and of the inputs. Loads return in order: inputs requested behind
  // weights of a later stage would wait for those.
  constexpr unsigned kHeld = 2 * kStage;
  constexpr unsigned kPasses = kDim / 128 / kHeld;
  static_assert(kSteps % kHeld == 0 && kChunks == 4);
  constexpr unsigned kPerWave = (kTokens + kFusedWaves - 1) / kFusedWaves;
  using Four = float __attribute__((ext_vector_type(4)));
  using Eight = float __attribute__((ext_vector_type(8)));
  static_assert(kFusedWaves == 8);
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid % 32;
  const unsigned wave = tid / 32;
  const auto* rows =
      static_cast<const std::uint8_t*>(a.down) +
      std::size_t{tile * kFusedWaves + wave} * kChunks * kChunkBytes;
  using Words = std::uint32_t __attribute__((ext_vector_type(4)));
  C12Eight raw[kHeld / 2];
  Words bases;  // per chunk; lane s: step s's four
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c)
    bases[c] = reinterpret_cast<const std::uint32_t*>(
        rows + c * kChunkBytes + kC12Chunk * 3 / 2)[lane % kSteps];
  const auto load_weights = [&](unsigned j) {  // steps j, j + 1
    raw[j % kHeld / 2].Load(rows + j / kSteps * kChunkBytes, j % kSteps, lane);
  };
#pragma unroll
  for (unsigned j = 0; j < kHeld; j += 2)
    load_weights(j);
  FusedWait(&st->done[0], combine_rows);
  bool active[kPerWave];
#pragma unroll
  for (unsigned h = 0; h < kPerWave; ++h)
    active[h] = wave + h * kFusedWaves < kTokens;
  Four x[2][kPerWave][kStage];
  const auto load_input = [&](unsigned slot, unsigned first) {
#pragma unroll
    for (unsigned h = 0; h < kPerWave; ++h) {
      if (active[h]) {
        const auto* xn = reinterpret_cast<const Four*>(
            a.xn + std::size_t{wave + h * kFusedWaves} * kDim);
#pragma unroll
        for (unsigned s = 0; s < kStage; ++s)
          x[slot][h][s] = xn[(first + s) * 32 + lane];
      }
    }
  };
  load_input(0, 0);
  load_input(1, kStage);
  if (tid == 0)
    __hip_atomic_fetch_add(&st->loading, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  Eight sum[kPerWave] = {};
#pragma unroll 1
  for (unsigned pass = 0; pass < kPasses; ++pass) {
    const unsigned first = pass * kHeld;
    const std::uint32_t base = bases[first / kSteps];
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
      __syncthreads();
#pragma unroll
      for (unsigned s = 0; s < kStage; s += 2) {
        const unsigned j = p * kStage + s;
        stage[(wave * kStage + s) * 16 + lane] = raw[j / 2].Decode(
            __builtin_amdgcn_readlane(base, (first + j) % kSteps),
            __builtin_amdgcn_readlane(base, (first + j) % kSteps + 1),
            a.down_side, lane);
      }
      __syncthreads();
      if (active[0]) {
#pragma unroll 1
        for (unsigned r = 0; r < kFusedWaves; ++r) {
          const auto* w =
              reinterpret_cast<const uint2*>(stage + r * kStage * 16) + lane;
          float acc[kPerWave];
#pragma unroll
          for (unsigned h = 0; h < kPerWave; ++h)
            acc[h] = sum[h][r];
#pragma unroll
          for (unsigned s = 0; s < kStage; ++s) {
            const uint2 v = w[s * 32];
#pragma unroll
            for (unsigned h = 0; h < kPerWave; ++h) {
              const Four in = x[p][h][s];
              acc[h] = C12Fma(v, make_float4(in.x, in.y, in.z, in.w), acc[h]);
            }
          }
#pragma unroll
          for (unsigned h = 0; h < kPerWave; ++h)
            sum[h][r] = acc[h];
        }
      }
      if (pass + 1 < kPasses) {
        load_input(p, first + kHeld + p * kStage);
#pragma unroll
        for (unsigned s = 0; s < kStage; s += 2)
          load_weights(first + kHeld + p * kStage + s);
      }
    }
  }
#pragma unroll
  for (unsigned h = 0; h < kPerWave; ++h) {
    if (!active[h])
      break;
    float sums[8];
#pragma unroll
    for (unsigned r = 0; r < 8; ++r)
      sums[r] = sum[h][r];
    const float total = FusedScatterSum(sums, lane);
    if (lane % 4 == 0)
      st->down[(wave + h * kFusedWaves) * kRank + tile * kFusedWaves +
               lane / 4] = total;
  }
}

/// FusedDownC12 for one to kC12RowWaves tokens: each wave multiplies its own
/// row from registers, with the same products and sums. The block stages the
/// inputs in LDS. A pass of the loop turns the registers' rings once: unrolled,
/// its code would come from DRAM at every launch, as the weights between two
/// launches evict it.
template<int kTokens, std::uint32_t kDim, std::uint32_t kRank>
__device__ __forceinline__ void FusedDownC12Waves(const HcFusedMix& a,
                                                  HcFusedState* st,
                                                  unsigned tile, uint4* stage,
                                                  unsigned combine_rows) {
  constexpr unsigned kChunks = kDim / kC12Chunk;
  constexpr unsigned kSteps = kC12Chunk / 128;  // per chunk
  constexpr std::size_t kChunkBytes = kC12Chunk / 32 * kC12Bytes;
  constexpr unsigned kHeld = 16;  // steps in registers
  constexpr unsigned kStage = 8;  // steps, a float4 of the input per thread
  constexpr unsigned kStages = kHeld / kStage;
  constexpr unsigned kPasses = kDim / 128 / kHeld;
  static_assert(kStage * 32 == kThreads && kHeld % kSteps == 0);
  using Four = float __attribute__((ext_vector_type(4)));
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid % 32;
  const unsigned row = tile * kFusedWaves + tid / 32;
  const auto* rows = static_cast<const std::uint8_t*>(a.down) +
                     std::size_t{row} * kChunks * kChunkBytes;
  C12Steps raw[kHeld / 2];
  std::uint32_t bases[kHeld / kSteps];  // lane s: step s's four
  const auto load_bases = [&](unsigned c) {
    return reinterpret_cast<const std::uint32_t*>(
        rows + c * kChunkBytes + kC12Chunk * 3 / 2)[lane % kSteps];
  };
  const auto load_weights = [&](unsigned pass, unsigned j) {  // j, j + 1
    raw[j / 2].Load(rows + (pass * kHeld + j) / kSteps * kChunkBytes, kC12Chunk,
                    j % kSteps, lane);
  };
#pragma unroll
  for (unsigned c = 0; c < kHeld / kSteps; ++c)
    bases[c] = load_bases(c);
#pragma unroll
  for (unsigned j = 0; j < kHeld; j += 2)
    load_weights(0, j);
  FusedWait(&st->done[0], combine_rows);
  auto* xs = reinterpret_cast<Four*>(stage);
  const auto* xn = reinterpret_cast<const Four*>(a.xn) + tid;
  // All of the inputs now, while the L2 holds what the combine wrote: behind
  // the weights below, every wave would wait for them.
  Four x[kPasses * kStages][kTokens];
#pragma unroll
  for (unsigned p = 0; p < kPasses * kStages; ++p)
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t)
      x[p][t] = xn[std::size_t{t} * (kDim / 4) + p * kThreads];
  if (tid == 0)
    __hip_atomic_fetch_add(&st->loading, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  float sum[kTokens] = {};
#pragma unroll 1
  for (unsigned pass = 0; pass < kPasses; ++pass) {
    const bool more = pass + 1 < kPasses;
    std::uint32_t next[kHeld / kSteps];
    if (more) {
#pragma unroll
      for (unsigned c = 0; c < kHeld / kSteps; ++c)
        next[c] = load_bases((pass + 1) * (kHeld / kSteps) + c);
    }
#pragma unroll
    for (unsigned p = 0; p < kStages; ++p) {
      // Two halves of LDS: a stage is written while the last one is read.
      Four* at = xs + p % 2 * kThreads * kTokens;
#pragma unroll
      for (int t = 0; t < kTokens; ++t)
        at[t * kThreads + tid] = x[p][t];
      __syncthreads();
#pragma unroll
      for (unsigned s = 0; s < kStage; ++s) {
        const unsigned j = p * kStage + s;
        const std::uint32_t b =
            __builtin_amdgcn_readlane(bases[j / kSteps], j % kSteps);
        const C12Steps& two = raw[j / 2];
        const uint2 w = j % 2 == 0
                            ? two.template Decode<0>(b, a.down_side, lane)
                            : two.template Decode<1>(b, a.down_side, lane);
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const Four v = at[t * kThreads + s * 32 + lane];
          sum[t] = C12Fma(w, make_float4(v.x, v.y, v.z, v.w), sum[t]);
        }
      }
      if (more) {
#pragma unroll
        for (unsigned s = 0; s < kStage; s += 2)
          load_weights(pass + 1, p * kStage + s);
      }
    }
#pragma unroll
    for (unsigned c = 0; c < kHeld / kSteps; ++c)
      bases[c] = next[c];
#pragma unroll
    for (unsigned p = 0; p + kStages < kPasses * kStages; ++p)
#pragma unroll
      for (int t = 0; t < kTokens; ++t)
        x[p][t] = x[p + kStages][t];
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    const float total = WaveSum(sum[t]);
    if (lane == 0)
      st->down[t * kRank + row] = total;
  }
}

/// Loads the kernel's code from here to CodeEnd<kId>() into L2, a line per
/// thread of the last blocks. Other kernels' weights evict it between two
/// launches, and instruction fetches would miss line after line.
template<unsigned kId>
__device__ __forceinline__ void WarmCode() {
  std::uint64_t pc;
  std::int32_t bytes;
  asm volatile(
      "s_getpc_b64 %0\n"
      ".Lgufo_code_begin_%c2:\n"
      "s_mov_b32 %1, .Lgufo_code_end_%c2-.Lgufo_code_begin_%c2"
      : "=&s"(pc), "=s"(bytes)
      : "i"(kId));
  const int at = static_cast<int>(
      ((gridDim.x - 1 - blockIdx.x) * blockDim.x + threadIdx.x) * 128);
  if (at < bytes) {
    const std::uint32_t line =
        *reinterpret_cast<const volatile std::uint32_t*>(pc + at);
    asm volatile("" : : "v"(line));
  }
}

/// The same for the rest of the kernel, by every block about to wait for the
/// down rows: the weights that stream meanwhile evict what WarmCode loaded.
template<unsigned kId>
__device__ __forceinline__ void WarmTail() {
  std::uint64_t pc;
  std::int32_t bytes;
  asm volatile(
      "s_getpc_b64 %0\n"
      ".Lgufo_code_tail_%c2:\n"
      "s_mov_b32 %1, .Lgufo_code_end_%c2-.Lgufo_code_tail_%c2"
      : "=&s"(pc), "=s"(bytes)
      : "i"(kId));
  const int at = static_cast<int>(threadIdx.x * 128);
  if (at < bytes) {
    const std::uint32_t line =
        *reinterpret_cast<const volatile std::uint32_t*>(pc + at);
    asm volatile("" : : "v"(line));
  }
}
/// Marks the end of WarmCode<kId>'s range: any later place in the kernel.
template<unsigned kId>
__device__ __forceinline__ void CodeEnd() {
  asm volatile(".Lgufo_code_end_%c0:" : : "i"(kId));
}

__device__ __forceinline__ const float* FirstSteerScales(const float* scales) {
  return scales;
}

template<int kTokens, std::uint32_t kGeomHidden, std::uint32_t kGeomRank,
         bool kSteer = false, HcMixWeights kWeights = HcMixWeights::kQ8_0,
         typename... Extra>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st, Extra... extra) {
  constexpr bool kPerRowSteer = sizeof...(Extra) != 0;
  MarkStart(a.mark);
  // This launch's geometry (Flash-Next 2560 x rank 320, Qwen4-35B-A3B 2048 x
  // rank 256), shadowing the namespace maxima HcFusedState is sized for.
  constexpr std::uint32_t kFusedHidden = kGeomHidden;
  constexpr std::uint32_t kFusedRank = kGeomRank;
  constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
  constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
  constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
  constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
  constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
  constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
  static_assert(
      kFusedRankBlocks >= 8 && kFusedRankBlocks <= 16 &&
          kFusedDimBlocks % 32 == 0 &&
          kFusedParts <=
              ::gufo::models::qwen4exp::rocm::hc_fused_detail::kFusedParts,
      "geometry fits the fused state and lane mapping");
  __shared__ float shared[32];
  // The steering projection's partials (SteerHeldRow).
  __shared__ float steer_partial[kSteer ? ::gufo::hip::kSteerThreads : 1];
  static_assert(kThreads == ::gufo::hip::kSteerThreads);
  __shared__ unsigned item;
  __shared__ unsigned last;
  constexpr bool kC12 = kWeights == HcMixWeights::kC12;
  __shared__ Q8_1Block lo_s[kC12 ? 1 : kTokens * kFusedRankBlocks];
  // One token's down input, staged by each block that takes a down tile.
  __shared__ Q8_1Block xn_s[kTokens == 1 && !kC12 ? kFusedDimBlocks : 1];
  // kC12: the low rank rows, and a down tile's weights.
  __shared__ float4 lo_f[kC12 ? kTokens * kFusedRank / 4 : 1];
  __shared__ uint4 stage_s[kC12 ? C12StageWords(kTokens) : 1];
  // One per kernel: the labels are the object file's.
  constexpr unsigned kCode = kFusedHidden * 128 + kTokens * 8 +
                             static_cast<unsigned>(kWeights) * 4 +
                             kPerRowSteer * 2 + kSteer;
  WarmCode<kCode>();
  bool xn_ready = false;
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // MoeEpilogueKernel, grid (t, hidden / kThreads), its k <= 16 route: the
  // block_out rows the combine reads.
  constexpr unsigned kMoeChunks = kFusedHidden / kThreads;
  if (a.moe_out != nullptr) {
    for (unsigned e;
         (e = FusedTake(&st->taken[4], &item)) < kTokens * kMoeChunks;) {
      const std::uint32_t t = e / kMoeChunks;
      const std::uint32_t i = (e % kMoeChunks) * kThreads + threadIdx.x;
      const std::uint32_t k = a.moe_k;
      const std::uint32_t dim = kFusedHidden;
      // 10 slots cover both known geometries (8 and 10 routed experts per
      // token); the launch guard rejects anything wider.
      constexpr std::uint32_t kMaxSlots = kFusedMoeSlots;
      const float* rows = a.moe_out + static_cast<std::size_t>(t) * k * dim + i;
      float w[kMaxSlots];
      float v[kMaxSlots];
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        w[s] = s < k ? a.moe_weights[t * k + s] : 0.0f;
        v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
      }
      const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
      const float sh = a.moe_shared[idx];
      const float g =
          a.moe_gate[static_cast<std::size_t>(t) * a.moe_gate_stride];
      float acc = Materialize(0.0f);
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        if (s < k) {
          acc = Materialize(acc + w[s] * v[s]);
        }
      }
      a.moe_block_out[idx] = acc + SigmoidF(g) * sh;
      FusedDone(&st->done[2]);
    }
  }

  // HcCombineKernel, grid (t, s), for rows of up to kHeld * kThreads.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t streams = a.streams;
    const std::uint32_t t = u / kFusedStreams;
    const std::uint32_t s = u % kFusedStreams;
    const float* parts =
        a.inject + (static_cast<std::size_t>(t) * streams + s) * a.inject_parts;
    const std::size_t base =
        (static_cast<std::size_t>(t) * streams + s) * hidden;
    float* dst = a.res + base;
    const float* src = a.block_out + static_cast<std::size_t>(t) * hidden;
    const float* g = a.gamma + static_cast<std::size_t>(s) * hidden;
    // Elements per thread: 8 at hidden 2,048, 10 at 2,560.
    constexpr std::uint32_t kHeld = (kFusedHidden + kThreads - 1) / kThreads;
    const InjectParts inject_sum(parts, a.inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
    float sv[kSteer ? kHeld : 1];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      gv[c] = g[k];
      if constexpr (kSteer)
        sv[c] = a.steer.v[k];
    }
    if (a.moe_out != nullptr)
      FusedWait(&st->done[2], kTokens * kMoeChunks);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      b[c] = src[i < hidden ? i : hidden - 1];
    }
    // Each stream's item reduces the same row in the same order.
    if constexpr (kPerRowSteer) {
      const float steer_coeff = FirstSteerScales(extra...)[t];
      if (steer_coeff != 0.0f) {
        auto term = a.steer;
        term.coefficient = steer_coeff;
        ::gufo::hip::SteerHeldRow(b, sv, term, hidden, steer_partial);
      }
    } else if constexpr (kSteer) {
      ::gufo::hip::SteerHeldRow(b, sv, a.steer, hidden, steer_partial);
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + a.eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        a.xn[base + i] = v;
        if constexpr (kWeights == HcMixWeights::kQ8_0)
          QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // qwen4exp_q8_hc_down_kernel<kTokens>: one row per wave, iterations of loads
  // ahead, the MMVQ products and FMA chain.
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    if constexpr (kC12) {
      if constexpr (kTokens <= static_cast<int>(kC12RowWaves))
        FusedDownC12Waves<kTokens, kFusedDim, kFusedRank>(a, st, tile, stage_s,
                                                          kRows);
      else
        FusedDownC12<kTokens, kFusedDim, kFusedRank>(a, st, tile, stage_s,
                                                     kRows);
      FusedDone(&st->done[1]);
      continue;
    }
    constexpr int kPrefetch = 2;
    const unsigned row = tile * kFusedWaves + wave;
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    const int part = (lane & 3) * 2;
    if constexpr (kTokens == 1) {
      // One token's row loads its weights (up to 32 steps) before the
      // combine is done, ahead of the up rows', and takes its input from
      // LDS: any read, cached or not, waits some 10 us behind the weights.
      constexpr int kSteps = static_cast<int>(kFusedDimBlocks) / 8;
      constexpr int kHeld = kSteps < 32 ? kSteps : 32;
      static_assert(kSteps % 4 == 0);
      const Q8_0Block* weights = down + row * kFusedDimBlocks + lane / 4;
      int v[kHeld][2];
      __half dw[kHeld];
      const auto load = [&](int j) {
        dw[j % kHeld] = weights[8 * j].d;
        FusedCodes(weights[8 * j].qs, part, v[j % kHeld]);
      };
#pragma unroll
      for (int j = 0; j < kHeld; ++j)
        load(j);
      if (threadIdx.x == 0)
        __hip_atomic_fetch_add(&st->loading, 1u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
      FusedWait(&st->done[0], kRows);
      if (!xn_ready) {
        for (unsigned k = threadIdx.x; k < kFusedDimBlocks; k += kThreads)
          xn_s[k] = input[k];
        __syncthreads();
        xn_ready = true;
      }
      float sum = 0.0f;
#pragma unroll
      for (int first = 0; first < kSteps; first += 4) {
        int u[4][2];
        __half dx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const Q8_1Block& x = xn_s[8 * (first + j) + lane / 4];
          dx[j] = __low2half(x.ds);
          FusedCodes(x.qs, part, u[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int h = (first + j) % kHeld;
          int dot =
              __builtin_amdgcn_sudot4(true, v[h][0], true, u[j][0], 0, false);
          dot =
              __builtin_amdgcn_sudot4(true, v[h][1], true, u[j][1], dot, false);
          // What fast-math compiles qwen4exp_q8_hc_down_kernel<1>'s
          // sum + (dw * dx) * dot to, spelled out: one accumulator,
          // fma(dw * dot, dx, sum) in block order.
          const float product =
              __fmul_rn(__half2float(dw[h]), static_cast<float>(dot));
          sum = __fmaf_rn(product, __half2float(dx[j]), sum);
          asm volatile("" : "+v"(sum));
        }
#pragma unroll
        for (int j = first; j < first + 4; ++j) {
          if (j + kHeld < kSteps)
            load(j + kHeld);
        }
      }
      sum = WaveSum(sum);
      if (lane == 0)
        st->down[row] = sum;
      FusedDone(&st->done[1]);
      continue;
    }
    // The first iteration's weights do not depend on the combine: they load
    // while it runs.
    int v[kPrefetch][2];
    __half dw[kPrefetch];
    const auto load_weights = [&](int first) {
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const Q8_0Block& wb = down[row * kFusedDimBlocks + first + 8 * j];
        dw[j] = wb.d;
        FusedCodes(wb.qs, part, v[j]);
      }
    };
    load_weights(lane / 4);
    FusedWait(&st->done[0], kRows);
    float sum[kTokens] = {};
    for (int first = lane / 4; first < static_cast<int>(kFusedDimBlocks);
         first += 8 * kPrefetch) {
      int u[kPrefetch][kTokens][2];
      __half dx[kPrefetch][kTokens];
      if (first != lane / 4)
        load_weights(first);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int kb = first + 8 * j;
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const Q8_1Block& x = input[t * kFusedDimBlocks + kb];
          dx[j][t] = __low2half(x.ds);
          FusedCodes(x.qs, part, u[j][t]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot = __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][t][0], 0,
                                            false);
          dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][t][1], dot,
                                        false);
          const float product =
              __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
          sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      sum[t] = WaveSum(sum[t]);
      if (lane == 0) {
        st->down[t * kFusedRank + row] = sum[t];
      }
    }
    FusedDone(&st->done[1]);
  }

  // SiluScaleQ8Kernel into LDS (and, for the first unit, the F32 and Q8_1
  // rows), then mul_mat_vec_q8 over the unit's 4 x 32 up rows and the
  // unit's HcMixEpilogueKernel<4> wave. A unit loads its weights as soon as
  // it takes the unit: the combine's few reads then queue behind them, but
  // DRAM no longer idles through the MoE epilogue and the combine (one
  // token: 30.6 -> 28.8 us per launch on rotating weights). Its inject
  // weights and norm wait for the combine.
  constexpr int kAhead = kC12 || kTokens <= 4 ? 16 : 8;
  bool lo_ready = false;
  bool took_unit = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    took_unit = true;
    // Four lanes per Q8 block; past eight blocks (rank 320: two more) the
    // first lanes also take the row's remaining blocks.
    const int kb0 = lane / 4;
    const int kqs = (lane % 4) * 2;
    // Rank 320 needs a second Q8 block per lane; rank 256 does not, and the
    // whole second set of loads is dead code there.
    constexpr bool kSecondBlock = kFusedRankBlocks > 8;
    const bool second =
        kSecondBlock && lane < static_cast<int>(kFusedRankBlocks - 8) * 4;
    const int kb1 = second ? kb0 + 8 : kb0;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    // kC12: two steps of four weights per lane and row.
    const std::uint8_t* rows_c12 =
        static_cast<const std::uint8_t*>(a.up) +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks *
            kC12Bytes;
    constexpr int kUpSteps = 2;
    static_assert(!kC12 || kFusedRank == 128 * kUpSteps);
    C12Steps raw[kC12 ? kAhead : 1];
    std::uint32_t bases = 0;  // lane 2 r + p: row r's four of step p
    int v0[kAhead][2], v1[kSecondBlock ? kAhead : 1][2];
    __half w0[kAhead], w1[kSecondBlock ? kAhead : 1];
    const auto load = [&](int r0) {
      if constexpr (kC12) {
        constexpr std::uint32_t kRowBytes = kFusedRankBlocks * kC12Bytes;
#pragma unroll
        for (int r = 0; r < kAhead; ++r)
          raw[r].Load(rows_c12 + (r0 + r) * kRowBytes, kFusedRank, 0, lane);
        bases = *reinterpret_cast<const std::uint32_t*>(
            rows_c12 + (r0 + lane / 2 % kAhead) * kRowBytes +
            kFusedRank * 3 / 2 + 4 * (lane % 2));
        return;
      }
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        const Q8_0Block* wr = rows + (r0 + r) * kFusedRankBlocks;
        FusedCodes(wr[kb0].qs, kqs, v0[r]);
        w0[r] = wr[kb0].d;
        if constexpr (kSecondBlock) {
          FusedCodes(wr[kb1].qs, kqs, v1[r]);
          w1[r] = wr[kb1].d;
        }
      }
    };
    // The down rows' weights are needed first.
    if (kC12 || kTokens == 1)
      FusedWait(&st->loading, kFusedDownTiles);
    load(0);
    FusedWait(&st->done[0], kRows);
    // The epilogue's operands: wave t's norm and inject weights.
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t i = unit * 32 + lane;
    // Past eight tokens a wave takes tokens wave and wave + 8.
    constexpr unsigned kPerWave = (kTokens + kFusedWaves - 1) / kFusedWaves;
    float vt[kPerWave][kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
#pragma unroll
      for (unsigned h = 0; h < kPerWave; ++h) {
        const unsigned tw = wave + h * kFusedWaves;
        if (tw >= kTokens)
          break;
        const float* x = a.xn + static_cast<std::size_t>(tw) * kFusedDim;
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          vt[h][q] = x[static_cast<std::size_t>(q) * hidden + i];
        }
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    // kC12: the weights decode as they arrive, ahead of the down projection.
    uint2 weights[kC12 ? kAhead : 1][kUpSteps];
    if constexpr (kC12) {
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        weights[r][0] = raw[r].template Decode<0>(
            __builtin_amdgcn_readlane(bases, 2 * r), a.up_side, lane);
        weights[r][1] = raw[r].template Decode<1>(
            __builtin_amdgcn_readlane(bases, 2 * r + 1), a.up_side, lane);
      }
    }
    if (!lo_ready) {
      WarmTail<kCode>();
      FusedWait(&st->done[1], kFusedDownTiles);
      // Whole 32-lane groups, which stay within a 320-wide row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
        if constexpr (kC12) {
          reinterpret_cast<float*>(lo_f)[k] = lo;
          if (unit == 0)
            a.lo[k] = lo;
          continue;
        }
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    int u0[kTokens][2], u1[kSecondBlock ? kTokens : 1][2];
    float d10[kTokens], d11[kSecondBlock ? kTokens : 1];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if constexpr (kC12)
        continue;
      const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + kb0];
      FusedCodes(x0.qs, kqs, u0[t]);
      d10[t] = __low2float(x0.ds);
      if constexpr (kSecondBlock) {
        const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + kb1];
        FusedCodes(x1.qs, kqs, u1[t]);
        d11[t] = __low2float(x1.ds);
      }
    }
    if constexpr (kC12) {
      // A token at a time: its low rank row's eight values per lane times
      // sixteen rows, whose sums reduce eight at once.
#pragma unroll 1
      for (int t = 0; t < kTokens; ++t) {
        const float4 x0 = lo_f[t * kFusedRank / 4 + lane];
        const float4 x1 = lo_f[t * kFusedRank / 4 + 32 + lane];
#pragma unroll
        for (int g = 0; g < 16; g += 8) {
          float sum[8];
#pragma unroll
          for (int r = 0; r < 8; ++r)
            sum[r] = C12Fma(weights[g + r][1], x1,
                            C12Fma(weights[g + r][0], x0, 0.0f));
          const float value = FusedScatterSum(sum, lane);
          if (lane % 4 == 0)
            gate_s[t][s][e0 + g + lane / 4] = value;
        }
      }
    }
    const float zero = Materialize(0.0f);
#pragma unroll
    for (int r0 = kC12 ? 16 : 0; r0 < 16; r0 += kAhead) {
      if (r0 != 0) {
        load(r0);
      }
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        float sum[kTokens];
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot =
              __builtin_amdgcn_sudot4(true, v0[r][0], true, u0[t][0], 0, false);
          dot = __builtin_amdgcn_sudot4(true, v0[r][1], true, u0[t][1], dot,
                                        false);
          sum[t] =
              __fmaf_rn(__fmul_rn(__half2float(w0[r]), static_cast<float>(dot)),
                        d10[t], zero);
          if constexpr (kSecondBlock) {
            if (second) {
              dot = __builtin_amdgcn_sudot4(true, v1[r][0], true, u1[t][0], 0,
                                            false);
              dot = __builtin_amdgcn_sudot4(true, v1[r][1], true, u1[t][1], dot,
                                            false);
              sum[t] = __fmaf_rn(
                  __fmul_rn(__half2float(w1[r]), static_cast<float>(dot)),
                  d11[t], sum[t]);
            }
          }
        }
        if constexpr (kTokens == 1) {
          const float value = WaveSum(sum[0]);
          if (lane == 0) {
            gate_s[0][s][e0 + r0 + r] = value;
          }
        } else if constexpr (kTokens <= 8) {
          constexpr int kShift = 5 - FusedScatterLevels(kTokens);
          const float value = FusedScatterSum(sum, lane);
          const int t = lane >> kShift;
          if ((lane & ((1 << kShift) - 1)) == 0 && t < kTokens) {
            gate_s[t][s][e0 + r0 + r] = value;
          }
        } else {
          // Two groups of eight tokens, each the eight-token reduction (a
          // row's sum is the scalar projection's at any width).
          float lo8[8], hi8[8];
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            lo8[t] = sum[t];
            hi8[t] = t + 8 < kTokens ? sum[t + 8] : 0.0f;
          }
          const float v_lo = FusedScatterSum(lo8, lane);
          const float v_hi = FusedScatterSum(hi8, lane);
          const int t = lane >> 2;
          if ((lane & 3) == 0) {
            gate_s[t][s][e0 + r0 + r] = v_lo;
            if (t + 8 < kTokens)
              gate_s[t + 8][s][e0 + r0 + r] = v_hi;
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned h = 0; h < kPerWave; ++h) {
      const std::uint32_t t = wave + h * kFusedWaves;
      if (t >= kTokens)
        break;
      const float (&v)[kFusedStreams] = vt[h];
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            st->dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    // The part's last unit totals its eight waves in order, as the
    // epilogue block's thread per logit does.
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* dots =
            st->dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  // Blocks without a mix unit idle through the SiLU, up products and
  // epilogue, which read nothing from DRAM: once the down tiles are done
  // they warm the cache with the head of the weights the next kernel reads.
  if (!took_unit && a.next_bytes != 0) {
    FusedWait(&st->done[1], kFusedDownTiles);
    constexpr unsigned kChunk = kThreads * 16 * 4;
    const auto* next = static_cast<const uint4*>(a.next);
    unsigned acc = 0;
    for (unsigned chunk;
         (chunk = FusedTake(&st->taken[3], &item)) * kChunk < a.next_bytes;) {
      const std::size_t base = std::size_t{chunk} * (kChunk / 16);
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const std::size_t i = base + j * kThreads + threadIdx.x;
        if (i * 16 < a.next_bytes) {
          const uint4 v = next[i];
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
    }
    asm volatile("" : : "v"(acc));  // keeps the loads
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->loading);
    FusedClear(&st->exited);
    MarkEnd(a.mark);
  }
  CodeEnd<kCode>();
}

template<HcMixWeights kWeights, int kTokens, std::uint32_t kHidden,
         std::uint32_t kRank, bool kSteer>
inline void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                               std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    hipLaunchKernelGGL(
        (HcMixQ8FusedKernel<kTokens, kHidden, kRank, kSteer, kWeights>),
        dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads), 0, stream,
        mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ8Fused<kWeights, kTokens + 1, kHidden, kRank, kSteer>(
        mix, state, n_tokens, stream);
  }
}

template<HcMixWeights kWeights, int kTokens, int kMaxTokens,
         std::uint32_t kHidden, std::uint32_t kRank>
inline void LaunchHcMixQ8FusedMixedSteer(const HcFusedMix& mix,
                                         HcFusedState* state,
                                         const float* steer_scales,
                                         std::uint32_t n_tokens,
                                         hipStream_t stream) {
  if (n_tokens == kTokens) {
    hipLaunchKernelGGL((HcMixQ8FusedKernel<kTokens, kHidden, kRank, true,
                                           kWeights, const float*>),
                       dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads),
                       0, stream, mix, state, steer_scales);
  } else if constexpr (kTokens < kMaxTokens) {
    LaunchHcMixQ8FusedMixedSteer<kWeights, kTokens + 1, kMaxTokens, kHidden,
                                 kRank>(mix, state, steer_scales, n_tokens,
                                        stream);
  }
}

}  // namespace hc_fused_detail

/// Device bytes of HcMixQ8Fused's counters and intermediates. Allocate them
/// zeroed once; every launch leaves its counters zero again, so captured
/// graphs replay it. Launches sharing one state must be stream-ordered.
inline std::size_t HcMixQ8FusedStateBytes() {
  return sizeof(hc_fused_detail::HcFusedState);
}

/// A decode batch's (1..8 tokens) HcCombineQ8_1, down projection, SiLU
/// scale, up projection and HcMixEpilogue in one launch, byte for byte their
/// outputs (the up projection's gate rows are not stored). Only geometry G's
/// four streams of G.hidden at rank G.hc_rank; false, with nothing launched,
/// otherwise.
template<Geometry G>
bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream, const float* steer_scales = nullptr) {
  using namespace hc_fused_detail;
  constexpr std::uint32_t kMixedMaxTokens =
      G.hc_rank <= 256 ? kFusedMaxTokens : 8;
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      mix.hidden != G.hidden || mix.rank != G.hc_rank ||
      mix.streams != kFusedStreams || mix.gamma == nullptr ||
      mix.lo_q8_cols < mix.rank || mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr) ||
      (mix.moe_out != nullptr &&
       (mix.moe_k > kFusedMoeSlots || mix.moe_block_out != mix.block_out))) {
    return false;
  }
  const auto launch = [&]<HcMixWeights kWeights>() {
    auto* fused = static_cast<HcFusedState*>(state);
    if (mix.steer.v != nullptr && steer_scales != nullptr) {
      if (n_tokens < 2 || n_tokens > kMixedMaxTokens)
        return false;
      LaunchHcMixQ8FusedMixedSteer<kWeights, 2, kMixedMaxTokens, G.hidden,
                                   G.hc_rank>(mix, fused, steer_scales,
                                              n_tokens, stream);
    } else if (mix.steer.v != nullptr) {
      LaunchHcMixQ8Fused<kWeights, 1, G.hidden, G.hc_rank, true>(
          mix, fused, n_tokens, stream);
    } else {
      LaunchHcMixQ8Fused<kWeights, 1, G.hidden, G.hc_rank, false>(
          mix, fused, n_tokens, stream);
    }
    return true;
  };
  if (mix.weights == HcMixWeights::kQ8_0)
    return launch.template operator()<HcMixWeights::kQ8_0>();
  if constexpr (HcMixTakesC12(G))
    return launch.template operator()<HcMixWeights::kC12>();
  return false;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_
