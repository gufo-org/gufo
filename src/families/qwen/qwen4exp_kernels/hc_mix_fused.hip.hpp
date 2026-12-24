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
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__GFX12__)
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
  unsigned taken[9];  ///< items taken: combine rows, down tiles, mix units,
                      ///< next-weight chunks, MoE epilogue chunks, TP stage,
                      ///< router GEMM tiles, router TopK tokens, TP reduce
  unsigned done[7];   ///< combine rows, down tiles, MoE epilogue chunks,
                      ///< TP stage/sync, mixed rows written, router GEMM tiles,
                      ///< TP reduce
  unsigned exited;    ///< blocks finished
  unsigned router_exited;       ///< router TopK tokens finished
  unsigned tp_slot;             ///< active TP ring slot (or ~0u on abort)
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

__device__ __forceinline__ float FusedBf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

__device__ inline float FusedBlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = -INFINITY;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = fmaxf(total, shared[w]);
  }
  return total;
}

/// Bit-exact copy of SmallGemmRow<type, tokens, true, 4> for fused router.
/// `kRouterType`: 1 = F32, 2 = BF16, 3 = F16.
template<int kRouterType, unsigned kTokens>
__device__ __forceinline__ void FusedRouterGemmRow(
    const void* w, const float* x, float* out, std::uint32_t m, std::uint32_t k,
    std::uint32_t row, std::uint32_t lane) {
  constexpr std::size_t kElemBytes = kRouterType == 1 ? 4 : 2;
  const auto* wrow = static_cast<const std::uint8_t*>(w) +
                     static_cast<std::size_t>(k) * kElemBytes * row;
  constexpr unsigned kSteps = kTokens <= 2 ? 4 : (kTokens <= 4 ? 2 : 1);
  const std::uint32_t stride = warpSize * 4;
  float acc[kTokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][kTokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kRouterType == 1) {
        const float4 w4 = reinterpret_cast<const float4*>(
            static_cast<const void*>(wrow))[i0 / 4];
        wv[st][0] = w4.x;
        wv[st][1] = w4.y;
        wv[st][2] = w4.z;
        wv[st][3] = w4.w;
      } else {
        const ushort4 h4 = reinterpret_cast<const ushort4*>(
            static_cast<const void*>(wrow))[i0 / 4];
        if constexpr (kRouterType == 2) {
          wv[st][0] = FusedBf16ToF32(h4.x);
          wv[st][1] = FusedBf16ToF32(h4.y);
          wv[st][2] = FusedBf16ToF32(h4.z);
          wv[st][3] = FusedBf16ToF32(h4.w);
        } else {
          wv[st][0] = __half2float(__ushort_as_half(h4.x));
          wv[st][1] = __half2float(__ushort_as_half(h4.y));
          wv[st][2] = __half2float(__ushort_as_half(h4.z));
          wv[st][3] = __half2float(__ushort_as_half(h4.w));
        }
      }
#pragma unroll
      for (unsigned j = 0; j < kTokens; ++j) {
        const float4 x4 = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(j) * k)[i0 / 4];
        xv[st][j][0] = x4.x;
        xv[st][j][1] = x4.y;
        xv[st][j][2] = x4.z;
        xv[st][j][3] = x4.w;
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
#pragma unroll
      for (unsigned j = 0; j < kTokens; ++j) {
        float a = acc[j];
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          a = __builtin_fmaf(wv[st][r], xv[st][j][r], a);
        }
        acc[j] = Materialize(a);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < kTokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

/// Bit-exact copy of RouterTopKToken<512>.
template<unsigned MaxExperts>
__device__ __forceinline__ void FusedRouterTopKToken(
    const float* logits, std::uint32_t stride, std::int32_t* ids,
    float* weights, std::uint32_t n_experts, std::uint32_t k, std::uint32_t t,
    float* probs, float* shared, std::uint32_t* chosen, float* chosen_p) {
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = FusedBlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] = __expf(src[e] - max_logit);
    local_sum += probs[e];
  }
  const float denom = BlockSum(local_sum, shared);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] /= denom;
  }
  __syncthreads();

  if (threadIdx.x >= 32)
    return;
  constexpr unsigned Items = MaxExperts / 32;
  float values[Items];
#pragma unroll
  for (unsigned j = 0; j < Items; ++j) {
    unsigned e = threadIdx.x + j * 32;
    values[j] = e < n_experts ? probs[e] : -1.0f;
  }
  for (unsigned slot = 0; slot < k; ++slot) {
    float best = -1.0f;
    unsigned index = 0xffffffffu;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      unsigned e = threadIdx.x + j * 32;
      if (values[j] > best) {
        best = values[j];
        index = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float other = XorLane(best, offset);
      unsigned oi = XorLane(index, offset);
      if (other > best || (other == best && oi < index)) {
        best = other;
        index = oi;
      }
    }
    if (threadIdx.x == 0) {
      chosen[slot] = index;
      chosen_p[slot] = best;
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      if (threadIdx.x + j * 32 == index)
        values[j] = -1.0f;
    }
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      sum = Materialize(sum + chosen_p[slot]);
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      ids[t * k + slot] = static_cast<std::int32_t>(chosen[slot]);
      weights[t * k + slot] = chosen_p[slot] / sum;
    }
  }
}

/// Bit-exact copy of RouterGroups<tokens> (kRouterDownOffset == 12).
template<unsigned tokens>
__device__ __forceinline__ void FusedRouterGroups(const std::int32_t* ids,
                                                  std::int32_t* groups,
                                                  unsigned masks[2][256]) {
  static_assert(tokens >= 4 && tokens <= 8 && kThreads == 256);
  constexpr std::size_t kDownOffset = 12;
  constexpr unsigned slots = tokens * 8;
  const unsigned a = threadIdx.x;
  masks[0][a] = masks[1][a] = 0;
  const int expert = a < slots ? ids[a] : -1;
  __syncthreads();
  if (expert >= 0)
    atomicOr(&masks[a / 32][expert], 1u << (a % 32));
  __syncthreads();
  const unsigned lo = expert >= 0 ? masks[0][expert] : 0;
  const unsigned hi = expert >= 0 ? masks[1][expert] : 0;
  const bool owner =
      a < slots && (expert < 0 || a + 1 == (lo ? __ffs(lo) : 32 + __ffs(hi)));
  const unsigned members = __ballot(owner);
  __shared__ unsigned totals[2];
  if (a == 0 || a == 32)
    totals[a / 32] = __popc(members);
  if (a < slots) {
    auto* group = groups + a * (tokens + 1);
    group[0] = expert < 0 ? -2 : owner ? expert : -1;
    if (owner && expert >= 0) {
#pragma unroll
      for (unsigned t = 0; t < tokens; ++t)
        group[t + 1] = ((t < 4 ? lo : hi) >> (8 * (t % 4))) & 255u;
    }
  }
  __syncthreads();
  auto* list = groups + slots * (tokens + 1);
  auto* down = groups + slots * kDownOffset;
  if (a == 0)
    list[0] = down[0] = totals[0] + totals[1];
  if (owner) {
    const unsigned rank =
        __popc(members & ((1u << (a % 32)) - 1)) + (a >= 32 ? totals[0] : 0);
    list[rank + 1] = a;
    reinterpret_cast<int4*>(down)[rank + 1] =
        make_int4(expert, static_cast<int>(a), static_cast<int>(lo),
                  static_cast<int>(hi));
  }
}

template<int kTokens, std::uint32_t kGeomHidden, std::uint32_t kGeomRank,
         bool kSteer = false, int kRouterType = 0>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st) {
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
  __shared__ Q8_1Block lo_s[kTokens * kFusedRankBlocks];
  __shared__ union {
    float gate_s[kTokens][kFusedStreams][32];
    float probs[kRouterType != 0 ? 512 : 1];
    unsigned masks[2][kRouterType != 0 ? 256 : 1];
  } stage_s;
  __shared__ std::uint32_t router_chosen[kRouterType != 0 ? 32 : 1];
  __shared__ float router_chosen_p[kRouterType != 0 ? 32 : 1];
  auto& gate_s = stage_s.gate_s;
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // MoeEpilogueKernel, grid (t, hidden / kThreads), its k <= 16 route: the
  // block_out rows the combine reads (8 parallel coalesced blocks).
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

  // Optional TP=2 fused IPC AllReduce over a.tp_data (which aliases
  // block_out). For kTokens == 1, a single block holds the 8 KiB vector in
  // registers across the peer exchange and writes the sum once into L2-cached
  // block_out. For kTokens >= 2, kTokens blocks stage their 8 KiB slices to
  // peer_slots in parallel, the last arriving block syncs flags, and kTokens
  // blocks add local_slots once per token into L2-cached block_out (avoiding
  // 4x uncached reads across the 4 HC streams). Bit-identical to
  // FusedIpcAllReduceSmallKernel.
  if (a.tp_reduce.peer_slots != nullptr) {
    if constexpr (kTokens == 1) {
      for (unsigned tp; (tp = FusedTake(&st->taken[5], &item)) < 1u;) {
        if (a.moe_out != nullptr) {
          FusedWait(&st->done[2], kTokens * kMoeChunks);
        }
        __shared__ std::uint64_t tp_seq;
        __shared__ bool tp_abort;
        constexpr std::uint64_t kTpFailed = ~0ULL;
        if (threadIdx.x == 0) {
          const std::uint64_t cur =
              __hip_atomic_load(a.tp_reduce.local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM);
          if (cur == kTpFailed) {
            tp_abort = true;
            tp_seq = 0;
          } else {
            tp_abort = false;
            const std::uint64_t next = *a.tp_reduce.d_seq + 1ULL;
            *a.tp_reduce.d_seq = next;
            tp_seq = next;
          }
        }
        __syncthreads();
        if (!tp_abort) {
          const std::uint64_t seq = tp_seq;
          const std::size_t slot =
              static_cast<std::size_t>((seq - 1ULL) & a.tp_reduce.slot_mask);
          constexpr std::size_t kVec4 = kFusedHidden / 4;
          constexpr std::size_t kPerThread = (kVec4 + kThreads - 1) / kThreads;
          float4* __restrict__ dst_peer = reinterpret_cast<float4*>(
              a.tp_reduce.peer_slots + slot * a.tp_reduce.slot_floats);
          const float4* __restrict__ src_peer = reinterpret_cast<const float4*>(
              a.tp_reduce.local_slots + slot * a.tp_reduce.slot_floats);
          float4* __restrict__ inout = reinterpret_cast<float4*>(a.tp_data);
          float4 lv[kPerThread];
#pragma unroll
          for (std::size_t c = 0; c < kPerThread; ++c) {
            const std::size_t idx = threadIdx.x + c * kThreads;
            if (idx < kVec4) {
              lv[c] = inout[idx];
              dst_peer[idx] = lv[c];
            }
          }
          __threadfence_system();
          __syncthreads();
          if (threadIdx.x == 0) {
            __hip_atomic_store(a.tp_reduce.peer_flag, seq, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const std::uint64_t start = wall_clock64();
            std::uint32_t polls = 0;
            for (;;) {
              const std::uint64_t got =
                  __hip_atomic_load(a.tp_reduce.local_flag, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM);
              if (got >= seq) {
                if (got == kTpFailed) {
                  tp_abort = true;
                }
                break;
              }
              if (++polls > 256u) {
                __builtin_amdgcn_s_sleep(1);
              }
              if ((polls & 31u) == 0u && a.tp_reduce.wait_ticks != 0 &&
                  wall_clock64() - start > a.tp_reduce.wait_ticks) {
                if (a.tp_reduce.timed_out != nullptr) {
                  __hip_atomic_store(a.tp_reduce.timed_out, 1u,
                                     __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM);
                }
                tp_abort = true;
                break;
              }
            }
          }
          __syncthreads();
          if (!tp_abort) {
#pragma unroll
            for (std::size_t c = 0; c < kPerThread; ++c) {
              const std::size_t idx = threadIdx.x + c * kThreads;
              if (idx < kVec4) {
                const float4 p = src_peer[idx];
                lv[c].x += p.x;
                lv[c].y += p.y;
                lv[c].z += p.z;
                lv[c].w += p.w;
                inout[idx] = lv[c];
              }
            }
          }
        }
        FusedDone(&st->done[3]);
      }
    } else {
      constexpr std::size_t kTokVec4 = kFusedHidden / 4;
      for (unsigned tk; (tk = FusedTake(&st->taken[5], &item)) <
                        static_cast<unsigned>(kTokens);) {
        if (a.moe_out != nullptr) {
          FusedWait(&st->done[2], kTokens * kMoeChunks);
        }
        __shared__ std::uint64_t tp_seq;
        __shared__ bool tp_abort;
        constexpr std::uint64_t kTpFailed = ~0ULL;
        if (threadIdx.x == 0) {
          const std::uint64_t cur =
              __hip_atomic_load(a.tp_reduce.local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM);
          if (cur == kTpFailed) {
            tp_abort = true;
            tp_seq = 0;
          } else {
            tp_abort = false;
            tp_seq = *a.tp_reduce.d_seq + 1ULL;
          }
        }
        __syncthreads();
        const std::uint64_t seq = tp_seq;
        if (!tp_abort) {
          const std::size_t slot =
              static_cast<std::size_t>((seq - 1ULL) & a.tp_reduce.slot_mask);
          float4* __restrict__ dst_peer =
              reinterpret_cast<float4*>(a.tp_reduce.peer_slots +
                                        slot * a.tp_reduce.slot_floats) +
              std::size_t{tk} * kTokVec4;
          const float4* __restrict__ inout =
              reinterpret_cast<const float4*>(a.tp_data) +
              std::size_t{tk} * kTokVec4;
#pragma unroll
          for (std::size_t idx = threadIdx.x; idx < kTokVec4; idx += kThreads) {
            dst_peer[idx] = inout[idx];
          }
          __threadfence_system();
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          const unsigned arrived =
              __hip_atomic_fetch_add(&st->done[3], 1u, __ATOMIC_ACQ_REL,
                                     __HIP_MEMORY_SCOPE_AGENT) +
              1u;
          if (arrived == static_cast<unsigned>(kTokens)) {
            bool ok = !tp_abort;
            if (ok) {
              *a.tp_reduce.d_seq = seq;
              __hip_atomic_store(a.tp_reduce.peer_flag, seq, __ATOMIC_RELEASE,
                                 __HIP_MEMORY_SCOPE_SYSTEM);
              const std::uint64_t start = wall_clock64();
              std::uint32_t polls = 0;
              for (;;) {
                const std::uint64_t got =
                    __hip_atomic_load(a.tp_reduce.local_flag, __ATOMIC_ACQUIRE,
                                      __HIP_MEMORY_SCOPE_SYSTEM);
                if (got >= seq) {
                  if (got == kTpFailed) {
                    ok = false;
                  }
                  break;
                }
                if (++polls > 256u) {
                  __builtin_amdgcn_s_sleep(1);
                }
                if ((polls & 31u) == 0u && a.tp_reduce.wait_ticks != 0 &&
                    wall_clock64() - start > a.tp_reduce.wait_ticks) {
                  if (a.tp_reduce.timed_out != nullptr) {
                    __hip_atomic_store(a.tp_reduce.timed_out, 1u,
                                       __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                  }
                  ok = false;
                  break;
                }
              }
            }
            st->tp_slot =
                ok ? static_cast<unsigned>((seq - 1ULL) & a.tp_reduce.slot_mask)
                   : 0xffffffffu;
            __threadfence();
            __hip_atomic_store(&st->done[3],
                               static_cast<unsigned>(kTokens) + 1u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
          }
        }
      }
      for (unsigned tk; (tk = FusedTake(&st->taken[8], &item)) <
                        static_cast<unsigned>(kTokens);) {
        FusedWait(&st->done[3], static_cast<unsigned>(kTokens) + 1u);
        const unsigned slot = st->tp_slot;
        if (slot != 0xffffffffu) {
          const float4* __restrict__ src_peer =
              reinterpret_cast<const float4*>(a.tp_reduce.local_slots +
                                              static_cast<std::size_t>(slot) *
                                                  a.tp_reduce.slot_floats) +
              std::size_t{tk} * kTokVec4;
          float4* __restrict__ inout =
              reinterpret_cast<float4*>(a.tp_data) + std::size_t{tk} * kTokVec4;
#pragma unroll
          for (std::size_t idx = threadIdx.x; idx < kTokVec4; idx += kThreads) {
            float4 lv = inout[idx];
            const float4 p = src_peer[idx];
            lv.x += p.x;
            lv.y += p.y;
            lv.z += p.z;
            lv.w += p.w;
            inout[idx] = lv;
          }
        }
        FusedDone(&st->done[6]);
      }
    }
  }

  // HcCombineKernel, grid (t, s), for rows of up to kHeld * kThreads.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    if (a.tp_reduce.peer_slots != nullptr) {
      if constexpr (kTokens == 1) {
        FusedWait(&st->done[3], 1u);
      } else {
        FusedWait(&st->done[6], static_cast<unsigned>(kTokens));
      }
    } else if (a.moe_out != nullptr) {
      FusedWait(&st->done[2], kTokens * kMoeChunks);
    }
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
      b[c] = src[k];
      gv[c] = g[k];
      if constexpr (kSteer)
        sv[c] = a.steer.v[k];
    }
    // Each stream's item reduces the same row in the same order.
    if constexpr (kSteer)
      ::gufo::hip::SteerHeldRow(b, sv, a.steer, hidden, steer_partial);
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
        QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // Keep 32 down tiles + 64 up units (96 blocks) with bit-exact sudot4 so
  // kTokens = 2..8 matches kTokens = 1 token-for-token and all 64 up units
  // preload hc.up weights behind the TP P2P wait.
  constexpr bool kSplitDown64 = false;
  constexpr unsigned kDownTiles =
      kSplitDown64 ? (kFusedRank / (kFusedWaves / 2)) : kFusedDownTiles;
  __shared__ float down_part[kSplitDown64 ? (kFusedWaves / 2) : 1][2];

  for (unsigned tile; (tile = FusedTake(&st->taken[1], &item)) < kDownTiles;) {
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    {
      constexpr int kPrefetch = kTokens == 1 ? 4 : 2;
      const int part = (lane & 3) * 2;
      if constexpr (kSplitDown64) {
        const unsigned row = tile * (kFusedWaves / 2) + (wave >> 1);
        const int half = static_cast<int>(wave & 1);
        const int kb_begin = half * 128 + lane / 4;
        const int kb_end = half * 128 + 128;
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
        load_weights(kb_begin);
        FusedWait(&st->done[0], kRows);
        float sum = 0.0f;
        for (int first = kb_begin; first < kb_end; first += 8 * kPrefetch) {
          int u[kPrefetch][2];
          __half dx[kPrefetch];
          if (first != kb_begin)
            load_weights(first);
#pragma unroll
          for (int j = 0; j < kPrefetch; ++j) {
            const Q8_1Block& x = input[first + 8 * j];
            dx[j] = __low2half(x.ds);
            FusedCodes(x.qs, part, u[j]);
          }
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int j = 0; j < kPrefetch; ++j) {
            int dot =
                __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][0], 0, false);
            dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][1], dot,
                                          false);
            const float product =
                __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
            sum = __fmaf_rn(product, __half2float(dx[j]), sum);
            asm volatile("" : "+v"(sum));
          }
        }
        sum = WaveSum(sum);
        if (lane == 0) {
          down_part[wave >> 1][half] = sum;
        }
        __syncthreads();
        if (threadIdx.x < kFusedWaves / 2) {
          st->down[tile * (kFusedWaves / 2) + threadIdx.x] =
              down_part[threadIdx.x][0] + down_part[threadIdx.x][1];
        }
        FusedDone(&st->done[1]);
      } else {
        const unsigned row = tile * kFusedWaves + wave;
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
              int dot = __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][t][0],
                                                0, false);
              dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][t][1],
                                            dot, false);
              if constexpr (kTokens == 1) {
                const float product =
                    __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                sum[t] = __fmaf_rn(product, __half2float(dx[j][t]), sum[t]);
                asm volatile("" : "+v"(sum[t]));
              } else {
                const float product =
                    __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
              }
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
    }
  }

  // SiluScaleQ8Kernel into LDS (and, for the first unit, the F32 and Q8_1
  // rows), then mul_mat_vec_q8 over the unit's 4 x 32 up rows and the
  // unit's HcMixEpilogueKernel<4> wave.
  constexpr int kAhead = kSplitDown64 ? 4 : (kTokens <= 4 ? 16 : 8);
  bool lo_ready = false;
  bool took_unit = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    took_unit = true;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    // Four lanes per Q8 block; past eight blocks (rank 320: two more) the
    // first lanes also take the row's remaining blocks.
    constexpr bool kSecondBlock = kFusedRankBlocks > 8;
    const int kb0 = lane / 4;
    const int kqs = (lane % 4) * 2;
    const bool second =
        kSecondBlock && lane < static_cast<int>(kFusedRankBlocks - 8) * 4;
    const int kb1 = second ? kb0 + 8 : kb0;
    int v0[kAhead][2], v1[kSecondBlock ? kAhead : 1][2];
    __half w0[kAhead], w1[kSecondBlock ? kAhead : 1];
    const auto load_sudot = [&](int r0) {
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
    load_sudot(0);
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
    if (!lo_ready) {
      FusedWait(&st->done[1], kDownTiles);
      // Whole 32-lane groups, which stay within a 320-wide row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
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
    {
      int u0[kTokens][2], u1[kSecondBlock ? kTokens : 1][2];
      float d10[kTokens], d11[kSecondBlock ? kTokens : 1];
#pragma unroll
      for (int t = 0; t < kTokens; ++t) {
        const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + kb0];
        FusedCodes(x0.qs, kqs, u0[t]);
        d10[t] = __low2float(x0.ds);
        if constexpr (kSecondBlock) {
          const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + kb1];
          FusedCodes(x1.qs, kqs, u1[t]);
          d11[t] = __low2float(x1.ds);
        }
      }
      const float zero = Materialize(0.0f);
#pragma unroll
      for (int r0 = 0; r0 < 16; r0 += kAhead) {
        if (r0 != 0) {
          load_sudot(r0);
        }
#pragma unroll
        for (int r = 0; r < kAhead; ++r) {
          float sum[kTokens];
#pragma unroll
          for (int t = 0; t < kTokens; ++t) {
            int dot = __builtin_amdgcn_sudot4(true, v0[r][0], true, u0[t][0], 0,
                                              false);
            dot = __builtin_amdgcn_sudot4(true, v0[r][1], true, u0[t][1], dot,
                                          false);
            sum[t] = __fmaf_rn(
                __fmul_rn(__half2float(w0[r]), static_cast<float>(dot)), d10[t],
                zero);
            if constexpr (kSecondBlock) {
              if (second) {
                dot = __builtin_amdgcn_sudot4(true, v1[r][0], true, u1[t][0], 0,
                                              false);
                dot = __builtin_amdgcn_sudot4(true, v1[r][1], true, u1[t][1],
                                              dot, false);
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
    if constexpr (kRouterType != 0) {
      FusedDone(&st->done[4]);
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
    FusedWait(&st->done[1], kDownTiles);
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
  if constexpr (kRouterType != 0) {
    // Wait for every mix unit to publish a.mixed before starting the router.
    // Every block has already exited the taken[2] loop, so all kFusedUnits
    // items are owned by running blocks or already finished (deadlock-free).
    FusedWait(&st->done[4], kFusedUnits);
    constexpr std::uint32_t kRouterRows = kTokens == 1 ? 4 : kFusedWaves;
    const std::uint32_t gemm_blocks =
        (a.router.m + kRouterRows - 1) / kRouterRows;
    for (unsigned rt; (rt = FusedTake(&st->taken[6], &item)) < gemm_blocks;) {
      if (wave < kRouterRows) {
        const std::uint32_t row = rt * kRouterRows + wave;
        if (row < a.router.m) {
          FusedRouterGemmRow<kRouterType, static_cast<unsigned>(kTokens)>(
              a.router.w, a.mixed, a.router.logits, a.router.m, a.hidden, row,
              static_cast<std::uint32_t>(lane));
        }
      }
      if (a.router.counts != nullptr && rt == 0) {
        for (std::uint32_t e = threadIdx.x; e < a.router.n_experts;
             e += blockDim.x) {
          a.router.counts[e] = 0;
        }
      }
      FusedDone(&st->done[5]);
    }
    for (unsigned tok; (tok = FusedTake(&st->taken[7], &item)) <
                       static_cast<unsigned>(kTokens);) {
      FusedWait(&st->done[5], gemm_blocks);
      FusedRouterTopKToken<512>(a.router.logits, a.router.m, a.router.ids,
                                a.router.weights, a.router.n_experts,
                                a.router.top_k, tok, stage_s.probs, shared,
                                router_chosen, router_chosen_p);
      __syncthreads();
      if (a.router.counts != nullptr && threadIdx.x < a.router.top_k) {
        atomicAdd(a.router.counts + router_chosen[threadIdx.x], 1u);
      }
      if constexpr (kTokens >= 4 && kTokens <= 8) {
        if (a.router.groups != nullptr) {
          __threadfence();
          __syncthreads();
          if (threadIdx.x == 0) {
            last =
                __hip_atomic_fetch_add(&st->router_exited, 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) ==
                static_cast<unsigned>(kTokens) - 1u;
          }
          __syncthreads();
          if (last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            FusedRouterGroups<static_cast<unsigned>(kTokens)>(
                a.router.ids, a.router.groups, stage_s.masks);
          }
        }
      }
    }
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
    FusedClear(&st->router_exited);
    FusedClear(&st->exited);
  }
}

template<int kTokens, std::uint32_t kHidden, std::uint32_t kRank,
         bool kSteer = false, int kRouterType = 0>
inline void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                               std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    hipLaunchKernelGGL(
        (HcMixQ8FusedKernel<kTokens, kHidden, kRank, kSteer, kRouterType>),
        dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads), 0, stream,
        mix, state);
  } else if constexpr (kTokens < (kRouterType != 0
                                      ? 8
                                      : static_cast<int>(kFusedMaxTokens))) {
    LaunchHcMixQ8Fused<kTokens + 1, kHidden, kRank, kSteer, kRouterType>(
        mix, state, n_tokens, stream);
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
                  hipStream_t stream) {
  using namespace hc_fused_detail;
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      mix.hidden != G.hidden || mix.rank != G.hc_rank ||
      mix.streams != kFusedStreams || mix.gamma == nullptr ||
      mix.lo_q8_cols < mix.rank || mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr) ||
      (mix.moe_out != nullptr &&
       (mix.moe_k > kFusedMoeSlots || mix.moe_block_out != mix.block_out)) ||
      (mix.tp_reduce.peer_slots != nullptr &&
       (mix.tp_data != mix.block_out || mix.hidden % 4 != 0 ||
        (reinterpret_cast<std::uintptr_t>(mix.tp_data) & 15U) != 0 ||
        std::size_t{n_tokens} * mix.hidden > mix.tp_reduce.slot_floats ||
        mix.tp_reduce.local_slots == nullptr ||
        mix.tp_reduce.peer_flag == nullptr ||
        mix.tp_reduce.local_flag == nullptr ||
        mix.tp_reduce.d_seq == nullptr))) {
    return false;
  }
  if (mix.router.w != nullptr) {
    const bool router_aligned =
        ((reinterpret_cast<std::uintptr_t>(mix.router.w) |
          reinterpret_cast<std::uintptr_t>(mix.mixed)) %
         16) == 0;
    const bool router_ok =
        mix.steer.v == nullptr && n_tokens <= 8 && router_aligned &&
        (mix.hidden % (32 * 4 * 4) == 0) && mix.router.type >= 1 &&
        mix.router.type <= 3 && mix.router.logits != nullptr &&
        mix.router.ids != nullptr && mix.router.weights != nullptr &&
        mix.router.n_experts > 0 && mix.router.n_experts <= 512 &&
        mix.router.n_experts <= mix.router.m && mix.router.top_k > 0 &&
        mix.router.top_k <= 32 &&
        (mix.router.groups == nullptr ||
         (n_tokens >= 4 && n_tokens <= 8 && mix.router.top_k == 8 &&
          mix.router.n_experts == 256));
    if (!router_ok) {
      return false;
    }
    if (mix.router.type == 3) {
      LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank, false, 3>(
          mix, static_cast<HcFusedState*>(state), n_tokens, stream);
    } else if (mix.router.type == 2) {
      LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank, false, 2>(
          mix, static_cast<HcFusedState*>(state), n_tokens, stream);
    } else {
      LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank, false, 1>(
          mix, static_cast<HcFusedState*>(state), n_tokens, stream);
    }
    return true;
  }
  if (mix.steer.v != nullptr)
    LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank, true>(
        mix, static_cast<HcFusedState*>(state), n_tokens, stream);
  else
    LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank>(
        mix, static_cast<HcFusedState*>(state), n_tokens, stream);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_
