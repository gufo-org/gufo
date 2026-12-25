#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_

// Device helpers and kernels that more than one of the qwen4exp kernel units
// (kernels*.hip.cpp) launch. Private to those units: everything is in an
// anonymous namespace, so each unit compiles its own copy, as when they were
// one file.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <hipcub/block/block_radix_sort.hpp>
#include <stdexcept>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr unsigned kThreads = 256;

// The projection shapes of the known geometries (config.hpp), for the tuned
// launch orders below; every other shape takes the generic tiles. All
// known models share 4 hyper-connection streams, 16 GDN key heads of 128,
// 2 KV heads and 256-wide attention heads.
template<typename Pred>
constexpr bool AnyKnownGeometry(Pred pred) noexcept {
  for (const Geometry& g : kKnownGeometries) {
    if (pred(g))
      return true;
  }
  return false;
}

constexpr std::size_t SsmValueRows(const Geometry& g) noexcept {
  return std::size_t{g.ssm_v_heads} * 128;
}

/// [hc_dim, rank]: the HC up projection.
constexpr bool IsHcUpShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    return m == 4 * std::size_t{g.hidden} && k == g.hc_rank;
  });
}

/// [hidden, value_dim]: the GDN output projection (and, at the same shape,
/// the attention output projection).
constexpr bool IsSsmOutShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry(
      [&](const Geometry& g) { return m == g.hidden && k == SsmValueRows(g); });
}

/// [hidden, value_dim / 2]: a TP2 rank's GDN output projection, over half of
/// the value heads.
constexpr bool IsTpSsmOutShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    return m == g.hidden && 2 * k == SsmValueRows(g);
  });
}

/// [q|k|v|z or q|gate|k|v, hidden]: the GDN and attention input projections.
constexpr bool IsInputProjectionShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    const std::size_t qkvz = 2 * 2048 + 2 * SsmValueRows(g);
    const std::size_t attn_qkv = (2 * std::size_t{g.heads} + 4) * 256;
    return k == g.hidden && (m == qkvz || m == attn_qkv);
  });
}

static_assert(IsHcUpShape(10240, 320) && IsHcUpShape(8192, 256));

static_assert(IsSsmOutShape(2560, 6144) && IsSsmOutShape(2048, 4096));
static_assert(IsTpSsmOutShape(2560, 3072));

static_assert(IsInputProjectionShape(16384, 2560) &&
              IsInputProjectionShape(13312, 2560) &&
              IsInputProjectionShape(12288, 2048) &&
              IsInputProjectionShape(9216, 2048));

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

__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Reads element i of a Q8_0 / F32 / BF16 / F16 row.
__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
  }
  return 0.0f;
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
  }
  return 0;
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
template<bool kOrdered = false>
__device__ float BlockSum(float v, float* shared) {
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
    total += shared[w];
    if constexpr (kOrdered)
      total = Materialize(total);
  }
  return total;
}

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

/// Four halves already loaded as one 8-byte word.
__device__ __forceinline__ float4 Unpack4(uint2 raw) {
  const float2 lo = __half22float2(__builtin_bit_cast(__half2, raw.x));
  const float2 hi = __half22float2(__builtin_bit_cast(__half2, raw.y));
  return float4{lo.x, lo.y, hi.x, hi.y};
}

__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;

constexpr std::size_t kQ8ActTileBytes = 576;

constexpr std::size_t kQ8ActScaleOffset = 512;

__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

/// One token per block keeps independent rows in flight. The FP32 mixed
/// row, optional F16/Q8 projection inputs and inject partials share one
/// read of the four residual streams. Grid: (inject parts, tokens).
template<bool kMix = true>
__global__ void HcMixEpilogueF16Kernel(const __half* xn, const float* gate,
                                       const float* inject_w, float* mixed,
                                       __half* mixed_half, void* mixed_q8,
                                       float* inject, std::uint32_t hidden,
                                       std::size_t half_stride = 0,
                                       std::size_t xn_pad = 0) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t part = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (part * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const bool live = i < hidden;
  float4 wq[kStreams][kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[o][s] = live && inject_w != nullptr
                     ? *reinterpret_cast<const float4*>(
                           inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                           (static_cast<std::size_t>(s) * hidden) + i)
                     : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = (static_cast<std::size_t>(t) * hc_dim) +
                            (static_cast<std::size_t>(s) * hidden) + i;
    v[s] = live ? Load4(xn + idx + t * xn_pad) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && live) {
      const float4 g = *reinterpret_cast<const float4*>(gate + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (kMix && live) {
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    if (mixed_half != nullptr) {
      __half* out =
          mixed_half + (static_cast<std::size_t>(t) * half_stride) + i;
      *reinterpret_cast<__half2*>(out) = __floats2half2_rn(acc.x, acc.y);
      *reinterpret_cast<__half2*>(out + 2) = __floats2half2_rn(acc.z, acc.w);
    }
  }
  if (kMix && mixed_q8 != nullptr) {
    // Eight lanes hold one 32-wide block (every lane joins the reduction).
    float max_abs = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                          fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (live) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.w * id))));
      const std::size_t kb = i / 32;
      const std::uint32_t pos = i % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(mixed_q8, hidden / 32, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    // HcInjectPart's order, pinned: one product, then FMAs in stream and
    // component order. A plain `dot +=` chain is contracted and reassociated
    // differently per instantiation under fast-math, so a short prefill
    // pass (this epilogue) and a wide one (the combine's fused partials)
    // gave the same token different inject logits in the last bit.
    float dot = __fmul_rn(wq[o][0].x, v[0].x);
    dot = __fmaf_rn(wq[o][0].y, v[0].y, dot);
    dot = __fmaf_rn(wq[o][0].z, v[0].z, dot);
    dot = __fmaf_rn(wq[o][0].w, v[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[o][s].x, v[s].x, dot);
      dot = __fmaf_rn(wq[o][s].y, v[s].y, dot);
      dot = __fmaf_rn(wq[o][s].z, v[s].z, dot);
      dot = __fmaf_rn(wq[o][s].w, v[s].w, dot);
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }

  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total = __fadd_rn(total, partial[threadIdx.x][w]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           part] = total;
  }
}

/// One weight row of SmallGemmKernel on the calling wave.
template<WeightType type, unsigned tokens, bool kWhole, unsigned kWideSteps = 0>
__device__ __forceinline__ void SmallGemmRow(const void* w, const float* x,
                                             float* out, std::uint32_t m,
                                             std::uint32_t k, std::uint32_t row,
                                             std::uint32_t lane) {
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  // A lane's steps are loaded kSteps at a time so their reads overlap (one
  // step at a time leaves a decode-sized projection latency-bound); the
  // steps still accumulate one after another, in order.
  // kWideSteps: more steps in flight for wide decode projections (the
  // products and their order are the same at any step count).
  constexpr unsigned kSteps = kWideSteps != 0         ? kWideSteps
                              : kWhole || tokens <= 2 ? 4
                                                      : 2;
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kWhole) {
        // Rows of whole passes (k a multiple of stride * kSteps): every step
        // is in range, so the four elements arrive as one load: 16 bytes for
        // F32, 8 bytes for F16/BF16 (widened exactly, as RowElement does).
        if constexpr (type == WeightType::kF32) {
          const float4 w4 = reinterpret_cast<const float4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          wv[st][0] = w4.x;
          wv[st][1] = w4.y;
          wv[st][2] = w4.z;
          wv[st][3] = w4.w;
        } else {
          static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
          const ushort4 h4 = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          if constexpr (type == WeightType::kBF16) {
            wv[st][0] = Bf16ToF32(h4.x);
            wv[st][1] = Bf16ToF32(h4.y);
            wv[st][2] = Bf16ToF32(h4.z);
            wv[st][3] = Bf16ToF32(h4.w);
          } else {
            wv[st][0] = __half2float(__ushort_as_half(h4.x));
            wv[st][1] = __half2float(__ushort_as_half(h4.y));
            wv[st][2] = __half2float(__ushort_as_half(h4.z));
            wv[st][3] = __half2float(__ushort_as_half(h4.w));
          }
        }
#pragma unroll
        for (unsigned j = 0; j < tokens; ++j) {
          const float4 x4 = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(j) * k)[i0 / 4];
          xv[st][j][0] = x4.x;
          xv[st][j][1] = x4.y;
          xv[st][j][2] = x4.z;
          xv[st][j][3] = x4.w;
        }
        continue;
      }
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        wv[st][r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          xv[st][j][r] = i0 + r < k ? xr[r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if (!kWhole && i0 >= k) {
        break;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        if constexpr (kWhole) {
          // The bounds-checked path compiles acc + dot to one FMA chain
          // from acc in element order; spelled out so it cannot reassociate.
          float a = acc[j];
#pragma unroll
          for (unsigned r = 0; r < 4; ++r) {
            a = __builtin_fmaf(wv[st][r], xv[st][j][r], a);
          }
          acc[j] = Materialize(a);
          continue;
        }
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          dot += wv[st][r] * xv[st][j][r];
        }
        acc[j] = Materialize(acc[j] + dot);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

/// SsmConvKernel with one thread per (channel, kTokensPerThread tokens) for
/// the 4-tap kernel: the taps stay in one float4 and the window slides in
/// registers, so a token costs one load and one store instead of eight
/// loads. Lanes run along channels, so every access is a contiguous row.
constexpr std::uint32_t kSsmConvTaps = 4;

/// The four-tap convolution of one channel, SiLU applied, in one pinned
/// F32 order. Every route uses it: a prefill pass of eight rows or fewer
/// (SsmConv4Kernel<true, ...>), a wider one (SsmConv4Kernel<false, ...>) and
/// the fused projection over its LDS tile, so a token's convolution does not
/// depend on the pass width.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

// YaRN frequency. The product is kept opaque so every rope site rounds the
// angle identically: fast-math may otherwise reassociate position * freq *
// multiplier differently per kernel and break cross-site byte identity.
__device__ __forceinline__ float YarnFrequency(float freq, std::uint32_t pair,
                                               const YarnRope& yarn) {
  float scaled = freq * YarnPairMultiplier(yarn, pair);
  asm volatile("" : "+v"(scaled));
  return scaled;
}

// YaRN attention factor on cos and sin, opaque for the same reason: the
// sites rotate with different expressions (explicit FMA or fast-math
// contraction), which must all see the same rounded scaled values.
__device__ __forceinline__ void YarnScale(float& sine, float& cosine,
                                          const YarnRope& yarn) {
  sine *= yarn.mscale;
  cosine *= yarn.mscale;
  asm volatile("" : "+v"(sine), "+v"(cosine));
}

// F16 WMMA fragments (wave32): sixteen halves per lane on gfx11, eight per
// lane on gfx12; eight F32 accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8h = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;

using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

#if defined(__GFX12__)
using WmmaHalfFrag = v8h;

__device__ __forceinline__ v8f Wmma(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#else
using WmmaHalfFrag = v16h;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
#if defined(__GFX12__)
  asm volatile("s_wait_dscnt 0" ::: "memory");
#else
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/families/qwen/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};

static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};

static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};

static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

/// block_q6_K: 128 low-nibble bytes, 64 high-bit bytes, 16 int8 scales of 16
/// elements each, then d (F16). K block b of a superblock (half n = b / 4,
/// quarter q = b % 4) takes element l (0-31) from nibble q / 2 of
/// ql[64 n + 32 (q % 2) + l] and bits 2q of qh[32 n + l], with scale
/// 8 n + 2 q + l / 16; the value is d * scale * (code - 32).
constexpr std::size_t kQ6KBlockBytes = 210;

/// The 16 codes (0-63, one per byte) of elements 16 `part` + 0..15 of K
/// block `b` of a Q6_K superblock.
__device__ __forceinline__ void Q6KCodes(const std::uint8_t* sb, int b,
                                         int part, std::uint32_t (&codes)[4]) {
  const int n = b / 4;
  const int q = b % 4;
  std::uint32_t ql[4];
  std::uint32_t qh[4];
  __builtin_memcpy(ql, sb + 64 * n + 32 * (q % 2) + 16 * part, 16);
  __builtin_memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
  const unsigned lo_shift = 4U * static_cast<unsigned>(q / 2);
  const unsigned hi_shift = 2U * static_cast<unsigned>(q);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    codes[i] = ((ql[i] >> lo_shift) & 0x0F0F0F0FU) |
               (((qh[i] >> hi_shift) & 0x03030303U) << 4U);
  }
}

/// d * scale of 16-element group `g` (0-15) of a Q6_K superblock.
__device__ __forceinline__ float Q6KScale(const std::uint8_t* sb, int g) {
  const auto sc = static_cast<std::int8_t>(sb[192 + g]);
  std::uint16_t d;
  __builtin_memcpy(&d, sb + 208, 2);
  return __half2float(__ushort_as_half(d)) * static_cast<float>(sc);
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

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).

/// Rows of the 128-row tile that starts at row `first` of its bucket.
__device__ __forceinline__ int RoutedTileRows(int bucket_rows, int first) {
  return min(128, bucket_rows - first);
}

/// Where the paired gate/up projection leaves column `col` of row `t` of the
/// tile at row `first` when it writes no slots: the compact rows of the down
/// projection's own tile, as 64-column panels [m / 64][rows][64]. One block
/// writes, and one K64 stage reads, whole panels.
__device__ __forceinline__ std::size_t RoutedPanelAt(int bucket_begin,
                                                     int bucket_rows, int first,
                                                     int t, int col,
                                                     std::size_t m) {
  return static_cast<std::size_t>(bucket_begin + first) * m +
         static_cast<std::size_t>(
             col / 64 * RoutedTileRows(bucket_rows, first) + t) *
             64 +
         col % 64;
}

constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// Lane i receives lane i ^ 16's value (XorLane(v, 16)). Every lane is active,
/// so fetching inactive lanes changes nothing, but it tells the compiler that
/// the old value is never read: no register copy precedes the swap.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(0, static_cast<int>(v), 0x76543210,
                                   0xfedcba98, /*fi=*/true, /*bc=*/false));
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

// Compressed BF16 projections (DeviceTensor::c12; layout in kernels.hpp).
/// Two weights of a group of eight (C12Decode8): code bytes p and p + 1 of
/// `mword` (seven mantissa bits, then the sign) beside bytes p and p + 1 of
/// `ebytes` (one exponent byte per weight), as (exponent << 8) | code in
/// each half.
__device__ __forceinline__ std::uint32_t C12Gather(std::uint32_t mword,
                                                   std::uint32_t ebytes,
                                                   unsigned p) {
  return __builtin_amdgcn_perm(
      ebytes, mword, ((5 + p) << 24) | ((p + 1) << 16) | ((4 + p) << 8) | p);
}

/// Eight decoded weights: code words m0 and m1 (weights 0-3 and 4-7) and
/// their exponent nibbles `n` (byte i: weight i low, weight i + 4 high) of a
/// block with base `h`. F16 (HalfProjection's rounding) unless kBf16.
template<bool kBf16 = false>
__device__ __forceinline__ uint4 C12Decode8(std::uint32_t m0, std::uint32_t m1,
                                            std::uint32_t n, std::uint32_t h) {
  if constexpr (!kBf16) {
    // Each weight's sign and mantissa with exponent field code + 1 (always
    // normal), times the block's scale 2^(h - 113): the product is the BF16
    // value exactly, so the one F16 multiply rounds it as __float2half_rn
    // does (exactly when normal, to nearest-even when subnormal, to
    // infinity past the F16 range). Every kept base has that scale an F16
    // (EncodeC12): normal from h = 99, subnormal below.
    static_assert(kC12MinBase >= 89 && kC12MaxBase <= 128);
    const std::uint32_t sc = h >= 99u ? (h - 98u) << 10 : 1u << (h - 89u);
    const std::uint32_t sc2 = sc | (sc << 16);
    const std::uint32_t e_lo = (n & 0x0f0f0f0fu) + 0x01010101u;
    const std::uint32_t e_hi = ((n >> 4) & 0x0f0f0f0fu) + 0x01010101u;
    const auto pair = [&](std::uint32_t mword, std::uint32_t e, unsigned p) {
      // (exponent << 10) | (mantissa << 3) | (sign << 2) per half: neither
      // half reaches its top bit. Adding 0x8000 - 4 per set sign bit moves
      // it to bit 15 without a carry.
      const std::uint32_t g = C12Gather(mword, e, p);
      const std::uint32_t y = (g << 2) + ((g & 0x00010001u) * 0x7ffcu);
      return __builtin_bit_cast(std::uint32_t,
                                __hmul2(__builtin_bit_cast(__half2, y),
                                        __builtin_bit_cast(__half2, sc2)));
    };
    return make_uint4(pair(m0, e_lo, 0), pair(m0, e_lo, 2), pair(m1, e_hi, 0),
                      pair(m1, e_hi, 2));
  }
  // BF16 bits: sign, base + code, mantissa.
  const std::uint32_t hh = (h << 7) | (h << 23);
  const std::uint32_t c_lo = n & 0x0f0f0f0fu;
  const std::uint32_t c_hi = (n >> 4) & 0x0f0f0f0fu;
  const auto pair = [&](std::uint32_t mword, std::uint32_t c, unsigned p) {
    const std::uint32_t g = C12Gather(mword, c, p);
    return ((g >> 1) & 0x07ff07ffu) + hh + ((g & 0x00010001u) << 15);
  };
  return make_uint4(pair(m0, c_lo, 0), pair(m0, c_lo, 2), pair(m1, c_hi, 0),
                    pair(m1, c_hi, 2));
}

/// Row t of a batch launch: its session's position and local row index.
/// Single-session launches (kRows false) keep their own arguments.
template<bool kRows>
__device__ __forceinline__ std::uint32_t BatchPosition(
    AttentionBatchTable table, const std::uint32_t* start_pos,
    std::uint32_t t) {
  if constexpr (kRows) {
    const AttentionBatchRow row = table.rows[t];
    return *row.start_pos + row.local;
  } else {
    return *start_pos + t;
  }
}

/// One workgroup per row. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
template<std::uint32_t kBlock, std::uint32_t kWords>
__device__ __forceinline__ void CompactSelection(const std::uint32_t* mask,
                                                 std::uint32_t mask_words,
                                                 std::uint32_t n_complete,
                                                 std::uint32_t* lists,
                                                 std::uint32_t* counts,
                                                 std::uint32_t capacity) {
  constexpr std::uint32_t kChunk = kBlock * kWords;
  constexpr std::uint32_t kWaves = kBlock / 32;
  __shared__ std::uint32_t wave_total[kWaves];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  // The position comes from the device, the row size from the host: blocks
  // past mask_words have no mask bits and are not selected.
  const std::uint32_t n_words = min((n_complete + 31) / 32, mask_words);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    std::uint32_t total = 0;
    if constexpr (kWords == 1) {
      // The narrow selector uses up to 32 waves. Scan their counts in
      // parallel rather than accumulating 32 dependent LDS reads.
      std::uint32_t prefix = lane < kWaves ? wave_total[lane] : 0;
#pragma unroll
      for (std::uint32_t off = 1; off < kWaves; off <<= 1) {
        const auto v = __shfl_up(prefix, off);
        prefix += lane >= off ? v : 0u;
      }
      const auto prev = __shfl(prefix, (wave + 31) % 32);
      base = wave == 0 ? 0 : prev;
      total = __shfl(prefix, kWaves - 1);
    } else {
      for (std::uint32_t w = 0; w < wave; ++w)
        base += wave_total[w];
      for (std::uint32_t w = 0; w < kWaves; ++w)
        total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

// F16 WMMA fragments, shared by the selection and attention kernels.
#if defined(__GFX12__)
__device__ __forceinline__ WmmaHalfFrag LoadFrag(const __half* p) {
  union {
    v8h f;
    uint4 u;
  } cvt;
  const unsigned half_id = (threadIdx.x & 31U) >> 4U;
  cvt.u = *reinterpret_cast<const uint4*>(p + half_id * 8U);
  return cvt.f;
}
#else
__device__ __forceinline__ WmmaHalfFrag LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}
#endif

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_
