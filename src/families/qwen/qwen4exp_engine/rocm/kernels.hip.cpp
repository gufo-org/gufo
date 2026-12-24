#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

#include <gufo/ext/experimental/steering_device.hpp>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: the hyper-connection mixers, embeddings, norms, elementwise
// activations and Q8 activation layouts. They follow the layouts and operator
// formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

__global__ void EmbedKernel(const void* table, WeightType type,
                            const std::int32_t* tokens, float* res,
                            std::uint32_t hidden, std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const auto* row = static_cast<const std::uint8_t*>(table) +
                    RowBytes(type, hidden) * tokens[t];
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = RowElement(row, type, i);
    for (std::uint32_t s = 0; s < streams; ++s) {
      res[(static_cast<std::size_t>(t) * streams + s) * hidden + i] = v;
    }
  }
}

__global__ void RmsNormKernel(const float* x, const float* gamma, float* out,
                              std::uint32_t group_dim, std::uint32_t groups,
                              float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    ss += src[i] * src[i];
  }
  // Keep the cross-wave sum in source order across HIP compiler versions.
  ss = BlockSum<true>(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
  // A grouped norm shares one gamma row across the groups of a token.
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    dst[i] = src[i] * scale * (g != nullptr ? g[i] : 1.0f);
  }
}

/// RmsNormKernel for rows of exactly kPer * kThreads elements: every load,
/// gamma included, is issued before the sum and the scaling pass reuses the
/// registers. Each thread keeps its elements and its fma chain in the same
/// order, so the sums and the outputs are bit for bit those of the loop.
template<unsigned kPer>
__device__ __forceinline__ void RmsNormCachedRow(const float* src,
                                                 const float* g, float* dst,
                                                 std::uint32_t group_dim,
                                                 float eps) {
  __shared__ float shared[32];
  float v[kPer];
  float gv[kPer];
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    v[j] = src[threadIdx.x + j * kThreads];
  }
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    gv[j] = g != nullptr ? g[threadIdx.x + j * kThreads] : 1.0f;
  }
  float ss = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    ss = Materialize(__builtin_fmaf(v[j], v[j], ss));
  }
  ss = BlockSum<true>(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    dst[threadIdx.x + j * kThreads] = Materialize(v[j] * scale) * gv[j];
  }
}

template<unsigned kPer>
__global__ void RmsNormCachedKernel(const float* x, const float* gamma,
                                    float* out, std::uint32_t group_dim,
                                    std::uint32_t groups, float eps) {
  const std::size_t row = blockIdx.x;
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  RmsNormCachedRow<kPer>(x + row * group_dim, g, out + row * group_dim,
                         group_dim, eps);
}

__global__ void MtpHiddenNormKernel(const float* base, const float* alt,
                                    const std::int32_t* index,
                                    const float* gamma, float* dst, float eps) {
  constexpr auto dim = kMtpHiddenNormDim;
  static_assert(dim % kThreads == 0);
  const std::size_t row = blockIdx.x;
  const auto start = *index;
  const float* src = start < 0 ? alt : base + (start + row) * dim;
  RmsNormCachedRow<dim / kThreads>(src, gamma, dst + row * dim, dim, eps);
}

/// grid (hidden chunks of kThreads, tokens): the stream loop stays inside
/// the thread. With `inject_w` every block also contributes its slice of the
/// inject dot products, written as partial sums [t][stream][chunk] that
/// HcCombine totals (a fixed-order reduction, so the result is stable).
/// `kStreams` fixes the stream count (0: the `streams` argument, up to 8) so
/// the stream loops unroll: every read is issued up front, the inject
/// weights before the `mixed` store, and the sums still run stream by
/// stream in order.
template<std::uint32_t kStreams>
__global__ void HcMixEpilogueKernel(const float* xn, const float* gate,
                                    const float* inject_w, float* mixed,
                                    float* inject, std::uint32_t hidden,
                                    std::uint32_t streams, void* mixed_q8) {
  constexpr std::uint32_t kMaxStreams = 8;
  constexpr std::uint32_t kSlots = kStreams != 0 ? kStreams : kMaxStreams;
  if constexpr (kStreams != 0) {
    streams = kStreams;
  }
  // Chunks vary fastest: consecutive blocks read one token's rows.
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(streams) * hidden;
  const float* x = xn + static_cast<std::size_t>(t) * hc_dim;
  const float* g = gate + static_cast<std::size_t>(t) * hc_dim;
  const bool live = i < hidden;
  float v[kSlots];
  float gv[kSlots];
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = live && s < streams ? x[idx] : 0.0f;
    gv[s] = live && s < streams ? g[idx] : 0.0f;
  }
  float wv[kSlots][kSlots];
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      wv[o][s] =
          inject_w != nullptr && live && o < streams && s < streams
              ? inject_w[o * hc_dim + static_cast<std::size_t>(s) * hidden + i]
              : 0.0f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    if (live && s < streams) {
      acc = Materialize(acc + v[s] * SigmoidF(gv[s]));
    }
  }
  if (live) {
    const float out = acc / static_cast<float>(streams);
    mixed[static_cast<std::size_t>(t) * hidden + i] = out;
    // hidden % 32 == 0, so whole 32-lane groups take this branch together.
    if (mixed_q8 != nullptr) {
      QuantizeQ8_1Lane(out, mixed_q8, static_cast<std::size_t>(t) * hidden + i);
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  // All inject dots reduce through one shared pass: wave sums first, then
  // one thread per logit totals the waves.
  __shared__ float partial[kMaxStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
    if (o >= streams) {
      break;
    }
    float dot = 0.0f;
    if (live) {
#pragma unroll
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        if (s < streams) {
          dot = Materialize(dot + wv[o][s] * v[s]);
        }
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < streams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
  }
}

template<typename XnT>
__global__ void HcMixEpilogueVec4Kernel(const XnT* xn, const float* gate,
                                        const float* inject_w, float* mixed,
                                        float* inject, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * hc_dim;
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      const float4 g = *reinterpret_cast<const float4*>(
          gate + static_cast<std::size_t>(t) * hc_dim + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
  }
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    const float* w = inject_w + static_cast<std::size_t>(o) * hc_dim;
    float dot = 0.0F;
    if (i < hidden) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(s) * hidden + i);
        dot += q.x * v[s].x;
        dot += q.y * v[s].y;
        dot += q.z * v[s].z;
        dot += q.w * v[s].w;
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
  }
}

/// HcCombineKernel's tiled-Q8 store of element i of stream s: a wave holds
/// one 32-wide block of the row, quantized for the next mixer's W8A8 down
/// projection, K = streams * hidden.
__device__ __forceinline__ void QuantizeQ8TiledLane(
    float v, void* xn_q8, std::uint32_t t, std::uint32_t s, std::uint32_t i,
    std::uint32_t hidden, std::uint32_t streams) {
  float max_abs = fabsf(v);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(v * id));
  const std::size_t num_blocks =
      (static_cast<std::size_t>(streams) * hidden) / 32;
  const std::size_t kb = (static_cast<std::size_t>(s) * hidden + i) / 32;
  const std::size_t lane = threadIdx.x & 31u;
  std::int8_t* tile = Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
  const std::size_t tl = t % kQ8ActTileTokens;
  tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
  if (lane == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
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

/// grid (tokens, streams): one block owns one residual stream, so the
/// grouped norm of the next mixer reduces over exactly its own elements.
/// `XnT` is float for the reference route and __half for the F16 mixer
/// input route; a non-null `xn_q8` also receives the norm quantized into
/// the tiled Q8 layout (hidden % 32 == 0) for the W8A8 down projection.
/// With kSteer, the block output row is steered by `steer` (the write's
/// direction, coefficient and mode) as it is read; every stream block of a
/// token reduces the same row in the same order, so all four see one row.
template<typename XnT, bool kSteer = false>
__global__ void HcCombineKernel(float* res, const float* block_out,
                                const float* inject, std::uint32_t inject_parts,
                                const float* gamma, XnT* xn, void* xn_q8,
                                std::uint32_t hidden, std::uint32_t streams,
                                float eps, void* xn_q8_1,
                                hip::SteeringTerm steer = {}) {
  __shared__ float shared[32];
  // The steering projection's partials (SteerRowScale).
  __shared__ float steer_partial[kSteer ? hip::kSteerThreads : 1];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const float* parts =
      inject + (static_cast<std::size_t>(t) * streams + s) * inject_parts;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const float* g = gamma + static_cast<std::size_t>(s) * hidden;
  // A row of up to kHeld elements per thread stays in registers between the
  // two passes, every read issued up front (a strided loop of loads behind
  // stores to `res` would wait out each one): the inject partials first, as
  // the update needs their sum before any row element, then the row at
  // clamped indices (a load under `i < hidden` is a branch of its own, and
  // the compiler waits for it there). Lanes past `hidden` never use theirs.
  // Same arithmetic, same order.
  constexpr std::uint32_t kHeld = 10;
  if (hidden != 0 && hidden <= kHeld * blockDim.x) {
    const InjectParts inject_sum(parts, inject_parts);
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
      gv[c] = gamma != nullptr ? g[k] : 0.0f;
      if constexpr (kSteer)
        sv[c] = steer.v[k];
    }
    if constexpr (kSteer)
      hip::SteerHeldRow(b, sv, steer, hidden, steer_partial);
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
    if (gamma == nullptr) {
      return;
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        xn[base + i] = static_cast<XnT>(v);
        if (xn_q8_1 != nullptr) {
          QuantizeQ8_1Lane(v, xn_q8_1, base + i);
        }
        if (xn_q8 != nullptr) {
          QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
        }
      }
    }
    return;
  }
  const float w = 2.0f * SigmoidF(InjectParts(parts, inject_parts).Sum() /
                                  static_cast<float>(streams));
  float steer_scale = 0.0f;
  if constexpr (kSteer)
    steer_scale = hip::SteerRowScale([&](std::uint32_t i) { return src[i]; },
                                     steer, hidden, steer_partial);
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float b = src[i];
    if constexpr (kSteer)
      b = hip::SteerElement(b, steer_scale, steer, i);
    const float v = dst[i] + b * w;
    dst[i] = v;
    ss += v * v;
  }
  if (gamma == nullptr) {
    return;
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] * scale * g[i];
    xn[base + i] = static_cast<XnT>(v);
    if (xn_q8_1 != nullptr) {
      // The small-batch mixer down projection's input, as mmq would
      // quantize xn (float rows only; hidden % 32 == 0).
      QuantizeQ8_1Lane(v, xn_q8_1, base + i);
    }
    if (xn_q8 != nullptr) {
      QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
    }
  }
}

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden, std::uint32_t tx = threadIdx.x,
    bool store = true) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + tx) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] = live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (store && tx < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[tx][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + tx) * parts + part] =
        total;
  }
}

/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
/// Residual rows of a wide prefill pass: F32, or BF16 bits (Loom's
/// layout; rounded to nearest even on store) between the pass's combines.
__device__ __forceinline__ float4 LoadRes4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 LoadRes4(const std::uint16_t* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u)};
}
__device__ __forceinline__ void StoreRes4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ std::uint32_t Bf16Bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void StoreRes4(std::uint16_t* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Bits(v.x) | (Bf16Bits(v.y) << 16),
                                       Bf16Bits(v.z) | (Bf16Bits(v.w) << 16)};
}

/// The steering scale of block output row `src` for thread `tx` of a
/// kThreads part of a block (SteerRowScale: SteerKernel's order, through the
/// part's kThreads floats `partial`). `width` 0 (a part past the last token)
/// adds nothing. Every part of the block must call it: it holds block
/// barriers.
__device__ __forceinline__ float SteerScale4(const float* src,
                                             const hip::SteeringTerm& steer,
                                             std::uint32_t width,
                                             std::uint32_t tx, float* partial) {
  static_assert(kThreads == hip::kSteerThreads);
  return hip::SteerRowScale([src](std::uint32_t i) { return src[i]; }, steer,
                            width, partial, tx);
}
__device__ __forceinline__ float4 Steer4(float4 b, float scale,
                                         const hip::SteeringTerm& steer,
                                         std::uint32_t i) {
  const float4 v = *reinterpret_cast<const float4*>(steer.v + i);
  return float4{fmaf(scale, v.x, b.x), fmaf(scale, v.y, b.y),
                fmaf(scale, v.z, b.z), fmaf(scale, v.w, b.w)};
}
/// Stores row `src` steered in place once every lane of the block has read
/// it (a block barrier: every part must call it).
__device__ __forceinline__ void StoreSteered4(float* src, float scale,
                                              const hip::SteeringTerm& steer,
                                              std::uint32_t width,
                                              std::uint32_t tx) {
  __syncthreads();
  for (std::uint32_t i = tx * 4; i < width; i += kThreads * 4) {
    auto* p = reinterpret_cast<float4*>(src + i);
    *p = Steer4(*p, scale, steer, i);
  }
}

/// With kSteer, the block output row is steered by `steer` as it is read. A
/// deferring combine also stores the steered row back over the block output
/// once every lane has read it: the combine that settles the update (the
/// prior of HcCombineMoeF16Kernel, HcApplyDeferredKernel) rereads it.
template<typename XnT, bool kDefer = false, bool kInject = false,
         std::uint32_t kMaxChunks = 4 * kMaxKnownHidden / 4 / kThreads,
         typename ResT = float, std::uint32_t kHalves = 1, bool kSteer = false,
         typename ResOutT = ResT>
__global__ void HcCombineVec4Kernel(
    ResT* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    std::uint32_t n_tokens = ~0U, hip::SteeringTerm steer = {},
    std::size_t xn_pad = 0, ResOutT* res_out = nullptr,
    const float* peer_block_out = nullptr) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part, as in
  // HcCombineMoeF16Kernel: the parts share the gamma and inject reads.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2
      s_xn_parts[kHalves][kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  auto& s_xn = s_xn_parts[half];
  __shared__ float steer_parts[kSteer ? kHalves * kThreads : 1];
  float* const steer_partial = steer_parts + (kSteer ? half * kThreads : 0);
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::size_t limit = tok_live ? hc_dim : 0;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
  if constexpr (kDefer) {
    if (tok_live && tx < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + tx] = w[tx];
    }
  }
  ResT* dst_in = res + static_cast<std::size_t>(t) * hc_dim;
  ResOutT* dst_out = nullptr;
  if constexpr (std::is_same_v<ResT, ResOutT>) {
    dst_out = (res_out != nullptr ? res_out : res) +
              static_cast<std::size_t>(t) * hc_dim;
  } else {
    dst_out = res_out + static_cast<std::size_t>(t) * hc_dim;
  }
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const float* peer_src =
      peer_block_out != nullptr
          ? peer_block_out + static_cast<std::size_t>(t) * hidden
          : nullptr;
  float steer_scale = 0.0F;
  if constexpr (kSteer)
    steer_scale =
        SteerScale4(src, steer, tok_live ? hidden : 0, tx, steer_partial);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + tx) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = LoadRes4(dst_in + e);
      float4 b = *reinterpret_cast<const float4*>(src + i);
      if (peer_src != nullptr) {
        const float4 p = *reinterpret_cast<const float4*>(peer_src + i);
        b = float4{b.x + p.x, b.y + p.y, b.z + p.z, b.w + p.w};
      }
      if constexpr (kSteer)
        b = Steer4(b, steer_scale, steer, i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      if constexpr (!kDefer) {
        StoreRes4(dst_out + e, v[c]);
      }
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if constexpr (kSteer && kDefer)
    StoreSteered4(const_cast<float*>(src), steer_scale, steer,
                  tok_live ? hidden : 0, tx);
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + tx) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out = xn + (static_cast<std::size_t>(t) * (hc_dim + xn_pad)) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    // Eight lanes hold one 32-wide block: absmax over them, then each lane
    // stores its four codes as one word.
    float max_abs =
        fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (e < limit) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.w * id))));
      const std::size_t kb = e / 32;
      const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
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
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    for (std::uint32_t c = 0; c < parts; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
          const __half2 lo = s_xn[e / 2];
          const __half2 hi = s_xn[e / 2 + 1];
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden, tx,
                   tok_live);
    }
  }
}

/// HcCombineVec4Kernel<__half> with the MoE epilogue fused in: the block
/// output row is formed in registers from the routed experts' F16 rows,
/// their weights and the gated shared expert (MoeEpilogueVec4Kernel), so the
/// block output never round-trips memory. Threads own hidden lanes (up to
/// three float4 each) across the four streams.
///
/// With kSteer, the block output (the MoE write) is steered by `steer`: the
/// block builds the whole row first, reduces its projection, then applies
/// the update. A prior (deferred mixer) row is read already steered.
template<bool kNormalize, bool kPrior = false, bool kInject = false,
         std::uint32_t kMaxChunks = (kMaxKnownHidden / 4 + kThreads - 1) /
                                    kThreads,
         typename ResIn = float, typename ResOut = float,
         std::uint32_t kHalves = 1, bool kSteer = false>
__global__ void HcCombineMoeF16Kernel(
    ResOut* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out, const ResIn* res_src,
    std::uint32_t n_tokens, hip::SteeringTerm steer = {},
    std::size_t xn_pad = 0, std::size_t expert_stride = 0) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part: the parts read the
  // same gamma and inject weights at the same time, so all but the first
  // read hit the CU's caches. Each part runs the one-token code.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::uint32_t limit = tok_live ? hidden : 0;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  ResOut* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const ResIn* src_res = res_src + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows =
      expert_out + static_cast<std::size_t>(t) * used * expert_stride;
  // A steered row is built whole (the same arithmetic as below) before the
  // residual pass, which reads it from these registers. Its projection reads
  // the row back from shared memory in SteerKernel's order (SteerRowScale).
  float4 steered[kSteer ? kMaxChunks : 1];
  if constexpr (kSteer) {
    __shared__ float4 steer_rows[kHalves][kMaxChunks * kThreads];
    __shared__ float steer_parts[kHalves][kThreads];
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 b{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
#pragma unroll 8
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e = Load4(rows + k * expert_stride + i);
          b.x = __fmaf_rn(wk, e.x, b.x);
          b.y = __fmaf_rn(wk, e.y, b.y);
          b.z = __fmaf_rn(wk, e.z, b.z);
          b.w = __fmaf_rn(wk, e.w, b.w);
        }
        const float4 sh = *reinterpret_cast<const float4*>(
            shared_out + static_cast<std::size_t>(t) * hidden + i);
        b.x += g * sh.x;
        b.y += g * sh.y;
        b.z += g * sh.z;
        b.w += g * sh.w;
      }
      steered[c] = b;
      if (steer.ablate)
        steer_rows[half][c * kThreads + tx] = b;
    }
    float scale = steer.coefficient;
    if (steer.ablate) {
      __syncthreads();
      const float* row = reinterpret_cast<const float*>(steer_rows[half]);
      scale = hip::SteerRowScale([row](std::uint32_t i) { return row[i]; },
                                 steer, limit, steer_parts[half], tx);
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      if (i < limit)
        steered[c] = Steer4(steered[c], scale, steer, i);
    }
  }
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < limit)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    // The residual rows load before the expert sum: none depends on it.
    float4 r_in[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      r_in[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit)
        r_in[s] =
            LoadRes4(src_res + (static_cast<std::size_t>(s) * hidden) + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kSteer) {
      b = steered[c];
    } else if (i < limit) {
      // Unrolled so the expert rows' loads issue together; the FMAs keep
      // their order.
#pragma unroll 8
      for (std::uint32_t k = 0; k < used; ++k) {
        const float wk = weights[t * used + k];
        const float4 e = Load4(rows + k * expert_stride + i);
        b.x = __fmaf_rn(wk, e.x, b.x);
        b.y = __fmaf_rn(wk, e.y, b.y);
        b.z = __fmaf_rn(wk, e.z, b.z);
        b.w = __fmaf_rn(wk, e.w, b.w);
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r = r_in[s];
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // Retain the previous combine's F32 rounding boundary without
          // storing and reloading the intermediate residual.
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        StoreRes4(dst + e, v[s][c]);
        {
          // One square-accumulation order for every instantiation. The
          // deferred path must stay bit-identical to the separate-store
          // path, and fast-math reorders a plain `ss += x*x + ...`
          // differently per template instantiation (gfx1151 stream 3), so
          // the two would start from sums differing in the last F32 bits
          // and disagree in the Q8 block scales. The pinned order is the
          // compiled order of the separate-store build this defers.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 part[kInject ? kStreams : 1] = {};
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out =
            xn + (static_cast<std::size_t>(t) * (hc_dim + xn_pad)) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < limit) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
    if constexpr (kInject) {
      if (c < parts) {
        HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden,
                     tx, tok_live);
      }
    }
  }
}

__global__ void SiluScaleKernel(float* x, float scale, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] = SiluF(x[i] * scale);
  }
}

/// SiluScaleKernel over rows of `k` that also quantizes its output for the
/// next projection into Q8_1 rows of `k_padded` (k % 32 == 0, so 32-lane
/// groups are whole and stay within a row).
__global__ void SiluScaleQ8Kernel(float* x, float scale, std::size_t count,
                                  std::uint32_t k, std::uint32_t k_padded,
                                  void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = SiluF(x[i] * scale);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, (i / k) * k_padded + i % k);
}

/// out = silu(gate) * up as F16, four elements per thread.
__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 __half* __restrict__ out, std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 4;
  if (i + 4 > count) {
    for (std::size_t j = i; j < count; ++j) {
      out[j] = __float2half(SiluF(gate[j]) * up[j]);
    }
    return;
  }
  const float4 g = *reinterpret_cast<const float4*>(gate + i);
  const float4 u = *reinterpret_cast<const float4*>(up + i);
  const __half2 lo = __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
  const __half2 hi = __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
  *reinterpret_cast<__half2*>(out + i) = lo;
  *reinterpret_cast<__half2*>(out + i + 2) = hi;
}

/// up = silu(gate) * up over F16 rows (the separate routed Q8_0 gate and
/// up projections), in F32, rounded once to F16.
__global__ void SwigluHalfInPlaceKernel(const __half* __restrict__ gate,
                                        __half* __restrict__ up,
                                        std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 2;
  if (i + 2 > count) {
    if (i < count) {
      up[i] = __float2half(SiluF(__half2float(gate[i])) * __half2float(up[i]));
    }
    return;
  }
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(gate + i));
  const float2 u = __half22float2(*reinterpret_cast<const __half2*>(up + i));
  *reinterpret_cast<__half2*>(up + i) =
      __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
}

/// silu(gate) * up over rows of `k` elements, written only as the W8A8
/// tiled Q8 layout: four elements per lane, eight lanes per K block.
__global__ void SwigluQ8Kernel(const float* gate, const float* up, void* out_q8,
                               std::size_t n_rows, std::size_t k) {
  const std::size_t chunk =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t chunks_per_row = k / 4;
  const std::size_t row = chunk / chunks_per_row;
  const std::size_t i = (chunk % chunks_per_row) * 4;
  // Rows past the batch still join the wave reduction below.
  const bool live = row < n_rows;
  float4 v{0.0F, 0.0F, 0.0F, 0.0F};
  if (live) {
    const std::size_t idx = (row * k) + i;
    const float4 g = *reinterpret_cast<const float4*>(gate + idx);
    const float4 u = *reinterpret_cast<const float4*>(up + idx);
    v = float4{SiluF(g.x) * u.x, SiluF(g.y) * u.y, SiluF(g.z) * u.z,
               SiluF(g.w) * u.w};
  }
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  if (!live) {
    return;
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tl = row % kQ8ActTileTokens;
  const std::uint32_t pos = static_cast<std::uint32_t>(i % 32);
  std::int8_t* tile = Q8ActTile(out_q8, k / 32, row / kQ8ActTileTokens, i / 32);
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (pos == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    gate[i] = SiluF(gate[i]) * up[i];
  }
}

__global__ void SigmoidMulKernel(float* x, const float* g, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] *= SigmoidF(g[i]);
  }
}

/// SigmoidMulKernel that also writes x's unpadded Q8_1 rows (count % 32 == 0).
__global__ void SigmoidMulQ8Kernel(float* x, const float* g, std::size_t count,
                                   void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = x[i] * SigmoidF(g[i]);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, i);
}

template<typename T>
__global__ void NarrowKernel(const float* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(x[i]);
  }
}

/// Four columns per thread, one row per grid row (cols and stride multiples
/// of 4); each value rounds as NarrowKernel's does.
__global__ void NarrowRowsKernel(const float* x, __half* out,
                                 std::uint32_t cols, std::size_t stride,
                                 std::uint32_t row0) {
  const std::uint32_t c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= cols) {
    return;
  }
  const std::size_t row = row0 + blockIdx.y;
  const float4 v = *reinterpret_cast<const float4*>(x + row * cols + c);
  __half* dst = out + row * stride + c;
  *reinterpret_cast<__half2*>(dst) = __halves2half2(__half(v.x), __half(v.y));
  *reinterpret_cast<__half2*>(dst + 2) =
      __halves2half2(__half(v.z), __half(v.w));
}

__global__ void ExpandQ8_0Kernel(const std::uint8_t* q8, float* out,
                                 std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    const std::uint8_t* blk = q8 + (i / 32) * 34;
    const __half d = *reinterpret_cast<const __half*>(blk);
    const auto q = static_cast<const std::int8_t*>(
        static_cast<const void*>(blk + 2))[i % 32];
    out[i] = __half2float(d) * static_cast<float>(q);
  }
}

// YarnRope travels to the kernels by value as a plain 20-byte argument.
// Every rope kernel is instantiated with and without YaRN (`kYarn`) and the
// launcher picks one on the host: a runtime branch in the default kernel let
// fast-math contract its rotation differently, so the default instantiation
// keeps the original code and only the YaRN one carries the extra work.
static_assert(std::is_trivially_copyable_v<YarnRope> && sizeof(YarnRope) == 20);

/// Four elements per lane, eight lanes per 32-wide K block, four blocks per
/// wave: per-block absmax scale, four codes stored as one word straight
/// into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledVec4Kernel(const float* __restrict__ x,
                                          void* __restrict__ y,
                                          std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) >> 3u;
  const std::uint32_t lane8 = threadIdx.x & 7u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float4 v = *reinterpret_cast<const float4*>(x + (tok * k) + (blk * 32) +
                                                    (lane8 * 4));
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::uint32_t pos = lane8 * 4;  // 0, 4, ..., 28
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// One wave per (token, 32-wide K block): per-block absmax scale, codes
/// written straight into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledKernel(const float* __restrict__ x,
                                      void* __restrict__ y, std::size_t batch,
                                      std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(val * id));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

}  // namespace

namespace {

__global__ __launch_bounds__(256) void PrefetchRangesKernel(
    PrefetchRanges ranges, unsigned* sink) {
  // Eight loads per thread in flight: a few blocks then stream at the rate
  // DRAM has left, and leave the compute units to the pass's own kernels.
  constexpr int kLoads = 8;
  const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
  unsigned acc = 0;
  for (int r = 0; r < ranges.count; ++r) {
    const auto* p = static_cast<const uint4*>(ranges.data[r]);
    const std::size_t n = ranges.bytes[r] / sizeof(uint4);
    std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    for (; i + (kLoads - 1) * stride < n; i += kLoads * stride) {
      uint4 v[kLoads];
#pragma unroll
      for (int k = 0; k < kLoads; ++k)
        v[k] = p[i + k * stride];
#pragma unroll
      for (int k = 0; k < kLoads; ++k)
        acc ^= v[k].x ^ v[k].w;
    }
    for (; i < n; i += stride) {
      const uint4 v = p[i];
      acc ^= v.x ^ v.w;
    }
  }
  // Keeps the loads; never true in practice, and sink is null.
  if (acc == 0x9e3779b9u && sink != nullptr)
    *sink = acc;
}

}  // namespace

void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream) {
  if (ranges.count == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(PrefetchRangesKernel, dim3(blocks), dim3(256), 0, stream,
                     ranges, nullptr);
}

void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(EmbedKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     table, type, tokens, res, hidden, streams);
}

void MtpHiddenNorm(const float* base, const float* alt, const std::int32_t* row,
                   const float* gamma, float* dst, std::uint32_t n_tokens,
                   float eps, hipStream_t stream) {
  hipLaunchKernelGGL(MtpHiddenNormKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, base, alt, row, gamma, dst, eps);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream) {
  // Every (row, group) pair is one block; the kernel recovers the group
  // from the block index to pick its gamma slice.
  const std::uint32_t group_dim = dim / groups;
  // Hidden (2560) and HC (10240) rows: every load in flight before the sum.
  if (group_dim == 10 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<10>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  if (group_dim == 40 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<40>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_rows * groups), dim3(kThreads), 0,
                     stream, x, gamma, out, group_dim, groups, eps);
}

std::uint32_t HcInjectParts(std::uint32_t hidden) {
  return Blocks(hidden);
}

std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return Blocks((hidden + 3) / 4);
}

void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8) {
  if (hidden % 32 != 0) {
    mixed_q8 = nullptr;
  }
  if (streams == 4) {
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(Blocks(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(Blocks(hidden), n_tokens),
                     dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams, mixed_q8);
}

void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream) {
  if (streams != 4 || hidden % 4 != 0) {
    HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                  stream);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>,
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
}

void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t half_stride,
                          std::size_t xn_pad) {
  half_stride = half_stride != 0 ? half_stride : hidden;
  if (hidden % 32 == 0) {
    hipLaunchKernelGGL(
        (HcMixEpilogueF16Kernel<>), dim3(HcInjectPartsVec4(hidden), n_tokens),
        dim3(kThreads), 0, stream, xn, gate, inject_w, mixed, mixed_half,
        mixed_q8, inject, hidden, half_stride, xn_pad);
    return;
  }
  if (xn_pad != 0)
    throw std::logic_error("padded norm rows need whole 32-wide blocks");
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<__half>,
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
  if (mixed_half != nullptr) {
    NarrowActivationRows(mixed, mixed_half, n_tokens, hidden, half_stride,
                         stream);
  }
  if (mixed_q8 != nullptr) {
    QuantizeQ8Tiled(mixed, mixed_q8, n_tokens, hidden, stream);
  }
}

void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode, const hip::SteeringTerm& steer) {
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && n_tokens >= 16 && streams == 4 && hidden % 128 == 0 &&
      hidden <= kMaxKnownHidden) {
    if (steer.v != nullptr) {
      constexpr std::uint32_t kMaxChunks = 4 * kMaxKnownHidden / 4 / kThreads;
      hipLaunchKernelGGL((HcCombineVec4Kernel<float, false, false, kMaxChunks,
                                              float, 1, true>),
                         dim3(n_tokens), dim3(kThreads), 0, stream, res,
                         block_out, inject, inject_parts, gamma, xn, nullptr,
                         hidden, eps, nullptr, nullptr, nullptr, ~0U, steer);
      return;
    }
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps, nullptr);
    return;
  }
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<float, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                       nullptr, steer);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     nullptr);
}

bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream,
                   const hip::SteeringTerm& steer) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<float, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                       xn_q8, steer);
    return true;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

/// Counters of IndexerDecodeFusedKernel, zero between launches.
struct IndexerFusedState {
  unsigned k_done;  ///< key projection blocks finished
  unsigned q_done;  ///< query projection blocks finished
  unsigned stored;  ///< raw key rows stored
  unsigned exited;  ///< blocks finished
};

constexpr std::uint32_t kIndexerHeads = 4;

constexpr std::uint32_t kIndexerDim = 128;

/// A sparse decode pass's indexer (one to eight rows) in one launch, as
/// consecutive block ranges: SmallGemmKernel's whole-pass rows of the key
/// and then the query projection (eight rows per block); StoreRowsKernel's
/// block per token once its key rows exist, and RmsNormKernel's block per
/// (token, head) of the queries followed by RopeKernel's pairs of that head;
/// then PoolBlocksKernel's blocks once every raw key row is stored. Every
/// wave, block and element keeps its kernel's arithmetic.
template<WeightType type, unsigned tokens, bool kYarn>
__launch_bounds__(kThreads) __global__ void IndexerDecodeFusedKernel(
    const void* wk, const void* wq, const float* x, std::uint32_t k, float* ik,
    float* iq, float* ring, const float* q_gamma, const float* k_gamma,
    __half* blocks, const std::uint32_t* first_block,
    const std::uint32_t* start_pos, std::uint32_t ratio,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    std::uint32_t pool_blocks, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn, IndexerFusedState* st) {
  __shared__ float shared[32];
  __shared__ float v[256];
  constexpr std::uint32_t kRows = kThreads / 32;
  constexpr std::uint32_t d = kIndexerDim;
  constexpr std::uint32_t k_blocks = d / kRows;
  constexpr std::uint32_t q_blocks = kIndexerHeads * d / kRows;
  constexpr std::uint32_t norm_blocks = tokens * kIndexerHeads;
  const std::uint32_t total =
      k_blocks + q_blocks + tokens + norm_blocks + pool_blocks;
  std::uint32_t block = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % warpSize;
  if (block < k_blocks + q_blocks) {
    // SmallGemmKernel<type, tokens, false, true>.
    const bool key = block < k_blocks;
    const std::uint32_t row =
        (key ? block : block - k_blocks) * kRows + threadIdx.x / warpSize;
    if (key)
      SmallGemmRow<type, tokens, true>(wk, x, ik, d, k, row, lane);
    else
      SmallGemmRow<type, tokens, true>(wq, x, iq, kIndexerHeads * d, k, row,
                                       lane);
    FusedDone(key ? &st->k_done : &st->q_done);
  } else if ((block -= k_blocks + q_blocks) < tokens) {
    // StoreRowsKernel.
    FusedWait(&st->k_done, k_blocks);
    const std::uint32_t t = block;
    const std::uint32_t row = (*start_pos + t) & (capacity - 1);
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      ring[static_cast<std::size_t>(row) * d + i] =
          ik[static_cast<std::size_t>(t) * d + i];
    }
    FusedDone(&st->stored);
  } else if ((block -= tokens) < norm_blocks) {
    // RmsNormKernel (groups 1), then RopeKernel's pairs of this head.
    FusedWait(&st->q_done, q_blocks);
    const std::uint32_t t = block / kIndexerHeads;
    const std::uint32_t h = block % kIndexerHeads;
    float* row = iq + static_cast<std::size_t>(block) * d;
    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      ss += row[i] * row[i];
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(d) + eps);
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      row[i] = row[i] * scale * q_gamma[i];
    }
    __syncthreads();
    const std::uint32_t half = rotary_dim / 2;
    for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
      float freq = powf(theta, -2.0f * static_cast<float>(i) /
                                   static_cast<float>(rotary_dim));
      if constexpr (kYarn)
        freq = YarnFrequency(freq, i, yarn);
      float sn = 0.0f;
      float cs = 0.0f;
      qwen::vision::RopeSinCos(
          qwen::vision::RopePosition(rope, *start_pos + t, i) * freq, &sn, &cs);
      if constexpr (kYarn)
        YarnScale(sn, cs, yarn);
      const float a = row[i];
      const float b = row[i + half];
      if constexpr (kYarn) {
        row[i] = __fmaf_rn(a, cs, -__fmul_rn(b, sn));
        row[i + half] = __fmaf_rn(a, sn, __fmul_rn(b, cs));
      } else {
        row[i] = a * cs - b * sn;
        row[i + half] = a * sn + b * cs;
      }
    }
    (void)h;
  } else {
    // PoolBlocksKernel.
    block -= norm_blocks;
    FusedWait(&st->stored, tokens);
    const std::uint32_t b = *first_block + block;
    if (b < (*start_pos + tokens) / ratio) {
      const std::uint32_t i = threadIdx.x;
      float mean = 0.0f;
      if (i < d) {
        for (std::uint32_t r = 0; r < ratio; ++r) {
          const std::uint32_t row = (b * ratio + r) & (capacity - 1);
          mean += ring[static_cast<std::size_t>(row) * d + i];
        }
        mean /= static_cast<float>(ratio);
      }
      const float ss = BlockSum(i < d ? mean * mean : 0.0f, shared);
      const float scale = rsqrtf(ss / static_cast<float>(d) + eps);
      if (i < d) {
        v[i] = mean * scale * k_gamma[i];
      }
      __syncthreads();
      const std::uint32_t half = rotary_dim / 2;
      float outv = i < d ? v[i] : 0.0f;
      if (i < rotary_dim) {
        const std::uint32_t p = i < half ? i : i - half;
        float freq = powf(theta, -2.0f * static_cast<float>(p) /
                                     static_cast<float>(rotary_dim));
        if constexpr (kYarn)
          freq = YarnFrequency(freq, p, yarn);
        float sn = 0.0f;
        float cs = 0.0f;
        qwen::vision::RopeSinCos(
            qwen::vision::RopePosition(rope, b * ratio, p) * freq, &sn, &cs);
        if constexpr (kYarn)
          YarnScale(sn, cs, yarn);
        const float a = v[p];
        const float bb = v[p + half];
        outv = i < half ? a * cs - bb * sn : a * sn + bb * cs;
      }
      if (i < d) {
        blocks[static_cast<std::size_t>(b) * d + i] = __float2half_rn(outv);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == total - 1) {
    FusedClear(&st->k_done);
    FusedClear(&st->q_done);
    FusedClear(&st->stored);
    FusedClear(&st->exited);
  }
}

std::size_t IndexerFusedStateBytes() {
  return sizeof(IndexerFusedState);
}

namespace {

template<WeightType type, unsigned tokens>
void LaunchIndexerFused(const IndexerFusedArgs& a, hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t grid =
      (kIndexerDim + kIndexerHeads * kIndexerDim) / kRows +
      tokens * (1 + kIndexerHeads) + a.pool_blocks;
  auto* st = static_cast<IndexerFusedState*>(a.state);
  if (a.yarn.enabled != 0)
    hipLaunchKernelGGL((IndexerDecodeFusedKernel<type, tokens, true>),
                       dim3(grid), dim3(kThreads), 0, stream, a.wk, a.wq, a.x,
                       a.k, a.ik, a.iq, a.ring, a.q_gamma, a.k_gamma, a.blocks,
                       a.first_block, a.start_pos, a.ratio, a.rotary_dim,
                       a.theta, a.eps, a.capacity, a.pool_blocks, a.rope,
                       a.yarn, st);
  else
    hipLaunchKernelGGL((IndexerDecodeFusedKernel<type, tokens, false>),
                       dim3(grid), dim3(kThreads), 0, stream, a.wk, a.wq, a.x,
                       a.k, a.ik, a.iq, a.ring, a.q_gamma, a.k_gamma, a.blocks,
                       a.first_block, a.start_pos, a.ratio, a.rotary_dim,
                       a.theta, a.eps, a.capacity, a.pool_blocks, a.rope,
                       a.yarn, st);
}

template<WeightType type>
void IndexerFusedForType(const IndexerFusedArgs& a, hipStream_t stream) {
  switch (a.n_tokens) {
#define GUFO_INDEXER_FUSED(n) \
  case n:                     \
    return LaunchIndexerFused<type, n>(a, stream)
    GUFO_INDEXER_FUSED(1);
    GUFO_INDEXER_FUSED(2);
    GUFO_INDEXER_FUSED(3);
    GUFO_INDEXER_FUSED(4);
    GUFO_INDEXER_FUSED(5);
    GUFO_INDEXER_FUSED(6);
    GUFO_INDEXER_FUSED(7);
    GUFO_INDEXER_FUSED(8);
#undef GUFO_INDEXER_FUSED
    default:
      throw std::logic_error("fused indexer requires 1-8 token rows");
  }
}

}  // namespace

bool IndexerDecodeFused(const IndexerFusedArgs& a, hipStream_t stream) {
  // SmallGemmKernel's whole-pass rows need 16-byte rows of whole passes.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a.wk) |
                        reinterpret_cast<std::uintptr_t>(a.wq) |
                        reinterpret_cast<std::uintptr_t>(a.x)) %
                           16 ==
                       0;
  if (a.state == nullptr || !aligned || a.k % (32 * 4 * 4) != 0 ||
      a.heads != kIndexerHeads || a.dim != kIndexerDim ||
      a.rotary_dim > kIndexerDim || a.n_tokens == 0 || a.n_tokens > 8 ||
      (a.capacity & (a.capacity - 1)) != 0)
    return false;
  switch (a.type) {
    case WeightType::kBF16:
      IndexerFusedForType<WeightType::kBF16>(a, stream);
      return true;
    case WeightType::kF16:
      IndexerFusedForType<WeightType::kF16>(a, stream);
      return true;
    case WeightType::kF32:
      IndexerFusedForType<WeightType::kF32>(a, stream);
      return true;
    default:
      return false;
  }
}

bool HcCombineMoeF16(float* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w,
                     std::uint16_t* res16, bool res16_in,
                     const hip::SteeringTerm& steer, std::size_t xn_pad,
                     std::size_t expert_stride) {
  expert_stride = expert_stride != 0 ? expert_stride : hidden;
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  constexpr std::uint32_t kHalves = 2;
  const auto typed =
      [&]<std::uint32_t kMaxChunks, bool kSteer, typename In, typename Out>(
          Out* out, const In* in) {
        const auto combine =
            inject_w != nullptr
                ? HcCombineMoeF16Kernel<true, true, true, kMaxChunks, In, Out,
                                        kHalves, kSteer>
            : prior_out != nullptr
                ? (gamma ? HcCombineMoeF16Kernel<true, true, false, kMaxChunks,
                                                 In, Out, kHalves, kSteer>
                         : HcCombineMoeF16Kernel<false, true, false, kMaxChunks,
                                                 In, Out, kHalves, kSteer>)
                : (gamma
                       ? HcCombineMoeF16Kernel<true, false, false, kMaxChunks,
                                               In, Out, kHalves, kSteer>
                       : HcCombineMoeF16Kernel<false, false, false, kMaxChunks,
                                               In, Out, kHalves, kSteer>);
        hipLaunchKernelGGL(combine, dim3((n_tokens + kHalves - 1) / kHalves),
                           dim3(kThreads * kHalves), 0, stream, out, expert_out,
                           weights, shared_out, gate, gate_stride, used, inject,
                           inject_parts, gamma, xn, xn_q8, hidden, eps,
                           prior_out, prior_w, inject_w, inject_out, in,
                           n_tokens, steer, xn_pad, expert_stride);
      };
  // A BF16 residual (res16) receives the update; it is read from res16 or,
  // the first time in a pass, from the F32 rows.
  const auto launch = [&]<std::uint32_t kMaxChunks, bool kSteer>() {
    if (res16 == nullptr)
      typed.template operator()<kMaxChunks, kSteer, float, float>(res, res);
    else if (res16_in)
      typed.template operator()<kMaxChunks, kSteer, std::uint16_t,
                                std::uint16_t>(res16, res16);
    else
      typed.template operator()<kMaxChunks, kSteer, float, std::uint16_t>(res16,
                                                                          res);
  };
  const bool steered = steer.v != nullptr;
  if (hidden <= 2 * 4 * kThreads) {
    if (steered)
      launch.template operator()<2, true>();
    else
      launch.template operator()<2, false>();
  } else {
    if (steered)
      launch.template operator()<3, true>();
    else
      launch.template operator()<3, false>();
  }
  return true;
}

/// res[t][s][i] += block_out[t][i] * w[t][s], the update a deferring
/// HcCombineVec4Kernel left out, in the same expression.
__global__ void HcApplyDeferredKernel(float* res, const float* block_out,
                                      const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = *reinterpret_cast<const float4*>(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    *reinterpret_cast<float4*>(dst + e) =
        float4{__fmaf_rn(b.x, ws, r.x), __fmaf_rn(b.y, ws, r.y),
               __fmaf_rn(b.z, ws, r.z), __fmaf_rn(b.w, ws, r.w)};
  }
}

void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, w, hidden);
}

__global__ void ExpandRes16Kernel(const std::uint16_t* src, float* dst,
                                  std::size_t count4) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(kThreads) + threadIdx.x;
  if (i < count4)
    StoreRes4(dst + 4 * i, LoadRes4(src + 4 * i));
}

void ExpandRes16(const std::uint16_t* src, float* dst, std::size_t count,
                 hipStream_t stream) {
  const std::size_t count4 = count / 4;
  hipLaunchKernelGGL(
      ExpandRes16Kernel,
      dim3(static_cast<unsigned>((count4 + kThreads - 1) / kThreads)),
      dim3(kThreads), 0, stream, src, dst, count4);
}

__global__ void ExpandHalfToF32Kernel(const __half* src, float* dst,
                                      std::uint32_t rows, std::uint32_t cols4,
                                      std::size_t src_stride4) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(kThreads) + threadIdx.x;
  const std::size_t total4 = static_cast<std::size_t>(rows) * cols4;
  if (i < total4) {
    const std::size_t r = i / cols4;
    const std::size_t c = i - r * cols4;
    const uint2 raw = reinterpret_cast<const uint2*>(src)[r * src_stride4 + c];
    *reinterpret_cast<float4*>(dst + 4 * i) = Unpack4(raw);
  }
}

void ExpandHalfToF32(const __half* src, float* dst, std::uint32_t rows,
                     std::uint32_t cols, std::size_t src_stride,
                     hipStream_t stream) {
  const std::uint32_t cols4 = cols / 4;
  const std::size_t total4 = static_cast<std::size_t>(rows) * cols4;
  const std::size_t stride4 = (src_stride != 0 ? src_stride : cols) / 4;
  hipLaunchKernelGGL(
      ExpandHalfToF32Kernel,
      dim3(static_cast<unsigned>((total4 + kThreads - 1) / kThreads)),
      dim3(kThreads), 0, stream, src, dst, rows, cols4, stride4);
}

namespace {
/// HcCombineF16's one-block-per-token route (four streams).
template<bool kSteer>
bool HcCombineF16Vec4(float* res, const float* block_out, const float* inject,
                      std::uint32_t inject_parts, const float* gamma,
                      __half* xn, void* xn_q8, std::uint32_t n_tokens,
                      std::uint32_t hidden, float eps, hipStream_t stream,
                      float* defer_w, float* inject_out, const float* inject_w,
                      const std::uint16_t* res16,
                      const hip::SteeringTerm& steer, std::size_t xn_pad,
                      std::uint16_t* res16_out, bool res16_in,
                      const float* peer_block_out) {
  // Inject-writing combines take token pairs (HcCombineVec4Kernel).
  constexpr std::uint32_t kPairs = 2;
  const auto launch = [&]<std::uint32_t kMaxChunks>() {
    if (res16_out != nullptr && defer_w == nullptr) {
      if (inject_w != nullptr && gamma != nullptr) {
        if (res16_in) {
          hipLaunchKernelGGL(
              (HcCombineVec4Kernel<__half, false, true, kMaxChunks,
                                   std::uint16_t, kPairs, kSteer,
                                   std::uint16_t>),
              dim3((n_tokens + kPairs - 1) / kPairs), dim3(kThreads * kPairs),
              0, stream, res16_out, block_out, inject, inject_parts, gamma, xn,
              xn_q8, hidden, eps, nullptr, inject_w, inject_out, n_tokens,
              steer, xn_pad, res16_out, peer_block_out);
        } else {
          hipLaunchKernelGGL(
              (HcCombineVec4Kernel<__half, false, true, kMaxChunks, float,
                                   kPairs, kSteer, std::uint16_t>),
              dim3((n_tokens + kPairs - 1) / kPairs), dim3(kThreads * kPairs),
              0, stream, res, block_out, inject, inject_parts, gamma, xn, xn_q8,
              hidden, eps, nullptr, inject_w, inject_out, n_tokens, steer,
              xn_pad, res16_out, peer_block_out);
        }
      } else if (res16_in) {
        hipLaunchKernelGGL(
            (HcCombineVec4Kernel<__half, false, false, kMaxChunks,
                                 std::uint16_t, 1, kSteer, std::uint16_t>),
            dim3(n_tokens), dim3(kThreads), 0, stream, res16_out, block_out,
            inject, inject_parts, gamma, xn, xn_q8, hidden, eps, nullptr,
            nullptr, nullptr, ~0U, steer, xn_pad, res16_out, peer_block_out);
      } else {
        hipLaunchKernelGGL(
            (HcCombineVec4Kernel<__half, false, false, kMaxChunks, float, 1,
                                 kSteer, std::uint16_t>),
            dim3(n_tokens), dim3(kThreads), 0, stream, res, block_out, inject,
            inject_parts, gamma, xn, xn_q8, hidden, eps, nullptr, nullptr,
            nullptr, ~0U, steer, xn_pad, res16_out, peer_block_out);
      }
      return false;
    }
    if (res16 != nullptr) {
      // A deferring combine reads the BF16 residual and leaves it as is.
      auto* rows = const_cast<std::uint16_t*>(res16);
      if (inject_w != nullptr && gamma != nullptr)
        hipLaunchKernelGGL(
            (HcCombineVec4Kernel<__half, true, true, kMaxChunks, std::uint16_t,
                                 kPairs, kSteer>),
            dim3((n_tokens + kPairs - 1) / kPairs), dim3(kThreads * kPairs), 0,
            stream, rows, block_out, inject, inject_parts, gamma, xn, xn_q8,
            hidden, eps, defer_w, inject_w, inject_out, n_tokens, steer, xn_pad,
            static_cast<std::uint16_t*>(nullptr), peer_block_out);
      else
        hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, false, kMaxChunks,
                                                std::uint16_t, 1, kSteer>),
                           dim3(n_tokens), dim3(kThreads), 0, stream, rows,
                           block_out, inject, inject_parts, gamma, xn, xn_q8,
                           hidden, eps, defer_w, nullptr, nullptr, ~0U, steer,
                           xn_pad, static_cast<std::uint16_t*>(nullptr),
                           peer_block_out);
      return true;
    }
    if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
      // The inject partials may replace the logits this combine reads;
      // every thread reads them before its first barrier.
      hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, true, kMaxChunks,
                                              float, kPairs, kSteer>),
                         dim3((n_tokens + kPairs - 1) / kPairs),
                         dim3(kThreads * kPairs), 0, stream, res, block_out,
                         inject, inject_parts, gamma, xn, xn_q8, hidden, eps,
                         defer_w, inject_w, inject_out, n_tokens, steer, xn_pad,
                         static_cast<float*>(nullptr), peer_block_out);
      return true;
    }
    const auto combine =
        defer_w != nullptr ? HcCombineVec4Kernel<__half, true, false,
                                                 kMaxChunks, float, 1, kSteer>
                           : HcCombineVec4Kernel<__half, false, false,
                                                 kMaxChunks, float, 1, kSteer>;
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                       block_out, inject, inject_parts, gamma, xn, xn_q8,
                       hidden, eps, defer_w, nullptr, nullptr, ~0U, steer,
                       xn_pad, static_cast<float*>(nullptr), peer_block_out);
    return defer_w != nullptr;
  };
  if (hidden <= 2 * 4 * kThreads) {
    return launch.template operator()<8>();
  }
  return launch.template operator()<10>();
}
}  // namespace

bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w, float* inject_out, const float* inject_w,
                  const std::uint16_t* res16, const hip::SteeringTerm& steer,
                  std::size_t xn_pad, std::uint16_t* res16_out, bool res16_in,
                  const float* peer_block_out) {
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (streams == 4 && hidden % 128 == 0 && hidden <= kMaxKnownHidden) {
    return steer.v != nullptr
               ? HcCombineF16Vec4<true>(res, block_out, inject, inject_parts,
                                        gamma, xn, xn_q8, n_tokens, hidden, eps,
                                        stream, defer_w, inject_out, inject_w,
                                        res16, steer, xn_pad, res16_out,
                                        res16_in, peer_block_out)
               : HcCombineF16Vec4<false>(res, block_out, inject, inject_parts,
                                         gamma, xn, xn_q8, n_tokens, hidden,
                                         eps, stream, defer_w, inject_out,
                                         inject_w, res16, steer, xn_pad,
                                         res16_out, res16_in, peer_block_out);
  }
  if (xn_pad != 0)
    throw std::logic_error("padded norm rows need the four-stream combine");
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<__half, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                       nullptr, steer);
    return false;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                     nullptr);
  return false;
}

void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SiluScaleKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count);
}

bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || k_padded < k || k_padded % 32 != 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * k;
  hipLaunchKernelGGL(SiluScaleQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count, k, k_padded, x_q8);
  return true;
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  hipLaunchKernelGGL(SwigluKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

void SwigluHalfInPlace(const __half* gate, __half* up, std::size_t count,
                       hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfInPlaceKernel, dim3(Blocks((count + 1) / 2)),
                     dim3(kThreads), 0, stream, gate, up, count);
}

bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream) {
  if (k % 32 != 0) {
    return false;
  }
  const std::size_t chunks = n_rows * (k / 4);
  hipLaunchKernelGGL(SwigluQ8Kernel, dim3(Blocks(chunks)), dim3(kThreads), 0,
                     stream, gate, up, out_q8, n_rows, k);
  return true;
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(SigmoidMulKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count);
}

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(SigmoidMulQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count, x_q8);
  return true;
}

void ExpandQ8_0(const void* q8, float* out, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(ExpandQ8_0Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(q8), out, count);
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  if (bf16) {
    hipLaunchKernelGGL(NarrowKernel<hip_bfloat16>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x,
                       static_cast<hip_bfloat16*>(out), count);
  } else {
    hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x, static_cast<__half*>(out),
                       count);
  }
}

void NarrowActivationRows(const float* x, __half* out, std::size_t rows,
                          std::size_t cols, std::size_t stride,
                          hipStream_t stream) {
  const unsigned blocks =
      static_cast<unsigned>((cols / 4 + kThreads - 1) / kThreads);
  constexpr std::size_t kMaxGridRows = 65535;
  for (std::size_t r0 = 0; r0 < rows; r0 += kMaxGridRows) {
    const auto n = static_cast<unsigned>(std::min(kMaxGridRows, rows - r0));
    hipLaunchKernelGGL(NarrowRowsKernel, dim3(blocks, n), dim3(kThreads), 0,
                       stream, x, out, static_cast<std::uint32_t>(cols), stride,
                       static_cast<std::uint32_t>(r0));
  }
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The GEMM stages whole 128-token macro tiles, so the buffer is sized to
  // the batch rounded up to one (the padding tiles are never read as
  // results, only staged).
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return (padded / kQ8ActTileTokens) * (k / 32) * kQ8ActTileBytes;
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  const std::size_t blocks = batch * (k / 32);
  if (batch * k >= 4096) {
    const std::size_t per_block = kThreads / 8;
    hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,
                       dim3((blocks + per_block - 1) / per_block),
                       dim3(kThreads), 0, stream, x, out, batch, k);
    return;
  }
  const std::size_t waves = kThreads / 32;
  hipLaunchKernelGGL(QuantizeQ8TiledKernel, dim3((blocks + waves - 1) / waves),
                     dim3(kThreads), 0, stream, x, out, batch, k);
}

}  // namespace gufo::models::qwen4exp::rocm
