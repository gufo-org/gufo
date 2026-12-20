#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_mmq/moe_route.hpp"

// qwen4exp kernels: expert routing and counts, the MoE epilogue, MTP hidden
// rows and the sampling and draft-candidate kernels. They follow the layouts
// and operator formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

__device__ float BlockMax(float v, float* shared) {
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

// Keep the original block-wide softmax reduction. Selection then stays in
// one wave's registers, retaining probability ordering and lowest-index ties.
template<unsigned MaxExperts>
__device__ __forceinline__ void RouterTopKToken(
    const float* logits, std::uint32_t stride, std::int32_t* ids,
    float* weights, std::uint32_t n_experts, std::uint32_t k, std::uint32_t t,
    float* probs, float* shared, std::uint32_t* chosen, float* chosen_p) {
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = BlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] = __expf(src[e] - max_logit);
    local_sum += probs[e];
  }
  const float denom = BlockSum<true>(local_sum, shared);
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

template<unsigned MaxExperts>
__global__ void RouterTopKKernel(const float* logits, std::uint32_t stride,
                                 std::int32_t* ids, float* weights,
                                 std::uint32_t n_experts, std::uint32_t k) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  RouterTopKToken<MaxExperts>(logits, stride, ids, weights, n_experts, k,
                              blockIdx.x, probs, shared, chosen, chosen_p);
}

/// grid (dim chunks of kThreads, tokens). Up to kMaxSlots slots, every read
/// is issued before the first product (a slot loop waits out each load in
/// turn), and the sum still runs slot by slot from zero.
__global__ void MoeEpilogueKernel(const float* expert_out, const float* weights,
                                  const float* shared_out, const float* gate,
                                  std::uint32_t gate_stride, float* out,
                                  std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) {
    return;
  }
  constexpr std::uint32_t kMaxSlots = 16;
  if (k <= kMaxSlots) {
    const float* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
    float w[kMaxSlots];
    float v[kMaxSlots];
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      w[s] = s < k ? weights[t * k + s] : 0.0f;
      v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
    }
    const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
    const float sh = shared_out[idx];
    const float g = gate[static_cast<std::size_t>(t) * gate_stride];
    float acc = Materialize(0.0f);
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      if (s < k) {
        acc = Materialize(acc + w[s] * v[s]);
      }
    }
    out[idx] = acc + SigmoidF(g) * sh;
    return;
  }
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < k; ++s) {
    acc += weights[t * k + s] *
           expert_out[(static_cast<std::size_t>(t) * k + s) * dim + i];
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  out[idx] = acc + SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]) *
                       shared_out[idx];
}

/// Four adjacent output lanes per thread: the same reduction over the top-k
/// slots with a quarter of the waves, so the per-wave issue overhead no
/// longer hides the streaming reads.
/// `ExpertT` is float, or __half when the routed down projection wrote its
/// rows as F16.
template<typename ExpertT>
__global__ void MoeEpilogueVec4Kernel(const ExpertT* expert_out,
                                      const float* weights,
                                      const float* shared_out,
                                      const float* gate,
                                      std::uint32_t gate_stride, float* out,
                                      std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= dim) {
    return;
  }
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  const ExpertT* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
  for (std::uint32_t s = 0; s < k; ++s) {
    const float w = weights[t * k + s];
    const float4 v = Load4(rows + static_cast<std::size_t>(s) * dim);
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const float4 sh = *reinterpret_cast<const float4*>(shared_out + idx);
  acc.x += g * sh.x;
  acc.y += g * sh.y;
  acc.z += g * sh.z;
  acc.w += g * sh.w;
  *reinterpret_cast<float4*>(out + idx) = acc;
}

/// dst[t] = row < 0 ? alt[t] : base[(row + t)]: the draft block's hidden
/// input, a kept trunk row or its own carried residual.
__global__ void MtpHiddenKernel(const float* base, const float* alt,
                                const std::int32_t* row, float* dst,
                                std::uint32_t width) {
  const std::uint32_t t = blockIdx.x;
  const float* src = *row < 0
                         ? alt + static_cast<std::size_t>(t) * width
                         : base + (static_cast<std::size_t>(*row) + t) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * width + i] = src[i];
  }
}

/// MtpHiddenKernel in 16-byte pieces over grid (chunks of kThreads, tokens).
__global__ void MtpHiddenVec4Kernel(const float4* base, const float4* alt,
                                    const std::int32_t* row, float4* dst,
                                    std::uint32_t width4) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width4) {
    return;
  }
  const float4* src =
      *row < 0 ? alt + static_cast<std::size_t>(t) * width4
               : base + (static_cast<std::size_t>(*row) + t) * width4;
  dst[static_cast<std::size_t>(t) * width4 + i] = src[i];
}

__global__ void MtpAddEmbeddingKernel(const float* embedding, float* residual,
                                      std::uint32_t hidden,
                                      std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < streams * hidden; i += blockDim.x) {
    residual[static_cast<std::size_t>(t) * streams * hidden + i] +=
        embedding[static_cast<std::size_t>(t) * hidden + i % hidden];
  }
}

/// MtpAddEmbeddingKernel in 16-byte pieces over grid (chunks of
/// kThreads, tokens): the same one add per element. `hidden4` is hidden / 4.
__global__ void MtpAddEmbeddingVec4Kernel(const float4* embedding,
                                          float4* residual,
                                          std::uint32_t hidden4,
                                          std::uint32_t streams) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= streams * hidden4) {
    return;
  }
  const float4 a =
      embedding[static_cast<std::size_t>(t) * hidden4 + i % hidden4];
  float4& r = residual[static_cast<std::size_t>(t) * streams * hidden4 + i];
  float4 v = r;
  v.x += a.x;
  v.y += a.y;
  v.z += a.z;
  v.w += a.w;
  r = v;
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void ArgmaxPartialKernel(const float* logits,
                                    ArgmaxCandidate* partial,
                                    std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(t) * vocab;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[t * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void ArgmaxFinishKernel(const float* logits,
                                   const ArgmaxCandidate* partial,
                                   std::int32_t* out, std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[t * kArgmaxParts + threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    // std::max_element keeps element zero when it is NaN; later NaNs
    // never replace a finite candidate.
    out[t] =
        isnan(logits[static_cast<std::size_t>(t) * vocab]) ? 0 : best.index;
  }
}

__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           GreedyPenaltyRows penalties,
                                           float repeat, float frequency,
                                           float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kThreads + threadIdx.x; token < vocab;
       token += kArgmaxParts * kThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

// Tokens of one PenaltyArgmaxSpanKernel block.
constexpr std::uint32_t kPenaltySpan = 4096;

/// PenaltyArgmaxPartialKernel over a contiguous span of the vocabulary per
/// block: the span's penalty entries are found once and scattered into a
/// token -> entry table in LDS, instead of a binary search over the row's
/// whole list for every token. Every token gets the same value, and the
/// candidate order (value, then lowest index) does not depend on which
/// thread visits it, so the partial results rank the same.
__global__ void PenaltyArgmaxSpanKernel(
    const float* logits, GreedyPenaltyRows penalties, float repeat,
    float frequency, float presence, PenaltyArgmaxCandidate* partial,
    std::uint32_t vocab, std::uint32_t span) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  __shared__ std::uint32_t entry[kPenaltySpan];
  __shared__ std::uint32_t range[2];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  const std::uint32_t lo = blockIdx.x * span;
  const std::uint32_t hi = min(vocab, lo + span);
  for (std::uint32_t i = threadIdx.x; i < span; i += blockDim.x)
    entry[i] = UINT32_MAX;
  if (threadIdx.x < 2) {
    // The first entry at or after lo (thread 0) or hi (thread 1).
    const std::uint32_t bound = threadIdx.x == 0 ? lo : hi;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < bound)
        begin = mid + 1;
      else
        end = mid;
    }
    range[threadIdx.x] = begin;
  }
  __syncthreads();
  // The binary search finds a token's first entry: keep the lowest.
  for (std::uint32_t e = range[0] + threadIdx.x; e < range[1]; e += blockDim.x)
    atomicMin(&entry[penalties.penalties[e].token - lo], e);
  __syncthreads();
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t token = lo + threadIdx.x; token < hi;
       token += blockDim.x) {
    if (!isfinite(src[token]))
      continue;
    double value = src[token];
    if (const std::uint32_t e = entry[token - lo]; e != UINT32_MAX) {
      const auto penalty = penalties.penalties[e];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

constexpr unsigned kMtpCandidateTile = 1024;

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

// A token excluded from its tile's top Keep cannot enter the global top Keep.
// Reduce tiles repeatedly, retaining the original order of equal scores.
// Only token IDs need to survive between passes; the original logit buffer
// supplies scores and preserves the sign of zero in the final output.
template<unsigned Keep>
__global__ void MtpCandidateTileKernel(const float* logits,
                                       const std::uint32_t* input,
                                       std::uint32_t* output, float* scores,
                                       std::uint32_t size,
                                       std::uint32_t vocab) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const std::size_t i =
        std::size_t(blockIdx.x) * kMtpCandidateTile + threadIdx.x * 4 + j;
    const auto id = i < size ? (input != nullptr ? input[i] : i) : UINT32_MAX;
    ids[j] = static_cast<std::uint32_t>(id);
    const float value = id < vocab ? logits[id] : -INFINITY;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned rank = threadIdx.x * 4 + j;
    if (rank < min(Keep, size)) {
      output[blockIdx.x * Keep + rank] = ids[j];
      if (scores != nullptr) {
        const float value = ids[j] < vocab ? logits[ids[j]] : -INFINITY;
        scores[rank] = isfinite(value) ? value : -INFINITY;
      }
    }
  }
}

template<bool First>
__global__ void VerificationCandidateTileKernel(
    const float* logits, GreedyPenaltyRows penalties,
    const std::uint32_t* input, std::uint32_t* output, std::uint32_t size,
    std::uint32_t vocab, std::uint32_t stride,
    const std::uint32_t* allowed_masks = nullptr, std::uint32_t mask_stride = 0,
    std::uint32_t mask_active = 0) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  __shared__ unsigned excluded[kMtpCandidateTile / 32];
  __shared__ unsigned first_penalty;
  const unsigned row = blockIdx.y;
  const auto begin = blockIdx.x * kMtpCandidateTile;
  if constexpr (First) {
    if (threadIdx.x < kMtpCandidateTile / 32)
      excluded[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
      auto lo = penalties.offsets[row];
      auto hi = penalties.offsets[row + 1];
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (penalties.penalties[mid].token < begin)
          lo = mid + 1;
        else
          hi = mid;
      }
      first_penalty = lo;
    }
    __syncthreads();
    for (auto i = first_penalty + threadIdx.x; i < penalties.offsets[row + 1];
         i += blockDim.x) {
      const auto token = penalties.penalties[i].token;
      if (token >= begin + kMtpCandidateTile)
        break;
      const auto offset = token - begin;
      atomicOr(&excluded[offset / 32], 1U << (offset % 32));
    }
    __syncthreads();
  }
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto offset = threadIdx.x * 4 + j;
    const auto i = begin + offset;
    auto id = i < size ? (First ? i : input[std::size_t(row) * stride + i])
                       : UINT32_MAX;
    if constexpr (First) {
      if ((excluded[offset / 32] >> (offset % 32)) & 1U) {
        id = UINT32_MAX;
      } else if (id < vocab && allowed_masks != nullptr &&
                 ((mask_active >> row) & 1U) != 0U) {
        const auto word =
            allowed_masks[std::size_t(row) * mask_stride + (id >> 5)];
        if (((word >> (id & 31U)) & 1U) == 0U)
          id = UINT32_MAX;
      }
    }
    const float value =
        id < vocab ? logits[std::size_t(row) * vocab + id] : -INFINITY;
    // Drop the ID too: a subsequent pass must never resurrect an excluded
    // or nonfinite entry by reading its original logit.
    ids[j] = isfinite(value) ? id : UINT32_MAX;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto rank = threadIdx.x * 4 + j;
    if (rank < kMtpCandidates)
      output[std::size_t(row) * stride + blockIdx.x * kMtpCandidates + rank] =
          ids[j];
  }
}

__global__ void GatherVerificationCandidatesKernel(
    const float* logits, GreedyPenaltyRows penalties, const std::uint32_t* ids,
    sampling::LogitCandidate* out, std::uint32_t vocab, std::uint32_t stride) {
  const auto row = blockIdx.x;
  const auto count =
      kMtpCandidates + penalties.offsets[row + 1] - penalties.offsets[row];
  auto* destination = out + row * kMtpCandidates + penalties.offsets[row];
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    const auto id =
        i < kMtpCandidates
            ? ids[std::size_t(row) * stride + i]
            : penalties.penalties[penalties.offsets[row] + i - kMtpCandidates]
                  .token;
    destination[i] =
        id < vocab
            ? sampling::LogitCandidate{id,
                                       logits[std::size_t(row) * vocab + id]}
            : sampling::LogitCandidate{UINT32_MAX, -INFINITY};
  }
}

/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

}  // namespace

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(1), dim3(1024), 0, stream,
                     counts, pad_bounds, cursors, rows_token, rows_slot,
                     n_experts);
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k);
}

// One bit per (token, slot). The two waves that own slots rank their
// leaders in anchor order, exactly as group_moe_slots does for one list.
template<unsigned tokens>
__device__ __forceinline__ void RouterGroups(const std::int32_t* ids,
                                             std::int32_t* groups,
                                             unsigned masks[2][256]) {
  static_assert(tokens >= 4 && tokens <= 8 && kThreads == 256);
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
  auto* down = groups + slots * kRouterDownOffset;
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

/// Counters of RouterFusedKernel, zero between launches.
struct RouterFusedState {
  unsigned done;    ///< projection blocks finished
  unsigned exited;  ///< selection blocks finished
};

/// A decode pass's router in one launch: SmallGemmKernel's whole-pass rows
/// (eight per block) and then RouterTopKKernel's block per token, which waits
/// for every logit row. Each wave and block keeps its kernel's arithmetic.
template<WeightType type, unsigned tokens, unsigned MaxExperts>
__launch_bounds__(kThreads) __global__
    void RouterFusedKernel(const void* w, const float* x, float* logits,
                           std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                           float* weights, std::uint32_t n_experts,
                           std::uint32_t top_k, RouterFusedState* st,
                           std::uint32_t* counts, std::int32_t* groups) {
  __shared__ union {
    float probs[1024];
    unsigned masks[2][256];
  } scratch;
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t gemm_blocks = (m + kRows - 1) / kRows;
  if (blockIdx.x < gemm_blocks) {
    const std::uint32_t row = blockIdx.x * kRows + threadIdx.x / warpSize;
    if (row < m) {
      SmallGemmRow<type, tokens, true>(w, x, logits, m, k, row,
                                       threadIdx.x % warpSize);
    }
    // The selection blocks count their experts after every projection
    // block is done (ExpertCounts in this launch).
    if (counts != nullptr && blockIdx.x == 0) {
      for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x)
        counts[e] = 0;
    }
    FusedDone(&st->done);
    return;
  }
  FusedWait(&st->done, gemm_blocks);
  RouterTopKToken<MaxExperts>(logits, m, ids, weights, n_experts, top_k,
                              blockIdx.x - gemm_blocks, scratch.probs, shared,
                              chosen, chosen_p);
  __syncthreads();
  if (counts != nullptr && threadIdx.x < top_k)
    atomicAdd(counts + chosen[threadIdx.x], 1u);
  // Thread zero wrote this token's ids. The final increment acquires all
  // tokens' writes. No selection block has to wait on another block.
  __shared__ bool last;
  if (threadIdx.x == 0) {
    const bool final =
        __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_AGENT) == tokens - 1;
    if (final) {
      FusedClear(&st->done);
      FusedClear(&st->exited);
    }
    if constexpr (tokens >= 4)
      last = final;
  }
  if constexpr (tokens >= 4) {
    if (groups != nullptr) {
      __syncthreads();
      if (last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        RouterGroups<tokens>(ids, groups, scratch.masks);
      }
    }
  }
}

std::size_t RouterFusedStateBytes() {
  return sizeof(RouterFusedState);
}

constexpr std::uint32_t kExpertCountsSmallMax = 1024;

__global__ void ExpertCountsKernel(const std::int32_t* ids,
                                   std::uint32_t* counts, std::size_t slots) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < slots && ids[i] >= 0) {
    atomicAdd(counts + ids[i], 1u);
  }
}

/// ExpertCountsKernel for a narrow pass in one block, the zeroing included:
/// a histogram in LDS, then every expert's count written whole.
__global__ void ExpertCountsSmallKernel(const std::int32_t* ids,
                                        std::uint32_t* counts,
                                        std::uint32_t slots,
                                        std::uint32_t n_experts) {
  __shared__ std::uint32_t histogram[kExpertCountsSmallMax];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x)
    histogram[e] = 0;
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < slots; i += blockDim.x)
    if (ids[i] >= 0)
      atomicAdd(histogram + ids[i], 1u);
  __syncthreads();
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x)
    counts[e] = histogram[e];
}

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream) {
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  }
}

namespace {

template<WeightType type, unsigned tokens>
void LaunchRouterFused(const void* w, const float* x, float* logits,
                       std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                       float* weights, std::uint32_t n_experts,
                       std::uint32_t top_k, void* state, hipStream_t stream,
                       std::uint32_t* counts, std::int32_t* groups) {
  constexpr std::uint32_t kRows = kThreads / 32;
  hipLaunchKernelGGL((RouterFusedKernel<type, tokens, 512>),
                     dim3((m + kRows - 1) / kRows + tokens), dim3(kThreads), 0,
                     stream, w, x, logits, m, k, ids, weights, n_experts, top_k,
                     static_cast<RouterFusedState*>(state), counts, groups);
}

template<WeightType type>
void RouterFusedForType(const void* w, const float* x, float* logits,
                        std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                        std::int32_t* ids, float* weights,
                        std::uint32_t n_experts, std::uint32_t top_k,
                        void* state, hipStream_t stream, std::uint32_t* counts,
                        std::int32_t* groups) {
  switch (tokens) {
#define GUFO_ROUTER_FUSED(n)                                                   \
  case n:                                                                      \
    return LaunchRouterFused<type, n>(w, x, logits, m, k, ids, weights,        \
                                      n_experts, top_k, state, stream, counts, \
                                      groups)
    GUFO_ROUTER_FUSED(1);
    GUFO_ROUTER_FUSED(2);
    GUFO_ROUTER_FUSED(3);
    GUFO_ROUTER_FUSED(4);
    GUFO_ROUTER_FUSED(5);
    GUFO_ROUTER_FUSED(6);
    GUFO_ROUTER_FUSED(7);
    GUFO_ROUTER_FUSED(8);
#undef GUFO_ROUTER_FUSED
    default:
      throw std::logic_error("fused router requires 1-8 token rows");
  }
}

}  // namespace

bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream,
                 std::uint32_t* counts, std::int32_t* groups) {
  // The shapes LaunchSmallGemm gives its whole-pass rows, at the widths
  // RouterTopKKernel<512> selects from.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (state == nullptr || n_tokens == 0 || n_tokens > 8 || !aligned ||
      k % (32 * 4 * 4) != 0 || n_experts > 512 || n_experts > m || top_k > 32 ||
      (groups && (n_tokens < 4 || n_experts != 256 || top_k != 8)))
    return false;
  switch (type) {
    case WeightType::kF32:
      RouterFusedForType<WeightType::kF32>(w, x, logits, n_tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream, counts, groups);
      return true;
    case WeightType::kBF16:
      RouterFusedForType<WeightType::kBF16>(w, x, logits, n_tokens, m, k, ids,
                                            weights, n_experts, top_k, state,
                                            stream, counts, groups);
      return true;
    case WeightType::kF16:
      RouterFusedForType<WeightType::kF16>(w, x, logits, n_tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream, counts, groups);
      return true;
    default:
      return false;
  }
}

namespace {

/// Counters of RouterBatchKernel, zero between launches.
struct RouterBatchState {
  unsigned gemm;    ///< projection blocks finished
  unsigned topk;    ///< selection blocks finished
  unsigned exited;  ///< selection and routing blocks finished
};

constexpr std::uint32_t kRouterBatchSlots = 1024;

/// A 9-64-token decode batch's router in one launch, phase after phase:
/// SmallGemmKernel's whole-pass rows over `group`-token groups (each row the
/// same as its own 1-8 row call), RouterTopKKernel's block per token, then
/// the routed vector kernels' groupings from the ids: the gate/up expert
/// groups (group_moe_batch_split, counters zeroed by the first projection
/// block) and the down projection's slot order and runs
/// (quantize_q8_1_by_expert's ranks, group_moe_down_runs). Later phases wait
/// for earlier blocks, which the hardware dispatches first.
template<WeightType type, unsigned group>
__launch_bounds__(kThreads) __global__
    void RouterBatchKernel(const void* w, const float* x, float* logits,
                           std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                           float* weights, std::uint32_t n_experts,
                           std::uint32_t top_k, std::uint32_t tokens,
                           RouterBatchState* st, std::int32_t* groups,
                           std::int32_t* order) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  __shared__ std::int32_t lds[2 * kRouterBatchSlots];
  __shared__ std::int32_t lds_ids[kRouterBatchSlots];
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t row_blocks = (m + kRows - 1) / kRows;
  const std::uint32_t gemm_blocks = row_blocks * ((tokens + group - 1) / group);
  const std::uint32_t slots = tokens * top_k;
  const std::uint32_t split_blocks = (slots + kThreads - 1) / kThreads;
  const std::uint32_t b = blockIdx.x;
  if (b < gemm_blocks) {
    const std::uint32_t row = (b % row_blocks) * kRows + threadIdx.x / warpSize;
    const std::uint32_t first = b / row_blocks * group;
    const std::uint32_t lane = threadIdx.x % warpSize;
    if (row < m) {
      if (first + group <= tokens) {
        SmallGemmRow<type, group, true>(w, x + std::size_t{first} * k,
                                        logits + std::size_t{first} * m, m, k,
                                        row, lane);
      } else {
        for (std::uint32_t t = first; t < tokens; ++t)
          SmallGemmRow<type, 1, true>(w, x + std::size_t{t} * k,
                                      logits + std::size_t{t} * m, m, k, row,
                                      lane);
      }
    }
    if (b == 0 && threadIdx.x < 2)
      groups[threadIdx.x] = 0;
    FusedDone(&st->gemm);
    return;
  }
  if (b < gemm_blocks + tokens) {
    FusedWait(&st->gemm, gemm_blocks);
    RouterTopKToken<512>(logits, m, ids, weights, n_experts, top_k,
                         b - gemm_blocks, probs, shared, chosen, chosen_p);
    FusedDone(&st->topk);
  } else {
    FusedWait(&st->topk, tokens);
    // The groupings scan the ids many times over: from LDS.
    for (std::uint32_t i = threadIdx.x; i < slots; i += kThreads)
      lds_ids[i] = ids[i];
    __syncthreads();
    const std::uint32_t r = b - gemm_blocks - tokens;
    if (r < split_blocks) {
      const std::uint32_t anchor = r * kThreads + threadIdx.x;
      if (anchor < slots)
        moe_batch_split_anchor(lds_ids, groups, static_cast<int>(tokens),
                               static_cast<int>(top_k),
                               static_cast<int>(anchor));
    } else {
      moe_down_runs_block(lds_ids, order, order + slots, order + 2 * slots,
                          static_cast<int>(slots), lds);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) ==
          tokens + split_blocks) {
    FusedClear(&st->gemm);
    FusedClear(&st->topk);
    FusedClear(&st->exited);
  }
}

template<WeightType type, unsigned group>
void LaunchRouterBatch(const void* w, const float* x, float* logits,
                       std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                       std::int32_t* ids, float* weights,
                       std::uint32_t n_experts, std::uint32_t top_k,
                       void* state, std::int32_t* groups, std::int32_t* order,
                       hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t gemm_blocks =
      (m + kRows - 1) / kRows * ((tokens + group - 1) / group);
  const std::uint32_t split_blocks = (tokens * top_k + kThreads - 1) / kThreads;
  hipLaunchKernelGGL((RouterBatchKernel<type, group>),
                     dim3(gemm_blocks + tokens + split_blocks + 1),
                     dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                     weights, n_experts, top_k, tokens,
                     static_cast<RouterBatchState*>(state), groups, order);
}

}  // namespace

std::size_t RouterBatchStateBytes() {
  return sizeof(RouterBatchState);
}

bool RouterBatch(const void* w, WeightType type, const float* x, float* logits,
                 std::int32_t* ids, float* weights, std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, std::int32_t* groups,
                 std::int32_t* order, hipStream_t stream) {
  // SmallGemmWholeRows' shapes in two-row groups (kernels_small_gemm),
  // RouterTopKKernel<512>'s widths, and the routings' slot limits.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (state == nullptr || groups == nullptr || order == nullptr ||
      n_tokens <= 8 || n_tokens > 64 || !aligned || k % (32 * 4 * 4) != 0 ||
      n_experts > 512 || n_experts > m || top_k == 0 || top_k > 32 ||
      n_tokens * top_k > kRouterBatchSlots)
    return false;
  switch (type) {
    case WeightType::kF32:
      LaunchRouterBatch<WeightType::kF32, 2>(w, x, logits, n_tokens, m, k, ids,
                                             weights, n_experts, top_k, state,
                                             groups, order, stream);
      return true;
    case WeightType::kBF16:
      LaunchRouterBatch<WeightType::kBF16, 2>(w, x, logits, n_tokens, m, k, ids,
                                              weights, n_experts, top_k, state,
                                              groups, order, stream);
      return true;
    case WeightType::kF16:
      LaunchRouterBatch<WeightType::kF16, 2>(w, x, logits, n_tokens, m, k, ids,
                                             weights, n_experts, top_k, state,
                                             groups, order, stream);
      return true;
    default:
      return false;
  }
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  if (n_experts <= kExpertCountsSmallMax && slots <= 4 * kThreads) {
    // A decode pass: one launch instead of a memset and a counting kernel.
    hipLaunchKernelGGL(ExpertCountsSmallKernel, dim3(1), dim3(kThreads), 0,
                       stream, ids, counts, static_cast<std::uint32_t>(slots),
                       n_experts);
    return;
  }
  (void)hipMemsetAsync(counts, 0, n_experts * sizeof(std::uint32_t), stream);
  hipLaunchKernelGGL(ExpertCountsKernel, dim3(Blocks(slots)), dim3(kThreads), 0,
                     stream, ids, counts, slots);
}

void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueKernel, dim3(Blocks(dim), n_tokens),
                     dim3(kThreads), 0, stream, expert_out, weights, shared,
                     gate, gate_stride, out, k, dim);
}

void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream) {
  if (dim % 4 != 0) {
    MoeEpilogue(expert_out, weights, shared, gate, gate_stride, out, n_tokens,
                k, dim, stream);
    return;
  }
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>,
                     dim3(Blocks(dim / 4), n_tokens), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>,
                     dim3(Blocks(dim / 4), n_tokens), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(base) |
                        reinterpret_cast<std::uintptr_t>(alt) |
                        reinterpret_cast<std::uintptr_t>(dst)) %
                           16 ==
                       0;
  if (aligned && width % 4 == 0) {
    hipLaunchKernelGGL(MtpHiddenVec4Kernel, dim3(Blocks(width / 4), n_tokens),
                       dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(base),
                       reinterpret_cast<const float4*>(alt), row,
                       reinterpret_cast<float4*>(dst), width / 4);
    return;
  }
  hipLaunchKernelGGL(MtpHiddenKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     base, alt, row, dst, width);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(embedding) |
                        reinterpret_cast<std::uintptr_t>(residual)) %
                           16 ==
                       0;
  if (aligned && hidden % 4 == 0) {
    hipLaunchKernelGGL(
        MtpAddEmbeddingVec4Kernel, dim3(Blocks(streams * hidden / 4), n_tokens),
        dim3(kThreads), 0, stream, reinterpret_cast<const float4*>(embedding),
        reinterpret_cast<float4*>(residual), hidden / 4, streams);
    return;
  }
  hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, embedding, residual, hidden, streams);
}

/// One block: the softmax probability of the argmax row[0] names, written
/// as float bits into row[1]. Nonfinite logits contribute nothing.
__launch_bounds__(1024) __global__
    void ArgmaxConfidenceKernel(const float* logits, std::int32_t* row,
                                std::uint32_t vocab) {
  __shared__ float partial[32];
  const float top = logits[row[0]];
  float sum = 0.0F;
  // One block reads the whole row: issue a thread's next 16 loads together,
  // then add them in the same order. One load per step waited on memory
  // latency: 23 us over the draft head's 99,328 logits (now 9 us) and 48 us
  // over the full head (now 14 us), with the same sums.
  constexpr std::uint32_t kBatch = 16;
  std::uint32_t i = threadIdx.x;
  for (; i + (kBatch - 1) * blockDim.x < vocab; i += kBatch * blockDim.x) {
    float l[kBatch];
#pragma unroll
    for (std::uint32_t k = 0; k < kBatch; ++k)
      l[k] = logits[i + k * blockDim.x];
#pragma unroll
    for (std::uint32_t k = 0; k < kBatch; ++k)
      if (isfinite(l[k]))
        sum += __expf(l[k] - top);
  }
  for (; i < vocab; i += blockDim.x) {
    const float l = logits[i];
    if (isfinite(l))
      sum += __expf(l - top);
  }
  sum = WaveSum(sum);
  if ((threadIdx.x & 31U) == 0)
    partial[threadIdx.x >> 5U] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
    for (unsigned w = 0; w < blockDim.x / 32U; ++w)
      total += partial[w];
    const float p = isfinite(top) && total > 0.0F ? 1.0F / total : 0.0F;
    row[1] = __float_as_int(p);
  }
}

void ArgmaxConfidence(const float* logits, std::int32_t* row,
                      std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxConfidenceKernel, dim3(1), dim3(1024), 0, stream,
                     logits, row, vocab);
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(kArgmaxParts, n_tokens),
                     dim3(kThreads), 0, stream, logits, scratch, vocab);
  hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, logits, scratch, out, vocab);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  const std::uint32_t span = (vocab + kArgmaxParts - 1) / kArgmaxParts;
  if (span <= kPenaltySpan)
    PenaltyArgmaxSpanKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
        logits, penalties, repeat, frequency, presence, partial, vocab, span);
  else
    PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0,
                                 stream>>>(logits, penalties, repeat, frequency,
                                           presence, partial, vocab);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           vocab);
}

__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < 0)
    logits[i] = -INFINITY;
}

void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream) {
  hipLaunchKernelGGL(MaskDraftLogitsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, logits, table, n);
}

__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table,
                                    std::uint32_t table_rows) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || ids[i] < prefix)
    return;
  // A row past the table reads as an empty slot (-1), not past the table.
  const std::uint32_t row = ids[i] - prefix;
  ids[i] =
      row < table_rows ? static_cast<std::uint32_t>(table[row]) : UINT32_MAX;
}

void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, std::uint32_t table_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(RemapDraftIdsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, ids, n, prefix, table, table_rows);
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

template<unsigned Keep>
void SelectMtpCandidates(const float* logits, std::uint32_t* ids,
                         std::uint32_t* scratch_ids, float* scores,
                         std::uint32_t vocab, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || scratch_ids == nullptr ||
      vocab == 0) {
    throw std::invalid_argument("invalid MTP candidate selection");
  }
  const auto tiles = [](std::uint32_t n) {
    return 1U + (n - 1U) / kMtpCandidateTile;
  };
  unsigned passes = 1;
  for (auto size = vocab; size > kMtpCandidateTile; size = tiles(size) * Keep) {
    ++passes;
  }
  // Choose the first buffer so the final pass always lands in `ids`.
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab;
  for (;;) {
    const auto blocks = tiles(size);
    hipLaunchKernelGGL((MtpCandidateTileKernel<Keep>), dim3(blocks),
                       dim3(kThreads), 0, stream, logits, source, destination,
                       blocks == 1 ? scores : nullptr, size, vocab);
    if (blocks == 1) {
      break;
    }
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = (vocab + 1023) / 1024;
  return (tiles > 2 ? tiles : 2) * kMtpCandidates;
}

void VerificationCandidates(const float* logits, GreedyPenaltyRows penalties,
                            std::uint32_t* ids, std::uint32_t* scratch_ids,
                            sampling::LogitCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream,
                            const std::uint32_t* allowed_masks,
                            std::uint32_t mask_stride,
                            std::uint32_t mask_active) {
  if (!logits || !ids || !scratch_ids || !out || !vocab || !rows || rows > 7)
    throw std::invalid_argument("invalid verification candidate shape");
  const auto stride = MtpCandidateWorkspaceSize(vocab);
  const auto tiles = [](std::uint32_t n) { return 1U + (n - 1U) / 1024; };
  auto size = vocab;
  auto blocks = tiles(size);
  VerificationCandidateTileKernel<true>
      <<<dim3(blocks, rows), kThreads, 0, stream>>>(
          logits, penalties, nullptr, ids, size, vocab, stride, allowed_masks,
          mask_stride, mask_active);
  auto* source = ids;
  auto* destination = scratch_ids;
  while (blocks > 1) {
    size = blocks * kMtpCandidates;
    blocks = tiles(size);
    VerificationCandidateTileKernel<false>
        <<<dim3(blocks, rows), kThreads, 0, stream>>>(
            logits, penalties, source, destination, size, vocab, stride);
    std::swap(source, destination);
  }
  GatherVerificationCandidatesKernel<<<rows, kThreads, 0, stream>>>(
      logits, penalties, source, out, vocab, stride);
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP candidate scores");
  SelectMtpCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                      stream);
}

}  // namespace gufo::models::qwen4exp::rocm
