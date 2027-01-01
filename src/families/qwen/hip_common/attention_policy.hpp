#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "src/families/qwen/hip_common/execution_policy.hpp"

#if defined(__HIPCC__)
#define GUFO_QWEN_HIP_HOST_DEVICE __host__ __device__
#else
#define GUFO_QWEN_HIP_HOST_DEVICE
#endif

namespace gufo::hip::detail {

inline constexpr std::size_t kOptimizedAttentionMinBatch{1024};
inline constexpr std::uint32_t kTiledAttentionQueryHeads{24};
inline constexpr std::uint32_t kWmmaAttentionQueryHeads16{16};
inline constexpr std::uint32_t kTiledAttentionKvHeads{4};
inline constexpr std::uint32_t kTiledAttentionHeadDim{256};
inline constexpr std::size_t kSplitKDecodeAttentionMinContext{128};
inline constexpr std::uint32_t kSplitKDecodeAttentionMaxSplits{32};
inline constexpr std::uint32_t kFusedQkNormMaxHeadDim{256};

// gfx1151 has 64 KiB LDS per workgroup. The baseline also reserves one
// float per reduction lane, so a full 16K score row already exceeds it.
[[nodiscard]] constexpr bool BatchedAttentionScoresFitLds(
    std::size_t sequence_length) noexcept {
  return sequence_length <= (64 * 1024 / sizeof(float) - 256);
}

struct AttentionSupportParams {
  std::size_t batch_size{0};
  std::uint32_t start_pos{0};
  std::uint32_t max_context{0};
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
  bool has_k_cache_f16{false};
  bool has_v_cache_f16{false};
};

[[nodiscard]] constexpr bool ShouldAttemptOptimizedAttention(
    std::size_t visible_context) noexcept {
  return visible_context >= kOptimizedAttentionMinBatch;
}

// opt-c010-qk-rope-kv: fuse per-head Q/K RMSNorm, RoPE, and the KV-cache write
// into a single kernel per token (decode) / per token row (prefill). Flip to
// false to revert to the unfused chain (PerHeadRMSNorm x2 + RoPE +
// WriteKVCache*), which stays wired as the independent reference.
[[nodiscard]] constexpr bool ShouldFuseQKNormRoPEKvWrite(
    const QwenExecutionPolicy& policy) noexcept {
  return policy.fuse_qk_norm_rope_kv;
}

[[nodiscard]] constexpr bool ShouldFuseQKNormRoPEKvWrite() noexcept {
  return ShouldFuseQKNormRoPEKvWrite(QwenExecutionPolicy::Production());
}

[[nodiscard]] constexpr std::uint32_t SelectDecodeAttentionSplitCount(
    std::size_t sequence_length) noexcept {
  if (sequence_length < kSplitKDecodeAttentionMinContext) {
    return 1;
  }
  return kSplitKDecodeAttentionMaxSplits;
}

[[nodiscard]] constexpr bool IsFusedQkNormSupported(
    std::uint32_t head_dim) noexcept {
  return head_dim != 0 && head_dim <= kFusedQkNormMaxHeadDim;
}

// Softmax scale for Q.K^T: 1 / sqrt(head_dim), the same expression the
// sibling attention kernels carry inline (attention_decode.hip:82, qwen3_asr
// text_ops.hip:340, qwen3_tts talker_ops.hip:94). At the accelerated shape
// head_dim is 256, so this evaluates to 1/16.
[[nodiscard]] GUFO_QWEN_HIP_HOST_DEVICE inline float AttentionScale(
    std::uint32_t head_dim) noexcept {
  return 1.0F / std::sqrt(static_cast<float>(head_dim));
}

#undef GUFO_QWEN_HIP_HOST_DEVICE

[[nodiscard]] constexpr bool IsSplitKDecodeAttentionSupported(
    std::size_t sequence_length, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim) noexcept {
  return SelectDecodeAttentionSplitCount(sequence_length) > 1 &&
         num_heads != 0 && num_kv_heads != 0 &&
         (num_heads % num_kv_heads) == 0 && head_dim == 256;
}

[[nodiscard]] constexpr std::size_t DecodeAttentionScratchElements(
    std::uint32_t num_heads, std::uint32_t head_dim) noexcept {
  return static_cast<std::size_t>(num_heads) * kSplitKDecodeAttentionMaxSplits *
         (static_cast<std::size_t>(head_dim) + 2);
}

// A query-head / KV-head / head-dimension triple the tiled attention kernels
// are written for.
struct AcceleratedAttentionShape {
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
};

// The accelerated shape set. Membership is the single geometry the tiled
// kernels are written for; adding a geometry is a new row here rather than a
// new branch in the support predicate.
inline constexpr std::array<AcceleratedAttentionShape, 1>
    kAcceleratedAttentionShapes{{
        {kTiledAttentionQueryHeads, kTiledAttentionKvHeads,
         kTiledAttentionHeadDim},
    }};

[[nodiscard]] constexpr bool IsAcceleratedAttentionShape(
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) noexcept {
  for (const auto& shape : kAcceleratedAttentionShapes) {
    if (shape.num_heads == num_heads && shape.num_kv_heads == num_kv_heads &&
        shape.head_dim == head_dim) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] constexpr bool IsTiledAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return params.batch_size != 0 &&
         IsAcceleratedAttentionShape(params.num_heads, params.num_kv_heads,
                                     params.head_dim) &&
         static_cast<std::size_t>(params.start_pos) + params.batch_size <=
             params.max_context &&
         params.has_k_cache_f16 && params.has_v_cache_f16;
}

// Geometries supported by the WMMA causal prefill attention kernel. Includes
// both 24:4 (6:1 GQA, Qwen3.8-27B) and 16:4 (4:1 GQA, Qwen3.5-4B / Mica-4B)
// at head_dim 256, while leaving `kAcceleratedAttentionShapes` /
// `IsTiledAttentionSupported` scoped to the 6:1 GQA tiled fallback kernel.
inline constexpr std::array<AcceleratedAttentionShape, 2> kWmmaAttentionShapes{{
    {kTiledAttentionQueryHeads, kTiledAttentionKvHeads, kTiledAttentionHeadDim},
    {kWmmaAttentionQueryHeads16, kTiledAttentionKvHeads,
     kTiledAttentionHeadDim},
}};

[[nodiscard]] constexpr bool IsWmmaAttentionShape(
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) noexcept {
  for (const auto& shape : kWmmaAttentionShapes) {
    if (shape.num_heads == num_heads && shape.num_kv_heads == num_kv_heads &&
        shape.head_dim == head_dim) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] constexpr bool IsWmmaAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return params.batch_size != 0 &&
         IsWmmaAttentionShape(params.num_heads, params.num_kv_heads,
                              params.head_dim) &&
         static_cast<std::size_t>(params.start_pos) + params.batch_size <=
             params.max_context &&
         params.has_k_cache_f16 && params.has_v_cache_f16;
}

/// The row-split recurrence needs two scratch planes and a 128 x 128 state
/// tile.
[[nodiscard]] constexpr bool ShouldUseSsmRowSplitRecurrence(
    bool shape_supported, bool scratch_ready) noexcept {
  return shape_supported && scratch_ready;
}

/// Executes the existing prefill attention fallback chain without virtual
/// dispatch: tiled, then the baseline implementation.
template<typename TiledLauncher, typename BaselineLauncher>
inline void DispatchPrefillAttention(std::size_t visible_context,
                                     TiledLauncher&& launch_tiled,
                                     BaselineLauncher&& launch_baseline) {
  if (ShouldAttemptOptimizedAttention(visible_context)) {
    if (std::forward<TiledLauncher>(launch_tiled)()) {
      return;
    }
  }
  std::forward<BaselineLauncher>(launch_baseline)();
}

}  // namespace gufo::hip::detail

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
