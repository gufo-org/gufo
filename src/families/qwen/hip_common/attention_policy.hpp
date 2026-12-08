#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "src/families/qwen/hip_common/execution_policy.hpp"

namespace gufo::hip::detail {

inline constexpr std::size_t kOptimizedAttentionMinBatch{1024};
inline constexpr std::uint32_t kTiledAttentionQueryHeads{24};
inline constexpr std::uint32_t kTiledAttentionKvHeads{4};
inline constexpr std::uint32_t kTiledAttentionHeadDim{256};

inline constexpr std::size_t kSplitKDecodeAttentionMinContext{128};
inline constexpr std::uint32_t kSplitKDecodeAttentionMaxSplits{32};
inline constexpr std::uint32_t kFusedQkNormMaxHeadDim{256};

// gfx1151 has 64 KiB LDS per workgroup. The baseline also reserves one
// float per reduction lane, so a full 16K score row already exceeds it.
inline constexpr std::size_t kBatchedAttentionLdsScoreLimit{
    64 * 1024 / sizeof(float) - 256};

[[nodiscard]] constexpr bool BatchedAttentionScoresFitLds(
    std::size_t sequence_length) noexcept {
  return sequence_length <= kBatchedAttentionLdsScoreLimit;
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

// A head geometry the WMMA prefill kernel is compiled for. Each entry becomes
// exactly one template instantiation in kernels/attention_wmma.hip, so this
// table -- not a divisibility rule -- is what the WMMA route can serve.
struct WmmaAttentionShape {
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
};

inline constexpr WmmaAttentionShape kWmmaAttentionShapes[]{
    {24, 4, 256},  // Qwen3-Next prefill
    {32, 8, 128},  // Qwen3-Reranker-4B
};

// One entry of the table above becomes exactly one template instantiation, so
// this count is how the launcher enumerates them.
inline constexpr std::size_t kWmmaAttentionShapeCount{
    sizeof(kWmmaAttentionShapes) / sizeof(kWmmaAttentionShapes[0])};

// The WMMA prefill tile itself: 32 query rows x 2 query heads over 16 keys per
// block, 256 threads. The kernel derives its LDS sizes, wave split and register
// staging from these, so they live here where a host test can read them too.
inline constexpr std::uint32_t kWmmaAttentionQueryRows{32};
inline constexpr std::uint32_t kWmmaAttentionHeadsPerBlock{2};
inline constexpr std::uint32_t kWmmaAttentionKeys{16};
inline constexpr std::uint32_t kWmmaAttentionThreads{256};

// Whether the tile can be compiled for a geometry at all: GQA has to split
// across the heads one block owns, head_dim has to fill whole 16-wide WMMA
// k-steps, and the K/V staging -- every thread takes 8 halves of one key row --
// has to fill the block exactly, which fixes head_dim to a multiple of
// threads * 8 / keys.
[[nodiscard]] constexpr bool WmmaShapeIsInstantiable(
    WmmaAttentionShape shape) noexcept {
  const std::uint32_t gqa =
      shape.num_kv_heads != 0 ? shape.num_heads / shape.num_kv_heads : 0;
  return shape.num_kv_heads != 0 && shape.num_heads != 0 &&
         shape.num_heads % shape.num_kv_heads == 0 &&
         (gqa % kWmmaAttentionHeadsPerBlock) == 0 && shape.head_dim % 16 == 0 &&
         (kWmmaAttentionKeys * shape.head_dim) % (kWmmaAttentionThreads * 8) ==
             0;
}

// The key a query row may attend to: causal order, inside the cache, and no
// earlier than the row its own document starts at. An unpacked forward states
// key_begin 0 and gets the plain causal prefix.
[[nodiscard]] constexpr bool WmmaKeyVisible(std::uint32_t key_position,
                                            std::uint32_t query_position,
                                            std::uint32_t context_end,
                                            std::uint32_t key_begin) noexcept {
  return key_position >= key_begin && key_position <= query_position &&
         key_position < context_end;
}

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

// Everything both accelerated attention routes need besides head geometry: a
// non-empty batch, a context that holds it, and an FP16 KV cache to read.
[[nodiscard]] constexpr bool AttentionCachesReady(
    const AttentionSupportParams& params) noexcept {
  return params.batch_size != 0 &&
         static_cast<std::size_t>(params.start_pos) + params.batch_size <=
             params.max_context &&
         params.has_k_cache_f16 && params.has_v_cache_f16;
}

// The WMMA route serves every geometry in kWmmaAttentionShapes; the tiled
// v_dot2 kernel below serves only the Qwen3-Next geometry it is compiled for.
[[nodiscard]] constexpr bool IsWmmaAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return AttentionCachesReady(params) &&
         IsWmmaAttentionShape(params.num_heads, params.num_kv_heads,
                              params.head_dim);
}

// True while at least one table geometry is compilable, so the WMMA route can
// never be left with an empty dispatch chain.
[[nodiscard]] constexpr bool WmmaAnyShapeInstantiable() noexcept {
  for (const auto& shape : kWmmaAttentionShapes) {
    if (WmmaShapeIsInstantiable(shape)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] constexpr bool IsTiledAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return AttentionCachesReady(params) &&
         params.num_heads == kTiledAttentionQueryHeads &&
         params.num_kv_heads == kTiledAttentionKvHeads &&
         params.head_dim == kTiledAttentionHeadDim;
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

namespace gufo::hip {

// How many WMMA attention kernels this process has launched; defined by
// kernels/attention_wmma.hip. A caller that has to prove a forward reached the
// matrix-core route -- rather than the scalar fallback, which answers within
// the same tolerance -- reads the delta around the forward. Declared here
// because this header reaches host tests without the HIP SDK on the include
// path.
[[nodiscard]] std::uint64_t WmmaAttentionLaunchCount();

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
