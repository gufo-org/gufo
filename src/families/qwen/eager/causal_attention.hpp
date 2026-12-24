#ifndef GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::qwen::eager {

/// Consecutive tokens of one sequence, whose keys and values its caches hold
/// already. The caches are `[key head][capacity][128]` for the layer they start
/// at, in FP32 with BF16 values.
struct CausalSpan {
  const float* keys{nullptr};
  const float* values{nullptr};
  std::uint32_t capacity{0};
  /// The position of the first token.
  std::uint32_t position{0};
  std::uint32_t tokens{0};
};

/// The spans one launch takes.
inline constexpr std::size_t kMaxCausalSpans = 8;

/// PyTorch's eager attention for two query heads per key head of 128
/// dimensions: BF16 scores and probabilities, FP32 products. The tokens of
/// `spans` follow each other in `query`, `output` (optional) and
/// `output_bfloat16`, which are `[token][head][128]`.
///
/// A workgroup serves both query heads of a key head and several consecutive
/// tokens with one read of the keys and values. Every sum keeps the order of
/// the kernels that serve one token and head each, bit for bit.
///
/// Returns false for a shape it does not cover.
[[nodiscard]] bool LaunchCausalAttention(
    const float* query, float* output, void* output_bfloat16,
    std::span<const CausalSpan> spans, std::size_t heads, std::size_t kv_heads,
    std::size_t head_dim, hipStream_t stream);

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_CAUSAL_ATTENTION_HPP_
