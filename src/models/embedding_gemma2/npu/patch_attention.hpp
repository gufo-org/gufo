#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_NPU_PATCH_ATTENTION_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_NPU_PATCH_ATTENTION_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace gufo::models::embedding_gemma2::npu {

/// The attention of the vision tower's layers on the CPU, in BF16: every patch
/// of an image attends to all of them. On the NPU each head's scores and
/// weights, larger than its queries, keys and values, would cross the memory
/// twice.
class PatchAttention {
public:
  static constexpr std::size_t kHeads = 12, kDim = 64, kWidth = kHeads * kDim;

  /// Whether this CPU has the instructions (AVX-512 with BF16) and the cores.
  [[nodiscard]] static bool Supported();

  PatchAttention();
  ~PatchAttention();
  PatchAttention(const PatchAttention&) = delete;
  PatchAttention& operator=(const PatchAttention&) = delete;

  /// An image of rows x columns patches: the rotations of its positions.
  void Begin(std::size_t rows, std::size_t columns, float theta);

  /// From the patches' [queries | keys | values], kWidth each, before their
  /// norms (the weights [kDim]; the values' has none) and rotations, to what
  /// their heads gather [patch][kWidth].
  void Run(const std::uint16_t* qkv, std::span<const float> q_norm,
           std::span<const float> k_norm, float eps, std::uint16_t* context);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::embedding_gemma2::npu

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_NPU_PATCH_ATTENTION_HPP_
