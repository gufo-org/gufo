#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_CPU_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_CPU_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "src/models/embedding_gemma2/config.hpp"
#include "src/models/embedding_gemma2/npu/encoder_layers.hpp"
#include "src/models/embedding_gemma2/tensor.hpp"

namespace gufo::models::embedding_gemma2::npu {

/// The text encoder on the CPU, for texts so short that the NPU would mostly
/// wait between its products: the checkpoint's BF16 weights as they are, BF16
/// inputs of the products and float32 for the rest.
class CpuEncoder {
public:
  /// The longest sequence, in tokens: all of it is within the attention window.
  static constexpr std::size_t kMaxSequence = 512;

  /// Whether this CPU has the instructions (AVX-512 with BF16).
  [[nodiscard]] static bool Supported();

  CpuEncoder(const TextConfig& config, const TensorStore& store);
  ~CpuEncoder();
  CpuEncoder(const CpuEncoder&) = delete;
  CpuEncoder& operator=(const CpuEncoder&) = delete;

  /// The pooled, L2-normalized embeddings of the sequences [starts[i],
  /// starts[i + 1]) of `tokens`. A sequence's embedding does not depend on
  /// the ones beside it. Calls run one at a time, but beside the two below.
  [[nodiscard]] std::vector<std::vector<float>> Run(
      std::span<const std::uint32_t> tokens,
      std::span<const std::size_t> starts);

  /// What the CPU does for the layers on the NPU: before them every row's
  /// embedding, of its token (none: -1) unless `soft` has the row, and each
  /// layer's own input; after them the texts' embeddings. Calls run one at a
  /// time. `start`, if there is one, is called between the inputs of the first
  /// layers (EncoderLayers::Begin) and those of the others.
  void Prepare(std::span<const std::int64_t> tokens,
               std::span<const float* const> soft, EncoderLayers& layers,
               int set, int first_layers = EncoderLayers::kLayers,
               const std::function<void()>& start = {});
  [[nodiscard]] std::vector<std::vector<float>> Collect(
      std::span<const EncoderLayers::Text> texts, const EncoderLayers& layers,
      int set);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::embedding_gemma2::npu

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_CPU_HPP_
