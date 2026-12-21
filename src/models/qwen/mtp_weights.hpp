#ifndef GUFO_MODELS_QWEN_MTP_WEIGHTS_HPP_
#define GUFO_MODELS_QWEN_MTP_WEIGHTS_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/model_config.hpp>
#include <optional>
#include <string>

#include "src/models/qwen/state.hpp"

namespace gufo::speculative {

/// Weights of the single Qwen3.8 MTP layer, borrowed from its GGUF reader.
struct QwenMtpWeights {
  core::ModelConfig config;
  models::QwenTensorRef token_embedding;
  models::QwenTensorRef output;
  models::QwenTensorRef embedding_norm;
  models::QwenTensorRef hidden_norm;
  models::QwenTensorRef fusion_projection;
  models::QwenTensorRef shared_head_norm;
  models::QwenLayerWeights layer;

  [[nodiscard]] static std::optional<QwenMtpWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace gufo::speculative

#endif  // GUFO_MODELS_QWEN_MTP_WEIGHTS_HPP_
