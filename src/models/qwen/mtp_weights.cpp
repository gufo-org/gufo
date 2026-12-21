#include "src/models/qwen/mtp_weights.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include "src/families/qwen/config/qwen_config.hpp"

namespace gufo::speculative {
namespace {

models::QwenTensorRef TensorRef(const core::GgufReader& reader,
                                std::string_view name) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr) {
    return {};
  }
  return {.data = tensor->data,
          .type = tensor->type,
          .num_elements = tensor->ElementCount()};
}

bool IsNormType(core::GgmlType type) noexcept {
  return type == core::GgmlType::kF32 || type == core::GgmlType::kBF16;
}

bool IsMatrixType(core::GgmlType type) noexcept {
  return IsNormType(type) || type == core::GgmlType::kQ3_K ||
         type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ6_K;
}

bool Validate(const models::QwenTensorRef& tensor, std::size_t elements,
              std::string_view name, bool matrix, std::string* error_msg) {
  if (tensor.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "Missing Qwen MTP tensor: " + std::string(name);
    }
    return false;
  }
  if ((matrix && !IsMatrixType(tensor.type)) ||
      (!matrix && !IsNormType(tensor.type))) {
    if (error_msg != nullptr) {
      *error_msg = "Unsupported Qwen MTP tensor type for " + std::string(name) +
                   ": " + std::string(core::ToString(tensor.type));
    }
    return false;
  }
  if (tensor.num_elements != elements) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP tensor shape mismatch for " + std::string(name);
    }
    return false;
  }
  return true;
}

const void* OutputRow(const models::QwenTensorRef& output, std::size_t token_id,
                      std::size_t hidden_size) noexcept {
  if (output.type == core::GgmlType::kF32) {
    return static_cast<const float*>(output.data) + (token_id * hidden_size);
  }
  if (output.type == core::GgmlType::kBF16) {
    return static_cast<const std::uint16_t*>(output.data) +
           (token_id * hidden_size);
  }
  const std::size_t row_bytes =
      core::QuantizedRowBytes(output.type, hidden_size);
  return static_cast<const std::uint8_t*>(output.data) + (token_id * row_bytes);
}

}  // namespace

std::optional<QwenMtpWeights> QwenMtpWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto config = models::qwen::ExtractQwenConfig(reader, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }

  QwenMtpWeights weights;
  weights.config = *config;
  const std::size_t hidden = weights.config.hidden_size;
  const std::size_t intermediate = weights.config.intermediate_size;
  const std::size_t attention = weights.config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(weights.config.num_key_value_heads) *
      weights.config.head_dim;
  const std::size_t vocab = weights.config.vocab_size;

  weights.token_embedding = TensorRef(reader, "token_embd.weight");
  weights.output = TensorRef(reader, "output.weight");
  if (weights.output.empty()) {
    weights.output = weights.token_embedding;
  }
  weights.embedding_norm = TensorRef(reader, "blk.64.nextn.enorm.weight");
  weights.hidden_norm = TensorRef(reader, "blk.64.nextn.hnorm.weight");
  weights.fusion_projection = TensorRef(reader, "blk.64.nextn.eh_proj.weight");
  weights.shared_head_norm =
      TensorRef(reader, "blk.64.nextn.shared_head_norm.weight");

  auto& layer = weights.layer;
  layer.is_full_attention = true;
  layer.attn_norm = TensorRef(reader, "blk.64.attn_norm.weight");
  layer.attn_q = TensorRef(reader, "blk.64.attn_q.weight");
  layer.attn_k = TensorRef(reader, "blk.64.attn_k.weight");
  layer.attn_v = TensorRef(reader, "blk.64.attn_v.weight");
  layer.attn_output = TensorRef(reader, "blk.64.attn_output.weight");
  layer.attn_q_norm = TensorRef(reader, "blk.64.attn_q_norm.weight");
  layer.attn_k_norm = TensorRef(reader, "blk.64.attn_k_norm.weight");
  layer.ffn_norm = TensorRef(reader, "blk.64.post_attention_norm.weight");
  layer.ffn_gate = TensorRef(reader, "blk.64.ffn_gate.weight");
  layer.ffn_up = TensorRef(reader, "blk.64.ffn_up.weight");
  layer.ffn_down = TensorRef(reader, "blk.64.ffn_down.weight");

  const bool valid =
      Validate(weights.token_embedding, vocab * hidden, "token_embd.weight",
               true, error_msg) &&
      Validate(weights.output, vocab * hidden, "output.weight", true,
               error_msg) &&
      Validate(weights.embedding_norm, hidden, "blk.64.nextn.enorm.weight",
               false, error_msg) &&
      Validate(weights.hidden_norm, hidden, "blk.64.nextn.hnorm.weight", false,
               error_msg) &&
      Validate(weights.fusion_projection, hidden * hidden * 2,
               "blk.64.nextn.eh_proj.weight", true, error_msg) &&
      Validate(weights.shared_head_norm, hidden,
               "blk.64.nextn.shared_head_norm.weight", false, error_msg) &&
      Validate(layer.attn_norm, hidden, "blk.64.attn_norm.weight", false,
               error_msg) &&
      Validate(layer.attn_q, 2 * attention * hidden, "blk.64.attn_q.weight",
               true, error_msg) &&
      Validate(layer.attn_k, kv * hidden, "blk.64.attn_k.weight", true,
               error_msg) &&
      Validate(layer.attn_v, kv * hidden, "blk.64.attn_v.weight", true,
               error_msg) &&
      Validate(layer.attn_output, hidden * attention,
               "blk.64.attn_output.weight", true, error_msg) &&
      Validate(layer.attn_q_norm, weights.config.head_dim,
               "blk.64.attn_q_norm.weight", false, error_msg) &&
      Validate(layer.attn_k_norm, weights.config.head_dim,
               "blk.64.attn_k_norm.weight", false, error_msg) &&
      Validate(layer.ffn_norm, hidden, "blk.64.post_attention_norm.weight",
               false, error_msg) &&
      Validate(layer.ffn_gate, intermediate * hidden, "blk.64.ffn_gate.weight",
               true, error_msg) &&
      Validate(layer.ffn_up, intermediate * hidden, "blk.64.ffn_up.weight",
               true, error_msg) &&
      Validate(layer.ffn_down, hidden * intermediate, "blk.64.ffn_down.weight",
               true, error_msg);
  if (!valid) {
    return std::nullopt;
  }
  return weights;
}

}  // namespace gufo::speculative
