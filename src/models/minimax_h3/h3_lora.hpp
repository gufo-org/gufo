#ifndef GUFO_MODELS_MINIMAX_H3_H3_LORA_HPP_
#define GUFO_MODELS_MINIMAX_H3_H3_LORA_HPP_

#include <cstddef>
#include <filesystem>
#include <gufo/ext/experimental/lora_adapter.hpp>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/dit.hpp"

namespace gufo::minimax_h3 {

// One LoRA file and how strongly it changes the transformer.
struct LoraFile {
  std::filesystem::path path;
  float strength{1.0F};

  bool operator==(const LoraFile&) const = default;
};

// The checkpoint row that row `row` of a LoRA's attn.qkv_proj update changes.
// H3 LoRAs are made for ComfyUI's copy of the model, which stores all query
// rows, then all key rows, then all value rows. The checkpoint stores the
// query, key and value rows of one head after another.
[[nodiscard]] constexpr std::size_t QkvCheckpointRow(std::size_t row) {
  const std::size_t part = row / kDitAttentionWidth;
  const std::size_t head = row % kDitAttentionWidth / kDitHeadDimension;
  return (head * 3U + part) * kDitHeadDimension + row % kDitHeadDimension;
}

// Parsed LoRA files. The files stay mapped and must not change meanwhile.
class LoraSet {
public:
  // Refuses a file that holds anything other than low-rank pairs for the
  // transformer blocks, the token refiner or the AdaLN projections.
  [[nodiscard]] static std::optional<LoraSet> Load(
      std::span<const LoraFile> files, std::string* error = nullptr);

  // Updates of one transformer tensor in file order, empty when none changes
  // it. Each covers the whole tensor.
  [[nodiscard]] std::span<const lora::Term> TermsFor(
      std::string_view tensor) const;

private:
  std::vector<lora::Adapter> adapters_;
  // Points into the adapters' patches.
  std::map<std::string, std::vector<lora::Term>, std::less<>> terms_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_H3_LORA_HPP_
