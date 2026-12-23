#ifndef GUFO_MODELS_MINIMAX_H3_LORA_HPP_
#define GUFO_MODELS_MINIMAX_H3_LORA_HPP_

#include <filesystem>
#include <gufo/ext/experimental/lora_adapter.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

struct LoraSpec {
  std::filesystem::path path;
  float strength{1.0F};
};

/// Parses `PATH` or `PATH:SCALE` (trailing finite float after ':').
[[nodiscard]] std::optional<LoraSpec> ParseLoraSpec(std::string_view spec,
                                                    std::string* error = nullptr);

/// Loaded and validated MiniMax H3 LoRA adapter set indexed by base tensor name.
class LoraSet {
public:
  LoraSet() = default;

  [[nodiscard]] static std::optional<LoraSet> Load(
      const ModelInventory& inventory, const std::vector<LoraSpec>& specs,
      std::string* error = nullptr);

  [[nodiscard]] bool empty() const noexcept { return adapters_.empty(); }
  [[nodiscard]] std::size_t adapter_count() const noexcept {
    return adapters_.size();
  }
  [[nodiscard]] std::size_t patched_tensor_count() const noexcept {
    return by_tensor_.size();
  }
  [[nodiscard]] const std::vector<lora::Term>* TermsFor(
      std::string_view tensor_name) const noexcept;

private:
  std::vector<std::unique_ptr<lora::Adapter>> adapters_;
  std::unordered_map<std::string, std::vector<lora::Term>> by_tensor_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_LORA_HPP_
