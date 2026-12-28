// LoRA sites of NemoChonk Nano. The site IDs are stable across the trunk
// blocks; the MTP sidecar block is not adapted.
#pragma once

#include <cstdint>
#include <gufo/ext/experimental/text_lora.hpp>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace gufo::models::nemochonk {

/// Stable slots per trunk block. Only sites present in that block are bound.
enum class LoraSlot : std::uint32_t {
  kMixerOut = 0,
  kAttnQ,
  kAttnK,
  kAttnV,
  kAttnGate,
  kSsmAlpha,
  kSsmBeta,
  kFfnUp,
  kFfnDown,
  kFfnUpShexp,
  kFfnDownShexp,
  kLatentDown,
  kLatentUp,
  kFfnUpExps,
  kFfnDownExps,
  kSlots,
};

inline constexpr std::uint32_t kLoraSlots =
    static_cast<std::uint32_t>(LoraSlot::kSlots);

[[nodiscard]] constexpr std::uint32_t LoraSite(std::uint32_t layer,
                                               LoraSlot slot) {
  return layer * kLoraSlots + static_cast<std::uint32_t>(slot);
}

/// Site IDs after the trunk blocks for the target output head and token
/// embedding. The MTP draft head and embedding stay stock.
[[nodiscard]] constexpr std::uint32_t LoraOutputSite(std::uint32_t layers) {
  return layers * kLoraSlots;
}
[[nodiscard]] constexpr std::uint32_t LoraEmbeddingSite(std::uint32_t layers) {
  return layers * kLoraSlots + 1;
}
[[nodiscard]] constexpr std::uint32_t LoraSiteCount(std::uint32_t layers) {
  return layers * kLoraSlots + 2;
}

/// The sites NemoChonk currently declares for GGUF LoRA adapters: trunk
/// attention and FFN projections, the target output head and the input token
/// embedding. The MTP sidecar block is not a trunk layer; its draft head and
/// embedding stay stock.
[[nodiscard]] std::vector<lora::TextSite> LoraSites(const Config& config);

}  // namespace gufo::models::nemochonk
