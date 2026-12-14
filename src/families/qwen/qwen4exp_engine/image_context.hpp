#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_

// A qwen4exp prompt's images as the runner's prompt context, and its byte
// form for a TP2 peer, which must configure its states exactly as rank 0.

#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <vector>

#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen4exp {

struct QwenImageContext final : ext::TextPromptContext {
  explicit QwenImageContext(
      std::shared_ptr<const models::qwen::vision::Prompt> image_prompt)
      : prompt(std::move(image_prompt)) {
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.grid.offset);
      cache_prefixes.push_back(
          {image.grid.offset, {identity.begin(), identity.end()}});
    }
  }
  [[nodiscard]] std::shared_ptr<const ext::TextPromptContext> Realigned(
      std::span<const ext::TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved = models::qwen::vision::Realign(*prompt, tokens, common, seam,
                                               aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<QwenImageContext>(
        std::make_shared<const models::qwen::vision::Prompt>(
            std::move(*moved)));
  }
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

/// The prompt's tokens, RoPE layout, resized pixels and cache identities, so
/// a peer encodes the same images. Throws std::invalid_argument for a context
/// that is not a QwenImageContext.
[[nodiscard]] std::vector<std::uint8_t> EncodeQwenImageContext(
    const ext::TextPromptContext& context);
/// Rebuilds what EncodeQwenImageContext wrote, for a model whose context is
/// `max_context`. Throws std::invalid_argument for bytes that are truncated,
/// trail, or describe an inconsistent prompt.
[[nodiscard]] std::shared_ptr<const ext::TextPromptContext>
DecodeQwenImageContext(std::span<const std::uint8_t> bytes,
                       std::uint32_t max_context);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_
