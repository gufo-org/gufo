#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_

// A qwen4exp prompt's images as the runner's prompt context, and its byte
// form for a TP2 peer, which must configure its states exactly as rank 0.

#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen4exp {

/// A prompt's model-owned inputs: its images and, on a runner that holds both
/// drafters, its choice of DFlash2. The cache identities carry both, so a
/// context computed with one drafter never continues the other's. `prompt`
/// is null for a text-only request that chose DFlash2.
struct QwenImageContext final : ext::TextPromptContext {
  explicit QwenImageContext(
      std::shared_ptr<const models::qwen::vision::Prompt> image_prompt,
      bool dflash2_drafts = false)
      : prompt(std::move(image_prompt)), dflash2(dflash2_drafts) {
    if (!prompt) {
      cache_identity = Tagged({});
      return;
    }
    cache_identity = Tagged(prompt->cache_identity);
    for (const auto& image : prompt->images)
      cache_prefixes.push_back(
          {image.grid.offset,
           Tagged(prompt->IdentityForPrefix(image.grid.offset))});
  }
  /// Text with the drafter choice alone holds no token positions.
  [[nodiscard]] bool TokenizationIndependent() const override {
    return !prompt;
  }
  [[nodiscard]] std::shared_ptr<const ext::TextPromptContext> Realigned(
      std::span<const ext::TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    if (!prompt)
      return std::make_shared<QwenImageContext>(nullptr, dflash2);
    auto moved = models::qwen::vision::Realign(*prompt, tokens, common, seam,
                                               aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<QwenImageContext>(
        std::make_shared<const models::qwen::vision::Prompt>(std::move(*moved)),
        dflash2);
  }
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
  bool dflash2{false};

private:
  [[nodiscard]] std::vector<std::uint8_t> Tagged(
      std::span<const std::uint8_t> identity) const {
    static constexpr std::string_view kDflash2Tag = "qwen4exp-drafter=dflash2;";
    std::vector<std::uint8_t> out;
    if (dflash2)
      out.assign(kDflash2Tag.begin(), kDflash2Tag.end());
    out.insert(out.end(), identity.begin(), identity.end());
    return out;
  }
};

/// The prompt's tokens, RoPE layout, resized pixels and cache identities, so
/// a peer encodes the same images. Throws std::invalid_argument for a context
/// that is not a QwenImageContext with images or that drafts with DFlash2
/// (TP=2 runs no DFlash2 drafter).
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
