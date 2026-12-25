#ifndef GUFO_MODELS_QWEN_VISION_PROMPT_HPP_
#define GUFO_MODELS_QWEN_VISION_PROMPT_HPP_

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/text/chat_template.hpp"
#include "src/formats/image/image.hpp"

namespace gufo::models::qwen::vision {

class ImageCache;

inline constexpr std::uint32_t kImageToken = 248056;
inline constexpr std::uint32_t kPatchSize = 16;
inline constexpr std::uint32_t kMergeSize = 2;
/// Most context positions one resized image takes.
inline constexpr std::uint32_t kMaxImageRows = 16384;

struct ImageGrid {
  std::uint32_t offset{0};  ///< physical first image-pad token
  std::uint32_t height{0};  ///< merged language-token grid, not ViT patches
  std::uint32_t width{0};
  bool operator==(const ImageGrid&) const = default;
};

/// Compact request-owned position state, sufficient to restore RoPE without
/// retaining pixels or encoder scratch in a continuation snapshot.
struct RopeLayout {
  std::vector<ImageGrid> images;
  [[nodiscard]] std::array<std::int32_t, 3> Position(
      std::uint32_t physical) const;
  [[nodiscard]] std::int32_t Delta() const;
  [[nodiscard]] std::uint32_t PrefixLength() const;
  /// Images contributing at least one embedding to the computed prefix.
  [[nodiscard]] RopeLayout Prefix(std::uint32_t token_count) const;
  void Validate(std::uint32_t max_context) const;
  bool operator==(const RopeLayout&) const = default;
};

struct PreparedImage {
  /// Immutable resized RGB8 shared with CPU preprocessing reuse. Temporal
  /// repetition happens on GPU; continuation snapshots do not retain pixels.
  std::shared_ptr<const core::Image> pixels;
  ImageGrid grid;
  std::array<std::uint8_t, 32> prefix_identity{};
};

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  /// Frontier unchanged when an interrupted assistant is followed by a user.
  std::size_t stable_prefix_tokens{0};
  /// End of the leading system turns new conversations repeat, or 0.
  std::size_t shared_prefix_tokens{0};
  RopeLayout rope;
  std::vector<PreparedImage> images;
  /// SHA-256 covers decoded pixels, grid placement, preprocessing version,
  /// and the model-specific encoder identity. Tokens remain a separate key.
  std::vector<std::uint8_t> cache_identity;
  /// The encoder identity `cache_identity` starts with.
  std::string encoder_identity;
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

/// `kLow` limits both sides of the resized image to 512 pixels, which is at
/// most 16 x 16 merged tokens, unless the model's minimum size is larger. It
/// never exceeds the `kAuto` size. `kAuto` uses the model's full range.
[[nodiscard]] core::Image ResizeImage(
    const core::Image& image, tokenization::ChatMessage::ImageDetail detail);
[[nodiscard]] Prompt Prepare(
    const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options,
    std::string_view encoder_identity, std::uint32_t max_context,
    ImageCache* image_cache = nullptr);
/// `prompt` for `tokens`, another tokenization of its text that keeps its
/// first `common` tokens and continues with its tokens from `seam` on at
/// `aligned_seam` (#1539): images after the seam move, images inside
/// `[common, seam)` move in order to the image-pad runs `tokens` holds there,
/// and the cache identity follows them. Empty when an image straddles `common`
/// or `seam`, or its pads are not found.
[[nodiscard]] std::optional<Prompt> Realign(
    const Prompt& prompt, std::span<const tokenization::TokenId> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

}  // namespace gufo::models::qwen::vision
#endif
