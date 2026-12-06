#ifndef GUFO_MODELS_QWEN_VISION_PROMPT_HPP_
#define GUFO_MODELS_QWEN_VISION_PROMPT_HPP_

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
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

/// Vision encoder work for one request, written by the session that injects
/// the prompt's images. A later request that reuses the same session's
/// embeddings owns a new Prompt and therefore does not count them again.
struct EncodeUsage {
  std::atomic<std::size_t> images{0};
  std::atomic<std::uint64_t> nanoseconds{0};
};

/// CPU preprocessing of one request's images. A miss decoded and resized the
/// image, including when the request bypassed the ImageCache.
struct PreprocessUsage {
  std::size_t encoded_bytes{0};
  std::size_t pixels{0};
  std::size_t cache_hits{0};
  std::size_t cache_misses{0};
};

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  /// Frontier unchanged when an interrupted assistant is followed by a user.
  std::size_t stable_prefix_tokens{0};
  RopeLayout rope;
  std::vector<PreparedImage> images;
  /// SHA-256 covers decoded pixels, grid placement, preprocessing version,
  /// and the model-specific encoder identity. Tokens remain a separate key.
  std::vector<std::uint8_t> cache_identity;
  PreprocessUsage preprocess;
  /// Null for text-only prompts.
  std::shared_ptr<EncodeUsage> encode_usage;
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
  /// Image pads plus their vision start/end markers among the first
  /// `token_count` tokens.
  [[nodiscard]] std::size_t VisualTokens(std::size_t token_count) const;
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

}  // namespace gufo::models::qwen::vision
#endif
