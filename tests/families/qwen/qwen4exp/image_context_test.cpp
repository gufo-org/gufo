// The image prompt context a TP2 peer receives: what rank 0 encodes, rank 1
// rebuilds exactly, and bytes that do not describe a consistent prompt are
// refused.

#include "src/families/qwen/qwen4exp_engine/image_context.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qfn = gufo::models::qwen4exp;
namespace vision = gufo::models::qwen::vision;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr std::uint32_t kMaxContext = 4096;
constexpr std::uint32_t kFactor = vision::kPatchSize * vision::kMergeSize;

/// Two images in the layout; the context encodes only the second, as a
/// continuation whose first image is already in the cache would.
std::shared_ptr<qfn::QwenImageContext> Context() {
  auto prompt = std::make_shared<vision::Prompt>();
  prompt->tokens.assign(40, 7);
  prompt->stable_prefix_tokens = 30;
  prompt->shared_prefix_tokens = 4;
  prompt->rope.images = {{.offset = 5, .height = 2, .width = 3},
                         {.offset = 20, .height = 1, .width = 2}};
  prompt->cache_identity = {1, 2, 3, 4};
  prompt->encoder_identity = "encoder-v1";
  auto pixels = std::make_shared<gufo::core::Image>();
  pixels->width = 2 * kFactor;
  pixels->height = 1 * kFactor;
  pixels->pixels.resize(std::size_t{pixels->width} * pixels->height * 3);
  for (std::size_t at = 0; at < pixels->pixels.size(); ++at)
    pixels->pixels[at] = static_cast<std::uint8_t>(at * 31);
  vision::PreparedImage image;
  image.pixels = std::move(pixels);
  image.grid = prompt->rope.images[1];
  image.prefix_identity.fill(9);
  prompt->images.push_back(std::move(image));
  return std::make_shared<qfn::QwenImageContext>(std::move(prompt));
}

const vision::Prompt& PromptOf(const gufo::ext::TextPromptContext& context) {
  const auto* image = dynamic_cast<const qfn::QwenImageContext*>(&context);
  Require(image != nullptr && image->prompt != nullptr,
          "decode yields a Qwen image context");
  return *image->prompt;
}

void RequireRefused(const std::vector<std::uint8_t>& bytes,
                    const std::string& what) {
  try {
    (void)qfn::DecodeQwenImageContext(bytes, kMaxContext);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("refuses " + what);
}

/// Rewrites the little-endian u32 at `at`.
std::vector<std::uint8_t> WithU32(std::vector<std::uint8_t> bytes,
                                  std::size_t at, std::uint32_t value) {
  for (unsigned shift = 0, i = 0; shift < 32; shift += 8, ++i)
    bytes.at(at + i) = static_cast<std::uint8_t>(value >> shift);
  return bytes;
}

}  // namespace

int main() {
  try {
    const auto context = Context();
    const auto bytes = qfn::EncodeQwenImageContext(*context);
    const auto decoded = qfn::DecodeQwenImageContext(bytes, kMaxContext);
    const auto& sent = *context->prompt;
    const auto& got = PromptOf(*decoded);
    Require(got.tokens == sent.tokens &&
                got.stable_prefix_tokens == sent.stable_prefix_tokens &&
                got.shared_prefix_tokens == sent.shared_prefix_tokens &&
                got.rope == sent.rope &&
                got.cache_identity == sent.cache_identity &&
                got.encoder_identity == sent.encoder_identity &&
                got.images.size() == 1 &&
                got.images[0].grid == sent.images[0].grid &&
                got.images[0].prefix_identity ==
                    sent.images[0].prefix_identity &&
                got.images[0].pixels->width == sent.images[0].pixels->width &&
                got.images[0].pixels->height ==
                    sent.images[0].pixels->height &&
                got.images[0].pixels->pixels == sent.images[0].pixels->pixels,
            "the context round-trips exactly");
    Require(decoded->cache_identity == context->cache_identity &&
                decoded->cache_prefixes.size() == 1 &&
                context->cache_prefixes.size() == 1 &&
                decoded->cache_prefixes[0].token_count ==
                    context->cache_prefixes[0].token_count &&
                decoded->cache_prefixes[0].identity ==
                    context->cache_prefixes[0].identity,
            "the rebuilt context carries the same cache identities");
    Require(qfn::EncodeQwenImageContext(*decoded) == bytes,
            "re-encoding the rebuilt context gives the same bytes");

    for (std::size_t length = 0; length < bytes.size(); ++length)
      RequireRefused(std::vector<std::uint8_t>(bytes.begin(),
                                               bytes.begin() + length),
                     "a context truncated to " + std::to_string(length));
    auto trailing = bytes;
    trailing.push_back(0);
    RequireRefused(trailing, "trailing bytes");
    RequireRefused(WithU32(bytes, 0, 2), "an unknown format");

    // Byte offsets: format 0, identity length 4 and 4 bytes, encoder length
    // 12 and 10 bytes, prefixes 26 and 30, token count 34, 40 tokens, rope
    // count 198, two grids 202, image count 226, grid 230, prefix identity
    // 242, width 274, height 278, pixel length 282.
    constexpr std::size_t kRopeCount = 198;
    constexpr std::size_t kImageGrid = 230;
    constexpr std::size_t kWidth = 274;
    Require(bytes.size() == 286 + std::size_t{2} * kFactor * kFactor * 3,
            "the layout the offsets above assume");
    RequireRefused(WithU32(bytes, 34, kMaxContext + 1),
                   "more tokens than the context");
    RequireRefused(WithU32(bytes, kRopeCount + 4 + 12 + 8, 0),
                   "a layout grid with no width");
    // An image grid the layout does not hold: another offset, or another
    // size at the same offset.
    RequireRefused(WithU32(bytes, kImageGrid, 21),
                   "an image at an offset outside its layout");
    RequireRefused(WithU32(bytes, kImageGrid + 4, 2),
                   "an image whose grid differs from its layout's");
    // A width whose pixel count disagrees with the payload.
    RequireRefused(WithU32(bytes, kWidth, kFactor), "a bad pixel width");
    {
      // Dimensions that match the payload but not the grid: the image's
      // orientation swapped.
      auto swapped = WithU32(bytes, kWidth, 1 * kFactor);
      swapped = WithU32(swapped, kWidth + 4, 2 * kFactor);
      RequireRefused(swapped, "pixels sized for another grid");
    }
    bool refused = false;
    try {
      (void)qfn::EncodeQwenImageContext(gufo::ext::TextPromptContext{});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Require(refused, "encoding refuses a context that is not a Qwen one");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "PASS: qwen4exp image prompt contexts round-trip\n";
  return 0;
}
