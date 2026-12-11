#include "src/families/qwen/qwen4exp_engine/image_context.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gufo::models::qwen4exp {
namespace {

constexpr std::uint32_t kQwenImageContextFormat = 1;
constexpr std::uint32_t kResizeFactor =
    models::qwen::vision::kPatchSize * models::qwen::vision::kMergeSize;

}  // namespace

std::vector<std::uint8_t> EncodeQwenImageContext(
    const ext::TextPromptContext& context) {
  const auto* image = dynamic_cast<const QwenImageContext*>(&context);
  if (image == nullptr || image->prompt == nullptr || image->dflash2)
    throw std::invalid_argument("invalid Qwen prompt context");
  const auto& prompt = *image->prompt;
  std::vector<std::uint8_t> out;
  // The pixels dominate: one allocation instead of repeated growth.
  std::size_t capacity =
      64 + prompt.cache_identity.size() + prompt.encoder_identity.size() +
      prompt.tokens.size() * 4 + prompt.rope.images.size() * 12;
  for (const auto& value : prompt.images) {
    capacity += 64 + value.prefix_identity.size() +
                (value.pixels != nullptr ? value.pixels->pixels.size() : 0);
  }
  out.reserve(capacity);
  const auto u32 = [&](std::uint64_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Qwen prompt context is too large");
    for (unsigned shift = 0; shift < 32; shift += 8)
      out.push_back(static_cast<std::uint8_t>(value >> shift));
  };
  const auto bytes = [&](std::span<const std::uint8_t> value) {
    u32(value.size());
    out.insert(out.end(), value.begin(), value.end());
  };
  const auto grid = [&](const models::qwen::vision::ImageGrid& value) {
    u32(value.offset);
    u32(value.height);
    u32(value.width);
  };
  u32(kQwenImageContextFormat);
  bytes(prompt.cache_identity);
  bytes({reinterpret_cast<const std::uint8_t*>(prompt.encoder_identity.data()),
         prompt.encoder_identity.size()});
  u32(prompt.stable_prefix_tokens);
  u32(prompt.shared_prefix_tokens);
  u32(prompt.tokens.size());
  for (const auto token : prompt.tokens)
    u32(token);
  u32(prompt.rope.images.size());
  for (const auto& value : prompt.rope.images)
    grid(value);
  u32(prompt.images.size());
  for (const auto& value : prompt.images) {
    if (value.pixels == nullptr)
      throw std::invalid_argument("Qwen prompt context image has no pixels");
    grid(value.grid);
    out.insert(out.end(), value.prefix_identity.begin(),
               value.prefix_identity.end());
    u32(value.pixels->width);
    u32(value.pixels->height);
    bytes(value.pixels->pixels);
  }
  return out;
}

std::shared_ptr<const ext::TextPromptContext> DecodeQwenImageContext(
    std::span<const std::uint8_t> bytes, std::uint32_t max_context) {
  std::size_t offset = 0;
  const auto span = [&](std::size_t size) {
    if (bytes.size() - offset < size)
      throw std::invalid_argument("Qwen prompt context is truncated");
    const auto result = bytes.subspan(offset, size);
    offset += size;
    return result;
  };
  const auto u32 = [&]() {
    const auto raw = span(4);
    std::uint32_t value = 0;
    for (unsigned shift = 0, i = 0; shift < 32; shift += 8, ++i)
      value |= std::uint32_t{raw[i]} << shift;
    return value;
  };
  const auto grid = [&]() {
    models::qwen::vision::ImageGrid value;
    value.offset = u32();
    value.height = u32();
    value.width = u32();
    return value;
  };
  if (u32() != kQwenImageContextFormat)
    throw std::invalid_argument("Qwen prompt context format is unknown");
  auto prompt = std::make_shared<models::qwen::vision::Prompt>();
  const auto identity = span(u32());
  prompt->cache_identity.assign(identity.begin(), identity.end());
  const auto encoder = span(u32());
  prompt->encoder_identity.assign(encoder.begin(), encoder.end());
  prompt->stable_prefix_tokens = u32();
  prompt->shared_prefix_tokens = u32();
  const auto token_count = u32();
  if (token_count == 0 || token_count > max_context ||
      prompt->stable_prefix_tokens > token_count ||
      prompt->shared_prefix_tokens > token_count)
    throw std::invalid_argument("Qwen prompt context tokens are invalid");
  prompt->tokens.resize(token_count);
  for (auto& token : prompt->tokens)
    token = u32();
  const auto rope_count = u32();
  if (rope_count > token_count)
    throw std::invalid_argument("Qwen prompt context layout is invalid");
  prompt->rope.images.resize(rope_count);
  for (auto& value : prompt->rope.images)
    value = grid();
  prompt->rope.Validate(max_context);
  const auto image_count = u32();
  if (image_count == 0 || image_count > rope_count)
    throw std::invalid_argument("Qwen prompt context images are invalid");
  prompt->images.resize(image_count);
  // The images to encode are some of the layout's, in its order.
  std::size_t layout = 0;
  for (auto& value : prompt->images) {
    value.grid = grid();
    while (layout < rope_count && prompt->rope.images[layout] != value.grid)
      ++layout;
    if (layout++ == rope_count)
      throw std::invalid_argument(
          "Qwen prompt context image is not in its layout");
    const auto prefix = span(value.prefix_identity.size());
    std::copy(prefix.begin(), prefix.end(), value.prefix_identity.begin());
    auto image = std::make_shared<core::Image>();
    image->width = u32();
    image->height = u32();
    const auto pixels = span(u32());
    // As Prepare derives the grid from the resized image.
    if (std::uint64_t{image->width} * image->height * 3 != pixels.size() ||
        image->height / kResizeFactor != value.grid.height ||
        image->width / kResizeFactor != value.grid.width)
      throw std::invalid_argument("Qwen prompt context pixels are invalid");
    image->pixels.assign(pixels.begin(), pixels.end());
    value.pixels = std::move(image);
  }
  if (offset != bytes.size())
    throw std::invalid_argument("Qwen prompt context has trailing bytes");
  return std::make_shared<QwenImageContext>(std::move(prompt));
}

}  // namespace gufo::models::qwen4exp
