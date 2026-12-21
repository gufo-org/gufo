#include "vision/prompt.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string>

namespace gufo::models::deepseek_v41_flash::vision {
namespace {

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hash, std::string_view text) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

/// The identity every image's hashes extend.
crypto::Sha256Hasher StartIdentity(std::string_view encoder_identity) {
  crypto::Sha256Hasher identity;
  HashText(identity, kPreprocessingVersion);
  HashText(identity, encoder_identity);
  return identity;
}

/// Extends `identity` by an image at its placement and records the prefix
/// identity that covers it.
void HashImage(crypto::Sha256Hasher& identity, PreparedImage& image) {
  HashU32(identity, image.offset);
  HashU32(identity, image.grid.width);
  HashU32(identity, image.grid.height);
  identity.Update(image.pixels->pixels);
  image.prefix_identity = identity.Digest();
}

/// Python's round(): to nearest, ties to even.
std::int64_t RoundHalfEven(double value) {
  const int mode = std::fegetround();
  std::fesetround(FE_TONEAREST);
  const double rounded = std::nearbyint(value);
  std::fesetround(mode);
  return static_cast<std::int64_t>(rounded);
}

std::uint32_t CeilDiv(std::uint64_t a, std::uint64_t b) {
  return static_cast<std::uint32_t>((a + b - 1) / b);
}

struct Size {
  std::uint64_t height;
  std::uint64_t width;
};

/// llm_grid.
Size LlmGrid(Size pixels) {
  return {CeilDiv(pixels.height / kPatchSize, kDownsample),
          CeilDiv(pixels.width / kPatchSize, kDownsample)};
}

std::uint64_t NumImageTokens(Size grid) {
  return grid.height * (grid.width + 1) + 2;
}

/// solve_resize_ratio, in the same double arithmetic.
Size SolveResizeRatio(double height, double width) {
  const double r = height / width;
  const double max_w = std::sqrt((kMaxImageTokens - 2) / r + 0.25) - 0.5;
  const double max_h = max_w * r;
  constexpr std::uint64_t cell = kPatchSize * kDownsample;
  if (max_w < 1.0)
    return {(kMaxImageTokens - 2) / 2 * cell, cell};
  if (max_h < 1.0)
    return {cell, (kMaxImageTokens - 3) * cell};
  const double beta = std::min(std::floor(max_w) * cell / width,
                               std::floor(max_h) * cell / height);
  return {static_cast<std::uint64_t>(std::floor(height * beta / kPatchSize)) *
              kPatchSize,
          static_cast<std::uint64_t>(std::floor(width * beta / kPatchSize)) *
              kPatchSize};
}

// Pillow's Resample.c for 8-bit RGB with the bicubic filter (a = -0.5): per
// axis, double coefficients normalized to sum 1, then rounded to 22-bit
// fixed point; horizontal pass first, each pass rounded and clipped to 8 bits.
constexpr int kPrecisionBits = 32 - 8 - 2;

double BicubicFilter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0)
    x = -x;
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0)
    return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

struct Coefficients {
  std::vector<int> first;
  std::vector<int> count;
  std::vector<std::int32_t> weights;  // [output][size]
  int size{0};
};

Coefficients Precompute(std::uint32_t input, std::uint32_t output) {
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = 2.0 * filter_scale;
  Coefficients c;
  c.size = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.first.resize(output);
  c.count.resize(output);
  c.weights.assign(std::size_t{output} * c.size, 0);
  std::vector<double> k(c.size);
  for (std::uint32_t xx = 0; xx < output; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filter_scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0)
      xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > static_cast<int>(input))
      xmax = static_cast<int>(input);
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      k[x] = BicubicFilter((x + xmin - center + 0.5) * ss);
      ww += k[x];
    }
    for (int x = 0; x < xmax; ++x) {
      if (ww != 0.0)
        k[x] /= ww;
      const double scaled = k[x] * (1 << kPrecisionBits);
      c.weights[std::size_t{xx} * c.size + x] =
          static_cast<std::int32_t>(k[x] < 0 ? -0.5 + scaled : 0.5 + scaled);
    }
    c.first[xx] = xmin;
    c.count[xx] = xmax;
  }
  return c;
}

std::uint8_t Clip8(std::int64_t value) {
  return static_cast<std::uint8_t>(
      std::clamp<std::int64_t>(value >> kPrecisionBits, 0, 255));
}

core::Image ResizeHorizontal(const core::Image& image, std::uint32_t width) {
  const auto c = Precompute(image.width, width);
  core::Image out{.width = width, .height = image.height};
  out.pixels.resize(std::size_t{width} * image.height * 3);
  for (std::uint32_t y = 0; y < image.height; ++y) {
    const std::uint8_t* row =
        image.pixels.data() + std::size_t{y} * image.width * 3;
    for (std::uint32_t x = 0; x < width; ++x) {
      const std::int32_t* k = c.weights.data() + std::size_t{x} * c.size;
      for (unsigned channel = 0; channel < 3; ++channel) {
        std::int64_t ss = std::int64_t{1} << (kPrecisionBits - 1);
        for (int i = 0; i < c.count[x]; ++i)
          ss +=
              std::int64_t{row[(static_cast<std::size_t>(c.first[x]) + i) * 3 +
                               channel]} *
              k[i];
        out.pixels[(std::size_t{y} * width + x) * 3 + channel] = Clip8(ss);
      }
    }
  }
  return out;
}

core::Image ResizeVertical(const core::Image& image, std::uint32_t height) {
  const auto c = Precompute(image.height, height);
  core::Image out{.width = image.width, .height = height};
  out.pixels.resize(std::size_t{image.width} * height * 3);
  const std::size_t stride = std::size_t{image.width} * 3;
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::int32_t* k = c.weights.data() + std::size_t{y} * c.size;
    for (std::size_t x = 0; x < stride; ++x) {
      std::int64_t ss = std::int64_t{1} << (kPrecisionBits - 1);
      for (int i = 0; i < c.count[y]; ++i)
        ss +=
            std::int64_t{
                image.pixels[(static_cast<std::size_t>(c.first[y]) + i) *
                                 stride +
                             x]} *
            k[i];
      out.pixels[std::size_t{y} * stride + x] = Clip8(ss);
    }
  }
  return out;
}

/// Image.resize(size, BICUBIC): an unchanged axis is not resampled.
core::Image ResizeBicubicPil(const core::Image& image, std::uint32_t width,
                             std::uint32_t height) {
  if (width == image.width && height == image.height)
    return image;
  if (width == image.width)
    return ResizeVertical(image, height);
  const core::Image horizontal = ResizeHorizontal(image, width);
  return height == image.height ? horizontal
                                : ResizeVertical(horizontal, height);
}

}  // namespace

ImageGrid PlanGrid(std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0)
    throw std::invalid_argument("image has no pixels");
  double w = width, h = height;
  if (w * h < kMinPixels) {
    const double ratio = std::pow(kMinPixels / (w * h), 0.5);
    w = std::trunc(w * ratio);
    h = std::trunc(h * ratio);
  }
  if (w < 1 || h < 1)
    throw std::invalid_argument("image is too narrow");
  Size best{CeilDiv(static_cast<std::uint64_t>(h), kPatchSize) * kPatchSize,
            CeilDiv(static_cast<std::uint64_t>(w), kPatchSize) * kPatchSize};
  Size grid = LlmGrid(best);
  if (NumImageTokens(grid) > kMaxImageTokens) {
    best = SolveResizeRatio(h, w);
    grid = LlmGrid(best);
    if (NumImageTokens(grid) > kMaxImageTokens || best.height == 0 ||
        best.width == 0)
      throw std::logic_error("image grid exceeds its token budget");
  }
  return {
      .width = static_cast<std::uint32_t>(best.width),
      .height = static_cast<std::uint32_t>(best.height),
      .vit_width = static_cast<std::uint32_t>(best.width / kPatchSize),
      .vit_height = static_cast<std::uint32_t>(best.height / kPatchSize),
      .llm_width = static_cast<std::uint32_t>(grid.width),
      .llm_height = static_cast<std::uint32_t>(grid.height),
  };
}

core::Image PadImage(const core::Image& image, const ImageGrid& grid) {
  // ImageOps.contain, then pad: the resized image is pasted centred.
  std::uint32_t width = grid.width, height = grid.height;
  const double image_ratio = static_cast<double>(image.width) / image.height;
  const double target_ratio = static_cast<double>(grid.width) / grid.height;
  if (image_ratio > target_ratio) {
    height = static_cast<std::uint32_t>(RoundHalfEven(
        static_cast<double>(image.height) / image.width * grid.width));
  } else if (image_ratio < target_ratio) {
    width = static_cast<std::uint32_t>(RoundHalfEven(
        static_cast<double>(image.width) / image.height * grid.height));
  }
  if (width == 0 || height == 0)
    throw std::invalid_argument("image resizes to no pixels");
  const core::Image resized = ResizeBicubicPil(image, width, height);
  if (width == grid.width && height == grid.height)
    return resized;
  core::Image out{.width = grid.width, .height = grid.height};
  out.pixels.assign(std::size_t{grid.width} * grid.height * 3, 127);
  const std::uint32_t x = width != grid.width
                              ? static_cast<std::uint32_t>(
                                    RoundHalfEven((grid.width - width) * 0.5))
                              : 0;
  const std::uint32_t y =
      width != grid.width ? 0
                          : static_cast<std::uint32_t>(
                                RoundHalfEven((grid.height - height) * 0.5));
  for (std::uint32_t row = 0; row < height; ++row) {
    std::copy_n(
        resized.pixels.begin() + std::size_t{row} * width * 3,
        std::size_t{width} * 3,
        out.pixels.begin() + (std::size_t{y + row} * grid.width + x) * 3);
  }
  return out;
}

std::span<const std::uint8_t> Prompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->offset < token_count)
      return image->prefix_identity;
  }
  return {};
}

std::size_t Prompt::Expanded(std::size_t rendered) const {
  std::size_t position = rendered;
  for (const auto& image : images) {
    if (image.rendered_offset < rendered)
      position += image.grid.Tokens() - 1;
  }
  return position;
}

Prompt Expand(
    std::span<const int> rendered,
    std::span<const std::shared_ptr<const std::vector<std::uint8_t>>> images,
    std::string_view encoder_identity, std::uint32_t max_context) {
  if (!images.empty() && encoder_identity.empty())
    throw std::invalid_argument(
        "image input requires DeepSeek V4.1's --mmproj vision sidecar");
  const auto placeholders = std::ranges::count(rendered, kImageToken);
  if (placeholders != static_cast<std::ptrdiff_t>(images.size()))
    throw std::invalid_argument(
        "rendered prompt has " + std::to_string(placeholders) +
        " image placeholders for " + std::to_string(images.size()) + " images");
  Prompt prompt;
  auto identity = StartIdentity(encoder_identity);
  std::size_t next = 0;
  for (std::size_t i = 0; i < rendered.size(); ++i) {
    if (rendered[i] != kImageToken) {
      prompt.tokens.push_back(rendered[i]);
      continue;
    }
    const auto& bytes = images[next++];
    if (!bytes)
      throw std::invalid_argument("image has no data");
    const core::Image decoded = core::DecodeImage(*bytes);
    const ImageGrid grid = PlanGrid(decoded.width, decoded.height);
    auto pixels = std::make_shared<const core::Image>(PadImage(decoded, grid));
    const auto offset = static_cast<std::uint32_t>(prompt.tokens.size());
    prompt.tokens.insert(prompt.tokens.end(), grid.Tokens(), kImageToken);
    prompt.images.push_back(
        {std::move(pixels), grid, offset, static_cast<std::uint32_t>(i), {}});
    HashImage(identity, prompt.images.back());
  }
  if (prompt.tokens.size() >= max_context)
    throw std::length_error(
        "prompt exceeds the " + std::to_string(max_context) +
        "-token context; increase --context or shorten the conversation");
  if (!prompt.images.empty()) {
    const auto digest = identity.Finish();
    prompt.cache_identity.assign(digest.begin(), digest.end());
    prompt.encoder_identity = encoder_identity;
  }
  return prompt;
}

std::optional<Prompt> Realign(const Prompt& prompt, std::span<const int> tokens,
                              std::size_t common, std::size_t seam,
                              std::size_t aligned_seam) {
  if (!prompt.images.empty() && prompt.encoder_identity.empty())
    return std::nullopt;
  // The first run of exactly `count` image tokens at or after `from`.
  const auto find_run = [&](std::size_t from,
                            std::size_t count) -> std::optional<std::size_t> {
    const auto end = std::min(aligned_seam, tokens.size());
    for (std::size_t i = from; i + count <= end; ++i) {
      if (tokens[i] != kImageToken || (i != 0 && tokens[i - 1] == kImageToken))
        continue;
      std::size_t last = i;
      while (last < end && tokens[last] == kImageToken)
        ++last;
      if (last - i == count)
        return i;
      i = last;
    }
    return std::nullopt;
  };
  Prompt out;
  out.tokens.assign(tokens.begin(), tokens.end());
  out.encoder_identity = prompt.encoder_identity;
  auto identity = StartIdentity(prompt.encoder_identity);
  std::size_t from = common;  // where the next replaced image may begin
  std::size_t collapsed = 0;  // image tokens before it, less placeholders
  for (const auto& image : prompt.images) {
    const std::size_t count = image.grid.Tokens();
    std::size_t offset = image.offset;
    if (offset + count > common && offset < seam) {
      if (offset < common || offset + count > seam)
        return std::nullopt;
      const auto at = find_run(from, count);
      if (!at)
        return std::nullopt;
      offset = *at;
      from = *at + count;
    } else if (offset >= seam) {
      offset = offset - seam + aligned_seam;
    }
    if (offset + count > out.tokens.size() ||
        !std::all_of(
            out.tokens.begin() + static_cast<std::ptrdiff_t>(offset),
            out.tokens.begin() + static_cast<std::ptrdiff_t>(offset + count),
            [](int token) { return token == kImageToken; }))
      return std::nullopt;
    auto& moved = out.images.emplace_back(image);
    moved.offset = static_cast<std::uint32_t>(offset);
    moved.rendered_offset = static_cast<std::uint32_t>(offset - collapsed);
    collapsed += count - 1;
    HashImage(identity, moved);
  }
  if (!out.images.empty()) {
    const auto digest = identity.Finish();
    out.cache_identity.assign(digest.begin(), digest.end());
  }
  return out;
}

namespace {

constexpr std::uint32_t kPromptFormat = 1;

}  // namespace

std::vector<std::uint8_t> EncodePrompt(const Prompt& prompt) {
  std::vector<std::uint8_t> out;
  // The pixels dominate: one allocation instead of repeated growth.
  std::size_t capacity =
      32 + prompt.cache_identity.size() + prompt.tokens.size() * 4;
  for (const auto& image : prompt.images)
    capacity += 64 + (image.pixels ? image.pixels->pixels.size() : 0);
  out.reserve(capacity);
  const auto u32 = [&](std::uint64_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("DeepSeek prompt context is too large");
    for (unsigned shift = 0; shift < 32; shift += 8)
      out.push_back(static_cast<std::uint8_t>(value >> shift));
  };
  u32(kPromptFormat);
  u32(prompt.cache_identity.size());
  out.insert(out.end(), prompt.cache_identity.begin(),
             prompt.cache_identity.end());
  u32(prompt.tokens.size());
  for (const int token : prompt.tokens)
    u32(static_cast<std::uint32_t>(token));
  u32(prompt.images.size());
  for (const auto& image : prompt.images) {
    if (image.pixels == nullptr)
      throw std::invalid_argument(
          "DeepSeek prompt context image has no pixels");
    u32(image.offset);
    u32(image.rendered_offset);
    for (const auto value :
         {image.grid.width, image.grid.height, image.grid.vit_width,
          image.grid.vit_height, image.grid.llm_width, image.grid.llm_height})
      u32(value);
    out.insert(out.end(), image.prefix_identity.begin(),
               image.prefix_identity.end());
    u32(image.pixels->pixels.size());
    out.insert(out.end(), image.pixels->pixels.begin(),
               image.pixels->pixels.end());
  }
  return out;
}

Prompt DecodePrompt(std::span<const std::uint8_t> bytes,
                    std::uint32_t max_context) {
  std::size_t at = 0;
  const auto span = [&](std::size_t size) {
    if (bytes.size() - at < size)
      throw std::invalid_argument("DeepSeek prompt context is truncated");
    const auto result = bytes.subspan(at, size);
    at += size;
    return result;
  };
  const auto u32 = [&] {
    const auto raw = span(4);
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
      value |= std::uint32_t{raw[i]} << (8 * i);
    return value;
  };
  if (u32() != kPromptFormat)
    throw std::invalid_argument("DeepSeek prompt context format is unknown");
  Prompt prompt;
  const auto identity = span(u32());
  prompt.cache_identity.assign(identity.begin(), identity.end());
  const auto token_count = u32();
  if (token_count == 0 || token_count >= max_context)
    throw std::invalid_argument("DeepSeek prompt context tokens are invalid");
  prompt.tokens.resize(token_count);
  for (auto& token : prompt.tokens)
    token = static_cast<int>(u32());
  const auto image_count = u32();
  if (image_count == 0 || image_count > token_count ||
      prompt.cache_identity.size() != 32)
    throw std::invalid_argument("DeepSeek prompt context images are invalid");
  prompt.images.resize(image_count);
  std::size_t next = 0;  // first position after the previous image
  std::size_t rendered = 0;
  for (std::size_t i = 0; i < prompt.images.size(); ++i) {
    auto& image = prompt.images[i];
    image.offset = u32();
    image.rendered_offset = u32();
    auto& grid = image.grid;
    for (auto* value : {&grid.width, &grid.height, &grid.vit_width,
                        &grid.vit_height, &grid.llm_width, &grid.llm_height})
      *value = u32();
    const auto prefix = span(image.prefix_identity.size());
    std::copy(prefix.begin(), prefix.end(), image.prefix_identity.begin());
    // As PlanGrid derives them, and the span Expand writes: the placeholder
    // tokens at the image's own rendered position, after the previous image.
    const std::uint64_t end = std::uint64_t{image.offset} + grid.Tokens();
    const bool grid_valid =
        // Bounded first, so the products below cannot wrap: an image of
        // kMaxImageTokens has at most that many rows or columns of tokens.
        grid.vit_width != 0 && grid.vit_height != 0 &&
        grid.vit_width <= kMaxImageTokens * kDownsample &&
        grid.vit_height <= kMaxImageTokens * kDownsample &&
        grid.width == grid.vit_width * kPatchSize &&
        grid.height == grid.vit_height * kPatchSize &&
        grid.llm_width == (grid.vit_width + kDownsample - 1) / kDownsample &&
        grid.llm_height == (grid.vit_height + kDownsample - 1) / kDownsample &&
        grid.Tokens() <= kMaxImageTokens;
    if (!grid_valid || image.offset < next || end > token_count ||
        (i != 0 && image.rendered_offset <= rendered) ||
        image.rendered_offset > image.offset ||
        !std::all_of(prompt.tokens.begin() + image.offset,
                     prompt.tokens.begin() + static_cast<std::ptrdiff_t>(end),
                     [](int token) { return token == kImageToken; }))
      throw std::invalid_argument("DeepSeek prompt context image is invalid");
    next = end;
    rendered = image.rendered_offset;
    auto pixels = std::make_shared<core::Image>();
    pixels->width = grid.width;
    pixels->height = grid.height;
    const auto data = span(u32());
    if (data.size() != std::uint64_t{grid.width} * grid.height * 3)
      throw std::invalid_argument("DeepSeek prompt context pixels are invalid");
    pixels->pixels.assign(data.begin(), data.end());
    image.pixels = std::move(pixels);
  }
  if (at != bytes.size())
    throw std::invalid_argument("DeepSeek prompt context has trailing bytes");
  return prompt;
}

}  // namespace gufo::models::deepseek_v41_flash::vision
