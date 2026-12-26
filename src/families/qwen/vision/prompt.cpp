#include "src/families/qwen/vision/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/vision/image_cache.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/model/prompt_too_long.hpp"

namespace gufo::models::qwen::vision {
namespace {
constexpr std::uint32_t kResizeFactor = kPatchSize * kMergeSize;
constexpr std::uint32_t kMinPixels = 65536;
constexpr std::uint32_t kMaxPixels = 16777216;
constexpr std::uint32_t kLowDetailMaxSide = 512;

std::uint32_t RoundEven(double x) {
  const double floor = std::floor(x);
  const double part = x - floor;
  return static_cast<std::uint32_t>(
      floor +
      (part > 0.5 || (part == 0.5 && (static_cast<std::uint32_t>(floor) & 1))));
}

double Cubic(double x) {
  x = std::abs(x);
  if (x < 1)
    return ((1.5 * x - 2.5) * x) * x + 1;
  if (x < 2)
    return (((-0.5 * x + 2.5) * x - 4) * x) + 2;
  return 0;
}

struct Filter {
  std::uint32_t begin;
  std::vector<std::int16_t> weights;
};

struct FilterBank {
  std::vector<Filter> rows;
  unsigned precision{0};
};

FilterBank Filters(std::uint32_t input, std::uint32_t output) {
  const double scale = static_cast<double>(input) / output;
  const double antialias = std::max(scale, 1.0);
  const double support = antialias * 2;
  FilterBank filters;
  filters.rows.reserve(output);
  std::vector<std::vector<double>> coefficients;
  coefficients.reserve(output);
  double maximum = 0;
  for (std::uint32_t i = 0; i < output; ++i) {
    const double center = (i + 0.5) * scale;
    const auto begin = std::max(0, static_cast<int>(center - support + 0.5));
    const auto end = std::min(static_cast<int>(input),
                              static_cast<int>(center + support + 0.5));
    Filter filter{static_cast<std::uint32_t>(begin), {}};
    auto& weights = coefficients.emplace_back();
    double sum = 0;
    for (int j = begin; j < end; ++j) {
      const double weight = Cubic((j + 0.5 - center) / antialias);
      weights.push_back(weight);
      sum += weight;
    }
    for (auto& weight : weights) {
      weight /= sum;
      maximum = std::max(maximum, weight);
    }
    filters.rows.push_back(std::move(filter));
  }
  // PyTorch's uint8 antialiased resize quantizes each axis' coefficients
  // to int16, choosing one shared precision for that axis.
  for (; filters.precision < 22; ++filters.precision) {
    if (static_cast<int>(0.5 + maximum * (1U << (filters.precision + 1))) >=
        (1 << 15))
      break;
  }
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    for (const auto weight : coefficients[i]) {
      const double scaled = weight * (1U << filters.precision);
      filters.rows[i].weights.push_back(
          static_cast<std::int16_t>(scaled < 0 ? scaled - 0.5 : scaled + 0.5));
    }
  }
  return filters;
}

// Rounds the sums of one output row. The weights of a pixel add up to
// 1 << precision, at most 1 << 22, so that its sums fit 32 bits.
void StorePixels(std::span<const std::int32_t> sums, unsigned precision,
                 std::uint8_t* output) {
  for (std::size_t i = 0; i < sums.size(); ++i)
    output[i] =
        static_cast<std::uint8_t>(std::clamp(sums[i] >> precision, 0, 255));
}

// Runs `resize(begin, end)` over all output rows, on several threads if they
// take more than about a millisecond.
template<typename Function>
void ForRows(std::uint32_t rows, std::size_t products, const Function& resize) {
  constexpr std::size_t kProductsPerThread = 4'000'000;
  const auto threads = static_cast<std::uint32_t>(std::clamp<std::size_t>(
      products / kProductsPerThread, 1,
      std::clamp(std::thread::hardware_concurrency(), 1U, 8U)));
  const auto row = [&](std::uint32_t thread) {
    return static_cast<std::uint32_t>(std::uint64_t{rows} * thread / threads);
  };
  std::vector<std::jthread> workers;
  workers.reserve(threads - 1);
  for (std::uint32_t i = 1; i < threads; ++i)
    workers.emplace_back([&, i] { resize(row(i), row(i + 1)); });
  resize(0, row(1));
}

core::Image ResizeWidth(const core::Image& image, std::uint32_t width) {
  const auto filters = Filters(image.width, width);
  core::Image resized{width, image.height, {}};
  resized.pixels.resize(std::size_t{width} * image.height * 3);
  const auto taps = filters.rows[width / 2].weights.size();
  ForRows(image.height, resized.pixels.size() * taps,
          [&](std::uint32_t begin, std::uint32_t end) {
            std::vector<std::int32_t> sums(std::size_t{width} * 3);
            for (std::uint32_t y = begin; y < end; ++y) {
              const auto* row = &image.pixels[std::size_t{y} * image.width * 3];
              for (std::uint32_t x = 0; x < width; ++x) {
                const auto& filter = filters.rows[x];
                const auto* pixel = row + std::size_t{filter.begin} * 3;
                std::int32_t red = 1 << (filters.precision - 1);
                std::int32_t green = red, blue = red;
                for (const std::int32_t weight : filter.weights) {
                  red += pixel[0] * weight;
                  green += pixel[1] * weight;
                  blue += pixel[2] * weight;
                  pixel += 3;
                }
                sums[x * 3] = red;
                sums[x * 3 + 1] = green;
                sums[x * 3 + 2] = blue;
              }
              StorePixels(sums, filters.precision,
                          &resized.pixels[y * sums.size()]);
            }
          });
  return resized;
}

core::Image ResizeHeight(const core::Image& image, std::uint32_t height) {
  const auto filters = Filters(image.height, height);
  core::Image resized{image.width, height, {}};
  resized.pixels.resize(std::size_t{image.width} * height * 3);
  const auto taps = filters.rows[height / 2].weights.size();
  ForRows(height, resized.pixels.size() * taps,
          [&](std::uint32_t begin, std::uint32_t end) {
            std::vector<std::int32_t> sums(std::size_t{image.width} * 3);
            for (std::uint32_t y = begin; y < end; ++y) {
              const auto& filter = filters.rows[y];
              const auto* row = &image.pixels[filter.begin * sums.size()];
              std::ranges::fill(sums, 1 << (filters.precision - 1));
              for (const std::int32_t weight : filter.weights) {
                for (std::size_t i = 0; i < sums.size(); ++i)
                  sums[i] += row[i] * weight;
                row += sums.size();
              }
              StorePixels(sums, filters.precision,
                          &resized.pixels[y * sums.size()]);
            }
          });
  return resized;
}

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

crypto::Sha256Hasher StartIdentity(std::string_view encoder_identity) {
  crypto::Sha256Hasher identity;
  constexpr auto version = kImagePreprocessingVersion;
  identity.Update(
      {reinterpret_cast<const std::uint8_t*>(version.data()), version.size()});
  identity.Update(
      {reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
       encoder_identity.size()});
  return identity;
}

void HashImage(crypto::Sha256Hasher& identity, const ImageGrid& grid,
               const core::Image& pixels) {
  HashU32(identity, grid.offset);
  HashU32(identity, grid.height);
  HashU32(identity, grid.width);
  identity.Update(pixels.pixels);
}

// The first run of exactly `count` image pads in `tokens` at or after `from`.
std::optional<std::size_t> FindPadRun(
    std::span<const tokenization::TokenId> tokens, std::size_t from,
    std::size_t count) {
  for (std::size_t i = from; i + count <= tokens.size(); ++i) {
    if (tokens[i] != kImageToken || (i != 0 && tokens[i - 1] == kImageToken))
      continue;
    std::size_t end = i;
    while (end < tokens.size() && tokens[end] == kImageToken)
      ++end;
    if (end - i == count)
      return i;
    i = end;
  }
  return std::nullopt;
}

// End of the leading "<|im_start|>system\n...<|im_end|>\n" turns, which new
// conversations repeat: Qwen4 opens with its own reasoning-effort turn
// before the client's system message, and tools render into a system turn.
// Client text never encodes to the framing tokens.
std::size_t LeadingSystemTokens(const tokenization::QwenTokenizer& tokenizer,
                                std::span<const tokenization::TokenId> tokens,
                                const tokenization::TokenizerOptions& options) {
  const auto start = tokenizer.FindSpecialToken(tokenization::kImStart);
  const auto end = tokenizer.FindSpecialToken(tokenization::kImEnd);
  const auto role = tokenizer.Encode("system", options);
  const auto newline = tokenizer.Encode("\n", options);
  if (!start || !end || role.empty())
    return 0;
  std::size_t done = 0, at = 0;
  while (tokens.size() > at + role.size() + 1 && tokens[at] == *start &&
         std::ranges::equal(tokens.subspan(at + 1, role.size()), role)) {
    const auto it = std::ranges::find(tokens.subspan(at), *end);
    if (it == tokens.end())
      break;
    done = static_cast<std::size_t>(it - tokens.begin()) + 1;
    at = done;
    if (tokens.size() >= at + newline.size() &&
        std::ranges::equal(tokens.subspan(at, newline.size()), newline))
      at += newline.size();
    done = at;
  }
  return done;
}
}  // namespace

std::array<std::int32_t, 3> RopeLayout::Position(std::uint32_t physical) const {
  std::int64_t delta = 0;
  for (const auto& image : images) {
    if (physical < image.offset)
      break;
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (physical - image.offset < count) {
      const auto start = static_cast<std::int32_t>(image.offset + delta);
      const auto index = physical - image.offset;
      return {start, start + static_cast<std::int32_t>(index / image.width),
              start + static_cast<std::int32_t>(index % image.width)};
    }
    delta += static_cast<std::int64_t>(std::max(image.height, image.width)) -
             static_cast<std::int64_t>(count);
  }
  const auto value = static_cast<std::int32_t>(physical + delta);
  return {value, value, value};
}

std::int32_t RopeLayout::Delta() const {
  const auto end = PrefixLength();
  return Position(end)[0] - static_cast<std::int32_t>(end);
}

std::uint32_t RopeLayout::PrefixLength() const {
  if (images.empty())
    return 0;
  const auto& last = images.back();
  return last.offset + last.height * last.width;
}

RopeLayout RopeLayout::Prefix(std::uint32_t token_count) const {
  RopeLayout prefix;
  for (const auto& image : images) {
    if (image.offset >= token_count)
      break;
    prefix.images.push_back(image);
  }
  return prefix;
}

std::span<const std::uint8_t> Prompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->grid.offset < token_count)
      return image->prefix_identity;
  }
  return {};
}

void RopeLayout::Validate(std::uint32_t max_context) const {
  // Every non-overlapping image occupies at least one context position.
  if (images.size() > max_context)
    throw std::invalid_argument("image grids exceed model context");
  std::uint64_t previous_end = 0;
  for (const auto& image : images) {
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (image.height == 0 || image.width == 0 || image.offset < previous_end ||
        std::uint64_t{image.offset} + count > max_context ||
        max_context > static_cast<std::uint32_t>(
                          std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("invalid image position layout");
    }
    previous_end = image.offset + count;
  }
}

core::Image ResizeImage(core::Image image,
                        tokenization::ChatMessage::ImageDetail detail) {
  if (image.width == 0 || image.height == 0 ||
      std::uint64_t{image.width} * image.height > core::kMaxImagePixels ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3 ||
      static_cast<double>(std::max(image.width, image.height)) /
              std::min(image.width, image.height) >
          200) {
    throw std::invalid_argument("invalid image dimensions or aspect ratio");
  }
  std::uint32_t height =
      RoundEven(static_cast<double>(image.height) / kResizeFactor) *
      kResizeFactor;
  std::uint32_t width =
      RoundEven(static_cast<double>(image.width) / kResizeFactor) *
      kResizeFactor;
  const auto raise_to_minimum = [&] {
    const double beta =
        std::sqrt(static_cast<double>(kMinPixels) /
                  (static_cast<double>(image.width) * image.height));
    height = static_cast<std::uint32_t>(
                 std::ceil(image.height * beta / kResizeFactor)) *
             kResizeFactor;
    width = static_cast<std::uint32_t>(
                std::ceil(image.width * beta / kResizeFactor)) *
            kResizeFactor;
  };
  const auto rounded_pixels = std::uint64_t{height} * width;
  if (rounded_pixels > kMaxPixels) {
    const double beta =
        std::sqrt(static_cast<double>(image.width) * image.height / kMaxPixels);
    height = std::max(kResizeFactor, static_cast<std::uint32_t>(std::floor(
                                         image.height / beta / kResizeFactor)) *
                                         kResizeFactor);
    width = std::max(kResizeFactor, static_cast<std::uint32_t>(std::floor(
                                        image.width / beta / kResizeFactor)) *
                                        kResizeFactor);
  } else if (rounded_pixels < kMinPixels) {
    raise_to_minimum();
  }
  if (detail == tokenization::ChatMessage::ImageDetail::kLow &&
      (width > kLowDetailMaxSide || height > kLowDetailMaxSide)) {
    // A floating-point scale can land just below 512 on the longest side and
    // floor it to 480, so the bound uses integer arithmetic.
    const std::uint64_t longest = std::max(image.width, image.height);
    const auto bound = [&](std::uint32_t side) {
      const auto scaled = static_cast<std::uint32_t>(
          std::uint64_t{side} * kLowDetailMaxSide / longest);
      return std::max(kResizeFactor, scaled / kResizeFactor * kResizeFactor);
    };
    const auto automatic_height = height;
    const auto automatic_width = width;
    height = bound(image.height);
    width = bound(image.width);
    // For extreme aspect ratios the model's minimum overrides the bound, but
    // rounding that minimum up must not make 'low' larger than 'auto'.
    if (std::uint64_t{height} * width < kMinPixels) {
      raise_to_minimum();
      if (std::uint64_t{height} * width >
          std::uint64_t{automatic_height} * automatic_width) {
        height = automatic_height;
        width = automatic_width;
      }
    }
  }
  if (width == image.width && height == image.height)
    return image;
  // A filter between equal sizes keeps every pixel.
  if (width == image.width)
    return ResizeHeight(image, height);
  auto resized = ResizeWidth(image, width);
  return height == image.height ? resized : ResizeHeight(resized, height);
}

Prompt Prepare(const tokenization::QwenTokenizer& tokenizer,
               std::span<const tokenization::ChatMessage> messages,
               std::span<const tokenization::ChatTool> tools,
               const tokenization::ChatTemplateOptions& options,
               std::string_view encoder_identity, std::uint32_t max_context,
               ImageCache* image_cache) {
  std::vector<std::size_t> offsets;
  std::vector<tokenization::ContentSpan> content_spans;
  std::size_t stable_prefix_bytes = 0;
  std::string error;
  std::vector<const tokenization::ChatMessage*> rendered_order;
  const auto rendered = tokenization::QwenChatTemplate::Render(
      messages, tools, options, &error, &offsets, &stable_prefix_bytes,
      &content_spans, &rendered_order);
  if (!rendered)
    throw std::invalid_argument(error);
  Prompt prompt;
  tokenization::TokenizerOptions tok_options;
  tok_options.add_bos = false;
  tok_options.add_eos = false;
  tok_options.parse_special_tokens = true;
  const auto append = [&](std::size_t begin, std::size_t end) {
    auto tokens = tokenization::QwenChatTemplate::EncodeRendered(
        tokenizer, *rendered, begin, end, content_spans, tok_options,
        options.dialect);
    if (tokens.size() > max_context - prompt.tokens.size()) {
      // Tokenization stops at the first part that overflows, so the count is
      // a lower bound. The scheduler rejects a prompt that fills the context.
      throw core::PromptTooLong(
          prompt.tokens.size() + tokens.size(),
          max_context == 0 ? 0 : max_context - 1,
          "prompt exceeds the " + std::to_string(max_context) +
              "-token context; increase --context or shorten the "
              "conversation");
    }
    prompt.tokens.insert(prompt.tokens.end(), tokens.begin(), tokens.end());
  };
  auto identity = StartIdentity(encoder_identity);
  std::size_t cursor = 0;
  std::size_t index = 0;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto& message =
        rendered_order.empty() ? messages[i] : *rendered_order[i];
    for (const auto& image : message.images) {
      if (encoder_identity.empty()) {
        throw std::invalid_argument(
            "image input requires the model's matching mmproj");
      }
      if (index >= offsets.size())
        throw std::logic_error("image rendering lost a part");
      append(cursor, offsets[index]);
      auto pixels = image_cache
                        ? image_cache->Get(image.bytes, image.detail)
                        : std::make_shared<const core::Image>(ResizeImage(
                              core::DecodeImage(*image.bytes), image.detail));
      const ImageGrid grid{static_cast<std::uint32_t>(prompt.tokens.size()),
                           pixels->height / kResizeFactor,
                           pixels->width / kResizeFactor};
      const auto count = std::size_t{grid.height} * grid.width;
      if (count > max_context - prompt.tokens.size()) {
        throw core::PromptTooLong(prompt.tokens.size() + count,
                                  max_context == 0 ? 0 : max_context - 1,
                                  "image tokens exceed model context");
      }
      HashImage(identity, grid, *pixels);
      prompt.tokens.insert(prompt.tokens.end(), count, kImageToken);
      prompt.rope.images.push_back(grid);
      prompt.images.push_back({std::move(pixels), grid, identity.Digest()});
      cursor = offsets[index++] + tokenization::kImagePad.size();
    }
  }
  if (index != offsets.size())
    throw std::logic_error("image rendering added an unexpected part");
  append(cursor, rendered->size());
  // The boundary starts a special token (the assistant turn, or a final user
  // turn an agent replaces each request), after every image.
  // Encode only the mutable suffix; never decode or resize images twice.
  const auto suffix = tokenization::QwenChatTemplate::EncodeRendered(
      tokenizer, *rendered, stable_prefix_bytes, rendered->size(),
      content_spans, tok_options, options.dialect);
  if (suffix.size() > prompt.tokens.size() ||
      !std::ranges::equal(suffix, std::span(prompt.tokens).last(suffix.size())))
    throw std::logic_error("Qwen stable prefix is not a token boundary");
  prompt.stable_prefix_tokens = prompt.tokens.size() - suffix.size();
  prompt.shared_prefix_tokens =
      LeadingSystemTokens(tokenizer, prompt.tokens, tok_options);
  prompt.rope.Validate(max_context);
  if (!prompt.images.empty()) {
    const auto digest = identity.Finish();
    prompt.cache_identity.assign(digest.begin(), digest.end());
    prompt.encoder_identity = encoder_identity;
  }
  return prompt;
}

std::optional<Prompt> Realign(const Prompt& prompt,
                              std::span<const tokenization::TokenId> tokens,
                              std::size_t common, std::size_t seam,
                              std::size_t aligned_seam) {
  const auto move = [&](std::size_t position) {
    return position >= seam ? position - seam + aligned_seam : position;
  };
  Prompt out;
  out.tokens.assign(tokens.begin(), tokens.end());
  out.stable_prefix_tokens = move(prompt.stable_prefix_tokens);
  out.shared_prefix_tokens =
      prompt.shared_prefix_tokens < seam ? prompt.shared_prefix_tokens : 0;
  out.encoder_identity = prompt.encoder_identity;
  auto identity = StartIdentity(prompt.encoder_identity);
  // Where the next replaced image's pads may begin.
  std::size_t from = common;
  for (const auto& image : prompt.images) {
    auto grid = image.grid;
    const auto count = std::size_t{grid.height} * grid.width;
    if (grid.offset + count > common && grid.offset < seam) {
      if (grid.offset < common || grid.offset + count > seam)
        return std::nullopt;
      const auto at = FindPadRun(tokens.first(aligned_seam), from, count);
      if (!at)
        return std::nullopt;
      grid.offset = static_cast<std::uint32_t>(*at);
      from = *at + count;
    } else {
      grid.offset = static_cast<std::uint32_t>(move(grid.offset));
    }
    HashImage(identity, grid, *image.pixels);
    out.rope.images.push_back(grid);
    out.images.push_back({image.pixels, grid, identity.Digest()});
  }
  if (!out.images.empty()) {
    const auto digest = identity.Finish();
    out.cache_identity.assign(digest.begin(), digest.end());
  }
  return out;
}
}  // namespace gufo::models::qwen::vision
