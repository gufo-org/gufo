#include <algorithm>
#include <array>
#include <cmath>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include "src/models/qwen_image_21/model.hpp"

namespace gufo::models::qwen_image_21 {
namespace {

void CheckImage(const Image& image) {
  if (image.width <= 0 || image.height <= 0 ||
      static_cast<std::uint64_t>(image.width) * image.height >
          core::kMaxImagePixels ||
      image.rgba.size() !=
          static_cast<std::size_t>(image.width) * image.height * 4)
    throw std::invalid_argument("invalid RGBA image dimensions");
}

struct Filter {
  int begin{0};
  std::vector<std::int32_t> weights;
};

std::vector<Filter> LanczosFilters(int input, int output) {
  std::vector<Filter> result(output);
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = filter_scale * 3;
  for (int dst = 0; dst < output; ++dst) {
    const double center = (dst + 0.5) * scale;
    const int start = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input, static_cast<int>(center + support + 0.5));
    auto& f = result[dst];
    f.begin = start;
    std::vector<double> values;
    double sum = 0;
    for (int i = start; i < end; ++i) {
      const double x = (i - center + 0.5) / filter_scale;
      const auto sinc = [](double z) {
        return z == 0 ? 1.0
                      : std::sin(z * std::numbers::pi) / (z * std::numbers::pi);
      };
      const double w = (x >= -3 && x < 3) ? sinc(x) * sinc(x / 3) : 0;
      values.push_back(w);
      sum += w;
    }
    for (double value : values)
      f.weights.push_back(static_cast<std::int32_t>(value / sum * (1 << 22) +
                                                    (value < 0 ? -0.5 : 0.5)));
  }
  return result;
}

std::uint64_t HashSeed(std::span<const std::uint8_t> domain, std::uint64_t seed,
                       std::span<const Image> images) {
  crypto::Sha256Hasher hash;
  hash.Update(domain);
  const auto append = [&](std::uint64_t value) {
    std::array<std::uint8_t, 8> bytes{};
    for (int i = 0; i < 8; ++i)
      bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
    hash.Update(bytes);
  };
  append(seed);
  append(images.size());
  for (const auto& image : images) {
    CheckImage(image);
    append(image.width);
    append(image.height);
    hash.Update(image.rgba);
  }
  const auto digest = hash.Finish();
  std::uint64_t result = 0;
  for (int i = 0; i < 8; ++i)
    result |= static_cast<std::uint64_t>(digest[i]) << (8 * i);
  return result;
}

}  // namespace

std::uint64_t InitialNoiseSeed(std::uint64_t seed,
                               std::span<const Image> images,
                               const Image* init_image) {
  if (init_image) {
    constexpr std::uint8_t domain[] = "Qwen-Image-2.1 img2img noise v1";
    return HashSeed(domain, InitialNoiseSeed(seed, images),
                    std::span(init_image, 1));
  }
  if (images.empty())
    return seed;
  constexpr std::uint8_t domain[] = "Qwen-Image-2.1 edit noise v1";
  return HashSeed(domain, seed, images);
}

Image DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height),
          std::move(image.rgba)};
}

std::vector<std::uint8_t> EncodePng(const Image& image) {
  CheckImage(image);
  return core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                             static_cast<std::uint32_t>(image.height),
                             image.rgba);
}

Image ResizeImage(const Image& image, int width, int height) {
  CheckImage(image);
  if (width <= 0 || height <= 0 ||
      static_cast<std::uint64_t>(width) * height > core::kMaxImagePixels)
    throw std::invalid_argument("invalid resized image dimensions");
  if (width == image.width && height == image.height)
    return image;
  // Pillow resizes RGBA in premultiplied space using 22-bit integer Lanczos
  // coefficients. Retain each pass's uint8 rounding, including alpha.
  const auto horizontal = LanczosFilters(image.width, width);
  const auto vertical = LanczosFilters(image.height, height);
  const std::size_t pitch = static_cast<std::size_t>(image.width) * 4;
  const std::size_t stride = static_cast<std::size_t>(width) * 4;
  std::vector<std::uint8_t> rows(stride * image.height);
  Image output{width, height, std::vector<std::uint8_t>(stride * height)};
  // The absolute weights of a filter sum to at most 1.6, so that 32 bits hold
  // every sum.
  constexpr std::int32_t kHalf = 1 << 21;
  const auto round = [](std::int32_t sum) {
    return static_cast<std::uint8_t>(std::clamp(sum >> 22, 0, 255));
  };
#pragma omp parallel
  {
    std::vector<std::uint8_t> source(pitch);
#pragma omp for schedule(static)
    for (int y = 0; y < image.height; ++y) {
      const auto* in = image.rgba.data() + y * pitch;
      for (std::size_t i = 0; i < pitch; i += 4) {
        for (int c = 0; c < 3; ++c) {
          const int v = in[i + c] * in[i + 3] + 128;
          source[i + c] = static_cast<std::uint8_t>((v + (v >> 8)) >> 8);
        }
        source[i + 3] = in[i + 3];
      }
      auto* out = rows.data() + y * stride;
      for (const auto& f : horizontal) {
        std::array<std::int32_t, 4> sums{kHalf, kHalf, kHalf, kHalf};
        const auto* pixel =
            source.data() + static_cast<std::size_t>(f.begin) * 4;
        for (const auto weight : f.weights) {
          for (int c = 0; c < 4; ++c)
            sums[c] += weight * pixel[c];
          pixel += 4;
        }
        for (const auto sum : sums)
          *out++ = round(sum);
      }
    }
    std::vector<std::int32_t> sums(stride);
#pragma omp for schedule(static)
    for (int y = 0; y < height; ++y) {
      const auto& f = vertical[y];
      std::fill(sums.begin(), sums.end(), kHalf);
      for (std::size_t k = 0; k < f.weights.size(); ++k) {
        const auto weight = f.weights[k];
        const auto* row = rows.data() + (f.begin + k) * stride;
        for (std::size_t i = 0; i < stride; ++i)
          sums[i] += weight * row[i];
      }
      auto* out = output.rgba.data() + y * stride;
      for (std::size_t i = 0; i < stride; ++i)
        out[i] = round(sums[i]);
      for (std::size_t i = 0; i < stride; i += 4) {
        const int alpha = out[i + 3];
        if (alpha != 0 && alpha != 255)
          for (int c = 0; c < 3; ++c)
            out[i + c] = static_cast<std::uint8_t>(
                std::min(255, out[i + c] * 255 / alpha));
      }
    }
  }
  return output;
}

void ValidateStepCache(const StepCacheConfig& config) {
  if (!std::isfinite(config.threshold) || config.threshold < 0.0F ||
      config.threshold > 1.0F)
    throw std::invalid_argument(
        "cache threshold must be finite and between 0 and 1");
  if (config.warmup_steps < 1 || config.cooldown_steps < 1)
    throw std::invalid_argument(
        "cache warmup and cooldown steps must be at least 1");
  if (config.max_consecutive_skips < 0 || config.max_consecutive_skips > 100)
    throw std::invalid_argument(
        "cache max consecutive skips must be between 0 and 100");
}

void ValidateRequest(const Request& request) {
  if (request.prompt.size() > (64U << 10U))
    throw std::invalid_argument("image prompt exceeds 64 KiB");
  // 4.5 MiP admits every Qwen-Image-2.1 recommended size; the largest,
  // 2400 x 1792, is 4.1 MiP (#1324).
  if (request.width < 32 || request.height < 32 || request.width % 32 ||
      request.height % 32 || request.width > 4096 || request.height > 4096 ||
      static_cast<std::uint64_t>(request.width) * request.height > 4718592)
    throw std::invalid_argument(
        "image size must be multiples of 32, at most 4096 per side and "
        "4.5 megapixels");
  if (request.steps != 0 && (request.steps < 2 || request.steps > 100))
    throw std::invalid_argument("image steps must be between 2 and 100");
  if (request.images.size() > 10)
    throw std::invalid_argument(
        "Qwen-Image supports at most 10 reference images");
  std::size_t pixels = 0;
  for (const auto& image : request.images) {
    CheckImage(image);
    pixels += static_cast<std::size_t>(image.width) * image.height;
  }
  if (pixels > core::kMaxImagePixels)
    throw std::invalid_argument(
        "reference images exceed 32 megapixels combined");
  if (request.loras.size() > 16)
    throw std::invalid_argument("image requests apply at most 16 LoRAs");
  for (std::size_t i = 0; i < request.loras.size(); ++i) {
    const auto& lora = request.loras[i];
    if (lora.name.empty())
      throw std::invalid_argument("LoRA name must not be empty");
    for (std::size_t j = 0; j < i; ++j)
      if (request.loras[j].name == lora.name)
        throw std::invalid_argument("duplicate LoRA " + lora.name);
    if (!std::isfinite(lora.scale) || std::abs(lora.scale) > 10)
      throw std::invalid_argument(
          "LoRA scale must be finite and at most 10 in magnitude");
  }
  if (request.negative_prompt.size() > (64U << 10U))
    throw std::invalid_argument("negative prompt exceeds 64 KiB");
  if (request.guidance_scale &&
      !(*request.guidance_scale >= 0 && *request.guidance_scale <= 100))
    throw std::invalid_argument("guidance_scale must be between 0 and 100");
  if (!(request.strength >= 0.01 && request.strength <= 1))
    throw std::invalid_argument("strength must be between 0.01 and 1");
  if (request.strength < 1 && !request.init_image)
    throw std::invalid_argument("strength below 1 requires an input image");
  if (request.init_image)
    CheckImage(*request.init_image);
  if (request.mask) {
    const auto& mask = *request.mask;
    if (!request.init_image)
      throw std::invalid_argument("mask requires a start image");
    if (mask.width != request.init_image->width ||
        mask.height != request.init_image->height ||
        mask.values.size() != static_cast<std::size_t>(mask.width) *
                                  static_cast<std::size_t>(mask.height))
      throw std::invalid_argument("mask must have the start image's size");
    (void)TokenMask(mask, request.width, request.height);
  }
}

std::vector<float> TokenMask(const Mask& mask, int width, int height) {
  if (width % 16 || height % 16 || width <= 0 || height <= 0)
    throw std::invalid_argument("invalid inpainting output size");
  // Resize as the start image (Pillow Lanczos), through a gray RGBA copy.
  Image gray{mask.width, mask.height,
             std::vector<std::uint8_t>(mask.values.size() * 4, 255)};
  for (std::size_t i = 0; i < mask.values.size(); ++i)
    for (int c = 0; c < 3; ++c)
      gray.rgba[i * 4 + c] = mask.values[i];
  const auto resized = ResizeImage(gray, width, height);
  // A token repaints when any of its pixels is at least half selected, the
  // threshold of Diffusers' binarized mask.
  const int columns = width / 16;
  std::vector<float> tokens(static_cast<std::size_t>(columns) * (height / 16));
  bool any = false;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      if (resized.rgba[(static_cast<std::size_t>(y) * width + x) * 4] >= 128) {
        tokens[static_cast<std::size_t>(y / 16) * columns + x / 16] = 1;
        any = true;
      }
  if (!any)
    throw std::invalid_argument(
        "mask repaints no 16 x 16 block: resized to the output size, no mask "
        "pixel is at least half selected");
  return tokens;
}

float ResolveGuidance(const Request& request) {
  return request.guidance_scale.value_or(1.0F);
}

std::string ConditionPrompt(std::string_view prompt,
                            ext::ImageBackground background) {
  if (background != ext::ImageBackground::kTransparent)
    return std::string(prompt);
  // Qwen-Image-2.1 produces RGBA output when the prompt names the alpha
  // channel; the framing is model-specific, so it lives in this provider.
  return "This is an RGBA image with transparency. " + std::string(prompt) +
         " The image has alpha channel and the background is transparent.";
}

namespace {

float TimeShift(int image_tokens) {
  const double mu = 0.5 + (image_tokens - 256) * (0.9 - 0.5) / (8192 - 256);
  return static_cast<float>(std::exp(mu));
}

std::vector<float> Schedule(int steps, int image_tokens) {
  const float shift = TimeShift(image_tokens);
  std::vector<float> sigmas(steps + 1);
  for (int i = 0; i < steps; ++i) {
    const float t = static_cast<float>(1.0 - static_cast<double>(i) / steps);
    sigmas[i] = shift / (shift + (1.0F / t - 1.0F));
  }
  const float scale = (1.0F - sigmas[steps - 1]) / (1.0F - 0.02F);
  for (int i = 0; i < steps; ++i)
    sigmas[i] = 1.0F - (1.0F - sigmas[i]) / scale;
  sigmas[steps] = 0;
  return sigmas;
}

}  // namespace

std::vector<float> FlowSigmas(int steps, int image_tokens) {
  if (steps < 2 || steps > 100 || image_tokens < 1)
    throw std::invalid_argument("invalid image flow schedule");
  return Schedule(steps, image_tokens);
}

std::vector<float> StrengthTail(std::vector<float> sigmas, double strength) {
  if (!(strength > 0 && strength <= 1))
    throw std::invalid_argument("invalid image denoise strength");
  // Diffusers img2img get_timesteps: run the last steps * strength steps of
  // the full schedule (at least one), in the same double arithmetic.
  const auto steps = static_cast<double>(sigmas.size() - 1);
  const auto start = static_cast<std::ptrdiff_t>(
      std::max(steps - std::min(steps * strength, steps), 0.0));
  sigmas.erase(sigmas.begin(), sigmas.begin() + start);
  return sigmas;
}

int SamplingConfig::ResolveSteps(int requested) const {
  const int steps = requested == 0 ? DefaultSteps() : requested;
  if (!lora.sigmas.empty() && steps != DefaultSteps())
    throw std::invalid_argument("the schedule of the applied LoRA has " +
                                std::to_string(DefaultSteps()) +
                                " steps; omit steps or pass that number");
  if (IsTurbo() && steps != 8)
    throw std::invalid_argument(
        "Qwen-Image-2.1-Turbo requires its fixed eight-step schedule");
  if (steps < 2 || steps > 100)
    throw std::invalid_argument("image steps must be between 2 and 100");
  return steps;
}

std::vector<float> SamplingConfig::Sigmas(int requested,
                                          int image_tokens) const {
  const int steps = ResolveSteps(requested);
  if (!lora.sigmas.empty()) {
    // Diffusers `sigmas` with `shift_terminal` null: shifted for the
    // resolution or used as given, but never stretched to a terminal value.
    auto result = lora.sigmas;
    if (lora.shift) {
      const float shift = TimeShift(image_tokens);
      for (float& sigma : result)
        sigma = shift / (shift + (1.0F / sigma - 1.0F));
    }
    result.push_back(0);
    return result;
  }
  if (!IsTurbo())
    return FlowSigmas(steps, image_tokens);
  auto result = sample_sigmas;
  result.push_back(0);
  return result;
}

std::vector<float> SamplingConfig::DenoiseSigmas(int requested, double strength,
                                                 int image_tokens) const {
  return StrengthTail(Sigmas(requested, image_tokens), strength);
}

}  // namespace gufo::models::qwen_image_21
