#include "image_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace gufo::models::embedding_gemma2 {
namespace {

// Torchvision's uint8 antialiased bicubic path uses the Pillow filter
// (a = -0.5), separable passes, signed fixed-point coefficients, and uint8
// saturation after each pass. A floating-point resize followed by one cast
// changes pixels and, consequently, the embedding.
double Cubic(double x) {
  x = std::abs(x);
  if (x < 1.0) {
    return ((1.5 * x - 2.5) * x) * x + 1.0;
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

struct Filter {
  int begin;
  unsigned precision{0};
  std::vector<std::int16_t> weights;
};

std::vector<Filter> Filters(int input, int output) {
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(1.0, scale);
  const double support = 2.0 * filter_scale;
  std::vector<Filter> filters;
  filters.reserve(output);
  std::vector<std::vector<double>> normalized;
  double maximum = 0.0;
  for (int i = 0; i < output; ++i) {
    const double center = (i + 0.5) * scale;
    const int begin = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input, static_cast<int>(center + support + 0.5));
    std::vector<double> weights;
    double sum = 0.0;
    for (int j = begin; j < end; ++j) {
      const double value = Cubic((j - center + 0.5) / filter_scale);
      weights.push_back(value);
      sum += value;
    }
    for (double& value : weights) {
      value /= sum;
      maximum = std::max(maximum, value);
    }
    filters.push_back({begin, 0, {}});
    normalized.push_back(std::move(weights));
  }
  unsigned precision = 0;
  while (precision < 22 &&
         static_cast<int>(0.5 + maximum * (1 << (precision + 1))) < (1 << 15)) {
    ++precision;
  }
  for (std::size_t i = 0; i < filters.size(); ++i) {
    filters[i].precision = precision;
    for (double value : normalized[i]) {
      value *= (1 << precision);
      filters[i].weights.push_back(
          static_cast<std::int16_t>(value < 0.0 ? value - 0.5 : value + 0.5));
    }
  }
  return filters;
}

// Bytes filtered side by side: 16 RGB pixels, which the compiler keeps in
// vector registers.
constexpr std::size_t kSide = 48;

// The filter over rows of kSide bytes that lie `stride` apart. The absolute
// weights add up to less than 2^precision * 1.3 and the precision is at most
// 22, so that 32 bits hold every sum.
void Blend(const Filter& filter, const std::uint8_t* rows, std::size_t stride,
           std::uint8_t* out) {
  std::int32_t sums[kSide];
  std::fill_n(sums, kSide, 1 << (filter.precision - 1));
  for (const std::int16_t weight : filter.weights) {
    for (std::size_t i = 0; i < kSide; ++i) {
      sums[i] += weight * static_cast<std::int16_t>(rows[i]);
    }
    rows += stride;
  }
  for (std::size_t i = 0; i < kSide; ++i) {
    out[i] = static_cast<std::uint8_t>(
        std::clamp(sums[i] >> filter.precision, 0, 255));
  }
}

// `width` is a multiple of 16.
std::vector<std::uint8_t> Resize(const core::Image& image, int width,
                                 int height) {
  const std::size_t source_width = image.width, source_height = image.height;
  const std::size_t row = static_cast<std::size_t>(width) * 3;
  const auto horizontal = Filters(static_cast<int>(source_width), width);
  const auto vertical = Filters(static_cast<int>(source_height), height);
  // Across: 16 rows at a time, turned so that a column's pixels lie together.
  std::vector<std::uint8_t> intermediate(source_height * row);
  std::vector<std::uint8_t> columns(source_width * kSide);
  for (std::size_t y0 = 0; y0 < source_height; y0 += kSide / 3) {
    const std::size_t count = std::min(kSide / 3, source_height - y0);
    for (std::size_t r = 0; r < count; ++r) {
      const std::uint8_t* from = &image.pixels[(y0 + r) * source_width * 3];
      std::uint8_t* to = &columns[r * 3];
      for (std::size_t x = 0; x < source_width; ++x, from += 3, to += kSide) {
        to[0] = from[0];
        to[1] = from[1];
        to[2] = from[2];
      }
    }
    for (std::size_t x = 0; x < static_cast<std::size_t>(width); ++x) {
      std::uint8_t column[kSide];
      Blend(horizontal[x],
            &columns[static_cast<std::size_t>(horizontal[x].begin) * kSide],
            kSide, column);
      std::uint8_t* to = &intermediate[y0 * row + x * 3];
      for (std::size_t r = 0; r < count; ++r, to += row) {
        to[0] = column[r * 3];
        to[1] = column[r * 3 + 1];
        to[2] = column[r * 3 + 2];
      }
    }
  }
  std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * row);
  for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
    const Filter& filter = vertical[y];
    const std::uint8_t* from =
        &intermediate[static_cast<std::size_t>(filter.begin) * row];
    for (std::size_t i = 0; i < row; i += kSide) {
      Blend(filter, from + i, row, &output[y * row + i]);
    }
  }
  return output;
}

}  // namespace

bool ValidateImageProcessor(const std::string& model_dir, std::string* error) {
  std::ifstream file(std::filesystem::path(model_dir) /
                     "processor_config.json");
  std::ostringstream contents;
  contents << file.rdbuf();
  try {
    const auto root = json::parse(contents.str());
    const auto* config = root.find("image_processor");
    const auto enabled = [&](const char* key, bool expected) {
      const auto* value = config ? config->find(key) : nullptr;
      return value && value->is_bool() && value->as_bool() == expected;
    };
    if (config && config->is_object() &&
        config->member_str("image_processor_type") == "Gemma4ImageProcessor" &&
        enabled("do_convert_rgb", true) && enabled("do_resize", true) &&
        enabled("do_rescale", true) && enabled("do_normalize", false) &&
        config->member_size("patch_size") == 16 &&
        config->member_size("pooling_kernel_size") == 3 &&
        config->member_size("max_soft_tokens") == kDefaultImageSoftTokens &&
        config->member_size("resample") == 3 &&
        std::abs(config->member_double("rescale_factor") - 1.0 / 255.0) <
            1e-15) {
      return true;
    }
  } catch (const std::exception&) {
  }
  if (error)
    *error =
        "embedding_gemma2: unsupported or missing image processor "
        "configuration";
  return false;
}

bool SupportedImageSoftTokens(std::uint32_t max_soft_tokens) {
  return std::ranges::find(kImageSoftTokenBudgets, max_soft_tokens) !=
         kImageSoftTokenBudgets.end();
}

ImagePatches ProcessImage(const core::Image& image,
                          std::uint32_t max_soft_tokens) {
  if (!SupportedImageSoftTokens(max_soft_tokens)) {
    throw std::invalid_argument(
        "image max_soft_tokens must be one of 70, 140, 280, 560, or 1120");
  }
  if (image.width == 0 || image.height == 0 || image.width > kMaxImageSide ||
      image.height > kMaxImageSide ||
      std::size_t{image.width} * image.height > core::kMaxImagePixels ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument(
        "invalid embedding image dimensions or RGB data");
  }
  const int budget = static_cast<int>(max_soft_tokens);
  constexpr int kStride = 48;
  const double factor = std::sqrt(
      (budget * 9.0 * 256) / (static_cast<double>(image.width) * image.height));
  int height =
      static_cast<int>(std::floor(factor * image.height / kStride)) * kStride;
  int width =
      static_cast<int>(std::floor(factor * image.width / kStride)) * kStride;
  if (height == 0) {
    height = kStride;
    width = static_cast<int>(std::min<std::uint32_t>(image.width / image.height,
                                                     max_soft_tokens)) *
            kStride;
  } else if (width == 0) {
    width = kStride;
    height = static_cast<int>(std::min<std::uint32_t>(
                 image.height / image.width, max_soft_tokens)) *
             kStride;
  }
  std::vector<std::uint8_t> resized;
  const std::uint8_t* pixels = image.pixels.data();
  if (image.width != static_cast<std::uint32_t>(width) ||
      image.height != static_cast<std::uint32_t>(height)) {
    resized = Resize(image, width, height);
    pixels = resized.data();
  }
  ImagePatches result;
  result.rows = static_cast<std::uint32_t>(height / 16);
  result.columns = static_cast<std::uint32_t>(width / 16);
  const std::size_t row = static_cast<std::size_t>(width) * 3;
  result.pixels.resize(static_cast<std::size_t>(height) * row);
  float* to = result.pixels.data();
  for (int py = 0; py < height; py += 16) {
    for (std::size_t px = 0; px < row; px += kSide) {
      const std::uint8_t* from =
          pixels + static_cast<std::size_t>(py) * row + px;
      for (int y = 0; y < 16; ++y, from += row, to += kSide) {
        for (std::size_t i = 0; i < kSide; ++i) {
          to[i] = from[i] * (1.0F / 255.0F);
        }
      }
    }
  }
  return result;
}

}  // namespace gufo::models::embedding_gemma2
