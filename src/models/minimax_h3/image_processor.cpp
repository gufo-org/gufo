// Keyframe canvas fitting and vision patch construction for MiniMax H3
// FL2VA conditioning (upstream issue #177). See image_processor.hpp for the
// reference semantics; local://h3-fl2va-reference.md Part 3 pins the exact
// PIL arithmetic.

#include "src/models/minimax_h3/image_processor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace gufo::minimax_h3::image_processor {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// ---------------------------------------------------------------------------
// Pillow-parity Lanczos resampler.
//
// Copied from src/models/qwen_image_21/image.cpp (LanczosFilters, lines
// 45-73, and the resample body of ResizeImage, lines 179-237, in the same
// repository). That implementation is itself a reproduction of Pillow's
// ImagingResample.c: 22-bit fixed-point integer Lanczos-3 coefficients with
// per-pass rounding back to uint8. The original handles RGBA with
// premultiplication; keyframe inputs here are core::Image RGB8 (opaque),
// where Pillow's premultiply/unpremultiply round-trip is the identity, so
// only the three RGB channels are carried and the alpha passes are dropped.
// Everything numerically load-bearing — filter support, centers, weights,
// the 1 << 21 bias, and the >> 22 shift with clamping — is byte-for-byte
// the reference behavior.
// ---------------------------------------------------------------------------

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
    for (double value : values) {
      f.weights.push_back(static_cast<std::int32_t>(value / sum * (1 << 22) +
                                                    (value < 0 ? -0.5 : 0.5)));
    }
  }
  return result;
}

// Two-pass Lanczos resize of packed RGB8. Each pass rounds to uint8,
// matching Pillow exactly (including intermediate clipping).
bool ResizeRgb8(const std::vector<std::uint8_t>& source, int source_width,
                int source_height, int width, int height,
                std::vector<std::uint8_t>* output) {
  const auto horizontal = LanczosFilters(source_width, width);
  const auto vertical = LanczosFilters(source_height, height);
  std::vector<std::uint8_t> temp(static_cast<std::size_t>(width) *
                                 source_height * 3);
  for (int y = 0; y < source_height; ++y) {
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        std::int64_t sum = 1 << 21;
        const auto& f = horizontal[x];
        for (std::size_t k = 0; k < f.weights.size(); ++k) {
          sum += static_cast<std::int64_t>(f.weights[k]) *
                 source[(static_cast<std::size_t>(y) * source_width + f.begin +
                         k) *
                            3 +
                        c];
        }
        temp[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
            static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(sum >> 22, 0, 255));
      }
    }
  }
  output->resize(static_cast<std::size_t>(width) * height * 3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        std::int64_t sum = 1 << 21;
        const auto& f = vertical[y];
        for (std::size_t k = 0; k < f.weights.size(); ++k) {
          sum += static_cast<std::int64_t>(f.weights[k]) *
                 temp[((f.begin + k) * width + x) * 3 + c];
        }
        (*output)[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
            static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(sum >> 22, 0, 255));
      }
    }
  }
  return true;
}

// Python round(): round-half-to-even on the binary double value.
int BankerRound(double value) {
  const double floored = std::floor(value);
  const double fraction = value - floored;
  if (fraction > 0.5) {
    return static_cast<int>(floored) + 1;
  }
  if (fraction < 0.5) {
    return static_cast<int>(floored);
  }
  const int low = static_cast<int>(floored);
  return (low % 2 == 0) ? low : low + 1;
}

struct Taps {
  int first{0};
  std::vector<std::int32_t> weights;
};
struct BicubicTaps {
  std::vector<Taps> taps;
  int precision{0};
};
BicubicTaps BicubicFilter(int input, int output) {
  const double scale = static_cast<double>(input) / output;
  const double stretch = std::max(scale, 1.0);
  const auto cubic = [](double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0) {
      return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    return x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * a : 0.0;
  };
  BicubicTaps filter;
  filter.taps.resize(output);
  std::vector<std::vector<double>> exact(output);
  double largest = 0.0;
  for (int target = 0; target < output; ++target) {
    const double center = (target + 0.5) * scale;
    const int first =
        std::max(0, static_cast<int>(center - 2.0 * stretch + 0.5));
    const int last =
        std::min(input, static_cast<int>(center + 2.0 * stretch + 0.5));
    std::vector<double>& weights = exact[target];
    double sum = 0.0;
    for (int index = first; index < last; ++index) {
      weights.push_back(cubic((index - center + 0.5) * (1.0 / stretch)));
      sum += weights.back();
    }
    for (double& weight : weights) {
      weight /= sum;
      largest = std::max(largest, weight);
    }
    filter.taps[target].first = first;
  }
  // The most fraction bits that keep the largest weight in 16 bits.
  while (filter.precision < 22 &&
         static_cast<int>(0.5 + largest * (1 << (filter.precision + 1))) <
             (1 << 15)) {
    ++filter.precision;
  }
  for (int target = 0; target < output; ++target) {
    for (const double weight : exact[target]) {
      filter.taps[target].weights.push_back(static_cast<std::int32_t>(
          (weight < 0.0 ? -0.5 : 0.5) + weight * (1 << filter.precision)));
    }
  }
  return filter;
}

}  // namespace

std::vector<std::uint8_t> ResizeBicubic(std::span<const std::uint8_t> input,
                                        int input_width, int input_height,
                                        int width, int height) {
  const auto round = [](std::int32_t sum, int precision) {
    return static_cast<std::uint8_t>(std::clamp(sum >> precision, 0, 255));
  };
  const BicubicTaps columns = BicubicFilter(input_width, width);
  const BicubicTaps rows = BicubicFilter(input_height, height);
  const std::size_t stride = static_cast<std::size_t>(width) * 3U;
  std::vector<std::uint8_t> narrowed(stride * input_height);
  for (int y = 0; y < input_height; ++y) {
    const std::uint8_t* const source =
        input.data() + static_cast<std::size_t>(y) * input_width * 3U;
    std::uint8_t* target = narrowed.data() + y * stride;
    for (const Taps& taps : columns.taps) {
      std::array<std::int32_t, 3> sum{};
      sum.fill(1 << (columns.precision - 1));
      const std::uint8_t* pixel = source + taps.first * 3;
      for (const std::int32_t weight : taps.weights) {
        for (std::int32_t& channel : sum) {
          channel += weight * *pixel++;
        }
      }
      for (const std::int32_t channel : sum) {
        *target++ = round(channel, columns.precision);
      }
    }
  }
  std::vector<std::uint8_t> output(stride * height);
  std::vector<std::int32_t> line(stride);
  for (int y = 0; y < height; ++y) {
    const Taps& taps = rows.taps[y];
    std::ranges::fill(line, 1 << (rows.precision - 1));
    for (std::size_t tap = 0; tap < taps.weights.size(); ++tap) {
      const std::int32_t weight = taps.weights[tap];
      const std::uint8_t* const source =
          narrowed.data() + (taps.first + tap) * stride;
      for (std::size_t index = 0; index < stride; ++index) {
        line[index] += weight * source[index];
      }
    }
    for (std::size_t index = 0; index < stride; ++index) {
      output[y * stride + index] = round(line[index], rows.precision);
    }
  }
  return output;
}

bool PrepareKeyframe(const core::Image& image, int canvas_width,
                     int canvas_height, KeyframeFit fit,
                     std::vector<std::uint8_t>* rgb, std::string* error) {
  if (rgb == nullptr) {
    SetError(error, "MiniMax H3 keyframe output is missing");
    return false;
  }
  *rgb = {};
  if (canvas_width <= 0 || canvas_height <= 0 || canvas_width % 32 != 0 ||
      canvas_height % 32 != 0) {
    SetError(error,
             "MiniMax H3 keyframe canvas must be a positive multiple of 32");
    return false;
  }
  if (image.width == 0 || image.height == 0 ||
      image.pixels.size() !=
          static_cast<std::size_t>(image.width) * image.height * 3U) {
    SetError(error, "MiniMax H3 keyframe is not packed RGB8");
    return false;
  }
  const auto width = static_cast<int>(image.width);
  const auto height = static_cast<int>(image.height);
  if (width == canvas_width && height == canvas_height) {
    // Exact-size shortcut (before_encoder.py:136): no resampling.
    *rgb = image.pixels;
    return true;
  }
  if (fit == KeyframeFit::kStretch) {
    return ResizeRgb8(image.pixels, width, height, canvas_width, canvas_height,
                      rgb)
               ? true
               : (SetError(error, "MiniMax H3 keyframe stretch failed"), false);
  }
  // Aspect cover scale + center crop (before_encoder.py:150-158). The
  // arithmetic is explicit because VaeImageProcessor's crop mode differs by
  // +-1 px on many ratios.
  const double scale = std::max(static_cast<double>(canvas_width) / width,
                                static_cast<double>(canvas_height) / height);
  const int resized_width =
      std::max(canvas_width, BankerRound(static_cast<double>(width) * scale));
  const int resized_height =
      std::max(canvas_height, BankerRound(static_cast<double>(height) * scale));
  std::vector<std::uint8_t> scaled;
  if (resized_width == width && resized_height == height) {
    scaled = image.pixels;
  } else if (!ResizeRgb8(image.pixels, width, height, resized_width,
                         resized_height, &scaled)) {
    SetError(error, "MiniMax H3 keyframe cover resize failed");
    return false;
  }
  const int left = std::max(0, (resized_width - canvas_width) / 2);
  const int top = std::max(0, (resized_height - canvas_height) / 2);
  rgb->resize(static_cast<std::size_t>(canvas_width) * canvas_height * 3);
  for (int y = 0; y < canvas_height; ++y) {
    const std::uint8_t* source =
        scaled.data() +
        (static_cast<std::size_t>(top + y) * resized_width + left) * 3;
    std::uint8_t* destination =
        rgb->data() + static_cast<std::size_t>(y) * canvas_width * 3;
    std::copy_n(source, static_cast<std::size_t>(canvas_width) * 3,
                destination);
  }
  return true;
}

bool BuildKeyframeVision(const std::vector<std::uint8_t>& rgb, int width,
                         int height, KeyframeVision* output,
                         std::string* error) {
  if (width > 0 && height > 0 &&
      static_cast<std::int64_t>(width) * height < kVisionMinimumPixels) {
    SetError(error, "MiniMax H3 keyframe canvas is below the vision minimum");
    return false;
  }
  return BuildVision(rgb, rgb, width, height, output, error);
}

bool BuildVision(std::span<const std::uint8_t> first,
                 std::span<const std::uint8_t> second, int width, int height,
                 KeyframeVision* output, std::string* error) {
  if (output == nullptr) {
    SetError(error, "MiniMax H3 vision output is missing");
    return false;
  }
  *output = {};
  if (width <= 0 || height <= 0 || width % 32 != 0 || height % 32 != 0) {
    SetError(error,
             "MiniMax H3 picture size must be a positive multiple "
             "of 32 for vision patching");
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(width) * height * 3U;
  if (first.size() != bytes || second.size() != bytes) {
    SetError(error, "MiniMax H3 picture pixels do not cover the canvas");
    return false;
  }
  const auto grid_h = height / 16;
  const auto grid_w = width / 16;
  constexpr int kRowWidth = 3 * 2 * 16 * 16;  // (c, t, y, x) == 1536.
  const std::size_t rows = static_cast<std::size_t>(grid_h) * grid_w;
  output->grid_h = grid_h;
  output->grid_w = grid_w;
  output->pixel_values.assign(rows * kRowWidth, 0.0F);
  for (std::size_t token = 0; token < rows; ++token) {
    // Merge-block-major token order: four consecutive rows form the 2x2
    // block (Qwen2VLImageProcessorFast patchify).
    const int py =
        static_cast<int>(token / 4 / static_cast<std::size_t>(grid_w / 2)) * 2 +
        static_cast<int>(token / 2) % 2;
    const int px =
        static_cast<int>((token / 4) % static_cast<std::size_t>(grid_w / 2)) *
            2 +
        static_cast<int>(token % 2);
    float* row = output->pixel_values.data() + token * kRowWidth;
    for (int c = 0; c < 3; ++c) {
      for (int t = 0; t < 2; ++t) {
        for (int y = 0; y < 16; ++y) {
          const std::uint8_t* source =
              (t == 0 ? first : second).data() +
              (static_cast<std::size_t>(py * 16 + y) * width + px * 16) * 3 + c;
          float* destination =
              row + (static_cast<std::size_t>(c * 2 + t) * 16 + y) * 16;
          for (int x = 0; x < 16; ++x) {
            destination[x] =
                (static_cast<float>(source[static_cast<std::size_t>(x) * 3]) /
                     255.0F -
                 0.5F) /
                0.5F;
          }
        }
      }
    }
  }
  return true;
}

}  // namespace gufo::minimax_h3::image_processor
