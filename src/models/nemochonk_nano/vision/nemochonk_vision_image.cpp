#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <future>
#include <gufo/ext/image.hpp>
#include <stdexcept>
#include <string_view>
#include <thread>

// OpenCV's float paths and NumPy's normalization round every product and sum
// on its own; a fused multiply-add would change the last bit.
#pragma clang fp contract(off)

namespace gufo::models::nemochonk::vision {
namespace {

/// Python's round() of a double: half to even.
int RoundHalfEven(double x) {
  const double r = std::nearbyint(x);  // the default mode rounds half to even
  return static_cast<int>(r);
}

/// One (source, weight) term of an output index (OpenCV's DecimateAlpha).
struct AreaTerm {
  int source;
  float weight;
};

/// computeResizeAreaTab: the terms of each destination index, in order.
std::vector<std::vector<AreaTerm>> AreaTable(int src_size, int dst_size,
                                             double scale) {
  std::vector<std::vector<AreaTerm>> table(static_cast<std::size_t>(dst_size));
  for (int d = 0; d < dst_size; ++d) {
    const double f1 = d * scale;
    const double f2 = f1 + scale;
    const double cell = std::min(scale, src_size - f1);
    int s1 = static_cast<int>(std::ceil(f1));
    int s2 = static_cast<int>(std::floor(f2));
    s2 = std::min(s2, src_size - 1);
    s1 = std::min(s1, s2);
    auto& terms = table[static_cast<std::size_t>(d)];
    if (s1 - f1 > 1e-3)
      terms.push_back({s1 - 1, static_cast<float>((s1 - f1) / cell)});
    for (int s = s1; s < s2; ++s)
      terms.push_back({s, static_cast<float>(1.0 / cell)});
    if (f2 - s2 > 1e-3)
      terms.push_back({s2, static_cast<float>(
                               std::min(std::min(f2 - s2, 1.0), cell) / cell)});
  }
  return table;
}

/// cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA) of a packed RGB8
/// image as float32 samples, one output row at a time.
class AreaResize {
public:
  AreaResize(const std::uint8_t* rgb, int sw, int sh, int dw, int dh)
      : rgb_(rgb), sw_(sw), sh_(sh), dw_(dw), dh_(dh) {
    // cv::resize copies an image of the requested size.
    if (sw == dw && sh == dh)
      return;
    const double inv_x = static_cast<double>(dw) / sw;
    const double inv_y = static_cast<double>(dh) / sh;
    const double scale_x = 1.0 / inv_x;
    const double scale_y = 1.0 / inv_y;
    if (scale_x < 1 || scale_y < 1) {
      kind_ = Kind::kLinear;
      PlanLinear(scale_x, inv_x, scale_y, inv_y);
      return;
    }
    sx_ = static_cast<int>(std::lround(scale_x));
    sy_ = static_cast<int>(std::lround(scale_y));
    if (std::abs(scale_x - sx_) < __DBL_EPSILON__ &&
        std::abs(scale_y - sy_) < __DBL_EPSILON__) {
      kind_ = Kind::kBlocks;
      return;
    }
    kind_ = Kind::kArea;
    xtab_ = AreaTable(sw, dw, scale_x);
    ytab_ = AreaTable(sh, dh, scale_y);
  }

  /// What a thread needs beside the output.
  struct Buffers {
    std::vector<float> rows[2];
    int source[2]{-1, -1};
  };
  /// Writes output row `y`: dw packed RGB samples.
  void Row(int y, float* out, Buffers& buffers) const {
    switch (kind_) {
      case Kind::kCopy:
        std::copy_n(Source(y), Width(), out);
        break;
      case Kind::kBlocks:
        Blocks(y, out);
        break;
      case Kind::kArea:
        Area(y, out, buffers.rows[0]);
        break;
      case Kind::kLinear:
        Linear(y, out, buffers);
        break;
    }
  }

private:
  static constexpr int kChannels = 3;
  enum class Kind : std::uint8_t { kCopy, kBlocks, kArea, kLinear };

  [[nodiscard]] std::size_t Width() const {
    return static_cast<std::size_t>(dw_) * kChannels;
  }
  [[nodiscard]] const std::uint8_t* Source(int y) const {
    return rgb_ + static_cast<std::size_t>(y) * sw_ * kChannels;
  }

  /// resizeAreaFast_ (both scales integers): the mean of each output's block,
  /// summed four terms at a time as OpenCV's unrolled loop does.
  void Blocks(int dy, float* out) const {
    const int area = sx_ * sy_;
    const float scale = 1.0F / static_cast<float>(area);
    const std::uint8_t* const row = Source(dy * sy_);
    for (int dx = 0; dx < dw_; ++dx) {
      for (int c = 0; c < kChannels; ++c) {
        const auto term = [&](int k) {
          const auto at = static_cast<std::size_t>(k / sx_) * sw_ + k % sx_;
          return static_cast<float>(
              row[(static_cast<std::size_t>(dx) * sx_ + at) * kChannels + c]);
        };
        float sum = 0.0F;
        int k = 0;
        for (; k <= area - 4; k += 4)
          sum += term(k) + term(k + 1) + term(k + 2) + term(k + 3);
        for (; k < area; ++k)
          sum += term(k);
        *out++ = sum * scale;
      }
    }
  }

  /// resizeArea_ (a general downscale): each source row's horizontal sums,
  /// weighted into the output row.
  void Area(int dy, float* out, std::vector<float>& buffer) const {
    const std::size_t width = Width();
    buffer.resize(width);
    bool first = true;
    for (const AreaTerm& y : ytab_[static_cast<std::size_t>(dy)]) {
      const std::uint8_t* const row = Source(y.source);
      float* b = buffer.data();
      for (const auto& terms : xtab_) {
        float sum[kChannels]{};
        for (const AreaTerm& x : terms) {
          const std::uint8_t* s =
              row + static_cast<std::size_t>(x.source) * kChannels;
          for (int c = 0; c < kChannels; ++c)
            sum[c] = sum[c] + static_cast<float>(s[c]) * x.weight;
        }
        b = std::copy_n(sum, kChannels, b);
      }
      if (first)
        for (std::size_t i = 0; i < width; ++i)
          out[i] = y.weight * buffer[i];
      else
        for (std::size_t i = 0; i < width; ++i)
          out[i] = out[i] + y.weight * buffer[i];
      first = false;
    }
  }

  /// One axis of OpenCV's area-mode two-tap interpolation: the source index
  /// and fraction of each output index.
  static void LinearTap(int d, double scale, double inv_scale, int* source,
                        float* fraction) {
    const int s = static_cast<int>(std::floor(d * scale));
    auto f = static_cast<float>((d + 1) - (s + 1) * inv_scale);
    f = f <= 0 ? 0.0F : f - static_cast<float>(std::floor(f));
    *source = s;
    *fraction = f;
  }
  void PlanLinear(double scale_x, double inv_x, double scale_y, double inv_y) {
    xs_.resize(static_cast<std::size_t>(dw_));
    xf_.resize(xs_.size());
    ys_.resize(static_cast<std::size_t>(dh_));
    yf_.resize(ys_.size());
    xmax_ = dw_;
    for (int dx = 0; dx < dw_; ++dx) {
      int s = 0;
      float f = 0.0F;
      LinearTap(dx, scale_x, inv_x, &s, &f);
      if (s + 1 >= sw_) {
        xmax_ = std::min(xmax_, dx);
        if (s >= sw_ - 1) {
          f = 0.0F;
          s = sw_ - 1;
        }
      }
      xs_[static_cast<std::size_t>(dx)] = s;
      xf_[static_cast<std::size_t>(dx)] = f;
    }
    for (int dy = 0; dy < dh_; ++dy)
      LinearTap(dy, scale_y, inv_y, &ys_[static_cast<std::size_t>(dy)],
                &yf_[static_cast<std::size_t>(dy)]);
  }
  /// cv::resize's INTER_AREA when either axis grows: HResizeLinear of the two
  /// (clamped) source rows, then VResizeLinear.
  void Linear(int dy, float* out, Buffers& buffers) const {
    const std::size_t width = Width();
    const int s = ys_[static_cast<std::size_t>(dy)];
    const float f = yf_[static_cast<std::size_t>(dy)];
    const float* rows[2];
    for (int i = 0; i < 2; ++i) {
      const int y = std::clamp(s + i, 0, sh_ - 1);
      // Outputs in order share their sources.
      const int slot = y % 2;
      if (buffers.source[slot] != y) {
        buffers.source[slot] = y;
        buffers.rows[slot].resize(width);
        Horizontal(Source(y), buffers.rows[slot].data());
      }
      rows[i] = buffers.rows[slot].data();
    }
    const float b0 = 1.0F - f;
    const float b1 = f;
    for (std::size_t i = 0; i < width; ++i)
      out[i] = rows[0][i] * b0 + rows[1][i] * b1;
  }
  void Horizontal(const std::uint8_t* row, float* out) const {
    for (int dx = 0; dx < dw_; ++dx) {
      const auto i = static_cast<std::size_t>(dx);
      const std::uint8_t* const s =
          row + static_cast<std::size_t>(xs_[i]) * kChannels;
      const float a1 = xf_[i];
      const float a0 = 1.0F - a1;
      for (int c = 0; c < kChannels; ++c)
        *out++ = dx < xmax_ ? static_cast<float>(s[c]) * a0 +
                                  static_cast<float>(s[kChannels + c]) * a1
                            : static_cast<float>(s[c]);
    }
  }

  const std::uint8_t* rgb_;
  int sw_, sh_, dw_, dh_;
  Kind kind_{Kind::kCopy};
  int sx_{0}, sy_{0};                               // kBlocks
  std::vector<std::vector<AreaTerm>> xtab_, ytab_;  // kArea
  // kLinear: the first source and the fraction of each output index. From
  // xmax_ on there is no second source.
  std::vector<int> xs_, ys_;
  std::vector<float> xf_, yf_;
  int xmax_{0};
};

/// The chunks of a PNG that decide how it must be decoded.
struct PngTraits {
  bool alpha{false};  // Pixels may be transparent.
  /// If they are not, dropping the alpha of the RGBA decode gives the RGB
  /// decode: 8-bit samples, no conversion of a file gamma, no orientation.
  bool same_rgb{false};
};
PngTraits ReadPngTraits(std::span<const std::uint8_t> bytes) {
  constexpr std::size_t kDepth = 24, kColorType = 25;
  PngTraits traits;
  if (bytes.size() <= kColorType)
    return traits;
  const int type = bytes[kColorType];
  traits.alpha = type == 4 || type == 6;
  traits.same_rgb = traits.alpha && bytes[kDepth] == 8;
  const auto word = [&](std::size_t at) {
    return (std::uint32_t{bytes[at]} << 24) |
           (std::uint32_t{bytes[at + 1]} << 16) |
           (std::uint32_t{bytes[at + 2]} << 8) | bytes[at + 3];
  };
  for (std::size_t at = 8; at + 12 <= bytes.size();) {
    const std::size_t length = word(at);
    if (length > bytes.size() - at - 12)
      break;
    const std::string_view name(
        reinterpret_cast<const char*>(bytes.data()) + at + 4, 4);
    if (name == "tRNS")
      traits.alpha = true;
    // 45455 is the gamma that sRGB implies.
    if (name == "eXIf" ||
        (name == "gAMA" && (length != 4 || word(at + 8) != 45455)))
      traits.same_rgb = false;
    at += length + 12;
  }
  return traits;
}

constexpr std::size_t kThreads = 16;
/// Pixels worth a thread of their own.
constexpr std::size_t kPixelGrain = std::size_t{1} << 17;

}  // namespace

void ParallelRanges(std::size_t count, std::size_t grain, std::size_t threads,
                    const std::function<void(std::size_t, std::size_t)>& run) {
  threads = std::min<std::size_t>(
      threads, std::max(std::thread::hardware_concurrency(), 1U));
  threads = std::clamp<std::size_t>(count / std::max<std::size_t>(grain, 1), 1,
                                    threads);
  std::vector<std::future<void>> others;
  for (std::size_t i = 1; i < threads; ++i)
    others.push_back(std::async(std::launch::async, [&, i] {
      run(count * i / threads, count * (i + 1) / threads);
    }));
  std::exception_ptr error;
  const auto attempt = [&](const auto& f) {
    try {
      f();
    } catch (...) {
      if (!error)
        error = std::current_exception();
    }
  };
  attempt([&] { run(0, count / threads); });
  for (auto& other : others)
    attempt([&] { other.get(); });
  if (error)
    std::rethrow_exception(error);
}

RgbImage DecodeImage(std::span<const std::uint8_t> bytes) {
  const auto decode_rgb = [&] {
    core::Image decoded = core::DecodeImage(bytes);
    return RgbImage{static_cast<int>(decoded.width),
                    static_cast<int>(decoded.height),
                    std::move(decoded.pixels)};
  };
  // Only PNG keeps alpha through Gufo's RGBA decode (tRNS included).
  static constexpr std::uint8_t kPng[8] = {0x89, 'P',  'N',  'G',
                                           '\r', '\n', 0x1A, '\n'};
  if (bytes.size() < sizeof kPng || std::memcmp(bytes.data(), kPng, 8) != 0)
    return decode_rgb();
  const PngTraits traits = ReadPngTraits(bytes);
  if (!traits.alpha)
    return decode_rgb();
  std::future<RgbImage> rgb;
  if (!traits.same_rgb)
    rgb = std::async(std::launch::async, decode_rgb);
  const core::RgbaImage rgba = core::DecodeImageRgba(bytes);
  const std::size_t pixels = std::size_t{rgba.width} * rgba.height;
  bool transparent = false;
  for (std::size_t i = 0; i < pixels && !transparent; ++i)
    transparent = rgba.rgba[4 * i + 3] != 255;
  if (!transparent && rgb.valid())
    return rgb.get();
  // Opaque pixels stay as they are.
  return {static_cast<int>(rgba.width), static_cast<int>(rgba.height),
          CompositeOnWhite(rgba.rgba, pixels)};
}

ImageGrid PlanGrid(int width, int height) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("image has no pixels");
  double w = width;
  double h = height;
  const double ratio = std::max(h / kMaxImageSize, w / kMaxImageSize);
  if (ratio > 1) {
    // An extreme aspect ratio would otherwise round the shorter side to 0.
    w = std::max(RoundHalfEven(w / ratio), 1);
    h = std::max(RoundHalfEven(h / ratio), 1);
  }
  const int iw = static_cast<int>(w);
  const int ih = static_cast<int>(h);
  return {(iw - 1) / kCellPixels + 1, (ih - 1) / kCellPixels + 1};
}

std::vector<std::uint8_t> CompositeOnWhite(std::span<const std::uint8_t> rgba,
                                           std::size_t pixels) {
  if (rgba.size() != pixels * 4)
    throw std::invalid_argument("RGBA buffer does not match the image size");
  std::vector<std::uint8_t> out(pixels * 3);
  ParallelRanges(
      pixels, kPixelGrain, kThreads, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
          const std::uint32_t a = rgba[4 * i + 3];
          for (std::size_t c = 0; c < 3; ++c) {
            // Pillow's BLEND: DIV255(255 (255 - a) + c a).
            const std::uint32_t t =
                255U * (255U - a) + rgba[4 * i + c] * a + 128U;
            out[3 * i + c] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
          }
        }
      });
  return out;
}

void Preprocess(std::span<const std::uint8_t> rgb, int width, int height,
                const ImageGrid& grid, std::span<float> out) {
  const std::size_t pixels =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (width <= 0 || height <= 0 || rgb.size() != pixels * 3)
    throw std::invalid_argument("RGB buffer does not match the image size");
  const auto dw = static_cast<std::size_t>(grid.width());
  const auto dh = static_cast<std::size_t>(grid.height());
  const std::size_t plane = dw * dh;
  if (plane == 0 || out.size() != plane * 3)
    throw std::invalid_argument("pixel buffer does not match the image grid");
  // np.array(image, dtype=np.float32), then cv2.resize.
  const AreaResize resize(rgb.data(), width, height, grid.width(),
                          grid.height());
  const std::size_t grain = std::max<std::size_t>(
      kPixelGrain / std::max((pixels + plane) / dh, std::size_t{1}), 1);
  ParallelRanges(dh, grain, kThreads, [&](std::size_t begin, std::size_t end) {
    AreaResize::Buffers buffers;
    std::vector<float> row(dw * 3);
    for (std::size_t y = begin; y < end; ++y) {
      resize.Row(static_cast<int>(y), row.data(), buffers);
      // normalize(): / float32(255), - mean, / std, each in float32, to
      // CHW.
      for (std::size_t c = 0; c < 3; ++c) {
        float* const target = out.data() + c * plane + y * dw;
        const float mean = kMean[c], std = kStd[c];
        for (std::size_t x = 0; x < dw; ++x)
          target[x] = (row[x * 3 + c] / 255.0F - mean) / std;
      }
    }
  });
}

}  // namespace gufo::models::nemochonk::vision
