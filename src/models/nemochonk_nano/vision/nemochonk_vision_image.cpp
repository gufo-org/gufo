#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/image.hpp>
#include <stdexcept>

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

/// resizeAreaFast_ (both scales integers): each output the mean of its
/// block, summed four terms at a time as OpenCV's unrolled loop does.
std::vector<float> AreaFast(std::span<const float> src, int sw, int cn, int dw,
                            int dh, int sx, int sy) {
  const int area = sx * sy;
  const float scale = 1.0F / static_cast<float>(area);
  std::vector<std::size_t> offsets;
  for (int y = 0; y < sy; ++y)
    for (int x = 0; x < sx; ++x)
      offsets.push_back((static_cast<std::size_t>(y) * sw + x) * cn);
  std::vector<float> out(static_cast<std::size_t>(dw) * dh * cn);
  for (int dy = 0; dy < dh; ++dy) {
    for (int dx = 0; dx < dw; ++dx) {
      const float* base = src.data() + (static_cast<std::size_t>(dy) * sy * sw +
                                        static_cast<std::size_t>(dx) * sx) *
                                           cn;
      for (int c = 0; c < cn; ++c) {
        const float* s = base + c;
        float sum = 0.0F;
        int k = 0;
        for (; k <= area - 4; k += 4)
          sum += s[offsets[k]] + s[offsets[k + 1]] + s[offsets[k + 2]] +
                 s[offsets[k + 3]];
        for (; k < area; ++k)
          sum += s[offsets[k]];
        out[(static_cast<std::size_t>(dy) * dw + dx) * cn + c] = sum * scale;
      }
    }
  }
  return out;
}

/// resizeArea_ (a general downscale): each source row's horizontal sums,
/// weighted into its output rows.
std::vector<float> AreaGeneral(std::span<const float> src, int sw, int sh,
                               int cn, int dw, int dh, double scale_x,
                               double scale_y) {
  const auto xtab = AreaTable(sw, dw, scale_x);
  const auto ytab = AreaTable(sh, dh, scale_y);
  const std::size_t width = static_cast<std::size_t>(dw) * cn;
  std::vector<float> out(width * dh);
  std::vector<float> buf(width), sum(width);
  for (int dy = 0; dy < dh; ++dy) {
    bool first = true;
    for (const AreaTerm& y : ytab[static_cast<std::size_t>(dy)]) {
      const float* row =
          src.data() + static_cast<std::size_t>(y.source) * sw * cn;
      std::fill(buf.begin(), buf.end(), 0.0F);
      for (int dx = 0; dx < dw; ++dx) {
        float* b = buf.data() + static_cast<std::size_t>(dx) * cn;
        for (const AreaTerm& x : xtab[static_cast<std::size_t>(dx)]) {
          const float* s = row + static_cast<std::size_t>(x.source) * cn;
          for (int c = 0; c < cn; ++c)
            b[c] = b[c] + s[c] * x.weight;
        }
      }
      for (std::size_t i = 0; i < width; ++i)
        sum[i] = first ? y.weight * buf[i] : sum[i] + y.weight * buf[i];
      first = false;
    }
    std::copy(sum.begin(), sum.end(),
              out.begin() + static_cast<std::ptrdiff_t>(dy * width));
  }
  return out;
}

/// One axis of OpenCV's area-mode two-tap interpolation: the source index
/// and fraction of each output index.
void AreaLinearTap(int d, double scale, double inv_scale, int* source,
                   float* fraction) {
  const int s = static_cast<int>(std::floor(d * scale));
  auto f = static_cast<float>((d + 1) - (s + 1) * inv_scale);
  f = f <= 0 ? 0.0F : f - static_cast<float>(std::floor(f));
  *source = s;
  *fraction = f;
}

/// cv::resize's INTER_AREA when either axis grows: HResizeLinear over every
/// source row, then VResizeLinear of the two (clamped) rows of each output.
std::vector<float> AreaLinear(std::span<const float> src, int sw, int sh,
                              int cn, int dw, int dh, double scale_x,
                              double inv_x, double scale_y, double inv_y) {
  std::vector<int> xs(static_cast<std::size_t>(dw));
  std::vector<float> a0(static_cast<std::size_t>(dw)),
      a1(static_cast<std::size_t>(dw));
  int xmax = dw;  // from here on out = src[sx] (no second tap)
  for (int dx = 0; dx < dw; ++dx) {
    int s = 0;
    float f = 0.0F;
    AreaLinearTap(dx, scale_x, inv_x, &s, &f);
    if (s + 1 >= sw) {
      xmax = std::min(xmax, dx);
      if (s >= sw - 1) {
        f = 0.0F;
        s = sw - 1;
      }
    }
    xs[static_cast<std::size_t>(dx)] = s;
    a0[static_cast<std::size_t>(dx)] = 1.0F - f;
    a1[static_cast<std::size_t>(dx)] = f;
  }
  const std::size_t width = static_cast<std::size_t>(dw) * cn;
  std::vector<float> hor(width * sh);
  for (int y = 0; y < sh; ++y) {
    const float* row = src.data() + static_cast<std::size_t>(y) * sw * cn;
    float* h = hor.data() + static_cast<std::size_t>(y) * width;
    for (int dx = 0; dx < dw; ++dx) {
      const auto i = static_cast<std::size_t>(dx);
      const std::size_t s = static_cast<std::size_t>(xs[i]) * cn;
      for (int c = 0; c < cn; ++c)
        h[i * cn + c] = dx < xmax ? row[s + c] * a0[i] + row[s + cn + c] * a1[i]
                                  : row[s + c];
    }
  }
  std::vector<float> out(width * dh);
  for (int dy = 0; dy < dh; ++dy) {
    int s = 0;
    float f = 0.0F;
    AreaLinearTap(dy, scale_y, inv_y, &s, &f);
    const float b0 = 1.0F - f;
    const float b1 = f;
    const float* r0 =
        hor.data() + static_cast<std::size_t>(std::clamp(s, 0, sh - 1)) * width;
    const float* r1 =
        hor.data() +
        static_cast<std::size_t>(std::clamp(s + 1, 0, sh - 1)) * width;
    float* o = out.data() + static_cast<std::size_t>(dy) * width;
    for (std::size_t i = 0; i < width; ++i)
      o[i] = r0[i] * b0 + r1[i] * b1;
  }
  return out;
}

}  // namespace

RgbImage DecodeImage(std::span<const std::uint8_t> bytes) {
  core::Image decoded = core::DecodeImage(bytes);
  RgbImage out{static_cast<int>(decoded.width),
               static_cast<int>(decoded.height), std::move(decoded.pixels)};
  // Only PNG keeps alpha through Gufo's RGBA decode (tRNS included).
  static constexpr std::uint8_t kPng[8] = {0x89, 'P',  'N',  'G',
                                           '\r', '\n', 0x1A, '\n'};
  if (bytes.size() < sizeof kPng || std::memcmp(bytes.data(), kPng, 8) != 0)
    return out;
  const core::RgbaImage rgba = core::DecodeImageRgba(bytes);
  const std::size_t pixels = std::size_t{rgba.width} * rgba.height;
  bool transparent = false;
  for (std::size_t i = 0; i < pixels && !transparent; ++i)
    transparent = rgba.rgba[4 * i + 3] != 255;
  if (!transparent)
    return out;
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
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint32_t a = rgba[4 * i + 3];
    for (std::size_t c = 0; c < 3; ++c) {
      // Pillow's BLEND: DIV255(255 (255 - a) + c a).
      const std::uint32_t t = 255U * (255U - a) + rgba[4 * i + c] * a + 128U;
      out[3 * i + c] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
    }
  }
  return out;
}

std::vector<float> ResizeArea(std::span<const float> src, int src_width,
                              int src_height, int channels, int dst_width,
                              int dst_height) {
  if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
      channels <= 0 ||
      src.size() != static_cast<std::size_t>(src_width) * src_height * channels)
    throw std::invalid_argument("ResizeArea: invalid sizes");
  // cv::resize copies an image of the requested size.
  if (src_width == dst_width && src_height == dst_height)
    return {src.begin(), src.end()};
  const double inv_x = static_cast<double>(dst_width) / src_width;
  const double inv_y = static_cast<double>(dst_height) / src_height;
  const double scale_x = 1.0 / inv_x;
  const double scale_y = 1.0 / inv_y;
  if (scale_x >= 1 && scale_y >= 1) {
    const int isx = static_cast<int>(std::lround(scale_x));
    const int isy = static_cast<int>(std::lround(scale_y));
    if (std::abs(scale_x - isx) < __DBL_EPSILON__ &&
        std::abs(scale_y - isy) < __DBL_EPSILON__)
      return AreaFast(src, src_width, channels, dst_width, dst_height, isx,
                      isy);
    return AreaGeneral(src, src_width, src_height, channels, dst_width,
                       dst_height, scale_x, scale_y);
  }
  return AreaLinear(src, src_width, src_height, channels, dst_width, dst_height,
                    scale_x, inv_x, scale_y, inv_y);
}

std::vector<float> Preprocess(std::span<const std::uint8_t> rgb, int width,
                              int height, const ImageGrid& grid) {
  const std::size_t pixels =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (width <= 0 || height <= 0 || rgb.size() != pixels * 3)
    throw std::invalid_argument("RGB buffer does not match the image size");
  // np.array(image, dtype=np.float32), then cv2.resize.
  const std::vector<float> samples(rgb.begin(), rgb.end());
  const int dw = grid.width();
  const int dh = grid.height();
  const std::vector<float> resized =
      ResizeArea(samples, width, height, 3, dw, dh);
  // normalize(): / float32(255), - mean, / std, each in float32, to CHW.
  const std::size_t plane = static_cast<std::size_t>(dw) * dh;
  std::vector<float> out(plane * 3);
  for (std::size_t i = 0; i < plane; ++i) {
    for (std::size_t c = 0; c < 3; ++c) {
      float x = resized[i * 3 + c] / 255.0F;
      x -= kMean[c];
      x /= kStd[c];
      out[c * plane + i] = x;
    }
  }
  return out;
}

}  // namespace gufo::models::nemochonk::vision
