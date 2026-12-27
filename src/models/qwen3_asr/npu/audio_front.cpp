#include "src/models/qwen3_asr/npu/audio_front.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "gufo/ext/experimental/npu.hpp"

// Built with AVX-512 where CMake enables it, and portable elsewhere.
#if defined(__AVX512BF16__) && defined(__AVX512BW__)
#include "gufo/ext/families/qwen/npu/cpu_product.hpp"
#endif

namespace gufo::models::qwen3_asr::npu {
namespace {

namespace host = gufo::npu::host;
using Bf16 = std::uint16_t;

#if defined(__AVX512BF16__) && defined(__AVX512BW__)

using gufo::npu::Product;
void Store(Bf16* to, __m512 v) {
  gufo::npu::StoreBf16(to, v);
}
void StoreGelu(Bf16* to, __m512 v) {
  gufo::npu::StoreBf16(to, gufo::npu::Gelu(v));
}
void CheckCpu() {
  if (!__builtin_cpu_supports("avx512bf16") ||
      !__builtin_cpu_supports("avx512bw") ||
      !__builtin_cpu_supports("avx512dq") ||
      !__builtin_cpu_supports("avx512vl"))
    throw std::runtime_error("Qwen3-ASR NPU: the CPU lacks AVX-512 BF16");
}

#else

// As gufo::npu::Product.
struct Product {
  static constexpr int kLanes = 16;
  int in, out, taps, stride;
  std::vector<float> weights, bias;  // [output lanes][tap][input][kLanes]

  template<typename Weight>
  Product(int inputs, int outputs, int tap_count, Weight weight, const float* b)
      : in(inputs),
        out(outputs),
        taps(tap_count),
        stride(inputs),
        bias(std::size_t(outputs), 0.f) {
    if (b)
      std::copy_n(b, out, bias.begin());
    weights.reserve(std::size_t(in) * std::size_t(out) * std::size_t(taps));
    for (int p = 0; p < out; p += kLanes)
      for (int j = 0; j < taps; ++j)
        for (int i = 0; i < in; ++i)
          for (int o = 0; o < kLanes; ++o)
            weights.push_back(weight(p + o, i, j));
  }
  [[nodiscard]] int panels() const { return out / kLanes; }
  template<typename Done>
  void Run(const Bf16* x, const std::ptrdiff_t* offsets, int first_row,
           int last_row, int first_panel, int last_panel,
           const Done& done) const {
    int r = first_row;
    for (; r + kRows <= last_row; r += kRows)
      for (int p = first_panel; p < last_panel; ++p)
        Kernel<kRows>(x, offsets, r, p, done);
    for (; r < last_row; ++r)
      for (int p = first_panel; p < last_panel; ++p)
        Kernel<1>(x, offsets, r, p, done);
  }

private:
  static constexpr int kRows = 4;
  template<int kCount, typename Done>
  void Kernel(const Bf16* x, const std::ptrdiff_t* offsets, int row, int panel,
              const Done& done) const {
    float sum[kCount][kLanes];
    for (float* s : sum)
      std::copy_n(bias.data() + panel * kLanes, kLanes, s);
    const float* w = weights.data() + std::size_t(panel) * std::size_t(taps) *
                                          std::size_t(in) * kLanes;
    for (int j = 0; j < taps; ++j) {
      const Bf16* from = x + offsets[j] + std::ptrdiff_t(row) * stride;
      for (int i = 0; i < in; ++i, w += kLanes)
        for (int r = 0; r < kCount; ++r) {
          const float v =
              std::bit_cast<float>(std::uint32_t(from[r * stride + i]) << 16);
          for (int o = 0; o < kLanes; ++o)
            sum[r][o] += v * w[o];
        }
    }
    for (int r = 0; r < kCount; ++r)
      done(row + r, panel * kLanes, sum[r]);
  }
};
void Store(Bf16* to, const float* v) {
  host::FloatToBf16(v, to, Product::kLanes);
}
void StoreGelu(Bf16* to, const float* v) {
  float y[Product::kLanes];
  for (int i = 0; i < Product::kLanes; ++i)
    y[i] = 0.5f * v[i] * std::erfc(-v[i] * 0.70710678f);
  Store(to, y);
}
void CheckCpu() {}

#endif

constexpr int kKernel = 3;
// Lines and columns of the layers' outputs, whose inputs have twice as many:
// of the second convolution one column less.
constexpr int kHeights[] = {64, 32, 16}, kWidths[] = {50, 25, 13};
// Seconds at a time: enough for every core, few enough to stay in the cache.
constexpr std::size_t kBatch = 16;

std::vector<float> Floats(const Bf16* x, std::size_t n) {
  std::vector<float> out(n);
  host::Bf16ToFloat(x, out.data(), n);
  return out;
}

// [second][1 + lines + 1][1 + columns + 1][channels], the border always 0.
struct Plane {
  std::ptrdiff_t line{}, second{};
  int channels{};
  std::vector<Bf16> values;

  Plane(int height, int width, int channel_count)
      : line(std::ptrdiff_t(width + 2) * channel_count),
        second((height + 2) * line),
        channels(channel_count) {}
  void Reserve(std::size_t seconds) {
    values.resize(std::max(values.size(), seconds * std::size_t(second)));
  }
  Bf16* At(std::size_t s, int y, int x) {
    return values.data() + std::ptrdiff_t(s) * second + (y + 1) * line +
           (x + 1) * channels;
  }
};

}  // namespace

struct AudioFront::Impl {
  Product conv1, conv2, conv3, project;
  Plane mels{kMels, kFrames, 1},
      planes[3]{{kHeights[0], kWidths[0], kChannels},
                {kHeights[1], kWidths[1], kChannels},
                {kHeights[2], kWidths[2], kChannels}};

  // [outputs][kChannels][3][3], as nine taps of an input's channels.
  static Product Convolution(Part part) {
    const auto w = Floats(part.weight, std::size_t(kChannels) * kChannels * 9),
               b = Floats(part.bias, kChannels);
    Product p(
        kChannels, kChannels, 9,
        [&](int o, int i, int tap) {
          return w[(std::size_t(o) * kChannels + std::size_t(i)) * 9 +
                   std::size_t(tap)];
        },
        b.data());
    p.stride = 2 * kChannels;
    return p;
  }
  // Of one channel: a tap is a line of the kernel, and a zero.
  static Product First(Part part) {
    const auto w = Floats(part.weight, std::size_t(kChannels) * 9),
               b = Floats(part.bias, kChannels);
    Product p(
        kKernel + 1, kChannels, kKernel,
        [&](int o, int i, int tap) {
          return i < kKernel ? w[std::size_t(o * 9 + tap * kKernel + i)] : 0.f;
        },
        b.data());
    p.stride = 2;
    return p;
  }
  // [kHidden][kChannels][frequencies], a tap per frequency.
  static Product Projection(const Bf16* weight) {
    constexpr int kFrequencies = kHeights[2];
    const auto w = Floats(
        weight, std::size_t(kHidden) * kChannels * std::size_t(kFrequencies));
    return Product(
        kChannels, kHidden, kFrequencies,
        [&](int o, int i, int tap) {
          return w[(std::size_t(o) * kChannels + std::size_t(i)) *
                       kFrequencies +
                   std::size_t(tap)];
        },
        nullptr);
  }

  // Line y of the first `width` columns of a second.
  void Line(const Product& p, Plane& in, Plane& out, std::size_t s, int y,
            int width) {
    std::ptrdiff_t offsets[9];
    const int columns = p.taps / kKernel;
    for (int j = 0; j < p.taps; ++j)
      offsets[j] = j / columns * in.line + j % columns * in.channels;
    Bf16* const to = out.At(s, y, 0);
    p.Run(in.At(s, 2 * y - 1, -1), offsets, 0, width, 0, p.panels(),
          [&](int x, int o, const auto& v) {
            StoreGelu(to + std::ptrdiff_t(x) * kChannels + o, v);
          });
  }
};

AudioFront::AudioFront(Part conv1, Part conv2, Part conv3,
                       const std::uint16_t* out) {
  CheckCpu();
  impl_.reset(new Impl{Impl::First(conv1), Impl::Convolution(conv2),
                       Impl::Convolution(conv3), Impl::Projection(out)});
}
AudioFront::~AudioFront() = default;

std::size_t AudioFront::Tokens(std::size_t frames) {
  return frames / kFrames * kTimes + (frames % kFrames + 7) / 8;
}

void AudioFront::Run(
    std::span<const float> mel, std::size_t frames,
    const std::function<std::uint16_t*(std::size_t, int)>& row) {
  Impl& m = *impl_;
  const std::size_t seconds = (frames + kFrames - 1) / kFrames;
  for (std::size_t first = 0; first < seconds; first += kBatch) {
    const std::size_t count = std::min(kBatch, seconds - first);
    m.mels.Reserve(count);
    for (Plane& p : m.planes)
      p.Reserve(count);
    // The columns that the last second's times depend on.
    const auto width = [&](std::size_t s, int layer) {
      int w = int(Tokens(
          std::min<std::size_t>(kFrames, frames - (first + s) * kFrames)));
      for (int l = 2; l > layer; --l)
        w = std::min(2 * w, kWidths[l - 1]);
      return w;
    };
    const auto lines = [&](int layer, std::size_t grain, const auto& each) {
      const std::size_t n = std::size_t(kHeights[layer]);
      host::ParallelFor(count * n, grain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
          each(i / n, int(i % n), width(i / n, layer));
      });
    };
    host::ParallelFor(count * kMels, 32, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t i = lo; i < hi; ++i) {
        const std::size_t y = i % kMels, at = (first + i / kMels) * kFrames,
                          n = std::min<std::size_t>(kFrames, frames - at);
        Bf16* to = m.mels.At(i / kMels, int(y), 0);
        host::FloatToBf16(mel.data() + y * frames + at, to, n);
        std::fill(to + n, to + kFrames, Bf16(0));
      }
    });
    lines(0, 4, [&](std::size_t s, int y, int w) {
      m.Line(m.conv1, m.mels, m.planes[0], s, y, w);
    });
    lines(1, 2, [&](std::size_t s, int y, int w) {
      m.Line(m.conv2, m.planes[0], m.planes[1], s, y, w);
    });
    lines(2, 2, [&](std::size_t s, int y, int w) {
      m.Line(m.conv3, m.planes[1], m.planes[2], s, y, w);
    });
    host::ParallelFor(count, 1, [&](std::size_t lo, std::size_t hi) {
      std::ptrdiff_t offsets[kHeights[2]];
      for (int j = 0; j < kHeights[2]; ++j)
        offsets[j] = j * m.planes[2].line;
      for (std::size_t s = lo; s < hi; ++s) {
        const int times = width(s, 2);
        Bf16* to[kTimes];
        for (int t = 0; t < times; ++t)
          to[t] = row((first + s) * kTimes + std::size_t(t), t);
        m.project.Run(
            m.planes[2].At(s, 0, 0), offsets, 0, times, 0, m.project.panels(),
            [&](int t, int o, const auto& v) { Store(to[t] + o, v); });
      }
    });
  }
}

}  // namespace gufo::models::qwen3_asr::npu
