// npu::AudioFront against plain convolutions, with random weights: a second
// of log-mel and part of the next, whose missing frames are zeros.

#include "src/models/qwen3_asr/npu/audio_front.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numbers>
#include <random>
#include <vector>

namespace {

using gufo::models::qwen3_asr::npu::AudioFront;

constexpr int kChannels = AudioFront::kChannels, kHidden = AudioFront::kHidden,
              kMels = AudioFront::kMels, kFrames = AudioFront::kFrames;

std::uint16_t Bf16(float f) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}
float Float(std::uint16_t h) {
  return std::bit_cast<float>(std::uint32_t(h) << 16);
}

struct Weights {
  std::vector<std::uint16_t> weight, bias;
  Weights(int outputs, int inputs, std::mt19937& rng)
      : bias(std::size_t(outputs)) {
    std::normal_distribution<float> normal(0, 1.4f / std::sqrt(float(inputs)));
    for (int i = 0; i < outputs * inputs; ++i)
      weight.push_back(Bf16(normal(rng)));
    for (auto& b : bias)
      b = Bf16(normal(rng));
  }
};

// [height][width][channels]
struct Image {
  int height, width, channels;
  std::vector<float> values;
  Image(int h, int w, int c)
      : height(h),
        width(w),
        channels(c),
        values(std::size_t(h) * std::size_t(w) * std::size_t(c)) {}
  float* At(int y, int x) {
    return values.data() +
           (std::size_t(y) * std::size_t(width) + std::size_t(x)) *
               std::size_t(channels);
  }
};

// A 3 x 3 convolution of stride 2 and padding 1, and GELU.
Image Convolve(Image in, const Weights& w) {
  Image out((in.height + 1) / 2, (in.width + 1) / 2, kChannels);
  // [input][tap][output]
  std::vector<float> by_input(w.weight.size());
  for (int o = 0; o < kChannels; ++o)
    for (int i = 0; i < in.channels * 9; ++i)
      by_input[std::size_t(i * kChannels + o)] =
          Float(w.weight[std::size_t(o * in.channels * 9 + i)]);
  for (int y = 0; y < out.height; ++y)
    for (int x = 0; x < out.width; ++x) {
      float* to = out.At(y, x);
      for (int o = 0; o < kChannels; ++o)
        to[o] = Float(w.bias[std::size_t(o)]);
      for (int tap = 0; tap < 9; ++tap) {
        const int from_y = 2 * y + tap / 3 - 1, from_x = 2 * x + tap % 3 - 1;
        if (from_y < 0 || from_y >= in.height || from_x < 0 ||
            from_x >= in.width)
          continue;
        const float* from = in.At(from_y, from_x);
        for (int i = 0; i < in.channels; ++i) {
          const float v = from[i];
          const float* weights =
              by_input.data() + std::size_t(i * 9 + tap) * kChannels;
          for (int o = 0; o < kChannels; ++o)
            to[o] += v * weights[o];
        }
      }
      for (int o = 0; o < kChannels; ++o)
        to[o] *= 0.5f * std::erfc(-to[o] / std::numbers::sqrt2_v<float>);
    }
  return out;
}

int Test() {
  std::mt19937 rng(3);
  const Weights conv1(kChannels, 9, rng), conv2(kChannels, kChannels * 9, rng),
      conv3(kChannels, kChannels * 9, rng), last(kHidden, kChannels * 16, rng);
  AudioFront front({conv1.weight.data(), conv1.bias.data()},
                   {conv2.weight.data(), conv2.bias.data()},
                   {conv3.weight.data(), conv3.bias.data()},
                   last.weight.data());

  constexpr int kAll = kFrames + 42;
  std::normal_distribution<float> normal;
  std::vector<float> mel(std::size_t(kMels) * kAll);
  for (float& v : mel)
    v = normal(rng);
  const std::size_t tokens = AudioFront::Tokens(kAll);
  if (tokens != 13 + 6) {
    std::printf("FAIL: %zu tokens\n", tokens);
    return 1;
  }
  std::vector<std::uint16_t> got(tokens * kHidden);
  bool times = true;
  front.Run(mel, kAll, [&](std::size_t token, int time) {
    times &= token % 13 == std::size_t(time);
    return got.data() + token * kHidden;
  });

  double error = 0, power = 0;
  for (std::size_t second = 0; second < 2; ++second) {
    Image x(kMels, kFrames, 1);
    for (int y = 0; y < kMels; ++y)
      for (int f = 0; f < kFrames; ++f)
        if (const int at = int(second) * kFrames + f; at < kAll)
          *x.At(y, f) = Float(Bf16(mel[std::size_t(y * kAll + at)]));
    x = Convolve(Convolve(Convolve(x, conv1), conv2), conv3);
    for (std::size_t t = 0; t < 13 && second * 13 + t < tokens; ++t)
      for (int o = 0; o < kHidden; ++o) {
        double sum = 0;
        for (int c = 0; c < kChannels; ++c)
          for (int y = 0; y < 16; ++y)
            sum +=
                double(x.At(y, int(t))[c]) *
                Float(last.weight[std::size_t((o * kChannels + c) * 16 + y)]);
        const double off =
            Float(got[(second * 13 + t) * kHidden + std::size_t(o)]) - sum;
        error += off * off;
        power += sum * sum;
      }
  }
  const double relative = std::sqrt(error / power);
  std::printf("relative error %.1e\n", relative);
  const bool ok = times && relative < 1e-2;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return !ok;
}

}  // namespace

int main() {
  try {
    return Test();
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());  // a CPU without AVX-512 BF16
    return 77;
  }
}
