#pragma once

// A plain Qwen3 dense stack with random weights, as Qwen3Decoder and
// Qwen3Prefill run one, in f32 with the bf16 weights as they are.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "src/platform/npu/host_ops.hpp"

namespace gufo::test {

inline constexpr int kLayers = 28, kHidden = 2048, kFfn = 6144, kHeads = 16,
                     kKvHeads = 8, kHeadDim = 128;

inline std::uint16_t Bf16(float f) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}
inline float Float(std::uint16_t h) {
  return std::bit_cast<float>(std::uint32_t(h) << 16);
}

struct Matrix {
  int n{}, k{};
  std::vector<std::uint16_t> bits;

  // Roughly normal weights that keep the size of their input.
  Matrix(int outputs, int inputs, std::mt19937_64& rng)
      : n(outputs), k(inputs), bits(std::size_t(outputs) * inputs) {
    const float scale = 1.0f / (147.8f * std::sqrt(float(inputs)));
    for (auto& b : bits) {
      const std::uint64_t r = rng();
      int sum = 0;
      for (int i = 0; i < 4; ++i)
        sum += int(r >> (8 * i) & 255);
      b = Bf16((float(sum) - 510.0f) * scale);
    }
  }
  std::vector<float> operator()(const std::vector<float>& x) const {
    std::vector<float> y(static_cast<std::size_t>(n));
    npu::host::ParallelFor(y.size(), 64, [&](std::size_t lo, std::size_t hi) {
      npu::host::DotRowsBf16(x.data(), bits.data() + lo * std::size_t(k),
                             hi - lo, std::size_t(k), y.data() + lo);
    });
    return y;
  }
};

inline std::vector<float> RandomNorm(int n, std::mt19937_64& rng) {
  std::uniform_real_distribution<float> near_one(0.8f, 1.2f);
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v)
    x = near_one(rng);
  return v;
}

inline void RmsNorm(std::span<float> x, const std::vector<float>& weight) {
  double sum = 0;
  for (const float v : x)
    sum += double(v) * v;
  const double scale = 1 / std::sqrt(sum / double(x.size()) + 1e-6);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = float(x[i] * scale * weight[i]);
}

inline double RelativeError(std::span<const float> got,
                            std::span<const float> expected) {
  double error = 0, power = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    error += std::pow(double(got[i]) - expected[i], 2);
    power += std::pow(double(expected[i]), 2);
  }
  return std::sqrt(error / power);
}

class Qwen3Reference {
public:
  static constexpr double kTheta = 1e6;

  struct Layer {
    Matrix q, k, v, o, gate, up, down;
    std::vector<float> input_norm, post_norm, q_norm, k_norm;

    explicit Layer(std::mt19937_64& rng)
        : q(kHidden, kHidden, rng),
          k(kHidden / 2, kHidden, rng),
          v(kHidden / 2, kHidden, rng),
          o(kHidden, kHidden, rng),
          gate(kFfn, kHidden, rng),
          up(kFfn, kHidden, rng),
          down(kHidden, kFfn, rng),
          input_norm(RandomNorm(kHidden, rng)),
          post_norm(RandomNorm(kHidden, rng)),
          q_norm(RandomNorm(kHeadDim, rng)),
          k_norm(RandomNorm(kHeadDim, rng)) {}
  };
  // The K/V cache of a sequence: [layer][position * 8 heads][k 128 | v 128].
  using Cache = std::vector<std::vector<float>>;

  explicit Qwen3Reference(std::mt19937_64& rng) {
    // Layers repeat every kSets to save memory and time.
    for (int i = 0; i < kSets; ++i)
      sets_.emplace_back(rng);
  }
  const Layer& layer(int l) const { return sets_[std::size_t(l % kSets)]; }
  // For SetLayer of either program.
  template<typename Weights>
  Weights View(int l) const {
    const Layer& w = layer(l);
    return {w.q.bits.data(),    w.k.bits.data(),     w.v.bits.data(),
            w.o.bits.data(),    w.gate.bits.data(),  w.up.bits.data(),
            w.down.bits.data(), w.input_norm.data(), w.post_norm.data(),
            w.q_norm.data(),    w.k_norm.data()};
  }

  static Cache EmptyCache() { return Cache(kLayers); }
  static std::size_t Entry(int position, int head) {
    return std::size_t(position * kKvHeads + head) * 2 * kHeadDim;
  }

  // The row after those in the cache; returns its state before the final norm.
  std::vector<float> Forward(std::vector<float> h, Cache& cache) const {
    for (int l = 0; l < kLayers; ++l) {
      const Layer& w = layer(l);
      std::vector<float>& held = cache[std::size_t(l)];
      const int position = int(held.size() / Entry(1, 0));
      std::vector<float> x = h;
      RmsNorm(x, w.input_norm);
      std::vector<float> q = w.q(x), k = w.k(x);
      const std::vector<float> v = w.v(x);
      for (int i = 0; i < kHeads; ++i)
        Rotate(std::span(q).subspan(std::size_t(i) * kHeadDim, kHeadDim),
               w.q_norm, position);
      held.resize(held.size() + Entry(1, 0));
      for (int i = 0; i < kKvHeads; ++i) {
        const std::size_t at = std::size_t(i) * kHeadDim;
        Rotate(std::span(k).subspan(at, kHeadDim), w.k_norm, position);
        float* entry = held.data() + Entry(position, i);
        for (std::size_t d = 0; d < kHeadDim; ++d) {
          entry[d] = Float(Bf16(k[at + d]));
          entry[kHeadDim + d] = Float(Bf16(v[at + d]));
        }
      }
      std::vector<float> mixed(kHidden, 0.0f);
      for (int i = 0; i < kHeads; ++i) {
        const float* query = q.data() + i * kHeadDim;
        std::vector<double> weights;
        double top = -INFINITY, total = 0;
        for (int p = 0; p <= position; ++p) {
          double dot = 0;
          for (int d = 0; d < kHeadDim; ++d)
            dot += double(query[d]) * held[Entry(p, i / 2) + std::size_t(d)];
          weights.push_back(dot / std::sqrt(double(kHeadDim)));
          top = std::max(top, weights.back());
        }
        for (double& e : weights)
          total += e = std::exp(e - top);
        for (int p = 0; p <= position; ++p)
          for (int d = 0; d < kHeadDim; ++d)
            mixed[std::size_t(i * kHeadDim + d)] +=
                float(weights[std::size_t(p)] / total) *
                held[Entry(p, i / 2) + std::size_t(kHeadDim + d)];
      }
      Add(h, w.o(mixed));
      x = h;
      RmsNorm(x, w.post_norm);
      std::vector<float> gate = w.gate(x);
      const std::vector<float> up = w.up(x);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] *= up[i] / (1 + std::exp(-gate[i]));
      Add(h, w.down(gate));
    }
    return h;
  }

private:
  static constexpr int kSets = 3;

  static void Add(std::vector<float>& x, const std::vector<float>& y) {
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] += y[i];
  }
  static void Rotate(std::span<float> x, const std::vector<float>& weight,
                     int position) {
    RmsNorm(x, weight);
    constexpr std::size_t kHalf = kHeadDim / 2;
    for (std::size_t i = 0; i < kHalf; ++i) {
      const double a =
          position * std::pow(kTheta, -double(2 * i) / double(kHeadDim));
      const double u = x[i], v = x[i + kHalf];
      x[i] = float(u * std::cos(a) - v * std::sin(a));
      x[i + kHalf] = float(v * std::cos(a) + u * std::sin(a));
    }
  }

  std::vector<Layer> sets_;
};

}  // namespace gufo::test
