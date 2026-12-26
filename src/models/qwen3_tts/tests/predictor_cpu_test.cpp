// CpuPredictor against a plain double-precision loop: two layers, random norm
// weights, a prompt of two rows and then single rows up to kCapacity, a
// different head per row, and the same bits for any number of threads and for
// a sequence among others as alone.

#include "src/models/qwen3_tts/npu/predictor_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using gufo::models::qwen3_tts::npu::CpuPredictor;

constexpr int kH = CpuPredictor::kHidden, kF = CpuPredictor::kInner,
              kD = CpuPredictor::kHeadDim, kQ = CpuPredictor::kHeads * kD,
              kK = CpuPredictor::kKvHeads * kD, kVocabulary = 64,
              kRows = CpuPredictor::kCapacity, kLayers = 2;
constexpr double kEps = 1e-6, kTheta = 1e6;

using Row = std::vector<double>;

struct Matrix {
  int n, k;
  std::vector<std::uint16_t> bits;
  Matrix(int outputs, int inputs, double scale, std::mt19937& rng)
      : n(outputs), k(inputs), bits(std::size_t(outputs) * inputs) {
    std::normal_distribution<float> normal;
    for (auto& b : bits) {
      const float f = normal(rng) * float(scale);
      std::uint32_t u;
      std::memcpy(&u, &f, 4);
      b = std::uint16_t(u >> 16);
    }
  }
  Row operator()(const Row& x) const {
    Row y(std::size_t(n), 0.0);
    for (int r = 0; r < n; ++r)
      for (int i = 0; i < k; ++i) {
        const std::uint32_t u = std::uint32_t(bits[std::size_t(r) * k + i])
                                << 16;
        float f;
        std::memcpy(&f, &u, 4);
        y[r] += double(f) * x[i];
      }
    return y;
  }
};

// Norm weights near 1, so a swapped or ignored weight changes the result.
std::vector<float> NormWeights(int n, std::mt19937& rng) {
  std::uniform_real_distribution<float> uniform(0.5F, 1.5F);
  std::vector<float> w(static_cast<std::size_t>(n));
  for (float& f : w)
    f = uniform(rng);
  return w;
}

void Norm(double* x, const std::vector<float>& weight) {
  const int n = int(weight.size());
  double sum = 0;
  for (int i = 0; i < n; ++i)
    sum += x[i] * x[i];
  const double scale = 1 / std::sqrt(sum / n + kEps);
  for (int i = 0; i < n; ++i)
    x[i] *= scale * weight[std::size_t(i)];
}

void Rotate(double* x, const std::vector<float>& weight, int position) {
  Norm(x, weight);
  for (int i = 0; i < kD / 2; ++i) {
    const double a = position * std::pow(kTheta, -2.0 * i / kD);
    const double u = x[i], v = x[i + kD / 2];
    x[i] = u * std::cos(a) - v * std::sin(a);
    x[i + kD / 2] = v * std::cos(a) + u * std::sin(a);
  }
}

struct Layer {
  Matrix q, k, v, o, gate, up, down;
  std::vector<float> input_norm, post_norm, q_norm, k_norm;
  std::vector<Row> keys, values;

  explicit Layer(std::mt19937& rng)
      : q(kQ, kH, 1 / std::sqrt(double(kH)), rng),
        k(kK, kH, 1 / std::sqrt(double(kH)), rng),
        v(kK, kH, 1 / std::sqrt(double(kH)), rng),
        o(kH, kQ, 1 / std::sqrt(double(kQ)), rng),
        gate(kF, kH, 1 / std::sqrt(double(kH)), rng),
        up(kF, kH, 1 / std::sqrt(double(kH)), rng),
        down(kH, kF, 1 / std::sqrt(double(kF)), rng),
        input_norm(NormWeights(kH, rng)),
        post_norm(NormWeights(kH, rng)),
        q_norm(NormWeights(kD, rng)),
        k_norm(NormWeights(kD, rng)) {}

  // One position through the layer, in place.
  void Forward(Row& h, int position) {
    Row n = h;
    Norm(n.data(), input_norm);
    Row rq = q(n), rk = k(n);
    for (int i = 0; i < kQ; i += kD)
      Rotate(rq.data() + i, q_norm, position);
    for (int i = 0; i < kK; i += kD)
      Rotate(rk.data() + i, k_norm, position);
    keys.push_back(rk);
    values.push_back(v(n));
    Row mixed(kQ, 0.0);
    for (int a = 0; a < CpuPredictor::kHeads; ++a) {
      Row w;
      double total = 0;
      for (int t = 0; t <= position; ++t) {
        double dot = 0;
        for (int i = 0; i < kD; ++i)
          dot += rq[a * kD + i] * keys[t][a / 2 * kD + i];
        total += w.emplace_back(std::exp(dot / std::sqrt(double(kD))));
      }
      for (int t = 0; t <= position; ++t)
        for (int i = 0; i < kD; ++i)
          mixed[a * kD + i] += w[t] / total * values[t][a / 2 * kD + i];
    }
    const Row p = o(mixed);
    for (int i = 0; i < kH; ++i)
      h[i] += p[i];
    n = h;
    Norm(n.data(), post_norm);
    Row g = gate(n);
    const Row u = up(n);
    for (int i = 0; i < kF; ++i)
      g[i] *= u[i] / (1 + std::exp(-g[i]));
    const Row d = down(g);
    for (int i = 0; i < kH; ++i)
      h[i] += d[i];
  }
};

}  // namespace

int main() {
  if (!CpuPredictor::Supported()) {
    std::printf("SKIP: no AVX-512 VNNI or too few CPUs\n");
    return 77;
  }
  std::mt19937 rng(7);
  std::vector<Layer> layers;
  for (int l = 0; l < kLayers; ++l)
    layers.emplace_back(rng);
  // Row r's logits come from head r - 1, as code r comes from head r - 1.
  std::vector<Matrix> heads;
  for (int h = 0; h + 1 < kRows; ++h)
    heads.emplace_back(kVocabulary, kH, 1 / std::sqrt(double(kH)), rng);
  const std::vector<float> final_norm = NormWeights(kH, rng);
  std::vector<float> x(std::size_t(kRows) * kH);
  std::normal_distribution<float> normal;
  for (float& f : x)
    f = normal(rng);

  std::vector<Row> expected(kRows);
  for (int r = 0; r < kRows; ++r) {
    Row h(x.begin() + r * kH, x.begin() + (r + 1) * kH);
    for (Layer& layer : layers)
      layer.Forward(h, r);
    Norm(h.data(), final_norm);
    if (r > 0)
      expected[std::size_t(r)] = heads[std::size_t(r - 1)](h);
  }

  int failures = 0;
  std::vector<float> first;
  for (const int threads : {1, 4, CpuPredictor::kThreads}) {
    CpuPredictor predictor(kLayers, kRows - 1, kVocabulary, float(kEps),
                           float(kTheta), threads);
    for (int l = 0; l < kLayers; ++l) {
      const Layer& w = layers[std::size_t(l)];
      predictor.SetLayer(
          l, {w.q.bits.data(), w.k.bits.data(), w.v.bits.data(),
              w.o.bits.data(), w.gate.bits.data(), w.up.bits.data(),
              w.down.bits.data(), w.input_norm.data(), w.post_norm.data(),
              w.q_norm.data(), w.k_norm.data()});
    }
    for (int h = 0; h + 1 < kRows; ++h)
      predictor.SetHead(h, heads[std::size_t(h)].bits.data());
    predictor.SetFinalNorm(final_norm.data());
    std::vector<float> logits(std::size_t(kRows) * kVocabulary);
    for (int frame = 0; frame < 3; ++frame)  // later frames start over
      predictor.Frame(1, [&] {
        predictor.Run(x.data(), 1, 2, 0, 0, logits.data() + kVocabulary);
        for (int r = 2; r < kRows; ++r)
          predictor.Run(x.data() + r * kH, 1, 1, r, r - 1,
                        logits.data() + r * kVocabulary);
      });
    double worst = 0;
    for (int r = 1; r < kRows; ++r) {
      double error = 0, power = 0;
      for (int i = 0; i < kVocabulary; ++i) {
        error += std::pow(logits[r * kVocabulary + i] - expected[r][i], 2);
        power += std::pow(expected[r][i], 2);
      }
      worst = std::max(worst, std::sqrt(error / power));
    }
    std::printf("%d threads: worst relative error per row %.1e\n", threads,
                worst);
    failures += !(worst < 3e-2);
    if (first.empty())
      first = logits;
    failures += first != logits;

    // Sequence s has the same rows, moved on by s: 0 is that from above.
    const auto row = [&](int s, int r) {
      return x.data() + (r + s) % kRows * kH;
    };
    const auto run = [&](const std::vector<int>& sequences) {
      const int n = int(sequences.size());
      std::vector<float> in(std::size_t(n) * 2 * kH),
          out(std::size_t(n) * kVocabulary), all;
      predictor.Frame(n, [&] {
        for (int r = 0; r + 1 < kRows; ++r) {
          const int rows = r == 0 ? 2 : 1, position = r == 0 ? 0 : r + 1;
          for (int i = 0; i < n * rows; ++i)
            std::copy_n(
                row(sequences[std::size_t(i / rows)], position + i % rows), kH,
                in.data() + i * kH);
          predictor.Run(in.data(), n, rows, position, r, out.data());
          all.insert(all.end(), out.begin(), out.end());
        }
      });
      return all;  // [row][sequence][kVocabulary]
    };
    std::vector<std::vector<float>> alone;
    for (int s = 0; s < CpuPredictor::kSequences; ++s)
      alone.push_back(run({s}));
    failures += !std::equal(alone[0].begin(), alone[0].end(),
                            logits.begin() + kVocabulary);
    for (const std::vector<int>& sequences :
         {std::vector<int>{1, 0}, {4, 2, 6}, {0, 1, 2, 3, 4, 5, 6, 7}}) {
      const std::vector<float> together = run(sequences);
      for (std::size_t i = 0; i < sequences.size(); ++i)
        for (int r = 0; r + 1 < kRows; ++r)
          failures += !std::equal(
              together.begin() +
                  std::ptrdiff_t((r * sequences.size() + i) * kVocabulary),
              together.begin() +
                  std::ptrdiff_t((r * sequences.size() + i + 1) * kVocabulary),
              alone[std::size_t(sequences[i])].begin() + r * kVocabulary);
    }
  }
  // Positions past the cache and heads past the last one are refused, and
  // the predictor still runs afterwards.
  {
    CpuPredictor predictor(1, 1, kVocabulary, float(kEps), float(kTheta),
                           CpuPredictor::kThreads);
    const Layer& w = layers[0];
    predictor.SetLayer(
        0, {w.q.bits.data(), w.k.bits.data(), w.v.bits.data(), w.o.bits.data(),
            w.gate.bits.data(), w.up.bits.data(), w.down.bits.data(),
            w.input_norm.data(), w.post_norm.data(), w.q_norm.data(),
            w.k_norm.data()});
    predictor.SetHead(0, heads[0].bits.data());
    predictor.SetFinalNorm(final_norm.data());
    std::vector<float> logits(kVocabulary);
    const auto refused = [&](int rows, int position, int head) {
      try {
        predictor.Frame(1, [&] {
          predictor.Run(x.data(), 1, rows, position, head, logits.data());
        });
      } catch (const std::out_of_range&) {
        return true;
      }
      return false;
    };
    failures += !refused(2, CpuPredictor::kCapacity - 1, 0);
    failures += !refused(1, CpuPredictor::kCapacity, 0);
    failures += !refused(1, 0, 1);
    failures += !refused(3, 0, 0);
    failures += refused(1, CpuPredictor::kCapacity - 1, 0);
  }
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures != 0;
}
