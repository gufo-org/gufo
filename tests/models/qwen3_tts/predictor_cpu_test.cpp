// CpuPredictor against a plain double-precision loop: one layer, a prompt of
// two rows and then single rows, and the same bits for 1 and 4 threads.

#include "src/models/qwen3_tts/npu/predictor_cpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using gufo::models::qwen3_tts::npu::CpuPredictor;

constexpr int kH = CpuPredictor::kHidden, kF = CpuPredictor::kInner,
              kD = CpuPredictor::kHeadDim, kQ = CpuPredictor::kHeads * kD,
              kK = CpuPredictor::kKvHeads * kD, kVocabulary = 64, kRows = 5;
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

void Norm(double* x, int n) {
  double sum = 0;
  for (int i = 0; i < n; ++i)
    sum += x[i] * x[i];
  for (int i = 0; i < n; ++i)
    x[i] /= std::sqrt(sum / n + kEps);
}

void Rotate(double* x, int position) {
  Norm(x, kD);
  for (int i = 0; i < kD / 2; ++i) {
    const double a = position * std::pow(kTheta, -2.0 * i / kD);
    const double u = x[i], v = x[i + kD / 2];
    x[i] = u * std::cos(a) - v * std::sin(a);
    x[i + kD / 2] = v * std::cos(a) + u * std::sin(a);
  }
}

}  // namespace

int main() {
  if (!CpuPredictor::Supported()) {
    std::printf("SKIP: no AVX-512 VNNI or too few CPUs\n");
    return 77;
  }
  std::mt19937 rng(7);
  const double s = 1 / std::sqrt(double(kH));
  const Matrix q(kQ, kH, s, rng), k(kK, kH, s, rng), v(kK, kH, s, rng),
      o(kH, kQ, s, rng), gate(kF, kH, s, rng), up(kF, kH, s, rng),
      down(kH, kF, s, rng), head(kVocabulary, kH, s, rng);
  const std::vector<float> ones(kH, 1.f);
  std::vector<float> x(std::size_t(kRows) * kH);
  std::normal_distribution<float> normal;
  for (float& f : x)
    f = normal(rng);

  std::vector<Row> keys, values, expected;
  for (int r = 0; r < kRows; ++r) {
    Row h(x.begin() + r * kH, x.begin() + (r + 1) * kH), n = h;
    Norm(n.data(), kH);
    Row rq = q(n), rk = k(n);
    for (int i = 0; i < kQ; i += kD)
      Rotate(rq.data() + i, r);
    for (int i = 0; i < kK; i += kD)
      Rotate(rk.data() + i, r);
    keys.push_back(rk);
    values.push_back(v(n));
    Row mixed(kQ, 0.0);
    for (int a = 0; a < CpuPredictor::kHeads; ++a) {
      Row w;
      double total = 0;
      for (int t = 0; t <= r; ++t) {
        double dot = 0;
        for (int i = 0; i < kD; ++i)
          dot += rq[a * kD + i] * keys[t][a / 2 * kD + i];
        total += w.emplace_back(std::exp(dot / std::sqrt(double(kD))));
      }
      for (int t = 0; t <= r; ++t)
        for (int i = 0; i < kD; ++i)
          mixed[a * kD + i] += w[t] / total * values[t][a / 2 * kD + i];
    }
    const Row p = o(mixed);
    for (int i = 0; i < kH; ++i)
      h[i] += p[i];
    n = h;
    Norm(n.data(), kH);
    Row g = gate(n);
    const Row u = up(n);
    for (int i = 0; i < kF; ++i)
      g[i] *= u[i] / (1 + std::exp(-g[i]));
    const Row d = down(g);
    for (int i = 0; i < kH; ++i)
      h[i] += d[i];
    Norm(h.data(), kH);
    expected.push_back(head(h));
  }

  int failures = 0;
  std::vector<float> first;
  for (const int threads : {1, CpuPredictor::kThreads}) {
    CpuPredictor predictor(1, 1, kVocabulary, float(kEps), float(kTheta),
                           threads);
    predictor.SetLayer(
        0, {q.bits.data(), k.bits.data(), v.bits.data(), o.bits.data(),
            gate.bits.data(), up.bits.data(), down.bits.data(), ones.data(),
            ones.data(), ones.data(), ones.data()});
    predictor.SetHead(0, head.bits.data());
    predictor.SetFinalNorm(ones.data());
    std::vector<float> logits(std::size_t(kRows) * kVocabulary);
    for (int frame = 0; frame < 3; ++frame)  // later frames start over
      predictor.Frame([&] {
        predictor.Run(x.data(), 2, 0, 0, logits.data() + kVocabulary);
        for (int r = 2; r < kRows; ++r)
          predictor.Run(x.data() + r * kH, 1, r, 0,
                        logits.data() + r * kVocabulary);
      });
    double error = 0, power = 0;
    for (int r = 1; r < kRows; ++r)
      for (int i = 0; i < kVocabulary; ++i) {
        error += std::pow(logits[r * kVocabulary + i] - expected[r][i], 2);
        power += std::pow(expected[r][i], 2);
      }
    std::printf("%d threads: relative error %.1e\n", threads,
                std::sqrt(error / power));
    failures += !(std::sqrt(error / power) < 3e-2);
    if (first.empty())
      first = logits;
    failures += first != logits;
  }
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures != 0;
}
