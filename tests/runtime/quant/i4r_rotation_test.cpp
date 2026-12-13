#include "src/runtime/quant/i4r_rotation.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using gufo::quant::kI4rBlock;

void Expect(bool ok, std::string_view message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

double H(std::size_t i, std::size_t j) {
  const bool even = std::popcount(static_cast<std::uint32_t>(i & j)) % 2 == 0;
  return (even ? 1.0 : -1.0) / std::sqrt(static_cast<double>(kI4rBlock));
}

void TestTransform() {
  std::vector<float> in(kI4rBlock);
  for (std::size_t j = 0; j < kI4rBlock; ++j)
    in[j] = static_cast<float>((j * 37) % 23) - 11.0F;
  std::vector<float> v = in;
  gufo::quant::RotateBlock128(v.data());
  for (std::size_t i = 0; i < kI4rBlock; ++i) {
    double want = 0.0;
    for (std::size_t j = 0; j < kI4rBlock; ++j)
      want += H(i, j) * in[j];
    Expect(std::abs(v[i] - want) < 1.0e-4,
           "Hn matches the Sylvester definition");
  }
  gufo::quant::RotateBlock128(v.data());
  for (std::size_t i = 0; i < kI4rBlock; ++i)
    Expect(std::abs(v[i] - in[i]) < 1.0e-4F, "Hn is its own inverse");
}

// W built explicitly from its definition, independent of the staged code.
void TestGemv(std::size_t n_out, std::size_t n_in) {
  std::vector<float> m(n_out * n_in), x(n_in), su(n_in), sv(n_out), got(n_out);
  for (std::size_t i = 0; i < m.size(); ++i)
    m[i] = static_cast<float>((i * 101) % 17) - 8.0F;
  for (std::size_t i = 0; i < n_in; ++i) {
    x[i] = static_cast<float>((i * 7) % 11) - 5.0F;
    su[i] = i % 3 == 0 ? -1.0F : 1.0F;
  }
  for (std::size_t i = 0; i < n_out; ++i)
    sv[i] = i % 5 == 0 ? 1.0F : -1.0F;
  gufo::quant::RotatedGemv(m.data(), n_out, n_in, x.data(), su.data(),
                           sv.data(), got.data());
  for (std::size_t r = 0; r < n_out; ++r) {
    const std::size_t rb = r / kI4rBlock * kI4rBlock;
    double y = 0.0;
    for (std::size_t c = 0; c < n_in; ++c) {
      const std::size_t cb = c / kI4rBlock * kI4rBlock;
      double w = 0.0;
      for (std::size_t a = 0; a < kI4rBlock; ++a)
        for (std::size_t b = 0; b < kI4rBlock; ++b)
          w += H(r - rb, a) * m[(rb + a) * n_in + cb + b] * H(b, c - cb);
      y += sv[r] * w * su[c] * x[c];
    }
    Expect(std::abs(got[r] - y) < 1.0e-3 * (1.0 + std::abs(y)),
           "RotatedGemv matches diag(sv) Hn M Hn diag(su) x");
  }
}

}  // namespace

int main() {
  TestTransform();
  TestGemv(128, 128);
  TestGemv(256, 384);
  return 0;
}
