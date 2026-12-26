// The matrix-core projections and the norms around them against FP64 oracles
// that read plain row-major operands and share no code with the kernels.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/embedding_gemma2/hip/projections.hpp"
#include "src/models/embedding_gemma2/hip/vision_ops.hpp"
#include "src/models/embedding_gemma2/tests/hip_oracle.hpp"

namespace hip = gufo::models::embedding_gemma2::hip;
using namespace gufo::models::embedding_gemma2::oracle;

namespace {

void TestProjection(std::uint32_t rows, std::uint32_t channels,
                    std::uint32_t inner, hipStream_t stream) {
  std::mt19937 rng(rows + channels + inner);
  const Matrix weight = Random(channels, inner, 0.05F, &rng);
  const Matrix input = Random(rows, inner, 1.0F, &rng);
  const Device<Bf16> w(PackedWeights(weight)), x(Packed(input));
  // One row more than the result has, which must stay as it is.
  const Device<float> y(
      std::vector<float>(std::size_t{rows + 1} * channels, 7.0F));
  hip::LaunchProjection(w.get(), x.get(), rows, y.get(), channels, inner,
                        stream);
  const std::vector<float> actual = y.Read(stream);
  double worst = 0.0;
  for (std::uint32_t r = 0; r < rows; r += Step(rows)) {
    for (std::uint32_t c = 0; c < channels; c += 7) {
      const Exact e = Dot(input, r, weight, c);
      const double error =
          std::abs(actual[std::size_t{r} * channels + c] - e.sum);
      worst = std::max(worst, error / (e.magnitude * kFloatError));
      Check(std::isfinite(error), "projection is not finite");
    }
  }
  std::cout << "projection " << rows << "x" << channels << "x" << inner
            << ": error " << worst << " units of the sum of magnitudes\n";
  // Sequential sums of `inner` terms stay well below their worst case.
  Check(worst < 8.0, "projection differs from the oracle");
  for (std::uint32_t c = 0; c < channels; ++c)
    Check(actual[std::size_t{rows} * channels + c] == 7.0F,
          "projection writes behind the last row");

  // The last row alone gives the same bits.
  Matrix last{1, inner, {}};
  last.data.assign(input.data.end() - inner, input.data.end());
  const Device<Bf16> alone(Packed(last));
  const Device<float> z(std::vector<float>(channels, 0.0F));
  hip::LaunchProjection(w.get(), alone.get(), 1, z.get(), channels, inner,
                        stream);
  const std::vector<float> single = z.Read(stream);
  Check(std::equal(single.begin(), single.end(),
                   actual.begin() + std::size_t{rows - 1} * channels),
        "a row alone differs from the same row in a batch");
}

void TestGated(std::uint32_t rows, std::uint32_t width, std::uint32_t inner,
               hipStream_t stream) {
  std::mt19937 rng(rows + width);
  const Matrix weight = Random(2 * width, inner, 0.08F, &rng);
  const Matrix input = Random(rows, inner, 1.0F, &rng);
  const Device<Bf16> w(PackedWeights(weight, true)), x(Packed(input));
  const std::uint32_t padded = hip::PaddedRows(rows);
  const Device<Bf16> y(std::vector<Bf16>(std::size_t{padded} * width));
  hip::LaunchGatedProjection(w.get(), x.get(), rows, y.get(), width, inner,
                             stream);
  const std::vector<Bf16> actual = y.Read(stream);
  double worst = 0.0;
  for (std::uint32_t r = 0; r < rows; r += Step(rows)) {
    for (std::uint32_t c = 0; c < width; c += 5) {
      const Exact gate = Dot(input, r, weight, c);
      const Exact up = Dot(input, r, weight, width + c);
      const double expected = Gelu(gate.sum) * up.sum;
      const double error =
          std::abs(Load(actual[hip::PackedIndex(padded, r, c)]) - expected) -
          HalfUnit(expected);
      // Relative to what FP32 sums of the two projections allow.
      const double allowed =
          kFloatError * (1.2 * gate.magnitude * std::abs(up.sum) +
                         (std::abs(gate.sum) + 1.0) * up.magnitude);
      worst = std::max(worst, error / allowed);
      Check(std::isfinite(error), "gated projection is not finite");
    }
  }
  std::cout << "gated " << rows << "x" << width << "x" << inner << ": error "
            << worst << '\n';
  Check(worst < 8.0, "gated projection differs from the oracle");
}

void TestNorms(std::uint32_t rows, std::uint32_t width, hipStream_t stream) {
  constexpr float kEpsilon = 1e-6F;
  std::mt19937 rng(rows + width);
  std::normal_distribution<float> normal;
  const Matrix post = Random(1, width, 1.0F, &rng);
  const Matrix next = Random(1, width, 1.0F, &rng);
  std::vector<float> update(std::size_t{rows} * width), state(update.size());
  for (float& x : update)
    x = 3.0F * normal(rng);
  for (float& x : state)
    x = 20.0F * normal(rng);
  const Device<float> u(update), s(state);
  const Device<Bf16> p(post.data), q(next.data);
  const std::uint32_t padded = hip::PaddedRows(rows);
  const std::vector<Bf16> empty(std::size_t{padded} * width);
  const Device<Bf16> before(empty), after(empty);
  hip::LaunchPackedNorm(s.get(), q.get(), before.get(), rows, width, kEpsilon,
                        stream);
  hip::LaunchResidualNorm(u.get(), p.get(), s.get(), q.get(), after.get(), rows,
                          width, kEpsilon, stream);
  const std::vector<Bf16> normed = before.Read(stream);
  const std::vector<Bf16> output = after.Read(stream);
  const std::vector<float> sum = s.Read(stream);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::size_t at = std::size_t{r} * width;
    std::vector<double> x(state.begin() + at, state.begin() + at + width);
    const std::vector<double> dx(update.begin() + at,
                                 update.begin() + at + width);
    const std::vector<double> first = Normalized(x, next, kEpsilon);
    const std::vector<double> added = Normalized(dx, post, kEpsilon);
    for (std::uint32_t c = 0; c < width; ++c)
      x[c] += added[c];
    const std::vector<double> second = Normalized(x, next, kEpsilon);
    for (std::uint32_t c = 0; c < width; ++c) {
      const std::size_t packed = hip::PackedIndex(padded, r, c);
      Check(std::abs(Load(normed[packed]) - first[c]) <=
                HalfUnit(first[c]) + 1e-6 * std::abs(first[c]),
            "norm differs from the oracle");
      Check(std::abs(sum[at + c] - x[c]) <= 2e-5, "residual differs");
      Check(std::abs(Load(output[packed]) - second[c]) <=
                HalfUnit(second[c]) + 2e-6 * (std::abs(second[c]) + 1.0),
            "norm after the residual differs from the oracle");
    }
  }
  std::cout << "norms " << rows << "x" << width << ": ok\n";
}

void TestVisionQkv(std::uint32_t rows, std::uint32_t columns,
                   hipStream_t stream) {
  constexpr std::uint32_t kHidden = 768, kHeads = 12, kWidth = 64;
  const std::uint32_t n = rows * columns, padded = hip::VisionPaddedPatches(n);
  std::mt19937 rng(n);
  const Matrix weight = Random(3 * kHidden, kHidden, 0.05F, &rng);
  const Matrix input = Random(n, kHidden, 1.0F, &rng);
  const Matrix norms[2] = {Random(1, kWidth, 1.0F, &rng),
                           Random(1, kWidth, 1.0F, &rng)};
  std::vector<float> turns(std::size_t{hip::kVisionPositions} * 32);
  hip::FillVisionRotary(turns.data());
  const Device<Bf16> w(PackedWeights(weight)), x(Packed(input));
  const Device<Bf16> qn(norms[0].data), kn(norms[1].data);
  const Device<float> rotary(turns);
  const std::vector<Bf16> empty(std::size_t{padded} * kHidden, Round(kNan));
  const Device<Bf16> q(empty), k(empty), v(empty);
  hip::LaunchVisionQkv(w.get(), x.get(), qn.get(), kn.get(), rotary.get(),
                       q.get(), k.get(), v.get(), n, columns, stream);
  const std::vector<Bf16> actual[3] = {q.Read(stream), k.Read(stream),
                                       v.Read(stream)};
  double worst = 0.0;
  for (std::uint32_t p = 0; p < n; p += Step(n)) {
    for (std::uint32_t role = 0; role < 3; ++role) {
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        double y[kWidth], squares = 0.0;
        for (std::uint32_t i = 0; i < kWidth; ++i) {
          y[i] = Dot(input, p, weight, role * kHidden + h * kWidth + i).sum;
          squares += y[i] * y[i];
        }
        const double scale = 1.0 / std::sqrt(squares / kWidth + 1e-6);
        for (std::uint32_t i = 0; i < kWidth; ++i)
          y[i] *= scale * (role < 2 ? norms[role].at(0, i) : 1.0);
        for (std::uint32_t i = 0; i < kWidth; ++i) {
          double expected = y[i];
          if (role < 2) {
            const double angle =
                (i < 32 ? p % columns : p / columns) *
                std::pow(100.0, -static_cast<double>(i % 16) / 16.0);
            const bool second = i % 32 >= 16;
            expected = y[i] * std::cos(angle) +
                       (second ? y[i - 16] : -y[i + 16]) * std::sin(angle);
          }
          // Values are transposed within their fragment.
          const std::uint32_t row = role == 2 ? i % 16 : p % 16;
          const std::uint32_t column = role == 2 ? p % 16 : i % 16;
          const double got = Load(
              actual[role]
                    [(std::size_t{h} * padded + p / 16 * 16) * kWidth +
                     i / 16 * 256 + column / 8 * 128 + row * 8 + column % 8]);
          const double error = std::abs(got - expected) - HalfUnit(expected);
          Check(std::isfinite(got), "vision q, k or v is not finite");
          worst = std::max(worst, error);
        }
      }
    }
  }
  // Attention multiplies the values behind the last patch by zero.
  for (std::uint32_t p = n; p < padded; ++p)
    for (std::uint32_t i = 0; i < kHidden; ++i)
      Check(std::isfinite(Load(
                actual[2][(std::size_t{i / kWidth} * padded + p / 16 * 16) *
                              kWidth +
                          i % kWidth / 16 * 256 + p % 16 / 8 * 128 +
                          i % 16 * 8 + p % 8])),
            "a value behind the last patch is not finite");
  std::cout << "vision qkv " << rows << "x" << columns << ": error " << worst
            << '\n';
  Check(worst < 4e-6, "vision q, k or v differs from the oracle");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP embedding_gemma2_projections_hip_test: no GPU\n";
    return 77;
  }
  try {
    hipStream_t stream = nullptr;
    Ok(hipStreamCreate(&stream));
    for (const std::uint32_t rows : {1U, 16U, 17U, 63U, 65U, 1500U}) {
      TestProjection(rows, 768, 768, stream);
      TestProjection(rows, 512, 2048, stream);
      TestGated(rows, 2048, 512, stream);
      TestNorms(std::min(rows, 200U), 512, stream);
      TestNorms(std::min(rows, 200U), 768, stream);
    }
    TestProjection(5, 768, 3072, stream);
    // Several passes over the rows.
    TestProjection(6000, 512, 2048, stream);
    TestVisionQkv(3, 3, stream);
    TestVisionQkv(42, 57, stream);
    (void)hipStreamDestroy(stream);
  } catch (const std::exception& error) {
    std::cerr << "FAIL embedding_gemma2_projections_hip_test: " << error.what()
              << '\n';
    return 1;
  }
  return 0;
}
