// The vision tower's attention against an FP64 oracle that shares no code with
// the kernel.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "src/models/embedding_gemma2/hip/packed.hpp"
#include "src/models/embedding_gemma2/hip/vision_ops.hpp"

namespace hip = gufo::models::embedding_gemma2::hip;

namespace {

constexpr std::size_t kHeads = 12, kWidth = 64, kHidden = kHeads * kWidth;

std::uint16_t Round(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >>
                                    16);
}
double Load(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}
bool Ok(hipError_t status) {
  return status == hipSuccess;
}

struct Case {
  std::size_t patches;
  /// Norm of a head's queries and keys: scores reach its square.
  float norm;
  /// Aligns every query against the keys, so that all scores are far below 0.
  bool negative;
  /// Later keys score higher and higher, so that the softmax base moves.
  bool rising;
};

// [head][patch][channel] rows of one operand.
std::vector<std::uint16_t> Rows(const Case& c, int operand, std::mt19937* rng) {
  std::normal_distribution<float> normal;
  std::vector<std::uint16_t> rows(kHidden * c.patches);
  for (std::size_t i = 0; i < rows.size(); i += kWidth) {
    float x[kWidth], sum = 0.0F;
    for (std::size_t j = 0; j < kWidth; ++j) {
      x[j] = normal(*rng);
      if (operand < 2 && (c.negative || c.rising))
        x[j] = x[j] * 0.1F + (c.negative && operand == 1 ? -1.0F : 1.0F);
      sum += x[j] * x[j];
    }
    float scale = (operand == 2 ? 8.0F : c.norm) / std::sqrt(sum);
    if (operand == 1 && c.rising)
      scale *= static_cast<float>(i / kWidth % c.patches + 1) /
               static_cast<float>(c.patches);
    for (std::size_t j = 0; j < kWidth; ++j)
      rows[i + j] = Round(x[j] * scale);
  }
  return rows;
}

bool Run(const Case& c, hipStream_t stream) {
  const std::size_t n = c.patches, padded = (n + 15) / 16 * 16;
  std::mt19937 rng(static_cast<unsigned>(n));
  std::vector<std::uint16_t> plain[3];
  void* device[4];
  for (int t = 0; t < 3; ++t) {
    plain[t] = Rows(c, t, &rng);
    // Large numbers behind the last patch must not reach the result.
    std::vector<std::uint16_t> packed(kHidden * padded, Round(100.0F));
    for (std::size_t h = 0; h < kHeads; ++h)
      for (std::size_t p = 0; p < n; ++p)
        for (std::size_t i = 0; i < kWidth; ++i) {
          const std::size_t row = t == 2 ? i % 16 : p % 16;
          const std::size_t column = t == 2 ? p % 16 : i % 16;
          packed[(h * padded + p / 16 * 16) * kWidth + i / 16 * 256 +
                 column / 8 * 128 + row * 8 + column % 8] =
              plain[t][(h * n + p) * kWidth + i];
        }
    if (!Ok(hipMalloc(&device[t], packed.size() * 2)) ||
        !Ok(hipMemcpy(device[t], packed.data(), packed.size() * 2,
                      hipMemcpyHostToDevice)))
      return false;
  }
  const std::uint32_t rows = hip::PaddedRows(n);
  std::vector<std::uint16_t> output(kHidden * rows), again(kHidden * rows);
  if (!Ok(hipMalloc(&device[3], output.size() * 2)))
    return false;
  for (auto* result : {&output, &again}) {
    // The rows behind the last patch are not written.
    if (!Ok(hipMemset(device[3], 0, output.size() * 2)))
      return false;
    hip::LaunchVisionAttention(device[0], device[1], device[2], device[3], n,
                               stream);
    if (!Ok(hipGetLastError()) || !Ok(hipStreamSynchronize(stream)) ||
        !Ok(hipMemcpy(result->data(), device[3], result->size() * 2,
                      hipMemcpyDeviceToHost)))
      return false;
  }
  for (void* buffer : device)
    (void)hipFree(buffer);
  if (output != again) {
    std::cerr << "FAIL n=" << n << ": two runs differ\n";
    return false;
  }

  double worst = 0.0;
  std::vector<double> weight(n);
  const std::size_t step = n > 100 ? 41 : 1;
  for (std::size_t h = 0; h < kHeads; ++h) {
    for (std::size_t p = 0; p < n; p += step) {
      double maximum = -INFINITY, sum = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        weight[k] = 0.0;
        for (std::size_t i = 0; i < kWidth; ++i)
          weight[k] += Load(plain[0][(h * n + p) * kWidth + i]) *
                       Load(plain[1][(h * n + k) * kWidth + i]);
        maximum = std::max(maximum, weight[k]);
      }
      for (double& w : weight)
        sum += w = std::exp(w - maximum);
      for (std::size_t i = 0; i < kWidth; ++i) {
        double expected = 0.0;
        for (std::size_t k = 0; k < n; ++k)
          expected += weight[k] * Load(plain[2][(h * n + k) * kWidth + i]);
        expected /= sum;
        const double actual = Load(output[hip::PackedIndex(
            rows, static_cast<std::uint32_t>(p),
            static_cast<std::uint32_t>(h * kWidth + i))]);
        // Beyond the rounding of the output to BF16, by half a unit in the last
        // place, only FP32 rounding of values of about one may remain.
        const double half_unit = std::ldexp(
            1.0, std::ilogb(std::max(std::abs(expected), 1e-30)) - 8);
        worst = std::max(worst, std::abs(actual - expected) - half_unit);
        if (!std::isfinite(actual))
          worst = INFINITY;
      }
    }
  }
  // Scores grow with the square of the norm, and their FP32 rounding with them.
  const double bound = 4e-7 * c.norm * c.norm;
  std::cout << "n=" << n << " norm=" << c.norm << " error " << worst
            << " bound " << bound << '\n';
  return worst < bound;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP embedding_gemma2_vision_hip_test: no GPU\n";
    return 77;
  }
  hipStream_t stream = nullptr;
  if (!Ok(hipStreamCreate(&stream)))
    return 1;
  bool passed = true;
  for (const Case& c :
       {// Small scores are nearly exact, so that the last bits of the weights
        // decide: with two of their three BF16 parts these two cases fail.
        Case{3, 1.0F, false, false}, Case{16, 1.0F, false, false},
        Case{1, 4.0F, false, false}, Case{15, 4.0F, false, false},
        Case{16, 4.0F, false, false}, Case{17, 4.0F, false, false},
        Case{33, 4.0F, false, false}, Case{2394, 4.0F, false, false},
        // The largest image. One long sum on the matrix cores fails here.
        Case{10080, 4.0F, false, false}, Case{9, 14.0F, true, false},
        Case{200, 14.0F, true, false}, Case{200, 14.0F, false, true},
        // The base moves at the last keys, after earlier sums were stored.
        Case{160, 14.0F, false, true}})
    passed = Run(c, stream) && passed;
  (void)hipStreamDestroy(stream);
  return passed ? 0 : 1;
}
