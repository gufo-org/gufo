// Steering kernels against a float64 reference: ablation and addition on F32
// and FP16 rows, a row's bits independent of the batch, and inactive slots.
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/runtime/lora/steering_kernels.hpp"
#include "tests/support/hip_device_buffer.hpp"

namespace {
using gufo::hip::SteeringRows;
using gufo::test::DeviceBuffer;

// Widths of the steered models (2048, 2304, 2560, 5120) and a ragged one.
constexpr std::uint32_t kWidths[] = {2048, 2304, 2560, 5120, 1000};
constexpr std::uint32_t kRows = 9;

void Require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "steering_kernel_test: %s\n", what);
    std::exit(1);
  }
}

float Sample(std::uint32_t i, std::uint32_t salt) {
  const auto h = (i * 2654435761u) ^ (salt * 40503u);
  return static_cast<float>(static_cast<int>(h % 2001) - 1000) / 1000.0F;
}

std::vector<float> Unit(std::uint32_t width) {
  std::vector<float> v(width);
  double square = 0;
  for (std::uint32_t i = 0; i < width; ++i) {
    v[i] = Sample(i, 7);
    square += double(v[i]) * v[i];
  }
  for (auto& x : v)
    x = static_cast<float>(x / std::sqrt(square));
  return v;
}

void CheckF32(std::uint32_t width, bool ablate) {
  const std::size_t stride = width + 3;
  std::vector<float> y(kRows * stride);
  for (std::size_t i = 0; i < y.size(); ++i)
    y[i] = Sample(static_cast<std::uint32_t>(i), 3) * 4.0F;
  const auto v = Unit(width);
  const float s = ablate ? 0.75F : 1.5F;
  DeviceBuffer<float> dy(y), dv(v);
  gufo::hip::LaunchSteer(dy.data(), {kRows, width, stride}, dv.data(), s,
                         ablate, nullptr);
  const auto out = dy.CopyToHost();
  double worst = 0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const float* in = y.data() + r * stride;
    double dot = 0;
    for (std::uint32_t i = 0; i < width; ++i)
      dot += double(in[i]) * v[i];
    double residual = 0;
    for (std::uint32_t i = 0; i < width; ++i) {
      const double want =
          ablate ? in[i] - double(s) * dot * v[i] : in[i] + double(s) * v[i];
      worst = std::max(worst, std::abs(out[r * stride + i] - want));
      residual += double(out[r * stride + i]) * v[i];
    }
    // Full ablation leaves no component along v.
    if (ablate)
      Require(std::abs(residual - (1 - double(s)) * dot) < 1e-4,
              "ablation leaves the wrong component");
    // Padding past the width is untouched.
    for (std::size_t i = width; i < stride; ++i)
      Require(out[r * stride + i] == in[i], "padding changed");
  }
  Require(worst < 2e-5, "F32 rows differ from the float64 reference");
  // A row's bits do not depend on the batch.
  for (std::uint32_t r = 0; r < kRows; ++r) {
    DeviceBuffer<float> one(std::vector<float>(y.begin() + r * stride,
                                               y.begin() + (r + 1) * stride));
    gufo::hip::LaunchSteer(one.data(), {1, width, stride}, dv.data(), s, ablate,
                           nullptr);
    const auto solo = one.CopyToHost();
    for (std::size_t i = 0; i < stride; ++i)
      Require(solo[i] == out[r * stride + i], "row depends on the batch");
  }
}

void CheckFp16AndSlots(std::uint32_t width) {
  std::vector<__half> y(kRows * width);
  for (std::size_t i = 0; i < y.size(); ++i)
    y[i] = __float2half(Sample(static_cast<std::uint32_t>(i), 5));
  std::vector<int> experts(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    experts[r] = r % 3 == 1 ? -1 : static_cast<int>(r);
  const auto v = Unit(width);
  DeviceBuffer<__half> dy(y);
  DeviceBuffer<float> dv(v);
  DeviceBuffer<int> de(experts);
  gufo::hip::LaunchSteerFp16(dy.data(), {kRows, width, width, de.data()},
                             dv.data(), 1.0F, true, nullptr);
  const auto out = dy.CopyToHost();
  for (std::uint32_t r = 0; r < kRows; ++r) {
    double dot = 0;
    for (std::uint32_t i = 0; i < width; ++i)
      dot += double(__half2float(y[r * width + i])) * v[i];
    for (std::uint32_t i = 0; i < width; ++i) {
      const float in = __half2float(y[r * width + i]);
      const float got = __half2float(out[r * width + i]);
      if (experts[r] < 0) {
        Require(got == in, "inactive slot changed");
        continue;
      }
      const double want = in - dot * v[i];
      // One FP16 rounding of the updated value.
      Require(std::abs(got - want) <= std::abs(want) * 0x1p-11 + 0x1p-24 + 1e-6,
              "FP16 rows differ from the float64 reference");
    }
  }
}
}  // namespace

int main() {
  for (const auto width : kWidths) {
    CheckF32(width, true);
    CheckF32(width, false);
    CheckFp16AndSlots(width);
  }
  std::puts("steering_kernel_test: ok");
  return 0;
}
