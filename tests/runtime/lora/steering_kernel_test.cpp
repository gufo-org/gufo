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

// The fused forms reproduce LaunchSteer's bits: the steered residual add,
// and a consumer applying row scales as y + scale * v.
void CheckFused(std::uint32_t width, bool ablate) {
  std::vector<float> y(kRows * width), h(kRows * width);
  for (std::size_t i = 0; i < y.size(); ++i) {
    y[i] = Sample(static_cast<std::uint32_t>(i), 5) * 4.0F;
    h[i] = Sample(static_cast<std::uint32_t>(i), 11) * 8.0F;
  }
  const auto v = Unit(width);
  const float s = ablate ? 0.75F : 1.5F;
  DeviceBuffer<float> steered(y), dy(y), dh(h), out(h), dv(v),
      scales(std::size_t{kRows});
  const SteeringRows rows{kRows, width, width};
  const gufo::hip::SteeringTerm term{dv.data(), s, ablate};
  gufo::hip::LaunchSteer(steered.data(), rows, dv.data(), s, ablate, nullptr);
  gufo::hip::LaunchSteerResidualAdd(dh.data(), dy.data(), out.data(), rows,
                                    term, nullptr);
  gufo::hip::LaunchSteerRowScales(dy.data(), 1, kRows, width, term,
                                  scales.data(), nullptr);
  const auto want = steered.CopyToHost();
  const auto got = out.CopyToHost();
  const auto scale = scales.CopyToHost();
  for (std::uint32_t r = 0; r < kRows; ++r)
    for (std::uint32_t i = 0; i < width; ++i) {
      const std::size_t k = r * width + i;
      Require(got[k] == h[k] + want[k], "steered residual add bits");
      Require(std::fmaf(scale[r], v[i], y[k]) == want[k], "row scale bits");
    }
}

// Pair scales of routed half rows against a float64 reference.
void CheckPairScales(std::uint32_t width, bool ablate) {
  constexpr std::uint32_t kSlots = 8;
  std::vector<__half> pairs(kRows * kSlots * width);
  std::vector<float> weights(kRows * kSlots);
  for (std::size_t i = 0; i < pairs.size(); ++i)
    pairs[i] = __float2half(Sample(static_cast<std::uint32_t>(i), 13));
  for (std::size_t i = 0; i < weights.size(); ++i)
    weights[i] = 0.125F + Sample(static_cast<std::uint32_t>(i), 17) * 0.1F;
  const auto v = Unit(width);
  const float s = ablate ? 1.0F : 1.5F;
  DeviceBuffer<__half> dp(pairs);
  DeviceBuffer<float> dw(weights), dv(v), scales(std::size_t{kRows});
  gufo::hip::LaunchSteerPairScales(dp.data(), dw.data(), kSlots, kRows, width,
                                   {dv.data(), s, ablate}, scales.data(),
                                   nullptr);
  const auto got = scales.CopyToHost();
  for (std::uint32_t t = 0; t < kRows; ++t) {
    double dot = 0;
    for (std::uint32_t i = 0; i < width; ++i) {
      double x = 0;
      for (std::uint32_t k = 0; k < kSlots; ++k)
        x += double(weights[t * kSlots + k]) *
             __half2float(pairs[(t * kSlots + k) * width + i]);
      dot += x * v[i];
    }
    const double want = ablate ? -double(s) * dot : double(s);
    Require(std::abs(got[t] - want) <= 1e-4 * (1 + std::abs(want)),
            "pair scale");
  }
}

}  // namespace

int main() {
  for (const auto width : kWidths) {
    CheckF32(width, true);
    CheckF32(width, false);
    CheckFp16AndSlots(width);
    for (const bool ablate : {true, false}) {
      CheckFused(width, ablate);
      CheckPairScales(width, ablate);
    }
  }
  std::puts("steering_kernel_test: ok");
  return 0;
}
