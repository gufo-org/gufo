#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/hip/arch.hpp"
#include "tests/support/model_path.hpp"

namespace {

namespace h3 = gufo::minimax_h3;
namespace ops = gufo::minimax_h3::dit_ops;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

float ToFloat(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
  float result = 0.0F;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

template<typename T>
class DeviceArray {
public:
  explicit DeviceArray(std::size_t count) : count_(count) {
    if (hipMalloc(&data_, count * sizeof(T)) != hipSuccess) {
      data_ = nullptr;
    }
  }
  ~DeviceArray() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  bool CopyFrom(std::span<const T> input) {
    return data_ != nullptr && input.size() == count_ &&
           hipMemcpy(data_, input.data(), input.size_bytes(),
                     hipMemcpyHostToDevice) == hipSuccess;
  }
  bool CopyTo(std::span<T> output) const {
    return data_ != nullptr && output.size() == count_ &&
           hipMemcpy(output.data(), data_, output.size_bytes(),
                     hipMemcpyDeviceToHost) == hipSuccess;
  }
  T* get() noexcept { return data_; }
  const T* get() const noexcept { return data_; }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

void CheckClose(std::span<const std::uint16_t> got,
                std::span<const float> expected, float tolerance) {
  CHECK(got.size() == expected.size());
  for (std::size_t index = 0; index < std::min(got.size(), expected.size());
       ++index) {
    const float delta = std::abs(ToFloat(got[index]) - expected[index]);
    if (delta > tolerance) {
      std::cerr << "first mismatch index=" << index
                << " got=" << ToFloat(got[index])
                << " expected=" << expected[index] << " delta=" << delta
                << '\n';
      CHECK(false);
      return;
    }
  }
}

__global__ void ApplyLookupForTest(const std::uint16_t* fused,
                                   std::uint16_t* output, const float* lookup,
                                   unsigned rows, unsigned width) {
  const unsigned row = blockIdx.y,
                 column = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows && column < width)
    output[std::size_t(row) * width + column] = ops::ApplySwiGluLookup(
        fused[std::size_t(row) * width * 2 + column],
        fused[(std::size_t(row) * 2 + 1) * width + column], lookup);
}

void CheckCastsElementwiseAndNorms() {
  const std::vector<float> f32 = {-4.25F, -1.0F, -0.125F, 0.0F,
                                  0.25F,  2.5F,  19.0F};
  DeviceArray<float> d_f32(f32.size());
  DeviceArray<float> d_roundtrip(f32.size());
  DeviceArray<std::uint16_t> d_bf16(f32.size());
  CHECK(d_f32.CopyFrom(f32));
  ops::LaunchF32ToBf16(d_f32.get(), d_bf16.get(), f32.size(), nullptr);
  ops::LaunchBf16ToF32(d_bf16.get(), d_roundtrip.get(), f32.size(), nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> roundtrip(f32.size());
  CHECK(d_roundtrip.CopyTo(roundtrip));
  for (std::size_t index = 0; index < f32.size(); ++index) {
    CHECK(roundtrip[index] == ToFloat(ToBf16(f32[index])));
  }

  const std::vector<std::uint16_t> left = {
      ToBf16(1.0F),   ToBf16(-2.0F), ToBf16(0.5F),  ToBf16(9.0F),
      ToBf16(-0.25F), ToBf16(7.0F),  ToBf16(0.125F)};
  const std::vector<std::uint16_t> right = {
      ToBf16(2.0F),  ToBf16(0.25F), ToBf16(-0.5F), ToBf16(-4.0F),
      ToBf16(0.75F), ToBf16(1.0F),  ToBf16(-0.25F)};
  DeviceArray<std::uint16_t> d_left(left.size());
  DeviceArray<std::uint16_t> d_right(right.size());
  DeviceArray<std::uint16_t> d_output(left.size());
  CHECK(d_left.CopyFrom(left));
  CHECK(d_right.CopyFrom(right));
  ops::LaunchAddSubtract(d_left.get(), d_right.get(), d_output.get(),
                         left.size(), false, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> got(left.size());
  CHECK(d_output.CopyTo(got));
  const std::vector<float> added = {3.0F, -1.75F, 0.0F,   5.0F,
                                    0.5F, 8.0F,   -0.125F};
  CheckClose(got, added, 0.01F);
  ops::LaunchAddSubtract(d_left.get(), d_right.get(), d_output.get(),
                         left.size(), true, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(d_output.CopyTo(got));
  const std::vector<float> subtracted = {-1.0F, -2.25F, 1.0F,  13.0F,
                                         -1.0F, 6.0F,   0.375F};
  CheckClose(got, subtracted, 0.01F);

  constexpr std::uint32_t kRows = 2;
  constexpr std::uint32_t kWidth = 5;
  const std::vector<std::uint16_t> norm_input = {
      ToBf16(1.0F),  ToBf16(2.0F), ToBf16(3.0F), ToBf16(4.0F),  ToBf16(5.0F),
      ToBf16(-2.0F), ToBf16(1.0F), ToBf16(0.5F), ToBf16(-1.0F), ToBf16(3.0F)};
  const std::vector<std::uint16_t> weight(kWidth, ToBf16(1.0F));
  const std::vector<std::uint16_t> bias(kWidth, ToBf16(0.125F));
  DeviceArray<std::uint16_t> d_norm_input(norm_input.size());
  DeviceArray<std::uint16_t> d_weight(weight.size());
  DeviceArray<std::uint16_t> d_bias(bias.size());
  DeviceArray<std::uint16_t> d_norm_output(norm_input.size());
  CHECK(d_norm_input.CopyFrom(norm_input));
  CHECK(d_weight.CopyFrom(weight));
  CHECK(d_bias.CopyFrom(bias));
  ops::LaunchRmsNorm(d_norm_input.get(), d_weight.get(), d_norm_output.get(),
                     kRows, kWidth, 1.0e-5F, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  got.resize(norm_input.size());
  CHECK(d_norm_output.CopyTo(got));
  for (const std::uint16_t value : got) {
    CHECK(std::isfinite(ToFloat(value)));
  }
  ops::LaunchLayerNorm(d_norm_input.get(), d_weight.get(), d_bias.get(),
                       d_norm_output.get(), kRows, kWidth, 1.0e-5F, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(d_norm_output.CopyTo(got));
  for (std::uint32_t row = 0; row < kRows; ++row) {
    float mean = 0.0F;
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      mean += ToFloat(norm_input[row * kWidth + column]);
    }
    mean /= static_cast<float>(kWidth);
    float variance = 0.0F;
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const float delta = ToFloat(norm_input[row * kWidth + column]) - mean;
      variance += delta * delta;
    }
    variance /= static_cast<float>(kWidth);
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const float expected =
          (ToFloat(norm_input[row * kWidth + column]) - mean) /
              std::sqrt(variance + 1.0e-5F) +
          0.125F;
      CHECK(std::abs(ToFloat(got[row * kWidth + column]) - expected) < 0.02F);
    }
  }
}

void CheckAdaLnGateAndSwiGlu() {
  constexpr std::uint32_t kRows = 3;
  constexpr std::uint32_t kWidth = 8;
  constexpr std::uint32_t kSlots = 6;
  constexpr std::uint32_t kModulationRows = 2;
  std::vector<std::uint16_t> input(kRows * kWidth);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = ToBf16((static_cast<float>(index) - 6.0F) / 7.0F);
  }
  const std::vector<std::uint16_t> branch(kRows * kWidth, ToBf16(0.25F));
  const std::vector<std::uint16_t> weight(kWidth, ToBf16(1.0F));
  std::vector<std::uint16_t> modulation(kModulationRows * kSlots * kWidth,
                                        ToBf16(0.0F));
  const std::vector<std::uint32_t> row_map = {0, 1, 0};
  for (std::uint32_t row = 0; row < kModulationRows; ++row) {
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      modulation[(row * kSlots + 0) * kWidth + column] =
          ToBf16(0.1F * static_cast<float>(row + 1));
      modulation[(row * kSlots + 1) * kWidth + column] =
          ToBf16(-0.05F * static_cast<float>(column));
      modulation[(row * kSlots + 2) * kWidth + column] = ToBf16(0.5F);
    }
  }
  DeviceArray<std::uint16_t> d_input(input.size());
  DeviceArray<std::uint16_t> d_branch(branch.size());
  DeviceArray<std::uint16_t> d_weight(weight.size());
  DeviceArray<std::uint16_t> d_modulation(modulation.size());
  DeviceArray<std::uint32_t> d_row_map(row_map.size());
  DeviceArray<float> d_inverse(kRows);
  DeviceArray<std::uint16_t> d_output(input.size());
  CHECK(d_input.CopyFrom(input));
  CHECK(d_branch.CopyFrom(branch));
  CHECK(d_weight.CopyFrom(weight));
  CHECK(d_modulation.CopyFrom(modulation));
  CHECK(d_row_map.CopyFrom(row_map));
  ops::LaunchAdaLnSplit(d_input.get(), d_weight.get(), d_modulation.get(),
                        d_row_map.get(), d_inverse.get(), d_output.get(), kRows,
                        kWidth, kSlots, 0, 1, 1.0e-5F, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> got(input.size());
  CHECK(d_output.CopyTo(got));
  for (std::uint32_t row = 0; row < kRows; ++row) {
    float mean_square = 0.0F;
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const float value = ToFloat(input[row * kWidth + column]);
      mean_square += value * value;
    }
    const float inverse =
        1.0F / std::sqrt(mean_square / static_cast<float>(kWidth) + 1.0e-5F);
    const std::uint32_t modulation_row = row_map[row];
    for (std::uint32_t column = 0; column < kWidth; ++column) {
      const float normalized = ToFloat(input[row * kWidth + column]) * inverse;
      const float shift =
          ToFloat(modulation[(modulation_row * kSlots + 0) * kWidth + column]);
      const float scale =
          ToFloat(modulation[(modulation_row * kSlots + 1) * kWidth + column]);
      const float expected = normalized * (1.0F + scale) + shift;
      CHECK(std::abs(ToFloat(got[row * kWidth + column]) - expected) < 0.02F);
    }
  }
  DeviceArray<float> d_final(input.size());
  std::vector<float> final_output(input.size());
  for (std::uint32_t modulation_row = 0; modulation_row < kModulationRows;
       ++modulation_row) {
    ops::LaunchFinalAdaLn(d_input.get(), d_weight.get(), d_modulation.get(),
                          modulation_row, d_final.get(), kRows, kWidth, kSlots,
                          0, 1, 1.0e-5F, nullptr);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(d_final.CopyTo(final_output));
    for (std::size_t index = 0; index < got.size(); ++index)
      if (row_map[index / kWidth] == modulation_row)
        CHECK(final_output[index] == ToFloat(got[index]));
  }
  ops::LaunchGate(d_input.get(), d_branch.get(), d_modulation.get(),
                  d_row_map.get(), d_output.get(), kRows, kWidth, kSlots, 2,
                  nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(d_output.CopyTo(got));
  for (std::size_t index = 0; index < got.size(); ++index) {
    CHECK(std::abs(ToFloat(got[index]) - (ToFloat(input[index]) + 0.125F)) <
          0.015F);
  }

  ops::LaunchGate(d_input.get(), d_branch.get(), d_modulation.get(),
                  d_row_map.get(), d_input.get(), kRows, kWidth, kSlots, 2,
                  nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> in_place(input.size());
  CHECK(d_input.CopyTo(in_place));
  CHECK(in_place == got);
  CHECK(d_input.CopyFrom(input));
  ops::LaunchGateRmsInverse(d_input.get(), d_branch.get(), d_modulation.get(),
                            d_row_map.get(), d_input.get(), d_inverse.get(),
                            kRows, kWidth, kSlots, 2, 1.0e-5F, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(d_input.CopyTo(in_place));
  CHECK(in_place == got);
  std::vector<float> inverse_result(kRows);
  CHECK(d_inverse.CopyTo(inverse_result));
  for (std::size_t row = 0; row < kRows; ++row) {
    double square = 0;
    for (std::size_t c = 0; c < kWidth; ++c) {
      double v = ToFloat(got[row * kWidth + c]);
      square += v * v;
    }
    CHECK(std::abs(inverse_result[row] -
                   1 / std::sqrt(square / kWidth + 1.0e-5)) < 1.0e-6);
  }

  constexpr std::uint32_t kSwiRows = 2;
  constexpr std::uint32_t kSwiWidth = 8;
  std::vector<std::uint16_t> fused(kSwiRows * kSwiWidth * 2U);
  for (std::uint32_t row = 0; row < kSwiRows; ++row) {
    for (std::uint32_t column = 0; column < kSwiWidth; ++column) {
      fused[(row * 2U) * kSwiWidth + column] =
          ToBf16((static_cast<float>(row * kSwiWidth + column) - 6.0F) / 4.0F);
      fused[(row * 2U + 1U) * kSwiWidth + column] =
          ToBf16((static_cast<float>(column) - 3.0F) / 5.0F);
    }
  }
  DeviceArray<std::uint16_t> d_fused(fused.size());
  DeviceArray<std::uint16_t> d_swiglu(kSwiRows * kSwiWidth);
  CHECK(d_fused.CopyFrom(fused));
  ops::LaunchSwiGlu(d_fused.get(), d_swiglu.get(), kSwiRows, kSwiWidth,
                    nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  got.resize(kSwiRows * kSwiWidth);
  CHECK(d_swiglu.CopyTo(got));
  for (std::uint32_t row = 0; row < kSwiRows; ++row) {
    for (std::uint32_t column = 0; column < kSwiWidth; ++column) {
      const float gate = ToFloat(fused[(row * 2U) * kSwiWidth + column]);
      const float up = ToFloat(fused[(row * 2U + 1U) * kSwiWidth + column]);
      const float expected = gate / (1.0F + std::exp(-gate)) * up;
      CHECK(std::abs(ToFloat(got[row * kSwiWidth + column]) - expected) <
            0.02F);
    }
  }

  constexpr std::uint32_t kLookupRows = 257;
  constexpr std::uint32_t kLookupWidth = 256;
  constexpr std::size_t kLookupEntries = 1ULL << 16U;
  constexpr std::size_t kLookupElements = kLookupRows * kLookupWidth;
  std::vector<std::uint16_t> lookup_fused(kLookupElements * 2U);
  for (std::size_t index = 0; index < kLookupElements; ++index) {
    const std::size_t row = index / kLookupWidth;
    const std::size_t column = index % kLookupWidth;
    lookup_fused[(row * 2U) * kLookupWidth + column] =
        static_cast<std::uint16_t>(index);
    lookup_fused[(row * 2U + 1U) * kLookupWidth + column] =
        ToBf16((static_cast<float>(index % 31U) - 15.0F) / 7.0F);
  }
  DeviceArray<std::uint16_t> d_lookup_fused(lookup_fused.size());
  DeviceArray<std::uint16_t> d_lookup_reference(kLookupElements);
  DeviceArray<std::uint16_t> d_lookup_output(kLookupElements);
  DeviceArray<float> d_silu_lookup(kLookupEntries);
  CHECK(d_lookup_fused.CopyFrom(lookup_fused));
  ops::LaunchBf16SiluLookup(d_silu_lookup.get(), nullptr);
  ops::LaunchSwiGlu(d_lookup_fused.get(), d_lookup_reference.get(), kLookupRows,
                    kLookupWidth, nullptr);
  ApplyLookupForTest<<<dim3(kLookupWidth / 256, kLookupRows), 256>>>(
      d_lookup_fused.get(), d_lookup_output.get(), d_silu_lookup.get(),
      kLookupRows, kLookupWidth);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> lookup_reference(kLookupElements);
  std::vector<std::uint16_t> lookup_output(kLookupElements);
  CHECK(d_lookup_reference.CopyTo(lookup_reference));
  CHECK(d_lookup_output.CopyTo(lookup_output));
  CHECK(lookup_output == lookup_reference);
}

void CheckPatchAndFinalProjection() {
  constexpr std::uint32_t kRows = 2;
  constexpr std::uint32_t kPatchWidth = 3;
  constexpr std::uint32_t kHiddenWidth = 5;
  const std::vector<float> patch = {1.0F, -2.0F, 0.5F, 0.25F, 3.0F, -1.0F};
  std::vector<float> patch_weight(kHiddenWidth * kPatchWidth);
  for (std::size_t index = 0; index < patch_weight.size(); ++index) {
    patch_weight[index] = (static_cast<float>(index) - 5.0F) / 11.0F;
  }
  const std::vector<float> patch_bias = {0.1F, -0.2F, 0.3F, -0.4F, 0.5F};
  DeviceArray<float> d_patch(patch.size());
  DeviceArray<float> d_patch_weight(patch_weight.size());
  DeviceArray<float> d_patch_bias(patch_bias.size());
  DeviceArray<std::uint16_t> d_hidden(kRows * kHiddenWidth);
  CHECK(d_patch.CopyFrom(patch));
  CHECK(d_patch_weight.CopyFrom(patch_weight));
  CHECK(d_patch_bias.CopyFrom(patch_bias));
  ops::LaunchPatchProjection(d_patch.get(), d_patch_weight.get(),
                             d_patch_bias.get(), d_hidden.get(), kRows,
                             kPatchWidth, kHiddenWidth, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> hidden(kRows * kHiddenWidth);
  CHECK(d_hidden.CopyTo(hidden));
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kHiddenWidth; ++column) {
      float expected = patch_bias[column];
      for (std::uint32_t index = 0; index < kPatchWidth; ++index) {
        expected =
            std::fma(patch[row * kPatchWidth + index],
                     patch_weight[column * kPatchWidth + index], expected);
      }
      CHECK(std::abs(ToFloat(hidden[row * kHiddenWidth + column]) - expected) <
            0.02F);
    }
  }

  constexpr std::uint32_t kOutputWidth = 3;
  std::vector<float> final_weight(kOutputWidth * kHiddenWidth);
  for (std::size_t index = 0; index < final_weight.size(); ++index) {
    final_weight[index] = (7.0F - static_cast<float>(index)) / 13.0F;
  }
  const std::vector<float> final_bias = {-0.25F, 0.5F, 0.125F};
  DeviceArray<float> d_final_weight(final_weight.size());
  DeviceArray<float> d_final_bias(final_bias.size());
  DeviceArray<float> d_output(kRows * kOutputWidth);
  CHECK(d_final_weight.CopyFrom(final_weight));
  CHECK(d_final_bias.CopyFrom(final_bias));
  ops::LaunchFinalProjection(d_hidden.get(), d_final_weight.get(),
                             d_final_bias.get(), d_output.get(), kRows,
                             kHiddenWidth, kOutputWidth, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> output(kRows * kOutputWidth);
  CHECK(d_output.CopyTo(output));
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t column = 0; column < kOutputWidth; ++column) {
      float expected = final_bias[column];
      for (std::uint32_t index = 0; index < kHiddenWidth; ++index) {
        expected =
            std::fma(ToFloat(hidden[row * kHiddenWidth + index]),
                     final_weight[column * kHiddenWidth + index], expected);
      }
      CHECK(std::abs(output[row * kOutputWidth + column] - expected) < 1.0e-5F);
    }
  }
}

void CheckGroupedQkvAndAttention() {
  constexpr std::uint32_t kRows = 3;
  constexpr std::uint32_t kHeads = 2;
  constexpr std::uint32_t kDimension = 4;
  constexpr std::uint32_t kRopeHalf = 2;
  constexpr std::size_t kInner = kHeads * kDimension;
  std::vector<std::uint16_t> qkv(kRows * kInner * 3);
  for (std::size_t index = 0; index < qkv.size(); ++index) {
    qkv[index] = ToBf16((static_cast<float>(index % 17) - 8.0F) / 9.0F);
  }
  const std::vector<std::uint16_t> norm(kDimension, ToBf16(1.0F));
  std::vector<std::uint16_t> cosine(kRows * kRopeHalf, ToBf16(1.0F));
  std::vector<std::uint16_t> sine(kRows * kRopeHalf, ToBf16(0.0F));
  cosine[kRopeHalf] = ToBf16(std::cos(0.5F));
  sine[kRopeHalf] = ToBf16(std::sin(0.5F));

  DeviceArray<std::uint16_t> d_qkv(qkv.size());
  DeviceArray<std::uint16_t> d_norm(norm.size());
  DeviceArray<std::uint16_t> d_cosine(cosine.size());
  DeviceArray<std::uint16_t> d_sine(sine.size());
  DeviceArray<std::uint16_t> d_query(kRows * kInner);
  DeviceArray<std::uint16_t> d_key(kRows * kInner);
  DeviceArray<std::uint16_t> d_value(kRows * kInner);
  DeviceArray<std::uint16_t> d_attention(kRows * kInner);
  CHECK(d_qkv.CopyFrom(qkv));
  CHECK(d_norm.CopyFrom(norm));
  CHECK(d_cosine.CopyFrom(cosine));
  CHECK(d_sine.CopyFrom(sine));
  ops::LaunchGroupedQkvNormRope(d_qkv.get(), d_norm.get(), d_norm.get(),
                                d_cosine.get(), d_sine.get(), d_query.get(),
                                d_key.get(), d_value.get(), kRows, kHeads,
                                kDimension, kRopeHalf, 1.0e-5F, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> query(kRows * kInner);
  std::vector<std::uint16_t> key(kRows * kInner);
  std::vector<std::uint16_t> value(kRows * kInner);
  CHECK(d_query.CopyTo(query));
  CHECK(d_key.CopyTo(key));
  CHECK(d_value.CopyTo(value));
  for (std::uint32_t row = 0; row < kRows; ++row) {
    for (std::uint32_t head = 0; head < kHeads; ++head) {
      const std::size_t grouped =
          static_cast<std::size_t>(row) * kInner * 3U +
          static_cast<std::size_t>(head) * kDimension * 3U;
      const std::size_t flat =
          (static_cast<std::size_t>(row) * kHeads + head) * kDimension;
      for (std::uint32_t dimension = 0; dimension < kDimension; ++dimension) {
        CHECK(value[flat + dimension] ==
              qkv[grouped + kDimension * 2U + dimension]);
      }
    }
  }
  ops::LaunchFullAttention(d_query.get(), d_key.get(), d_value.get(),
                           d_attention.get(), kRows, kHeads, kDimension,
                           1.0F / std::sqrt(static_cast<float>(kDimension)),
                           nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<std::uint16_t> attention(kRows * kInner);
  CHECK(d_attention.CopyTo(attention));
  for (const std::uint16_t element : attention) {
    CHECK(std::isfinite(ToFloat(element)));
  }
}

void CheckFusedQkvNormRope() {
  constexpr std::uint32_t rows = 17, heads = 3, dim = 128, half = 48;
  constexpr std::size_t elements = rows * heads * dim;
  std::vector<std::uint16_t> qkv(elements * 3), qw(dim), kw(dim);
  std::vector<std::uint16_t> cosine(rows * half), sine(rows * half);
  for (std::size_t i = 0; i < qkv.size(); ++i)
    qkv[i] = ToBf16(std::sin(float(i) * 0.017F));
  for (std::size_t i = 0; i < dim; ++i) {
    qw[i] = ToBf16(0.7F + float(i % 13) * 0.031F);
    kw[i] = ToBf16(1.2F - float(i % 17) * 0.029F);
  }
  for (std::size_t i = 0; i < cosine.size(); ++i) {
    cosine[i] = ToBf16(std::cos(float(i) * 0.013F));
    sine[i] = ToBf16(std::sin(float(i) * 0.013F));
  }
  DeviceArray<std::uint16_t> dqkv(qkv.size()), dqw(dim), dkw(dim),
      dc(cosine.size()), ds(sine.size()), dq(elements), dk(elements),
      dv(elements);
  CHECK(dqkv.CopyFrom(qkv));
  CHECK(dqw.CopyFrom(qw));
  CHECK(dkw.CopyFrom(kw));
  CHECK(dc.CopyFrom(cosine));
  CHECK(ds.CopyFrom(sine));
  std::vector<std::uint16_t> query(elements), key(elements), value(elements);
  std::vector<std::uint16_t> row_query, row_key, row_value;
  for (bool head_major : {false, true}) {
    ops::LaunchGroupedQkvNormRope(dqkv.get(), dqw.get(), dkw.get(), dc.get(),
                                  ds.get(), dq.get(), dk.get(), dv.get(), rows,
                                  heads, dim, half, 1.0e-5F, nullptr,
                                  head_major);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(dq.CopyTo(query));
    CHECK(dk.CopyTo(key));
    CHECK(dv.CopyTo(value));
    double error_squared = 0, norm_squared = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t h = 0; h < heads; ++h) {
        const auto base = (r * heads + h) * dim * 3;
        const auto out = (head_major ? h * rows + r : r * heads + h) * dim;
        for (unsigned plane = 0; plane < 2; ++plane) {
          const auto& weight = plane == 0 ? qw : kw;
          const auto& actual = plane == 0 ? query : key;
          double square_sum = 0;
          for (unsigned d = 0; d < dim; ++d) {
            const double x = ToFloat(qkv[base + plane * dim + d]);
            square_sum += x * x;
          }
          const double inverse = 1 / std::sqrt(square_sum / dim + 1.0e-5);
          const auto normalized = [&](unsigned d) {
            return ToFloat(qkv[base + plane * dim + d]) * inverse *
                   ToFloat(weight[d]);
          };
          for (unsigned d = 0; d < dim; ++d) {
            double expected = normalized(d);
            if (d < half * 2) {
              const auto rotary = r * half + d % half;
              const double c = ToFloat(cosine[rotary]);
              const double s = ToFloat(sine[rotary]);
              expected = d < half ? expected * c - normalized(d + half) * s
                                  : expected * c + normalized(d - half) * s;
            }
            CHECK(std::isfinite(ToFloat(actual[out + d])));
            const double delta = ToFloat(actual[out + d]) - expected;
            error_squared += delta * delta;
            norm_squared += expected * expected;
          }
        }
        for (unsigned d = 0; d < dim; ++d) {
          CHECK(value[out + d] == qkv[base + 2 * dim + d]);
          if (head_major) {
            const auto row_out = (r * heads + h) * dim + d;
            CHECK(query[out + d] == row_query[row_out]);
            CHECK(key[out + d] == row_key[row_out]);
            CHECK(value[out + d] == row_value[row_out]);
          }
        }
      }
    }
    CHECK(std::sqrt(error_squared / norm_squared) < 0.004);
    if (!head_major) {
      row_query = query;
      row_key = key;
      row_value = value;
    }
  }
}

// Element (row, column) of a tensor packed for the native projections.
std::size_t PackedIndex(std::size_t rows, std::size_t row, std::size_t column) {
  return (column / 16 * ops::PaddedRows(rows) + row / 16 * 16) * 16 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}

// The layouts of LaunchQkv, for head dimension 128.
std::size_t QueryIndex(std::size_t rows, std::size_t head, std::size_t row,
                       std::size_t d) {
  return (head * ops::PaddedRows(rows) + row / 16 * 16) * 128 + d / 16 * 256 +
         d % 16 / 8 * 128 + row % 16 * 8 + d % 8;
}

std::size_t ValueIndex(std::size_t rows, std::size_t head, std::size_t row,
                       std::size_t d) {
  return (head * ops::PaddedRows(rows) + row / 16 * 16) * 128 + d / 16 * 256 +
         (row % 16 / 8 ^ d % 16 / 8) * 128 + d % 16 * 8 + row % 8;
}

void CheckNativeQkv(std::size_t rows) {
  constexpr std::size_t guard = 16;
  constexpr auto heads = h3::kDitAttentionHeads, dim = h3::kDitHeadDimension;
  constexpr auto m = heads * dim * 3, k = h3::kDitHiddenSize;
  const auto elements = rows * heads * dim,
             packed_elements = ops::PaddedRows(rows) * heads * dim;
  std::vector<std::uint16_t> weights(m * k, 0), input(rows * k), raw(rows * m);
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = ToBf16(float(int((i * 17) % 193) - 96) / 32);
  // Independent, exactly soluble dots exercise every interleaved Q/K/V head,
  // both sides of every 256-channel tile, and the partial token tile.
  for (std::size_t r = 0; r < m; ++r) {
    const auto first = (r * 37) % k, second = (first + k / 2) % k;
    weights[r * k + first] = ToBf16(0.5F);
    weights[r * k + second] = ToBf16(-0.25F);
    for (std::size_t t = 0; t < rows; ++t)
      raw[t * m + r] = ToBf16(ToFloat(input[t * k + first]) * 0.5F -
                              ToFloat(input[t * k + second]) * 0.25F);
  }
  std::vector<std::uint16_t> qw(dim), kw(dim), cosine(rows * 48),
      sine(rows * 48);
  for (std::size_t d = 0; d < dim; ++d) {
    qw[d] = ToBf16(float(3 + d % 7) / 8);
    kw[d] = ToBf16(float(5 + d % 11) / 8);
  }
  for (std::size_t i = 0; i < cosine.size(); ++i) {
    cosine[i] = ToBf16(std::cos(float(i) * 0.013F));
    sine[i] = ToBf16(std::sin(float(i) * 0.013F));
  }
  DeviceArray<std::uint16_t> dw(weights.size()), pw(weights.size()),
      dx(input.size()), px(ops::PaddedRows(rows) * std::size_t(k)),
      dr(raw.size()), dqw(dim), dkw(dim), dc(cosine.size()), ds(sine.size()),
      dq(packed_elements + guard), dk(packed_elements + guard),
      dv(packed_elements + guard), rq(elements), rk(elements), rv(elements);
  CHECK(dw.CopyFrom(weights));
  CHECK(dx.CopyFrom(input));
  CHECK(dr.CopyFrom(raw));
  CHECK(dqw.CopyFrom(qw));
  CHECK(dkw.CopyFrom(kw));
  CHECK(dc.CopyFrom(cosine));
  CHECK(ds.CopyFrom(sine));
  std::vector<std::uint16_t> query(packed_elements + guard, 0x7fc1U),
      key(packed_elements + guard, 0x7fc1U), value(key);
  CHECK(dq.CopyFrom(query));
  CHECK(dk.CopyFrom(key));
  CHECK(dv.CopyFrom(value));
  ops::LaunchPackQkvWeights(dw.get(), pw.get(), nullptr);
  ops::LaunchPackDense(dx.get(), px.get(), rows, k, nullptr);
  ops::LaunchQkv(pw.get(), px.get(), dqw.get(), dkw.get(), dc.get(), ds.get(),
                 dq.get(), dk.get(), dv.get(), rows, nullptr);
  ops::LaunchGroupedQkvNormRope(
      dr.get(), dqw.get(), dkw.get(), dc.get(), ds.get(), rq.get(), rk.get(),
      rv.get(), rows, heads, dim, 48, h3::kDitNormEpsilon, nullptr, true);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(dq.CopyTo(query));
  CHECK(dk.CopyTo(key));
  CHECK(dv.CopyTo(value));
  std::vector<std::uint16_t> expected_q(elements), expected_k(elements),
      expected_v(elements);
  CHECK(rq.CopyTo(expected_q));
  CHECK(rk.CopyTo(expected_k));
  CHECK(rv.CopyTo(expected_v));
  // The pinned rocBLAS and native WMMA agree byte-for-byte on this case,
  // including up to 5.96e-8 at exact cancellation of the sparse CPU dots.
  // That FP32 residual can select an adjacent BF16 after RoPE. Bound it
  // against the independent dots; checkpoint replay separately requires
  // identical complete block/forward bytes, and norm/RoPE has an FP64 oracle.
  const auto matches = [](std::uint16_t actual, std::uint16_t expected,
                          float cancellation_bound, bool normalized) {
    if (actual == expected)
      return true;
    if (std::abs(ToFloat(actual) - ToFloat(expected)) <= cancellation_bound)
      return true;
    return normalized && std::isfinite(ToFloat(actual)) &&
           std::abs(int(actual) - int(expected)) <= 1;
  };
  bool exact = true;
  for (std::size_t i = 0; i < elements; ++i) {
    const std::size_t h = i / dim / rows, t = i / dim % rows, d = i % dim;
    const auto got_q = query[QueryIndex(rows, h, t, d)];
    // The reference rounds its key before the scale: half a step each.
    const auto got_k = key[QueryIndex(rows, h, t, d)];
    const float scaled_k = ToFloat(expected_k[i]) * ops::kKeyScale;
    const bool same = matches(got_q, expected_q[i], 1.0e-6F, true) &&
                      std::abs(ToFloat(got_k) - scaled_k) <=
                          1.0e-6F + std::abs(scaled_k) * 0x1p-7F;
    if (exact && !same) {
      std::cerr << "QKV norm/RoPE head=" << h << " row=" << t
                << " channel=" << d << " query=" << ToFloat(got_q)
                << " expected=" << ToFloat(expected_q[i])
                << " key=" << ToFloat(got_k) << " expected=" << scaled_k
                << '\n';
    }
    exact &= same;
  }
  for (std::size_t h = 0; h < heads; ++h)
    for (std::size_t d = 0; d < dim; ++d)
      for (std::size_t t = 0; t < ops::PaddedRows(rows); ++t) {
        const auto got = value[ValueIndex(rows, h, t, d)];
        const auto expected =
            t < rows ? expected_v[(h * rows + t) * dim + d] : 0;
        const bool same =
            matches(got, expected, t < rows ? 1.0e-7F : 0.0F, false);
        if (exact && !same)
          std::cerr << "QKV value head=" << h << " channel=" << d
                    << " row=" << t << " actual=" << ToFloat(got)
                    << " expected=" << ToFloat(expected) << '\n';
        exact &= same;
      }
  CHECK(exact);
  for (std::size_t i = 0; i < guard; ++i) {
    CHECK(query[packed_elements + i] == 0x7fc1U);
    CHECK(key[packed_elements + i] == 0x7fc1U);
    CHECK(value[packed_elements + i] == 0x7fc1U);
  }
}

enum class Branch { kFeedForward, kAttention, kAttentionAlone };

void CheckNativeHiddenProjection(Branch branch, std::size_t rows) {
  // Two nonzero coefficients per output give an independent exact result
  // across every output tile and K group, including the partial row tile.
  constexpr std::size_t guard = 16;
  constexpr auto m = h3::kDitHiddenSize;
  const auto k = branch == Branch::kFeedForward ? h3::kDitFeedForwardSize
                                                : h3::kDitAttentionWidth;
  std::vector<std::uint16_t> weights(std::size_t(m) * k, 0), input(rows * k);
  // The residual sits in the output buffer: the projection updates it in place.
  std::vector<std::uint16_t> modulation(3 * h3::kDitModulationSlots * m);
  std::vector<std::uint32_t> row_map(rows);
  for (std::size_t i = 0; i < modulation.size(); ++i)
    modulation[i] = ToBf16(float(int(i % 23) - 11) / 32);
  for (std::size_t i = 0; i < rows; ++i)
    row_map[i] = (i * 13) % 3;
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = ToBf16(float(int((i * 17) % 193) - 96) / 64);
  for (std::size_t r = 0; r < m; ++r) {
    weights[r * k + (r * 37) % k] = ToBf16(0.5F);
    weights[r * k + ((r * 37) % k + k / 2) % k] = ToBf16(-0.25F);
  }
  DeviceArray<std::uint16_t> dw(weights.size()), packed_weight(weights.size()),
      dx(input.size()), packed_input(ops::PaddedRows(rows) * std::size_t(k)),
      dy(rows * m + guard), dm(modulation.size());
  DeviceArray<std::uint32_t> dr(row_map.size());
  CHECK(dw.CopyFrom(weights));
  CHECK(dx.CopyFrom(input));
  CHECK(dm.CopyFrom(modulation));
  CHECK(dr.CopyFrom(row_map));
  std::vector<std::uint16_t> residual(rows * m + guard, 0x7fc1U);
  if (branch != Branch::kAttentionAlone)
    for (std::size_t i = 0; i < rows * m; ++i)
      residual[i] = ToBf16(float(int((i * 7) % 211) - 105) / 128);
  std::vector<std::uint16_t> result(residual.size());
  CHECK(dy.CopyFrom(residual));
  ops::LaunchPackDense(dw.get(), packed_weight.get(), m, k, nullptr);
  ops::LaunchPackDense(dx.get(), packed_input.get(), rows, k, nullptr);
  if (branch == Branch::kAttentionAlone)
    ops::LaunchAttentionBranch(packed_weight.get(), packed_input.get(),
                               dy.get(), rows, nullptr);
  else
    (branch == Branch::kAttention ? ops::LaunchAttentionOutput
                                  : ops::LaunchFfnDown)(
        packed_weight.get(), packed_input.get(), dy.get(), dm.get(), dr.get(),
        dy.get(), rows, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(dy.CopyTo(result));
  bool exact = true;
  for (std::size_t t = 0; t < rows; ++t) {
    for (std::size_t r = 0; r < m; ++r) {
      const auto first = (r * 37) % k, second = (first + k / 2) % k;
      const float expected = ToFloat(input[t * k + first]) * 0.5F -
                             ToFloat(input[t * k + second]) * 0.25F;
      if (branch == Branch::kAttentionAlone) {
        exact &= result[t * m + r] == ToBf16(expected);
        continue;
      }
      const std::size_t slot = branch == Branch::kAttention ? 2 : 5;
      const auto gate =
          modulation[(row_map[t] * h3::kDitModulationSlots + slot) * m + r];
      exact &= result[t * m + r] ==
               ToBf16(std::fma(ToFloat(ToBf16(expected)), ToFloat(gate),
                               ToFloat(residual[t * m + r])));
    }
  }
  CHECK(exact);
  for (std::size_t i = rows * m; i < result.size(); ++i)
    CHECK(result[i] == 0x7fc1U);
}

void CheckPackedAdaLn(bool attention, std::size_t rows) {
  constexpr std::size_t width = h3::kDitHiddenSize, guard = 16;
  constexpr auto slots = h3::kDitModulationSlots;
  std::vector<std::uint16_t> input(rows * width), weight(width),
      modulation(3 * slots * width);
  std::vector<std::uint32_t> row_map(rows);
  // Rows of different sizes, whose squares round in every sum of the norm.
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = ToBf16((float(int((i * 31) % 193) - 96) + 0.37F) *
                      std::exp2(float(int(i / width % 9) - 4)) / 32);
  for (std::size_t i = 0; i < width; ++i)
    weight[i] = ToBf16(float(3 + i % 7) / 8);
  for (std::size_t i = 0; i < modulation.size(); ++i)
    modulation[i] = ToBf16(float(int(i % 23) - 11) / 32);
  for (std::size_t i = 0; i < rows; ++i)
    row_map[i] = (i * 13) % 3;
  const std::size_t packed_elements = ops::PaddedRows(rows) * width;
  DeviceArray<std::uint16_t> dx(input.size()), dw(weight.size()),
      dm(modulation.size()), dy(packed_elements + guard),
      reference(input.size());
  DeviceArray<std::uint32_t> dr(row_map.size());
  DeviceArray<float> di(rows);
  std::vector<std::uint16_t> result(packed_elements + guard, 0x7fc1U);
  CHECK(dx.CopyFrom(input));
  CHECK(dw.CopyFrom(weight));
  CHECK(dm.CopyFrom(modulation));
  CHECK(dr.CopyFrom(row_map));
  CHECK(dy.CopyFrom(result));
  (attention ? ops::LaunchPackedAttentionAdaLn : ops::LaunchPackedMlpAdaLn)(
      dx.get(), dw.get(), dm.get(), dr.get(), dy.get(), rows, nullptr);
  const std::uint32_t shift_slot = attention ? 0 : 3;
  ops::LaunchAdaLnSplit(dx.get(), dw.get(), dm.get(), dr.get(), di.get(),
                        reference.get(), rows, width, slots, shift_slot,
                        shift_slot + 1, h3::kDitNormEpsilon, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(dy.CopyTo(result));
  std::vector<std::uint16_t> expected(input.size());
  CHECK(reference.CopyTo(expected));
  bool exact = true, accurate = true;
  for (std::size_t t = 0; t < rows; ++t) {
    double square = 0;
    for (std::size_t c = 0; c < width; ++c)
      square += std::pow(double(ToFloat(input[t * width + c])), 2);
    const double inverse = 1 / std::sqrt(square / width + h3::kDitNormEpsilon);
    const auto* factors = &modulation[row_map[t] * slots * width];
    for (std::size_t c = 0; c < width; ++c) {
      const auto got = result[PackedIndex(rows, t, c)];
      exact &= got == expected[t * width + c];
      const double shift = ToFloat(factors[shift_slot * width + c]);
      const double scaled =
          ToFloat(input[t * width + c]) * inverse * ToFloat(weight[c]) *
          (1.0 + ToFloat(factors[(shift_slot + 1) * width + c]));
      // Half a BF16 step, and the FP32 rounding of the two terms.
      accurate &= std::abs(ToFloat(got) - (scaled + shift)) <=
                  std::abs(scaled + shift) * 0x1p-8 +
                      (std::abs(scaled) + std::abs(shift)) * 0x1p-20;
    }
  }
  CHECK(exact);
  CHECK(accurate);
  for (std::size_t i = packed_elements; i < result.size(); ++i)
    CHECK(result[i] == 0x7fc1U);
  // Diagnostic readback must restore the public row-major tensor layout.
  ops::LaunchUnpackDense(dy.get(), dx.get(), rows, width, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(dx.CopyTo(input));
  exact = true;
  for (std::size_t t = 0; t < rows; ++t)
    for (std::size_t c = 0; c < width; ++c)
      exact &= input[t * width + c] == result[PackedIndex(rows, t, c)];
  CHECK(exact);
}

void CheckNativeFfnUp(std::size_t rows) {
  constexpr std::size_t guard = 16;
  constexpr auto m = h3::kDitFeedForwardSize, k = h3::kDitHiddenSize;
  std::vector<std::uint16_t> weights(std::size_t(m) * k * 2, 0),
      input(rows * k);
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = ToBf16(float(int((i * 17) % 193) - 96) / 32);
  for (std::size_t r = 0; r < m; ++r) {
    weights[r * k + (r * 37) % k] = ToBf16(0.5F);
    weights[(r + m) * k + ((r * 37) % k + k / 2) % k] = ToBf16(-0.25F);
  }
  std::vector<std::uint16_t> expected_fused(rows * m * 2);
  for (std::size_t t = 0; t < rows; ++t)
    for (std::size_t r = 0; r < m; ++r) {
      const auto first = (r * 37) % k, second = (first + k / 2) % k;
      expected_fused[t * m * 2 + r] =
          ToBf16(std::fma(ToFloat(input[t * k + first]), 0.5F, 0.0F));
      expected_fused[t * m * 2 + m + r] =
          ToBf16(std::fma(ToFloat(input[t * k + second]), -0.25F, 0.0F));
    }
  const std::size_t padded = ops::PaddedRows(rows);
  DeviceArray<std::uint16_t> dw(weights.size()), packed_weight(weights.size()),
      dx(input.size()), packed_input(padded * k), dy(padded * m + guard),
      d_expected_fused(expected_fused.size()), d_expected(rows * m);
  DeviceArray<float> lookup(65536);
  CHECK(dw.CopyFrom(weights));
  CHECK(dx.CopyFrom(input));
  CHECK(d_expected_fused.CopyFrom(expected_fused));
  std::vector<std::uint16_t> result(padded * m + guard, 0x7fc1U);
  CHECK(dy.CopyFrom(result));
  ops::LaunchBf16SiluLookup(lookup.get(), nullptr);
  ops::LaunchPackFfnUpWeights(dw.get(), packed_weight.get(), nullptr);
  ops::LaunchPackDense(dx.get(), packed_input.get(), rows, k, nullptr);
  ops::LaunchFfnUp(packed_weight.get(), packed_input.get(), dy.get(),
                   lookup.get(), rows, nullptr);
  ops::LaunchSwiGlu(d_expected_fused.get(), d_expected.get(), rows, m, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(dy.CopyTo(result));
  std::vector<std::uint16_t> expected(rows * m);
  CHECK(d_expected.CopyTo(expected));
  bool exact = true;
  for (std::size_t t = 0; t < rows; ++t)
    for (std::size_t r = 0; r < m; ++r) {
      const auto actual = result[PackedIndex(rows, t, r)];
      if (exact && actual != expected[t * m + r])
        std::cerr << "FFN up mismatch row=" << t << " channel=" << r
                  << " actual_bits=" << actual
                  << " expected_bits=" << expected[t * m + r] << '\n';
      exact &= actual == expected[t * m + r];
    }
  CHECK(exact);
  for (std::size_t i = padded * m; i < result.size(); ++i)
    CHECK(result[i] == 0x7fc1U);
}

void CheckNativeAttention(std::uint32_t rows, float query_scale = 1.7F) {
  constexpr std::uint32_t kHeads = 3, kDimension = 128;
  constexpr std::size_t kGuard = 16;
  const std::size_t elements = std::size_t(rows) * kHeads * kDimension;
  const auto random = [](std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return (static_cast<int>(x % 20001) - 10000) * 0.0001F;
  };
  std::vector<std::uint16_t> query(elements), key(elements), value(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    query[i] = ToBf16(random(i * 3) * query_scale);
    key[i] = ToBf16(random(i * 3 + 1) * query_scale * ops::kKeyScale);
    value[i] = ToBf16(random(i * 3 + 2));
  }
  const std::size_t packed_elements =
      std::size_t(ops::PaddedRows(rows)) * kHeads * kDimension;
  // Only the tails of the values are zero.
  std::vector<std::uint16_t> packed_query(packed_elements, 0x7fc1U),
      packed_key(packed_elements, ToBf16(3.0F)),
      packed_value(packed_elements, 0);
  for (std::uint32_t h = 0; h < kHeads; ++h)
    for (std::uint32_t t = 0; t < rows; ++t)
      for (std::uint32_t d = 0; d < kDimension; ++d) {
        const std::size_t i = (std::size_t(h) * rows + t) * kDimension + d;
        packed_query[QueryIndex(rows, h, t, d)] = query[i];
        packed_key[QueryIndex(rows, h, t, d)] = key[i];
        packed_value[ValueIndex(rows, h, t, d)] = value[i];
      }
  DeviceArray<std::uint16_t> dq(packed_elements), dk(packed_elements),
      dv(packed_elements), output(packed_elements + kGuard);
  CHECK(dq.CopyFrom(packed_query));
  CHECK(dk.CopyFrom(packed_key));
  CHECK(dv.CopyFrom(packed_value));
  std::vector<std::uint16_t> packed(packed_elements + kGuard, 0x7fc1U);
  CHECK(output.CopyFrom(packed));
  std::vector<std::uint16_t> actual(elements);
  const auto run = [&](std::vector<std::uint16_t>* result) {
    ops::LaunchWmmaAttention(dq.get(), dk.get(), dv.get(), output.get(), rows,
                             kHeads, nullptr);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(output.CopyTo(packed));
    for (std::uint32_t t = 0; t < rows; ++t)
      for (std::uint32_t c = 0; c < kHeads * kDimension; ++c)
        (*result)[std::size_t(t) * kHeads * kDimension + c] =
            packed[PackedIndex(rows, t, c)];
  };
  run(&actual);
  for (const std::uint16_t element : actual) {
    if (!std::isfinite(ToFloat(element))) {
      CHECK(false);
      return;
    }
  }
  for (std::size_t i = packed_elements; i < packed.size(); ++i)
    CHECK(packed[i] == 0x7fc1U);
  std::vector<std::uint16_t> replay(actual.size());
  run(&replay);
  CHECK(replay == actual);

  CHECK(std::abs(ops::kKeyScale * std::log(2.0) * std::sqrt(128.0) - 1) < 1e-7);
  // Independent dense FP64 softmax/PV, including the final key and query tails.
  // Do not compare against another optimized Gufo attention implementation.
  double error_squared = 0, norm_squared = 0, max_error = 0, max_reference = 0;
  for (std::uint32_t head = 0; head < kHeads; ++head) {
    for (std::uint32_t row : {0U, rows / 2, rows - 1}) {
      std::vector<double> probabilities(rows);
      double maximum = -std::numeric_limits<double>::infinity();
      for (std::uint32_t k = 0; k < rows; ++k) {
        double dot = 0;
        for (std::uint32_t d = 0; d < kDimension; ++d)
          dot +=
              double(ToFloat(
                  query[(std::size_t(head) * rows + row) * kDimension + d])) *
              ToFloat(key[(std::size_t(head) * rows + k) * kDimension + d]);
        probabilities[k] = dot * std::log(2.0);  // Keys are scaled.
        maximum = std::max(maximum, probabilities[k]);
      }
      double denominator = 0;
      for (double& probability : probabilities) {
        probability = std::exp(probability - maximum);
        denominator += probability;
      }
      for (std::uint32_t d = 0; d < kDimension; ++d) {
        double reference = 0;
        for (std::uint32_t k = 0; k < rows; ++k)
          reference +=
              probabilities[k] / denominator *
              ToFloat(value[(std::size_t(head) * rows + k) * kDimension + d]);
        const auto index = (std::size_t(row) * kHeads + head) * kDimension + d;
        const double delta = ToFloat(actual[index]) - reference;
        error_squared += delta * delta;
        norm_squared += reference * reference;
        max_error = std::max(max_error, std::abs(delta));
        max_reference = std::max(max_reference, std::abs(reference));
      }
    }
  }
  const double relative_l2 = std::sqrt(error_squared / norm_squared);
  const double relative_max = max_error / max_reference;
  std::cout << "H3 native attention FP64 teacher rows=" << rows
            << " scale=" << query_scale << " relative_l2=" << relative_l2
            << " relative_max=" << relative_max << '\n';
  CHECK(relative_l2 < 0.004);
  CHECK(relative_max < 0.01);
}

bool HasRdna35() {
  int device = 0;
  hipDeviceProp_t properties{};
  return hipGetDevice(&device) == hipSuccess &&
         hipGetDeviceProperties(&properties, device) == hipSuccess &&
         gufo::hip::IsRdna35(properties.gcnArchName) &&
         properties.integrated != 0;
}

int CheckAnalytic() {
  if (!HasRdna35()) {
    std::cout << "SKIP: integrated RDNA 3.5 GPU is unavailable\n";
    return 77;
  }
  CheckCastsElementwiseAndNorms();
  CheckAdaLnGateAndSwiGlu();
  CheckPatchAndFinalProjection();
  CheckGroupedQkvAndAttention();
  CheckFusedQkvNormRope();
  // One row tile and its tail, and several passes.
  for (std::size_t rows : {129U, 4097U}) {
    CheckNativeQkv(rows);
    CheckNativeHiddenProjection(Branch::kFeedForward, rows);
    CheckNativeHiddenProjection(Branch::kAttention, rows);
    CheckNativeHiddenProjection(Branch::kAttentionAlone, rows);
    CheckNativeFfnUp(rows);
  }
  for (const std::size_t rows : {1, 129, 1872}) {
    CheckPackedAdaLn(false, rows);
    CheckPackedAdaLn(true, rows);
  }
  for (std::uint32_t rows : {1U, 8U, 9U, 31U, 32U, 33U, 63U, 64U, 65U, 127U,
                             128U, 129U, 528U, 4097U})
    CheckNativeAttention(rows);
  CheckNativeAttention(33, 0.0F);
  CheckNativeAttention(65, 6.0F);
  // Scores spread over thousands of bits, whose maximum keeps moving.
  CheckNativeAttention(4097, 6.0F);
  CheckNativeAttention(4097, 60.0F);
  if (failures != 0) {
    std::cerr << failures << " MiniMax H3 DiT analytic checks failed\n";
    return 1;
  }
  std::cout << "MiniMax H3 DiT analytic checks passed\n";
  return 0;
}

int CheckFocusedOps() {
  if (!HasRdna35()) {
    std::cout << "SKIP: integrated RDNA 3.5 GPU is unavailable\n";
    return 77;
  }
  CheckAdaLnGateAndSwiGlu();
  if (failures != 0) {
    std::cerr << failures << " MiniMax H3 focused operation checks failed\n";
    return 1;
  }
  std::cout << "MiniMax H3 focused operation checks passed\n";
  return 0;
}

template<typename T>
bool ReadBinary(const std::filesystem::path& path, std::vector<T>* output) {
  std::error_code error;
  const std::uintmax_t bytes = std::filesystem::file_size(path, error);
  if (error || bytes % sizeof(T) != 0 ||
      bytes / sizeof(T) > std::numeric_limits<std::size_t>::max()) {
    std::cerr << "cannot size " << path << '\n';
    return false;
  }
  output->resize(static_cast<std::size_t>(bytes / sizeof(T)));
  std::ifstream input(path, std::ios::binary);
  input.read(reinterpret_cast<char*>(output->data()),
             static_cast<std::streamsize>(bytes));
  if (!input || input.gcount() != static_cast<std::streamsize>(bytes)) {
    std::cerr << "cannot read " << path << '\n';
    return false;
  }
  return true;
}

struct Metrics {
  double relative_l2{0.0};
  double relative_max{0.0};
  std::size_t first_mismatch{std::numeric_limits<std::size_t>::max()};
};

Metrics Compare(std::span<const std::uint16_t> got,
                std::span<const std::uint16_t> expected,
                double element_tolerance) {
  Metrics metrics;
  if (got.size() != expected.size()) {
    metrics.relative_l2 = std::numeric_limits<double>::infinity();
    metrics.relative_max = std::numeric_limits<double>::infinity();
    metrics.first_mismatch = 0;
    return metrics;
  }
  double error_squared = 0.0;
  double expected_squared = 0.0;
  double maximum_error = 0.0;
  double maximum_expected = 0.0;
  for (std::size_t index = 0; index < got.size(); ++index) {
    const double got_value = ToFloat(got[index]);
    const double expected_value = ToFloat(expected[index]);
    const double delta = got_value - expected_value;
    error_squared += delta * delta;
    expected_squared += expected_value * expected_value;
    maximum_error = std::max(maximum_error, std::abs(delta));
    maximum_expected = std::max(maximum_expected, std::abs(expected_value));
    if (metrics.first_mismatch == std::numeric_limits<std::size_t>::max() &&
        std::abs(delta) > element_tolerance) {
      metrics.first_mismatch = index;
    }
  }
  metrics.relative_l2 =
      std::sqrt(error_squared / std::max(expected_squared, 1.0e-24));
  metrics.relative_max = maximum_error / std::max(maximum_expected, 1.0e-12);
  return metrics;
}

bool CheckBoundary(std::string_view name, std::span<const std::uint16_t> got,
                   std::span<const std::uint16_t> expected) {
  const Metrics metrics = Compare(got, expected, 0.02);
  std::cout << name << " relative_l2=" << metrics.relative_l2
            << " relative_max=" << metrics.relative_max;
  if (metrics.first_mismatch != std::numeric_limits<std::size_t>::max()) {
    std::cout << " first_mismatch=" << metrics.first_mismatch
              << " got=" << ToFloat(got[metrics.first_mismatch])
              << " expected=" << ToFloat(expected[metrics.first_mismatch]);
  }
  std::cout << '\n';
  CHECK(metrics.relative_l2 < 1.0e-2);
  CHECK(metrics.relative_max < 1.0e-2);
  return metrics.relative_l2 < 1.0e-2 && metrics.relative_max < 1.0e-2;
}

// With several copies, the inputs repeat that often: every row then attends to
// the same rows in the same proportions, so the teacher's output repeats too.
int CheckReal(std::size_t copies) {
  if (!HasRdna35()) {
    std::cout << "SKIP: integrated RDNA 3.5 GPU is unavailable\n";
    return 77;
  }
  const std::string root_value_path =
      gufo::testing::ModelPath("minimax-h3", "GUFO_H3_MODEL_ROOT").string();
  const char* root_value =
      root_value_path.empty() ? nullptr : root_value_path.c_str();
  const char* golden_value = std::getenv("GUFO_H3_DIT_GOLDEN");
  if (root_value == nullptr || *root_value == '\0' || golden_value == nullptr ||
      *golden_value == '\0') {
    std::cout << "SKIP: GUFO_H3_MODEL_ROOT or GUFO_H3_DIT_GOLDEN unset\n";
    return 77;
  }
  std::string error;
  auto inventory =
      h3::ModelInventory::Inspect(root_value, GUFO_H3_SOURCE_MANIFEST, &error);
  CHECK(inventory.has_value());
  if (!inventory.has_value()) {
    std::cerr << error << '\n';
    return 1;
  }
  const std::filesystem::path golden(golden_value);
  const std::array<std::pair<std::string_view, std::string_view>, 9>
      expected_hashes = {{
          {"hidden.bf16",
           "08516eb99b3c24c644eaf5040680ba1e149be773202223833f8c2e40ab1dd3ec"},
          {"modulation.bf16",
           "dbfa48daedca87c113a556bbc59d0364914efe25e8b0c8deb4c89c80024707ed"},
          {"row_map.u32",
           "816629a33e18daef4f94301aba7b54ba832c50db86fd8ae16a66f86f8d03f5d0"},
          {"rope_cos.bf16",
           "bcc490f17cd0a9d2df03909560bdaa48d6794a2ad1750010067b922fd5be661b"},
          {"rope_sin.bf16",
           "0acfacc27e06e8e9478502dd435135d2f7fadf272dc62a0444bcde8ea2fb7156"},
          {"modulation_attention.bf16",
           "e95dc9de8cddadb5eac131c5834f66a200489dd874b0178bfabf4c123b635bbe"},
          {"attention_output.bf16",
           "d97ccc9d5cd47555b39c5dc13849fcd2625af0381b81994976030fd72acbad11"},
          {"modulation_mlp.bf16",
           "6ba2f26f6324cb49b772636150280c57fc21d1c72a4d83d9078d35865091b8e8"},
          {"block_output.bf16",
           "f5c7c96a6b33586d0aa5c6d77177b11b0c52eda935c40a3e9b325089b60047f5"},
      }};
  for (const auto& [path, hash] : expected_hashes) {
    CHECK(gufo::crypto::Sha256FileHex(golden / path) == hash);
  }
  std::vector<std::uint16_t> hidden;
  std::vector<std::uint16_t> modulation;
  std::vector<std::uint32_t> row_map;
  std::vector<std::uint16_t> rope_cos;
  std::vector<std::uint16_t> rope_sin;
  std::vector<std::uint16_t> expected_mod_attention;
  std::vector<std::uint16_t> expected_attention;
  std::vector<std::uint16_t> expected_mod_mlp;
  std::vector<std::uint16_t> expected_output;
  CHECK(ReadBinary(golden / "hidden.bf16", &hidden));
  CHECK(ReadBinary(golden / "modulation.bf16", &modulation));
  CHECK(ReadBinary(golden / "row_map.u32", &row_map));
  CHECK(ReadBinary(golden / "rope_cos.bf16", &rope_cos));
  CHECK(ReadBinary(golden / "rope_sin.bf16", &rope_sin));
  CHECK(ReadBinary(golden / "modulation_attention.bf16",
                   &expected_mod_attention));
  CHECK(ReadBinary(golden / "attention_output.bf16", &expected_attention));
  CHECK(ReadBinary(golden / "modulation_mlp.bf16", &expected_mod_mlp));
  CHECK(ReadBinary(golden / "block_output.bf16", &expected_output));
  if (failures != 0 || hidden.size() % h3::kDitHiddenSize != 0 ||
      modulation.size() % (h3::kDitModulationSlots * h3::kDitHiddenSize) != 0) {
    return 1;
  }
  CHECK(hidden.size() == 528U * h3::kDitHiddenSize);
  const auto repeat = [&](auto* values) {
    const std::size_t size = values->size();
    values->resize(size * copies);
    for (std::size_t i = size; i < values->size(); ++i) {
      (*values)[i] = (*values)[i - size];
    }
  };
  repeat(&hidden);
  repeat(&row_map);
  repeat(&rope_cos);
  repeat(&rope_sin);
  repeat(&expected_mod_attention);
  repeat(&expected_attention);
  repeat(&expected_mod_mlp);
  repeat(&expected_output);
  const std::size_t rows = hidden.size() / h3::kDitHiddenSize;
  const std::size_t modulation_rows =
      modulation.size() / (h3::kDitModulationSlots * h3::kDitHiddenSize);
  CHECK(row_map.size() == rows);
  CHECK(rope_cos.size() == rows * h3::kDitRopeHalf);
  CHECK(rope_sin.size() == rope_cos.size());

  auto session = h3::DitBlockSession::Create(
      *inventory,
      {.block_index = 0, .rows = rows, .modulation_rows = modulation_rows},
      nullptr, &error);
  CHECK(session != nullptr);
  if (session == nullptr) {
    std::cerr << error << '\n';
    return 1;
  }
  CHECK(session->gemm_plan_validations() == 0);
  const std::uintptr_t scratch = session->scratch_address();
  h3::DitBlockRetained retained;
  h3::DitBlockTelemetry telemetry;
  const h3::DitBlockInput input = {
      .hidden = hidden,
      .modulation = modulation,
      .row_map = row_map,
      .rope_cos = rope_cos,
      .rope_sin = rope_sin,
  };
  CHECK(session->Run(input, nullptr, &retained, &telemetry, &error));
  if (retained.block_output.empty()) {
    std::cerr << error << '\n';
    return 1;
  }
  CHECK(telemetry.dispatches > 0);
  CHECK(telemetry.attention_backend == "hip_bf16_wmma_flash");
  CHECK(telemetry.weight_bytes > 700ULL * 1024ULL * 1024ULL);
  CHECK(telemetry.activation_bytes > 0);
  CHECK(telemetry.scratch_address == scratch);
  CHECK(telemetry.first_non_finite.empty());
  CheckBoundary("modulation_attention", retained.modulation_attention,
                expected_mod_attention);
  CheckBoundary("attention_output", retained.attention_output,
                expected_attention);
  CheckBoundary("modulation_mlp", retained.modulation_mlp, expected_mod_mlp);
  CheckBoundary("block_output", retained.block_output, expected_output);

  h3::CancellationToken cancellation;
  cancellation.Cancel();
  h3::DitBlockRetained cancelled;
  h3::DitBlockTelemetry cancelled_telemetry;
  CHECK(!session->Run(input, &cancellation, &cancelled, &cancelled_telemetry,
                      &error));
  CHECK(error.find("cancelled") != std::string::npos);
  std::cout << "H3 DiT block0 rows=" << rows << " load_ms=" << telemetry.load_ms
            << " gpu_ms=" << telemetry.gpu_ms << " weights_gib="
            << static_cast<double>(telemetry.weight_bytes) /
                   (1024.0 * 1024.0 * 1024.0)
            << " activation_mib="
            << static_cast<double>(telemetry.activation_bytes) /
                   (1024.0 * 1024.0)
            << '\n';
  return failures == 0 ? 0 : 1;
}

int ProfileBlock(std::size_t rows, bool row_parallel) {
  if (!HasRdna35()) {
    std::cout << "SKIP: integrated RDNA 3.5 GPU is unavailable\n";
    return 77;
  }
  const std::string root_value_path =
      gufo::testing::ModelPath("minimax-h3", "GUFO_H3_MODEL_ROOT").string();
  const char* root_value =
      root_value_path.empty() ? nullptr : root_value_path.c_str();
  if (root_value == nullptr || *root_value == '\0') {
    std::cout << "SKIP: GUFO_H3_MODEL_ROOT unset\n";
    return 77;
  }

  constexpr std::size_t kModulationRows = 6;
  std::vector<std::uint16_t> hidden(rows * h3::kDitHiddenSize);
  std::vector<std::uint16_t> modulation(
      kModulationRows * h3::kDitModulationSlots * h3::kDitHiddenSize);
  std::vector<std::uint32_t> row_map(rows);
  std::vector<std::uint16_t> rope_cos(rows * h3::kDitRopeHalf);
  std::vector<std::uint16_t> rope_sin(rows * h3::kDitRopeHalf);
  for (std::size_t index = 0; index < hidden.size(); ++index) {
    hidden[index] =
        ToBf16(std::sin(static_cast<float>(index) * 0.00013F) * 0.25F);
  }
  for (std::size_t index = 0; index < modulation.size(); ++index) {
    modulation[index] =
        ToBf16(std::cos(static_cast<float>(index) * 0.00031F) * 0.04F);
  }
  for (std::size_t row = 0; row < rows; ++row) {
    row_map[row] = static_cast<std::uint32_t>(row % kModulationRows);
    for (std::size_t frequency = 0; frequency < h3::kDitRopeHalf; ++frequency) {
      const float angle = static_cast<float>(row) *
                          static_cast<float>(frequency + 1U) * 0.000017F;
      rope_cos[row * h3::kDitRopeHalf + frequency] = ToBf16(std::cos(angle));
      rope_sin[row * h3::kDitRopeHalf + frequency] = ToBf16(std::sin(angle));
    }
  }

  std::string error;
  auto inventory =
      h3::ModelInventory::Inspect(root_value, GUFO_H3_SOURCE_MANIFEST, &error);
  CHECK(inventory.has_value());
  if (!inventory.has_value()) {
    std::cerr << error << '\n';
    return 1;
  }
  auto session =
      h3::DitBlockSession::Create(*inventory,
                                  {.block_index = 0,
                                   .rows = rows,
                                   .modulation_rows = kModulationRows,
                                   .row_parallel_attention = row_parallel},
                                  nullptr, &error);
  CHECK(session != nullptr);
  if (session == nullptr ||
      !session->PrepareConstants(modulation, rope_cos, rope_sin, nullptr,
                                 &error)) {
    std::cerr << error << '\n';
    return 1;
  }

  std::vector<std::uint16_t> output(hidden.size());
  h3::DitBlockTelemetry telemetry;
  const auto begin = std::chrono::steady_clock::now();
  CHECK(session->RunPrepared({hidden, row_map}, nullptr, output, &telemetry,
                             &error));
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
  if (failures != 0) {
    std::cerr << error << '\n';
    return 1;
  }
  const auto bytes = std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(output.data()),
      output.size() * sizeof(output.front()));
  if (const char* output_path = std::getenv("GUFO_H3_DIT_PROFILE_OUTPUT");
      output_path != nullptr && *output_path != '\0') {
    const auto save = [&](const std::string& path, const auto& values) {
      std::ofstream file(path, std::ios::binary);
      file.write(
          reinterpret_cast<const char*>(values.data()),
          static_cast<std::streamsize>(values.size() * sizeof(values.front())));
      CHECK(file.good());
    };
    save(output_path, output);
    // An independent block teacher needs the actual input bytes, not a
    // second implementation of the fixture's sin/cos initialization.
    const std::string prefix(output_path);
    save(prefix + ".hidden", hidden);
    save(prefix + ".modulation", modulation);
    save(prefix + ".row_map", row_map);
    save(prefix + ".cos", rope_cos);
    save(prefix + ".sin", rope_sin);
  }
  std::cout << "H3 DiT production block profile rows=" << rows
            << " gpu_ms=" << telemetry.gpu_ms << " wall_ms=" << wall_ms
            << " attention_backend=" << telemetry.attention_backend
            << " activation_mib="
            << static_cast<double>(telemetry.activation_bytes) /
                   (1024.0 * 1024.0)
            << " output_sha256=" << gufo::crypto::Sha256Hex(bytes) << '\n';
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--real") {
    return CheckReal(std::strtoul(argv[2], nullptr, 10));
  }
  if (argc != 2 || (std::string_view(argv[1]) != "--analytic" &&
                    std::string_view(argv[1]) != "--ops" &&
                    std::string_view(argv[1]) != "--real" &&
                    std::string_view(argv[1]) != "--profile-1872" &&
                    std::string_view(argv[1]) != "--profile-7136-scalar" &&
                    std::string_view(argv[1]) != "--profile-7136-fused" &&
                    std::string_view(argv[1]) != "--profile-37716-fused")) {
    std::cerr << "usage: " << argv[0]
              << " --analytic|--ops|--real [copies]|--profile-1872|"
                 "--profile-7136-scalar|--profile-7136-fused|"
                 "--profile-37716-fused\n";
    return 2;
  }
  if (std::string_view(argv[1]) == "--ops") {
    return CheckFocusedOps();
  }
  if (std::string_view(argv[1]) == "--real") {
    return CheckReal(1);
  }
  if (std::string_view(argv[1]) == "--profile-1872") {
    return ProfileBlock(1872, true);
  }
  if (std::string_view(argv[1]) == "--profile-7136-scalar") {
    return ProfileBlock(7136, false);
  }
  if (std::string_view(argv[1]) == "--profile-7136-fused") {
    return ProfileBlock(7136, true);
  }
  if (std::string_view(argv[1]) == "--profile-37716-fused") {
    return ProfileBlock(37716, true);
  }
  return CheckAnalytic();
}
