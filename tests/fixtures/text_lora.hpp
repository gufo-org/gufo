#pragma once

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>

#include "tests/fixtures/gguf_builder.hpp"

namespace gufo::test_fixture {
// Regenerate a fixture by calling WriteTextLora with the same directory and
// seed. All dimensions are in GGUF order. Padding is deterministic too.
struct FactorFixture {
  std::string name;
  std::vector<std::uint64_t> dims;
  core::GgmlType type{core::GgmlType::kF32};
  std::optional<std::uint64_t> offset{};
  // Element values, repeated to fill the tensor, instead of the seeded powers
  // of two. Each must be exact in the tensor's type.
  std::vector<float> values{};
};
// F32 and BF16 share an exponent. Widen subnormals from bits even under
// x86 denormals-are-zero. GGUF tensor data may be unaligned.
inline std::vector<double> ReadFloatFactor(const core::GgufTensorInfo& tensor) {
  const bool bf16 = tensor.type == core::GgmlType::kBF16;
  if (!bf16 && tensor.type != core::GgmlType::kF32)
    throw std::invalid_argument("unsupported oracle factor");
  const auto* data = static_cast<const std::uint8_t*>(tensor.data);
  std::vector<double> values(tensor.ElementCount());
  for (auto& value : values) {
    std::uint32_t bits;
    if (bf16) {
      std::uint16_t high;
      std::memcpy(&high, data, sizeof(high));
      bits = std::uint32_t(high) << 16;
      data += sizeof(high);
    } else {
      std::memcpy(&bits, data, sizeof(bits));
      data += sizeof(bits);
    }
    if (bits & 0x7F800000U)
      value = std::bit_cast<float>(bits);
    else {
      const double magnitude = std::ldexp(double(bits & 0x7FFFFFU), -149);
      value = bits >> 31 ? -magnitude : magnitude;
    }
  }
  return values;
}
// The bits of a value exact in IEEE half.
inline std::uint16_t ExactHalfBits(float value) {
  const auto sign = static_cast<std::uint16_t>(std::signbit(value) ? 0x8000 : 0);
  const double magnitude = std::abs(static_cast<double>(value));
  int exponent = 0;
  (void)std::frexp(magnitude, &exponent);  // magnitude in [2^(e-1), 2^e)
  // Subnormal (and zero) halves count units of 2^-24.
  std::uint32_t biased = 0;
  double units = std::ldexp(magnitude, 24);
  if (magnitude != 0 && exponent - 1 >= -14) {
    biased = static_cast<std::uint32_t>(exponent - 1 + 15);
    units = std::ldexp(magnitude, 11 - exponent) - 1024;
  }
  if (biased > 30 || units != std::floor(units) || units >= 1024)
    throw std::invalid_argument("fixture value is not exact in F16");
  return static_cast<std::uint16_t>(sign | biased << 10 |
                                    static_cast<std::uint32_t>(units));
}
inline void WriteTextLora(const std::filesystem::path& path,
                          GgufBuilder builder,
                          std::span<const FactorFixture> factors,
                          std::uint32_t seed = 1323) {
  std::vector<std::uint8_t> payload;
  std::mt19937 rng(seed);
  for (const auto& f : factors) {
    const auto offset = f.offset.value_or((payload.size() + 31) / 32 * 32);
    builder.AddTensor(f.name, f.dims, f.type, offset);
    const auto count = std::accumulate(f.dims.begin(), f.dims.end(),
                                       std::size_t{1}, std::multiplies<>{});
    const auto bytes = core::EncodedSizeBytes(f.type, count);
    payload.resize(std::max(payload.size(), offset + bytes));
    for (std::size_t i = 0; i < count; ++i) {
      // Powers of two with an independent sign are exactly representable in all
      // three formats.
      auto sample = rng();
      std::uint32_t sign = (sample & 1u) << 31;
      auto exponent = static_cast<std::uint32_t>((sample >> 1) % 8);
      auto bits = sign | ((127u - exponent) << 23);
      auto half = static_cast<std::uint16_t>((sign >> 16) |
                                             ((15u - exponent) << 10));
      if (!f.values.empty()) {
        const float value = f.values[i % f.values.size()];
        bits = std::bit_cast<std::uint32_t>(value);
        if (f.type == core::GgmlType::kF16)
          half = ExactHalfBits(value);
        else if (f.type == core::GgmlType::kBF16 && (bits & 0xFFFFu))
          throw std::invalid_argument("fixture value is not exact in BF16");
      }
      auto* dst = payload.data() + offset;
      if (f.type == core::GgmlType::kF32)
        std::memcpy(dst + 4 * i, &bits, 4);
      else if (f.type == core::GgmlType::kF16 ||
               f.type == core::GgmlType::kBF16) {
        if (f.type == core::GgmlType::kBF16)
          half = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(dst + 2 * i, &half, 2);
      }
    }
  }
  auto bytes = builder.Build(payload.size());
  std::copy(payload.begin(), payload.end(),
            bytes.end() - static_cast<std::ptrdiff_t>(payload.size()));
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
inline GgufBuilder TextLoraMetadata(std::string_view arch = "fixture") {
  GgufBuilder b;
  b.AddMetadataString("general.type", "adapter");
  b.AddMetadataString("general.architecture", arch);
  b.AddMetadataString("adapter.type", "lora");
  return b;
}
}  // namespace gufo::test_fixture
