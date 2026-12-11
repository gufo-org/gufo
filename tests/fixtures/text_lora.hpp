#pragma once

#include <bit>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>

#include "tests/fixtures/gguf_builder.hpp"

namespace gufo::test_fixture {
// Regenerate a fixture by calling WriteTextLora with the same directory and
// seed. All dimensions are in GGUF order. Padding is deterministic too.
struct FactorFixture {
  std::string name;
  std::vector<std::uint64_t> dims;
  core::GgmlType type{core::GgmlType::kF32};
  std::optional<std::uint64_t> offset{};
};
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
      auto* dst = payload.data() + offset;
      if (f.type == core::GgmlType::kF32)
        std::memcpy(dst + 4 * i, &bits, 4);
      else if (f.type == core::GgmlType::kF16 ||
               f.type == core::GgmlType::kBF16) {
        const auto half = static_cast<std::uint16_t>(
            f.type == core::GgmlType::kBF16
                ? bits >> 16
                : (sign >> 16) | ((15u - exponent) << 10));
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
