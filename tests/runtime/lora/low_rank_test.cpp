#include "src/runtime/lora/low_rank.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tests/support/hip_device_buffer.hpp"

namespace {
using gufo::test::DeviceBuffer;

// Two experts at rank 5, which crosses the kernel's 4-wide rank chunk. Each
// expert's factors differ, and A ([rank][in]) and B ([out][rank]) are not
// transposes of each other, so a wrong per-expert offset or layout changes
// the result.
constexpr std::uint32_t kExperts = 2, kRank = 5, kIn = 8, kOut = 3, kRows = 4;
constexpr float kMultiplier = 2;

std::vector<float> Factor(std::uint32_t count, int salt) {
  std::vector<float> values(count);
  for (std::uint32_t i = 0; i < count; ++i)
    values[i] =
        static_cast<float>(static_cast<int>((i * 7 + salt) % 13) - 6) * 0.125F;
  return values;
}

// FP64 reference: input row r updates output row map[r] with its expert's
// factors, scaled by that row's weight; a negative expert keeps the row.
std::vector<double> Reference(const std::vector<float>& x,
                              const std::vector<float>& a,
                              const std::vector<float>& b,
                              const std::vector<float>& initial,
                              const std::vector<int>& experts,
                              const std::vector<float>* weights,
                              const std::vector<int>* map) {
  std::vector<double> y(initial.begin(), initial.end());
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::uint32_t dest = map ? (*map)[r] : r;
    if (experts[dest] < 0)
      continue;
    const auto e = static_cast<std::size_t>(experts[dest]);
    const double weight = weights ? (*weights)[dest] : 1.0;
    double t[kRank] = {};
    for (std::uint32_t k = 0; k < kRank; ++k)
      for (std::uint32_t i = 0; i < kIn; ++i)
        t[k] +=
            static_cast<double>(a[(e * kRank + k) * kIn + i]) * x[r * kIn + i];
    for (std::uint32_t o = 0; o < kOut; ++o) {
      double acc = 0;
      for (std::uint32_t k = 0; k < kRank; ++k)
        acc += static_cast<double>(b[(e * kOut + o) * kRank + k]) * t[k];
      y[dest * kOut + o] += weight * kMultiplier * acc;
    }
  }
  return y;
}

template<typename T>
void Expect(const std::vector<T>& got, const std::vector<double>& want,
            double relative, const char* what) {
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double value = static_cast<float>(got[i]);
    if (std::abs(value - want[i]) > relative * std::max(1.0, std::abs(want[i])))
      throw std::runtime_error(std::string("incorrect indexed ") + what +
                               " update at " + std::to_string(i));
  }
}

void CheckIndexed() {
  const auto input = Factor(kRows * kIn, 3);
  std::vector<float> initial(kRows * kOut);
  for (std::size_t i = 0; i < initial.size(); ++i)
    initial[i] = 10.0F + static_cast<float>(i);
  const auto a_host = Factor(kExperts * kRank * kIn, 1);
  const auto b_host = Factor(kExperts * kOut * kRank, 5);
  DeviceBuffer<float> a(a_host), b(b_host);

  // Output rows: expert 1, inactive, expert 0, expert 1.
  const std::vector<int> experts_host{1, -1, 0, 1};
  const std::vector<int> map_host{2, 0, 3, 1};
  const std::vector<float> weights_host{0.5F, 1, 2, -1.5F};
  DeviceBuffer<int> experts(experts_host), compact_to_pair(map_host);
  DeviceBuffer<float> weights(weights_host);

  // F32 with a compact map and weights.
  const auto mapped = Reference(input, a_host, b_host, initial, experts_host,
                                &weights_host, &map_host);
  DeviceBuffer<float> x(input), y(initial);
  gufo::hip::LaunchIndexedLowRankAdd(
      x.data(), a.data(), b.data(), kMultiplier, y.data(), kRows, kIn, kOut,
      kRank, {experts.data(), weights.data(), compact_to_pair.data()}, nullptr);
  Expect(y.CopyToHost(), mapped, 1e-5, "F32");

  // F32 in original order, weighted by the caller (production prefill).
  const auto plain =
      Reference(input, a_host, b_host, initial, experts_host, nullptr, nullptr);
  DeviceBuffer<float> y_plain(initial);
  gufo::hip::LaunchIndexedLowRankAdd(
      x.data(), a.data(), b.data(), kMultiplier, y_plain.data(), kRows, kIn,
      kOut, kRank, {experts.data(), nullptr, nullptr}, nullptr);
  Expect(y_plain.CopyToHost(), plain, 1e-5, "unmapped F32");

  // F16 rounds each output to half precision.
  DeviceBuffer<__half> x16(std::vector<__half>(input.begin(), input.end()));
  DeviceBuffer<__half> y16(std::vector<__half>(initial.begin(), initial.end()));
  gufo::hip::LaunchIndexedLowRankAddFp16(
      x16.data(), a.data(), b.data(), kMultiplier, y16.data(), kRows, kIn, kOut,
      kRank, {experts.data(), weights.data(), compact_to_pair.data()}, nullptr);
  Expect(y16.CopyToHost(), mapped, 2e-3, "F16");

  // The indexed launchers enforce the same rank and width limits.
  for (const auto [in, rank] : {std::pair<std::uint32_t, std::uint32_t>{kIn, 0},
                                {kIn, 65},
                                {6, kRank}}) {
    bool threw = false;
    try {
      gufo::hip::LaunchIndexedLowRankAdd(
          x.data(), a.data(), b.data(), 1, y.data(), kRows, in, kOut, rank,
          {experts.data(), nullptr, nullptr}, nullptr);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw)
      throw std::runtime_error("indexed launch accepted an invalid shape");
  }
}

void CheckEmbedding() {
  DeviceBuffer<int> tokens({2, 0});
  DeviceBuffer<float> a({1, 2, 8, 8, -2, 3}), b({1, 2, -1, 3});
  DeviceBuffer<float> y({10, 11, 12, 13});
  gufo::hip::LaunchEmbeddingLowRankAdd(tokens.data(), a.data(), b.data(), 0.5F,
                                       y.data(), 2, 2, 2, nullptr);
  if (y.CopyToHost() != std::vector<float>{12, 16.5F, 14.5F, 15.5F})
    throw std::runtime_error("incorrect embedding update");
}
}  // namespace

int main() {
  CheckIndexed();
  CheckEmbedding();
}
