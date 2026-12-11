#include "src/runtime/lora/low_rank.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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
    if (!(std::abs(value - want[i]) <=
          relative * std::max(1.0, std::abs(want[i]))))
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

// The dense site widths (in, out) the supported text models declare.
constexpr std::pair<std::uint32_t, std::uint32_t> kSiteWidths[] = {
    {6144, 2560}, {640, 2560},  {6144, 5120}, {17408, 5120},
    {3072, 2304}, {1152, 2304}, {4096, 2048}, {512, 2048}};
// Around the kernel's 4-wide rank chunk, and its largest rank.
constexpr std::uint32_t kSweepRanks[] = {1, 3, 4, 5, 16, 64};

class Generator {
public:
  explicit Generator(std::uint32_t seed) : state_(seed) {}
  // Uniform in [-scale, scale).
  float Next(float scale) {
    state_ = state_ * 1664525U + 1013904223U;
    return scale * (static_cast<float>(state_ >> 8) / 8388608.0F - 1.0F);
  }

private:
  std::uint32_t state_;
};

// Checks y0 + m * B (A x) against FP64 with the site oracle's
// magnitude-weighted bound: 2 eps (|y0| + |expected|) + 1e-6 sum |m b a x|.
void ExpectDense(const std::vector<float>& x, const std::vector<float>& a,
                 const std::vector<float>& b, double m,
                 const std::vector<float>& initial,
                 const std::vector<float>& got, std::uint32_t rows,
                 std::uint32_t in, std::uint32_t out, std::uint32_t rank,
                 const std::string& what) {
  std::vector<double> t(rank), magnitude(rank);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t k = 0; k < rank; ++k) {
      t[k] = magnitude[k] = 0;
      for (std::uint32_t i = 0; i < in; ++i) {
        const double v = static_cast<double>(a[std::size_t{k} * in + i]) *
                         x[std::size_t{r} * in + i];
        t[k] += v;
        magnitude[k] += std::abs(v);
      }
    }
    for (std::uint32_t o = 0; o < out; ++o) {
      double expected = 0, bound = 0;
      for (std::uint32_t k = 0; k < rank; ++k) {
        const double w = m * b[std::size_t{o} * rank + k];
        expected += w * t[k];
        bound += std::abs(w) * magnitude[k];
      }
      const std::size_t at = std::size_t{r} * out + o;
      const double base = initial[at];
      const double tolerance =
          2 * std::numeric_limits<float>::epsilon() *
              (std::abs(base) + std::abs(base + expected)) +
          1e-6 * bound;
      if (!(std::abs(got[at] - (base + expected)) <= tolerance))
        throw std::runtime_error(what + ": incorrect update at row " +
                                 std::to_string(r) + " output " +
                                 std::to_string(o));
    }
  }
}

// Every real site width and ranks around the 4-wide chunk, against FP64,
// with both input types. Each row computed alone must equal the same row
// inside the batch, bit for bit.
void CheckDenseSweep() {
  constexpr std::uint32_t rows = 3;
  constexpr float multiplier = 0.75F;
  for (const auto [in, out] : kSiteWidths)
    for (const std::uint32_t rank : kSweepRanks) {
      const std::string shape = std::to_string(in) + "->" +
                                std::to_string(out) + " rank " +
                                std::to_string(rank);
      Generator gen(in * 131U + out * 7U + rank);
      std::vector<float> x(std::size_t{rows} * in), initial(rows * out);
      std::vector<float> a_host(std::size_t{rank} * in),
          b_host(std::size_t{out} * rank);
      for (auto& v : x)
        v = gen.Next(1);
      for (auto& v : initial)
        v = gen.Next(1);
      for (auto& v : a_host)
        v = gen.Next(1 / std::sqrt(static_cast<float>(in)));
      for (auto& v : b_host)
        v = gen.Next(0.05F);
      DeviceBuffer<float> a(a_host), b(b_host);
      std::vector<__half> x16(x.size());
      std::vector<float> x16_values(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        x16[i] = __float2half(x[i]);
        x16_values[i] = __half2float(x16[i]);
      }
      DeviceBuffer<float> x32_device(x);
      DeviceBuffer<__half> x16_device(x16);
      for (const bool half : {false, true}) {
        const std::string what = shape + (half ? " F16" : " F32");
        const auto launch = [&](std::uint32_t first, std::uint32_t count,
                                float* y) {
          if (half)
            gufo::hip::LaunchLowRankAddFp16(
                x16_device.data() + std::size_t{first} * in, a.data(), b.data(),
                multiplier, y, count, in, out, rank, nullptr);
          else
            gufo::hip::LaunchLowRankAdd(
                x32_device.data() + std::size_t{first} * in, a.data(), b.data(),
                multiplier, y, count, in, out, rank, nullptr);
        };
        DeviceBuffer<float> batch(initial), single(initial);
        launch(0, rows, batch.data());
        for (std::uint32_t r = 0; r < rows; ++r)
          launch(r, 1, single.data() + std::size_t{r} * out);
        const auto got = batch.CopyToHost();
        const auto alone = single.CopyToHost();
        if (std::memcmp(got.data(), alone.data(), got.size() * sizeof(float)))
          throw std::runtime_error(what + ": a row alone differs in a batch");
        ExpectDense(half ? x16_values : x, a_host, b_host, multiplier, initial,
                    got, rows, in, out, rank, what);
      }
    }
}
}  // namespace

int main() {
  CheckIndexed();
  CheckEmbedding();
  CheckDenseSweep();
}
