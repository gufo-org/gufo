#include "src/runtime/lora/low_rank.hpp"

#include <hip/hip_fp16.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/lora/device_lora.hpp"
#include "src/runtime/lora/text_adapter.hpp"
#include "tests/fixtures/text_lora.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/hip_device_buffer.hpp"
#include "tests/support/parallel_for.hpp"
#include "tests/support/temporary_directory.hpp"

// Live bytes from the global operator new, so a test can bound what a call
// allocates on the host at its peak.
std::atomic<std::size_t> live_bytes{0}, peak_bytes{0};
constexpr std::size_t kHeader = alignof(std::max_align_t);
void* operator new(std::size_t n) {
  if (n > SIZE_MAX - kHeader)
    throw std::bad_alloc();
  auto* block = static_cast<std::byte*>(std::malloc(n + kHeader));
  if (!block)
    throw std::bad_alloc();
  std::memcpy(block, &n, sizeof(n));
  const std::size_t now = live_bytes += n;
  for (std::size_t peak = peak_bytes;
       now > peak && !peak_bytes.compare_exchange_weak(peak, now);)
    ;
  return block + kHeader;
}
void* operator new[](std::size_t n) {
  return operator new(n);
}
void operator delete(void* p) noexcept {
  if (!p)
    return;
  auto* block = static_cast<std::byte*>(p) - kHeader;
  std::size_t n;
  std::memcpy(&n, block, sizeof(n));
  live_bytes -= n;
  std::free(block);
}
void operator delete[](void* p) noexcept {
  operator delete(p);
}
void operator delete(void* p, std::size_t) noexcept {
  operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept {
  operator delete(p);
}

namespace {
using gufo::hip::LowRankRegime;
using gufo::test::DeviceBuffer;

// A factor in device storage: IEEE half, with the values rounded in place so
// a reference sees what the kernel reads, or float32.
struct DeviceFactor {
  DeviceBuffer<__half> half;
  DeviceBuffer<float> single;
  gufo::hip::LowRankFactor view;
};
DeviceFactor Upload(std::vector<float>& values, bool half) {
  DeviceFactor factor;
  if (!half) {
    factor.single = DeviceBuffer<float>(values);
    factor.view.single = factor.single.data();
    return factor;
  }
  std::vector<__half> stored(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    stored[i] = __float2half(values[i]);
    values[i] = __half2float(stored[i]);
  }
  factor.half = DeviceBuffer<__half>(stored);
  factor.view.half = factor.half.data();
  return factor;
}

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

void CheckIndexed(bool half_factors) {
  const auto input = Factor(kRows * kIn, 3);
  std::vector<float> initial(kRows * kOut);
  for (std::size_t i = 0; i < initial.size(); ++i)
    initial[i] = 10.0F + static_cast<float>(i);
  auto a_host = Factor(kExperts * kRank * kIn, 1);
  auto b_host = Factor(kExperts * kOut * kRank, 5);
  const auto a = Upload(a_host, half_factors), b = Upload(b_host, half_factors);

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
      x.data(), a.view, b.view, kMultiplier, y.data(), kRows, kIn, kOut, kRank,
      {experts.data(), weights.data(), compact_to_pair.data()}, nullptr);
  Expect(y.CopyToHost(), mapped, 1e-5, "F32");

  // F32 in original order, weighted by the caller (production prefill).
  const auto plain =
      Reference(input, a_host, b_host, initial, experts_host, nullptr, nullptr);
  DeviceBuffer<float> y_plain(initial);
  gufo::hip::LaunchIndexedLowRankAdd(
      x.data(), a.view, b.view, kMultiplier, y_plain.data(), kRows, kIn, kOut,
      kRank, {experts.data(), nullptr, nullptr}, nullptr);
  Expect(y_plain.CopyToHost(), plain, 1e-5, "unmapped F32");

  // F16 rounds each output to half precision.
  DeviceBuffer<__half> x16(std::vector<__half>(input.begin(), input.end()));
  DeviceBuffer<__half> y16(std::vector<__half>(initial.begin(), initial.end()));
  gufo::hip::LaunchIndexedLowRankAddFp16(
      x16.data(), a.view, b.view, kMultiplier, y16.data(), kRows, kIn, kOut,
      kRank, {experts.data(), weights.data(), compact_to_pair.data()}, nullptr);
  Expect(y16.CopyToHost(), mapped, 2e-3, "F16");

  // The indexed launchers enforce the same rank and width limits.
  for (const auto [in, rank] : {std::pair<std::uint32_t, std::uint32_t>{kIn, 0},
                                {kIn, 513},
                                {6, kRank}}) {
    bool threw = false;
    try {
      gufo::hip::LaunchIndexedLowRankAdd(
          x.data(), a.view, b.view, 1, y.data(), kRows, in, kOut, rank,
          {experts.data(), nullptr, nullptr}, nullptr);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw)
      throw std::runtime_error("indexed launch accepted an invalid shape");
  }
}

void CheckEmbedding(bool half_factors) {
  DeviceBuffer<int> tokens({2, 0});
  std::vector<float> a_host{1, 2, 8, 8, -2, 3}, b_host{1, 2, -1, 3};
  const auto a = Upload(a_host, half_factors), b = Upload(b_host, half_factors);
  DeviceBuffer<float> y({10, 11, 12, 13});
  gufo::hip::LaunchEmbeddingLowRankAdd(tokens.data(), a.view, b.view, 0.5F,
                                       y.data(), 2, 2, 2, nullptr);
  if (y.CopyToHost() != std::vector<float>{12, 16.5F, 14.5F, 15.5F})
    throw std::runtime_error("incorrect embedding update");
  // The largest rank: eighths up to 0.75 keep every partial sum exact.
  constexpr std::uint32_t rank = 512, out = 5;
  auto a_max = Factor(3 * rank, 2), b_max = Factor(out * rank, 9);
  const auto da = Upload(a_max, half_factors), db = Upload(b_max, half_factors);
  DeviceBuffer<float> y_max(std::vector<float>(2 * out, 1));
  gufo::hip::LaunchEmbeddingLowRankAdd(tokens.data(), da.view, db.view, 0.5F,
                                       y_max.data(), 2, out, rank, nullptr);
  const auto got = y_max.CopyToHost();
  for (std::uint32_t r = 0; r < 2; ++r)
    for (std::uint32_t o = 0; o < out; ++o) {
      const std::uint32_t token = r == 0 ? 2 : 0;
      double acc = 0;
      for (std::uint32_t k = 0; k < rank; ++k)
        acc += double(a_max[token * rank + k]) * b_max[o * rank + k];
      if (got[r * out + o] != 1 + 0.5 * acc)
        throw std::runtime_error("incorrect rank-512 embedding update");
    }
}

// The dense site widths (in, out) the supported text models declare.
constexpr std::pair<std::uint32_t, std::uint32_t> kSiteWidths[] = {
    {6144, 2560}, {640, 2560},   {6144, 5120}, {17408, 5120}, {3072, 2304},
    {1152, 2304}, {4096, 2048},  {512, 2048},  {5120, 48},    {5120, 1024},
    {5120, 6144}, {5120, 10240}, {5120, 12288}};
// Around the kernel's 4-wide rank chunk and the tile's 64-rank pass, and the
// largest rank.
constexpr std::uint32_t kSweepRanks[] = {1,  3,  4,   5,   8,  16,
                                         64, 65, 128, 256, 512};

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

// Which bound ExpectDense applies: float32 arithmetic, or the F16 tile's
// with the input as F16 or FP32.
enum class Bound { Float32, TileF16, TileFp32 };

// The bound of matrix work with half factors, as LaunchLowRankAdd routes it:
// the tile above rank 4 for widths that are a multiple of 16, except FP32
// input wider than 2,048 below rank 16.
Bound MatrixBound(std::uint32_t in, std::uint32_t rank, bool half_input) {
  if (rank <= 4 || in == 0 || in % 16 != 0 ||
      (!half_input && in > 2048 && rank < 16))
    return Bound::Float32;
  return half_input ? Bound::TileF16 : Bound::TileFp32;
}

// Checks y0 + m * B (A x) against FP64 with the site oracle's
// magnitude-weighted bound, 2 eps (|y0| + |expected|) + 1e-6 sum |m b a x|,
// and for the tile its TileSlack.
void ExpectDense(std::span<const float> x, std::span<const float> a,
                 std::span<const float> b, double m,
                 std::span<const float> initial, std::span<const float> got,
                 std::uint32_t rows, std::uint32_t in, std::uint32_t out,
                 std::uint32_t rank, const std::string& what,
                 Bound kind = Bound::Float32, bool half_output = false) {
  namespace oracle = gufo::test::dense_lora;
  const std::vector<double> wide(a.begin(), a.end());
  // Rows check on worker threads; the first failing row in row order is
  // reported, as the serial loop reported it.
  std::vector<std::string> failures(rows);
  gufo::test::ParallelFor(rows, [&](std::size_t r) {
    std::vector<double> w(rank);
    const auto row = oracle::Shrink(wide, x.subspan(r * in, in), rank,
                                    kind != Bound::TileFp32);
    for (std::uint32_t o = 0; o < out; ++o) {
      double expected = 0, bound = 0;
      for (std::uint32_t k = 0; k < rank; ++k) {
        w[k] = m * b[std::size_t{o} * rank + k];
        expected += w[k] * row.t[k];
        bound += std::abs(w[k]) * row.magnitude[k];
      }
      const std::size_t at = r * out + o;
      const double base = initial[at];
      double tolerance =
          2 * std::numeric_limits<float>::epsilon() *
              (std::abs(base) + std::abs(base + expected)) +
          1e-6 * bound +
          (kind == Bound::Float32 ? 0 : oracle::TileSlack(row, w, bound, in));
      if (half_output)
        tolerance += std::max(
            0x1p-25, 0x1p-11 * (std::abs(base + expected) + tolerance));
      if (!(std::abs(got[at] - (base + expected)) <= tolerance)) {
        failures[r] = what + ": incorrect update at row " + std::to_string(r) +
                      " output " + std::to_string(o) + ": " +
                      std::to_string(got[at]) + " against " +
                      std::to_string(base + expected);
        return;
      }
    }
  });
  for (const std::string& failure : failures)
    if (!failure.empty())
      throw std::runtime_error(failure);
}

// Each output row takes the summed updates of its group of routed rows.
void CheckSum(bool half, std::uint32_t in, std::uint32_t out,
              std::uint32_t rank, std::uint32_t group) {
  using gufo::test::dense_lora::BitEqual;
  constexpr std::uint32_t kSumRows = 3;
  const std::uint32_t pairs = kSumRows * group;
  const auto value = [](std::size_t i, unsigned step) {
    return (static_cast<float>(i * step % 17) - 8.0F) / 8.0F;
  };
  std::vector<float> x(std::size_t{pairs} * in), y(std::size_t{kSumRows} * out),
      a_host(std::size_t{kExperts} * rank * in),
      b_host(std::size_t{kExperts} * out * rank);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = value(i, 5);
  for (std::size_t i = 0; i < y.size(); ++i)
    y[i] = value(i, 3);
  for (std::size_t i = 0; i < a_host.size(); ++i)
    a_host[i] = value(i, 7);
  for (std::size_t i = 0; i < b_host.size(); ++i)
    b_host[i] = value(i, 11);
  // Every third pair is inactive, so one group of a single row has none.
  std::vector<int> experts(pairs);
  for (std::uint32_t i = 0; i < pairs; ++i)
    experts[i] = i % 3 == 1 ? -1 : static_cast<int>(i % kExperts);

  std::vector<double> want(y.begin(), y.end()), size(y.size(), 1.0);
  for (std::uint32_t i = 0; i < pairs; ++i) {
    if (experts[i] < 0)
      continue;
    const std::size_t e = static_cast<std::size_t>(experts[i]);
    for (std::uint32_t k = 0; k < rank; ++k) {
      double t = 0, t_size = 0;
      for (std::uint32_t c = 0; c < in; ++c) {
        const double v = double{a_host[(e * rank + k) * in + c]} *
                         x[std::size_t{i} * in + c];
        t += v;
        t_size += std::abs(v);
      }
      for (std::uint32_t o = 0; o < out; ++o) {
        const double w = kMultiplier * double{b_host[(e * out + o) * rank + k]};
        want[std::size_t{i / group} * out + o] += w * t;
        size[std::size_t{i / group} * out + o] += std::abs(w) * t_size;
      }
    }
  }
  const auto a = Upload(a_host, half), b = Upload(b_host, half);
  DeviceBuffer<float> dx(x);
  DeviceBuffer<__half> dx16(std::vector<__half>(x.begin(), x.end()));
  DeviceBuffer<int> ids(experts);
  for (const bool x_half : {false, true}) {
    const auto run = [&](std::uint32_t first, std::uint32_t rows, float* dy) {
      const std::size_t at = std::size_t{first} * group;
      gufo::hip::LaunchLowRankSum(
          x_half ? static_cast<const void*>(dx16.data() + at * in)
                 : dx.data() + at * in,
          x_half, a.view, b.view, kMultiplier, dy + std::size_t{first} * out,
          rows, group, in, out, rank, ids.data() + at, nullptr);
    };
    DeviceBuffer<float> batch(y), single(y);
    run(0, kSumRows, batch.data());
    for (std::uint32_t r = 0; r < kSumRows; ++r)
      run(r, 1, single.data());
    const auto got = batch.CopyToHost();
    for (std::size_t i = 0; i < want.size(); ++i)
      if (!(std::abs(got[i] - want[i]) <= 1e-5 * size[i]))
        throw std::runtime_error("incorrect low-rank sum at " +
                                 std::to_string(i));
    if (!BitEqual(got, single.CopyToHost()))
      throw std::runtime_error("a low-rank sum changed with the batch");
  }
}

// Two experts with runs of 19 and 34 rows. Compact input (Inkling) and
// pair-order input (Qwen4) put each row at different positions. Small rows
// take the original kernel, which must meet the float32 bound.
void CheckIndexedTile(bool half, std::uint32_t rank) {
  constexpr unsigned in = 80, out = 67, rows = 53;
  Generator gen(314 + rank);
  std::vector<float> a_host(kExperts * rank * in),
      b_host(kExperts * out * rank);
  for (auto& v : a_host)
    v = gen.Next(0.125F);
  for (auto& v : b_host)
    v = gen.Next(0.25F);
  const auto a = Upload(a_host, true), b = Upload(b_host, true);
  std::vector<int> ids(rows), map(rows);
  std::vector<float> x(rows * in), compact(rows * in), initial(rows * out),
      weights(rows);
  for (unsigned i = 0; i < rows; ++i) {
    const unsigned pair = (i * 13 + 22) % rows;
    map[i] = pair;
    ids[pair] = i == 17 || i == 34 ? -1 : int(i >= 19);
    weights[pair] = half ? 1.0F : gen.Next(2);
    for (unsigned j = 0; j < in; ++j) {
      const float v = gen.Next(std::ldexp(1.0F, int(i % 13) - 6));
      compact[i * in + j] = x[pair * in + j] =
          half ? __half2float(__float2half(v)) : v;
    }
  }
  for (auto& v : initial)
    v = __half2float(__float2half(gen.Next(1)));
  DeviceBuffer<int> experts(ids), pairs(map), offsets({0, 19, 53});
  DeviceBuffer<float> w(weights);
  const auto run = [&](const std::vector<float>& input,
                       gufo::hip::LowRankRoutes routes) {
    const auto count = static_cast<unsigned>(input.size() / in);
    if (half) {
      DeviceBuffer<__half> dx(std::vector<__half>(input.begin(), input.end()));
      DeviceBuffer<__half> dy(
          std::vector<__half>(initial.begin(), initial.end()));
      gufo::hip::LaunchIndexedLowRankAddFp16(dx.data(), a.view, b.view,
                                             kMultiplier, dy.data(), count, in,
                                             out, rank, routes, nullptr);
      const auto got = dy.CopyToHost();
      return std::vector<float>(got.begin(), got.end());
    }
    DeviceBuffer<float> dx(input), dy(initial);
    gufo::hip::LaunchIndexedLowRankAdd(dx.data(), a.view, b.view, kMultiplier,
                                       dy.data(), count, in, out, rank, routes,
                                       nullptr);
    return dy.CopyToHost();
  };
  gufo::hip::LowRankRoutes routes{experts.data(),
                                  half ? nullptr : w.data(),
                                  pairs.data(),
                                  LowRankRegime::Matrix,
                                  {offsets.data(), kExperts, nullptr}};
  const auto got = run(compact, routes);
  using gufo::test::dense_lora::BitEqual;
  routes.regime = LowRankRegime::SmallRows;
  const auto small = run(compact, routes);
  routes.regime = LowRankRegime::Matrix;
  routes.runs = {};
  if (!BitEqual(small, run(compact, routes)) || BitEqual(small, got))
    throw std::runtime_error("indexed tile requires matrix work with runs");

  std::vector<int> slots(80, -1);
  std::reverse_copy(map.begin(), map.begin() + 19, slots.begin());
  std::reverse_copy(map.begin() + 19, map.end(), slots.begin() + 32);
  DeviceBuffer<int> padded(slots), bounds({0, 32, 80});
  routes.compact_to_pair = nullptr;
  routes.runs = {bounds.data(), kExperts, padded.data()};
  if (!BitEqual(got, run(x, routes)))
    throw std::runtime_error("indexed row changed with run position");

  for (unsigned i = 0; i < rows; ++i) {
    const auto base = std::span(initial).subspan(i * out, out);
    const auto result = std::span(got).subspan(i * out, out);
    if (ids[i] < 0) {
      if (!BitEqual(base, result))
        throw std::runtime_error("inactive indexed row changed");
      continue;
    }
    const auto e = static_cast<unsigned>(ids[i]);
    const auto a_e = std::span(a_host).subspan(e * rank * in, rank * in);
    const auto b_e = std::span(b_host).subspan(e * out * rank, out * rank);
    const auto what =
        "rank " + std::to_string(rank) + " indexed pair " + std::to_string(i);
    ExpectDense(std::span(x).subspan(i * in, in), a_e, b_e,
                kMultiplier * weights[i], base, result, 1, in, out, rank, what,
                MatrixBound(in, rank, half), half);
    ExpectDense(std::span(x).subspan(i * in, in), a_e, b_e,
                kMultiplier * weights[i], base,
                std::span(small).subspan(i * out, out), 1, in, out, rank,
                what + ", original kernel", Bound::Float32, half);
  }
  // Pair 0 is row 35 in compact order, in the second run. Try it alone
  // after an empty run.
  DeviceBuffer<int> one({0, 0, 1});
  routes.runs = {one.data(), kExperts, nullptr};
  const auto alone = run(std::vector<float>(x.begin(), x.begin() + in), routes);
  if (!BitEqual(std::span(alone).first(out), std::span(got).first(out)))
    throw std::runtime_error("indexed row changed alone");
}

// Every real site width and ranks around the 4-wide chunk, against FP64,
// with both input types. Each row computed alone must equal the same row
// inside any batch in the same regime, bit for bit.
void CheckDenseSweep() {
  constexpr std::uint32_t rows = 8;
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
      std::vector<__half> x16(x.size());
      std::vector<float> x16_values(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        x16[i] = __float2half(x[i]);
        x16_values[i] = __half2float(x16[i]);
      }
      DeviceBuffer<float> x32_device(x);
      DeviceBuffer<__half> x16_device(x16);
      for (const bool half_factors : {true, false})
        for (const bool half : {false, true}) {
          // Rounding in Upload changes these copies only.
          auto a_values = a_host, b_values = b_host;
          auto a = Upload(a_values, half_factors),
               b = Upload(b_values, half_factors);
          const std::string what =
              shape + (half ? " F16" : " F32") +
              (half_factors ? " input, F16 factors" : " input, FP32 factors");
          DeviceBuffer<float> tmp(rows * rank), batch(initial), single(initial);
          std::vector<float> small_alone;
          for (auto regime :
               {LowRankRegime::SmallRows, LowRankRegime::Matrix}) {
            const bool small = regime == LowRankRegime::SmallRows;
            const auto scratch = small && rank > 4
                                     ? std::span<float>(tmp.data(), tmp.size())
                                     : std::span<float>{};
            const auto launch = [&](std::uint32_t first, std::uint32_t count,
                                    float* y) {
              if (half)
                gufo::hip::LaunchLowRankAddFp16(
                    x16_device.data() + std::size_t{first} * in, a.view, b.view,
                    multiplier, y, count, in, out, rank, regime, scratch,
                    nullptr);
              else
                gufo::hip::LaunchLowRankAdd(
                    x32_device.data() + std::size_t{first} * in, a.view, b.view,
                    multiplier, y, count, in, out, rank, regime, scratch,
                    nullptr);
            };
            const std::uint32_t count = small ? rows : 3;
            single.CopyFrom(initial);
            for (std::uint32_t r = 0; r < count; ++r)
              launch(r, 1, single.data() + std::size_t{r} * out);
            auto alone = single.CopyToHost();
            const Bound bound = small || !half_factors
                                    ? Bound::Float32
                                    : MatrixBound(in, rank, half);
            ExpectDense(half ? x16_values : x, a_values, b_values, multiplier,
                        initial, alone, count, in, out, rank, what, bound);
            for (std::uint32_t n = small ? 2 : count; n <= count; ++n) {
              batch.CopyFrom(initial);
              launch(0, n, batch.data());
              const auto got = batch.CopyToHost();
              if (std::memcmp(got.data(), alone.data(),
                              n * out * sizeof(float)))
                throw std::runtime_error(
                    what + ": a row alone differs in a batch of " +
                    std::to_string(n));
            }
            if (small) {
              small_alone = std::move(alone);
              continue;
            }
            if (bound != Bound::Float32) {
              // Widen the same rounded factors to force the original matrix
              // kernel. The tile is lossy and has its own FP64 check above.
              a = Upload(a_values, false);
              b = Upload(b_values, false);
              single.CopyFrom(initial);
              launch(0, count, single.data());
              alone = single.CopyToHost();
            }
            if (std::memcmp(small_alone.data(), alone.data(),
                            std::size_t{count} * out * sizeof(float)))
              throw std::runtime_error(what +
                                       ": small-row and matrix updates differ");
          }
        }
    }
}

// One matrix-regime update of `rows` rows from row `first`, with FP32 or F16
// input, into y.
struct MatrixCase {
  std::uint32_t in, out, rank;
  DeviceBuffer<float> x32;
  DeviceBuffer<__half> x16;
  gufo::hip::LowRankFactor a, b;
  void Launch(bool half, std::uint32_t first, std::uint32_t rows, float* y,
              std::uint32_t threads = 0) const {
    if (half)
      gufo::hip::LaunchLowRankAddFp16(
          x16.data() + std::size_t{first} * in, a, b, 0.75F, y, rows, in, out,
          rank, LowRankRegime::Matrix, {}, nullptr, threads);
    else
      gufo::hip::LaunchLowRankAdd(x32.data() + std::size_t{first} * in, a, b,
                                  0.75F, y, rows, in, out, rank,
                                  LowRankRegime::Matrix, {}, nullptr, threads);
  }
};

// The F16 tile at ranks taking each B load width (5 and 65: one half, 50 and
// 130: two, the others eight), in one to eight passes of 64 ranks, a narrow
// and a wide input and an output count that is not a multiple of 16 (FP32
// input at 6,144 and rank 5 takes the original kernel). Every row of 37 (two
// whole tiles and a tail of five) computed alone equals the same row in the
// whole batch and in a batch shifted by three rows (each row at two tile
// positions), and with every block size, bit for bit, and lies within its
// kernel's FP64 bound.
void CheckTile() {
  constexpr std::uint32_t rows = 37;
  for (const auto [in, out] :
       {std::pair<std::uint32_t, std::uint32_t>{80, 259}, {6144, 2560}})
    for (const std::uint32_t rank :
         {5U, 16U, 50U, 64U, 65U, 128U, 130U, 256U, 512U}) {
      Generator gen(in + rank);
      std::vector<float> x(std::size_t{rows} * in), initial(rows * out);
      std::vector<float> a_values(std::size_t{rank} * in),
          b_values(std::size_t{out} * rank);
      // Rows 2^-18 to 2^12 in size: a scale shared by a tile would push the
      // smaller rows' t below the half normal range.
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = std::ldexp(gen.Next(1), static_cast<int>(i / in % 7) * 5 - 18);
      for (auto& v : initial)
        v = gen.Next(1);
      for (auto& v : a_values)
        v = gen.Next(1 / std::sqrt(static_cast<float>(in)));
      for (auto& v : b_values)
        v = gen.Next(0.05F);
      std::vector<__half> x16(x.size());
      std::vector<float> x16_values(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        x16[i] = __float2half(x[i]);
        x16_values[i] = __half2float(x16[i]);
      }
      const auto a = Upload(a_values, true), b = Upload(b_values, true);
      const MatrixCase c{in,
                         out,
                         rank,
                         DeviceBuffer<float>(x),
                         DeviceBuffer<__half>(x16),
                         a.view,
                         b.view};
      DeviceBuffer<float> y(initial);
      for (const bool half : {false, true}) {
        const Bound bound = MatrixBound(in, rank, half);
        const std::string what =
            std::to_string(in) + "->" + std::to_string(out) + " rank " +
            std::to_string(rank) + (half ? " F16" : " F32") + " input" +
            (bound == Bound::Float32 ? ", original kernel" : ", tile");
        y.CopyFrom(initial);
        for (std::uint32_t r = 0; r < rows; ++r)
          c.Launch(half, r, 1, y.data() + std::size_t{r} * out);
        const auto alone = y.CopyToHost();
        ExpectDense(half ? x16_values : x, a_values, b_values, 0.75, initial,
                    alone, rows, in, out, rank, what, bound);
        // Whole, shifted by three rows, and each block size.
        for (const auto [first, threads] :
             {std::pair<std::uint32_t, std::uint32_t>{0, 0},
              {3, 0},
              {0, 256},
              {0, 512},
              {0, 1024}}) {
          y.CopyFrom(initial);
          c.Launch(half, first, rows - first,
                   y.data() + std::size_t{first} * out, threads);
          const auto got = y.CopyToHost();
          if (std::memcmp(got.data() + std::size_t{first} * out,
                          alone.data() + std::size_t{first} * out,
                          std::size_t{rows - first} * out * sizeof(float)))
            throw std::runtime_error(what +
                                     ": a row alone differs from rows from " +
                                     std::to_string(first) + " with " +
                                     std::to_string(threads) + " threads");
        }
      }
    }
}

// Activations above the half range and below its normal range, and rank
// vectors above and below them, stay finite and within the tile's bound:
// FP32 input is scaled per class before it becomes half, and t per row. Row 0
// holds |x| up to 2^20, row 1 below 2^-22 (2.4e-7), row 2 both in different
// classes. Rank 0 of A follows the signs of rows 0 and 3, so their t reach
// about 2^27 and 2^22, and row 4's F16 input of at most 2^-22 keeps its t
// near 2^-20, below the half normal range.
void CheckTileRange() {
  constexpr std::uint32_t in = 256, out = 48, rank = 16, rows = 5;
  Generator gen(97);
  std::vector<float> x(std::size_t{rows} * in), a_values(rank * in),
      b_values(out * rank), initial(rows * out, 0.0F);
  for (std::uint32_t i = 0; i < in; ++i) {
    const float sign = gen.Next(1) < 0 ? -1.0F : 1.0F;
    x[i] = sign * std::ldexp(1.0F + std::abs(gen.Next(1)), 19);
    x[in + i] = gen.Next(0x1p-22F);
    x[2 * in + i] = i < in / 2 ? gen.Next(0x1p20F) : gen.Next(0x1p-24F);
    x[3 * in + i] = sign * 0x1p15F;
    x[4 * in + i] = gen.Next(0x1p-22F);
  }
  for (std::uint32_t k = 0; k < rank; ++k)
    for (std::uint32_t i = 0; i < in; ++i)
      a_values[k * in + i] = k == 0 ? (x[3 * in + i] < 0 ? -0.6875F : 0.6875F)
                                    : gen.Next(0x1p-12F);
  for (auto& v : b_values)
    v = gen.Next(1);
  std::vector<__half> x16(x.size());
  std::vector<float> x16_values(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x16[i] = __float2half(x[i]);
    x16_values[i] = __half2float(x16[i]);
  }
  const auto a = Upload(a_values, true), b = Upload(b_values, true);
  const MatrixCase c{
      in,     out,   rank, DeviceBuffer<float>(x), DeviceBuffer<__half>(x16),
      a.view, b.view};
  DeviceBuffer<float> y(initial);
  // FP32 rows 0-2; F16 rows 3-4, whose input half holds exactly.
  c.Launch(false, 0, 3, y.data());
  c.Launch(true, 3, 2, y.data() + 3 * out);
  const auto got = y.CopyToHost();
  if (!std::ranges::all_of(got, [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("the tile overflowed on extreme magnitudes");
  ExpectDense(x, a_values, b_values, 0.75, initial, got, 3, in, out, rank,
              "extreme FP32 input", Bound::TileFp32);
  ExpectDense(std::vector<float>(x16_values.begin() + 3 * in, x16_values.end()),
              a_values, b_values, 0.75,
              std::vector<float>(initial.begin() + 3 * out, initial.end()),
              std::vector<float>(got.begin() + 3 * out, got.end()), 2, in, out,
              rank, "extreme rank vector", Bound::TileF16);
}

// Exact single-path updates: A and B are zero but for the listed entries,
// FP32 input, zero base. Returns y for `rows` input rows of `in`, 16 outputs.
std::vector<float> SinglePath(
    std::uint32_t in, std::uint32_t rank, const std::vector<float>& x,
    float multiplier, std::initializer_list<std::pair<int, int>> a_at,
    std::initializer_list<std::tuple<int, int, float>> b_at) {
  constexpr std::uint32_t out = 16;
  const auto rows = static_cast<std::uint32_t>(x.size() / in);
  std::vector<float> a_values(std::size_t{rank} * in), b_values(out * rank);
  for (const auto [k, i] : a_at)
    a_values[std::size_t(k) * in + i] = 1;
  for (const auto [o, k, v] : b_at)
    b_values[std::size_t(o) * rank + k] = v;
  const auto a = Upload(a_values, true), b = Upload(b_values, true);
  DeviceBuffer<float> input(x), y(std::vector<float>(rows * out));
  gufo::hip::LaunchLowRankAdd(input.data(), a.view, b.view, multiplier,
                              y.data(), rows, in, out, rank,
                              LowRankRegime::Matrix, {}, nullptr);
  return y.CopyToHost();
}

// Exact answers at the routing boundary and the range limits. 1 + 2^-12
// survives float32 arithmetic but rounds to 1 in half, which tells the tile
// from the original kernel: FP32 input of 6,144 takes the tile from rank 16,
// of 640 from rank 5. Multipliers outside the tile's window take the
// original kernel, a class keeps its own scale beside a far larger one, and
// infinite, zero, float32 subnormal and NaN rows keep their own results.
void CheckTileExact() {
  std::string failed;
  const auto expect = [&](bool ok, const std::string& what) {
    if (!ok)
      failed += (failed.empty() ? "" : "; ") + what;
  };
  const float above = 1 + 0x1p-12F;
  for (const auto [in, rank, want] : {std::tuple{6144U, 15U, above},
                                      {6144U, 16U, 1.0F},
                                      {640U, 4U, above},
                                      {640U, 5U, 1.0F}}) {
    std::vector<float> x(in);
    x[0] = above;
    expect(SinglePath(in, rank, x, 1, {{0, 0}}, {{0, 0, 1}})[0] == want,
           "width " + std::to_string(in) + " rank " + std::to_string(rank) +
               " took the wrong kernel");
  }
  constexpr std::uint32_t in = 128, rank = 16;
  // Multipliers outside [2^-80, 2^24] take the original kernel and stay
  // exact: an update of 1 at 2^120, and 2^-44 at 2^-126 from t = (2^120,
  // 2^82), which the tile would overflow and flush.
  std::vector<float> one(in);
  one[0] = 0x1p-120F;
  expect(SinglePath(in, rank, one, 0x1p120F, {{0, 0}}, {{0, 0, 1}})[0] == 1,
         "an update of 1 at multiplier 2^120");
  std::vector<float> small(in);
  small[0] = 0x1p120F;
  small[1] = 0x1p82F;
  expect(SinglePath(in, rank, small, 0x1p-126F, {{0, 0}, {1, 1}},
                    {{0, 1, 1}})[0] == 0x1p-44F,
         "an update of 2^-44 at multiplier 2^-126");
  // Class 1 alone feeds the update; class 0 holds a value 2^50 larger.
  std::vector<float> classes(in);
  classes[0] = 0x1p20F;
  classes[16] = 0x1.004p-30F;
  expect(SinglePath(in, rank, classes, 1, {{0, 16}}, {{0, 0, 1}})[0] ==
             0x1.004p-30F,
         "a small class beside a large one");
  // Rows: infinity, zero, float32 subnormal, NaN, ordinary. Output 0 reads
  // 2^-12 x[0] (2^-152 rounds to zero), output 1 half of x[0]. Nonfinite
  // input reaches its own row's outputs only. Bits, not float equality, so
  // a host flushing subnormals cannot pass a zero for 2^-141.
  std::vector<float> rows(5 * in);
  rows[0] = std::numeric_limits<float>::infinity();
  rows[2 * in] = 0x1p-140F;
  rows[3 * in] = std::numeric_limits<float>::quiet_NaN();
  rows[4 * in] = 1.5F;
  const auto got =
      SinglePath(in, rank, rows, 1, {{0, 0}}, {{0, 0, 0x1p-12F}, {1, 0, 0.5F}});
  const auto bits = [&](std::size_t i) {
    return std::bit_cast<std::uint32_t>(got[i]);
  };
  expect(!std::isfinite(got[0]) && !std::isfinite(got[1]), "the infinite row");
  expect(bits(16) == 0 && bits(17) == 0 && bits(32) == 0 &&
             bits(33) == std::bit_cast<std::uint32_t>(0x1p-141F) &&
             std::isnan(got[48]) && std::isnan(got[49]) &&
             got[64] == 0x1.8p-12F && got[65] == 0.75F,
         "the zero, subnormal, NaN or ordinary row");
  if (!failed.empty())
    throw std::runtime_error("incorrect exact tile updates: " + failed);
}

// Cancellation in one rank sets the scale of another: rank 0's class
// partials are 2^37, 2^12, -2^37 and -2^12, so float32 accumulation leaves
// it at -4096 instead of 0, and rank 1's 2^-28 then rounds away in half. The
// tile bounds rank-vector rounding by the largest sum_i |a_ki x_i|, the usual
// F16 GEMM bound, which covers this; the result must stay finite and within
// it at each width.
void CheckTileCancellation() {
  constexpr std::uint32_t rank = 16, out = 16;
  for (const std::uint32_t in : {1024U, 6144U}) {
    const std::uint32_t c = in / 8;
    std::vector<float> x(in), a_values(rank * in), b_values(out * rank);
    for (std::uint32_t i = 0; i < c; ++i) {
      x[i] = 0x1p15F;
      x[2 * c + i] = -0x1p15F;
      a_values[i] = a_values[2 * c + i] = 0x1p15F;
    }
    x[c] = 0x1p12F;
    x[3 * c] = -0x1p12F;
    a_values[c] = a_values[3 * c] = 1;
    x[4 * c] = 0x1p-14F;
    a_values[in + 4 * c] = 0x1p-14F;
    b_values[1] = 0x1p8F;     // output 0 reads rank 1
    b_values[rank] = 0x1p8F;  // output 1 reads rank 0
    std::vector<__half> x16(x.begin(), x.end());
    const auto a = Upload(a_values, true), b = Upload(b_values, true);
    DeviceBuffer<__half> input(x16);
    DeviceBuffer<float> y{std::vector<float>(out)};
    gufo::hip::LaunchLowRankAddFp16(input.data(), a.view, b.view, 0x1p20F,
                                    y.data(), 1, in, out, rank,
                                    LowRankRegime::Matrix, {}, nullptr);
    const auto got = y.CopyToHost();
    if (!std::ranges::all_of(got, [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("cancellation made the tile nonfinite");
    ExpectDense(x, a_values, b_values, 0x1p20, std::vector<float>(out), got, 1,
                in, out, rank, "cancellation at width " + std::to_string(in),
                Bound::TileF16);
  }
}

// Matrix work the tile does not take keeps float32 arithmetic and batch
// invariance: a factor stored as float32 (either one) and an input width
// that is not a multiple of 16.
void CheckTileFallback() {
  constexpr std::uint32_t rows = 20, out = 40, rank = 16;
  for (const auto [in, a_half, b_half] :
       {std::tuple{68U, true, true}, {64U, true, false}, {64U, false, true}}) {
    Generator gen(in + a_half + 2 * b_half);
    std::vector<float> x(std::size_t{rows} * in), initial(rows * out);
    std::vector<float> a_values(rank * in), b_values(out * rank);
    for (auto* values : {&x, &initial, &a_values, &b_values})
      for (auto& v : *values)
        v = gen.Next(1);
    const auto a = Upload(a_values, a_half), b = Upload(b_values, b_half);
    const MatrixCase c{in,
                       out,
                       rank,
                       DeviceBuffer<float>(x),
                       DeviceBuffer<__half>(std::vector<__half>(x.size())),
                       a.view,
                       b.view};
    DeviceBuffer<float> y(initial), single(initial);
    c.Launch(false, 0, rows, y.data());
    for (std::uint32_t r = 0; r < rows; ++r)
      c.Launch(false, r, 1, single.data() + std::size_t{r} * out);
    const auto got = y.CopyToHost();
    const std::string what = "width " + std::to_string(in) +
                             (a_half ? " half" : " float32") + " A, " +
                             (b_half ? "half" : "float32") + " B";
    if (got != single.CopyToHost())
      throw std::runtime_error(what + ": a row alone differs in a batch");
    ExpectDense(x, a_values, b_values, 0.75, initial, got, rows, in, out, rank,
                what);
  }
}

// An update into a column slice of wider rows, starting at an unaligned
// column, takes the bits of the same update into contiguous rows and keeps
// every byte outside the slice. Rank 3 takes the original kernel in both
// regimes; above rank 4 small rows take the split kernels and matrix work
// the tile, with one-pass (5, 50, 64) and multi-pass (65, 130, 128) ranks at
// each B load width. Each of 37 rows (two tiles and a tail) written alone
// matches the batch.
void CheckRowPitch() {
  constexpr std::uint32_t in = 80, out = 67, rows = 37, first = 5,
                          pitch = first + out + 9;
  for (const std::uint32_t rank : {3U, 5U, 50U, 64U, 65U, 130U, 128U}) {
    Generator gen(271 + rank);
    std::vector<float> x(std::size_t{rows} * in),
        wide(std::size_t{rows} * pitch), narrow(std::size_t{rows} * out);
    std::vector<float> a_values(std::size_t{rank} * in),
        b_values(std::size_t{out} * rank);
    for (auto* values : {&x, &wide})
      for (auto& v : *values)
        v = gen.Next(1);
    for (auto& v : a_values)
      v = gen.Next(1 / std::sqrt(static_cast<float>(in)));
    for (auto& v : b_values)
      v = gen.Next(0.05F);
    for (std::uint32_t r = 0; r < rows; ++r)
      std::copy_n(wide.begin() + std::size_t{r} * pitch + first, out,
                  narrow.begin() + std::size_t{r} * out);
    std::vector<__half> x16(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      x16[i] = __float2half(x[i]);
    const auto a = Upload(a_values, true), b = Upload(b_values, true);
    const DeviceBuffer<float> x32(x);
    const DeviceBuffer<__half> x16_device(x16);
    DeviceBuffer<float> tmp(std::size_t{rows} * rank), contiguous(narrow),
        sliced(wide);
    for (const bool half : {false, true})
      for (const auto regime :
           {LowRankRegime::SmallRows, LowRankRegime::Matrix}) {
        const bool small = regime == LowRankRegime::SmallRows;
        const std::string what = "rank " + std::to_string(rank) +
                                 (half ? " F16" : " F32") + " input, " +
                                 (small ? "small rows" : "matrix work");
        const auto scratch = small ? std::span<float>(tmp.data(), tmp.size())
                                   : std::span<float>{};
        gufo::hip::DeviceLoraPlan plan(scratch);
        plan.sites.resize(1);
        plan.sites[0].push_back({{a.view, b.view, 0, in, out, rank}, 0.75F});
        const auto launch = [&](std::uint32_t row, std::uint32_t count,
                                float* y, std::uint32_t y_pitch) {
          if (half)
            plan.AddFp16(0, x16_device.data() + std::size_t{row} * in, y, count,
                         regime, nullptr, y_pitch);
          else
            plan.Add(0, x32.data() + std::size_t{row} * in, y, count, regime,
                     nullptr, y_pitch);
        };
        contiguous.CopyFrom(narrow);
        launch(0, rows, contiguous.data(), 0);
        const auto want = contiguous.CopyToHost();
        sliced.CopyFrom(wide);
        launch(0, rows, sliced.data() + first, pitch);
        const auto batch = sliced.CopyToHost();
        sliced.CopyFrom(wide);
        for (std::uint32_t r = 0; r < rows; ++r)
          launch(r, 1, sliced.data() + std::size_t{r} * pitch + first, pitch);
        const auto alone = sliced.CopyToHost();
        for (std::uint32_t r = 0; r < rows; ++r)
          for (std::uint32_t c = 0; c < pitch; ++c) {
            const std::size_t at = std::size_t{r} * pitch + c;
            const bool inside = c >= first && c < first + out;
            const float expected =
                inside ? want[std::size_t{r} * out + c - first] : wide[at];
            const std::string where =
                " at row " + std::to_string(r) + " column " + std::to_string(c);
            if (std::memcmp(&batch[at], &expected, sizeof(float)))
              throw std::runtime_error(
                  what +
                  (inside ? ": a slice differs from contiguous rows"
                          : ": a slice changed a column outside it") +
                  where);
            if (std::memcmp(&alone[at], &batch[at], sizeof(float)))
              throw std::runtime_error(
                  what + ": a sliced row alone differs in a batch" + where);
          }
      }
  }
  // A pitch below the output count would overlap rows.
  const std::vector<float> zeros(16);
  const DeviceBuffer<float> x(zeros);
  DeviceBuffer<float> y(zeros);
  const gufo::hip::LowRankFactor factor{nullptr, x.data()};
  try {
    gufo::hip::LaunchLowRankAdd(x.data(), factor, factor, 1, y.data(), 2, 4, 2,
                                1, LowRankRegime::Matrix, {}, nullptr, 0, 1);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("a low-rank pitch below the output count passed");
}

// Keep a nonblocking peer busy until the switch returns. Bound the wait so
// a device-wide synchronization fails the test instead of hanging it.
struct PendingPeer {
  hipStream_t stream{};
  std::promise<void> release;
  std::future<void> gate{release.get_future()};
  PendingPeer() {
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP_CHECK(hipLaunchHostFunc(
        stream,
        [](void* arg) {
          auto& peer = *static_cast<PendingPeer*>(arg);
          peer.gate.wait_for(std::chrono::seconds(5));
        },
        this));
  }
  ~PendingPeer() {
    release.set_value();
    (void)hipStreamSynchronize(stream);
    (void)hipStreamDestroy(stream);
  }
};

// Opposite mixed factor types and different shrink results exercise reuse of
// the same rank vector across sites and a high-rank → stock → high-rank switch.
// Site b at the largest rank fills the slot's scratch with 64 rows.
void CheckSlotScratch(const std::filesystem::path& dir) {
  constexpr auto f32 = gufo::core::GgmlType::kF32;
  constexpr std::uint32_t top = gufo::hip::kLowRankMaxRank;
  const gufo::test_fixture::FactorFixture factors[] = {
      {"a.weight.lora_a", {4, 5}, f32, {}, {65536}},
      {"a.weight.lora_b", {5, 3}, f32, {}, {1}},
      {"b.weight.lora_a", {4, top}, f32, {}, {1}},
      {"b.weight.lora_b", {top, 3}, f32, {}, {65536}}};
  const gufo::lora::TextSite sites[] = {
      {"a.weight", 0, gufo::lora::TextLayout::Dense, 4, 3},
      {"b.weight", 1, gufo::lora::TextLayout::Dense, 4, 3}};
  const auto path = dir / "split.gguf";
  gufo::test_fixture::WriteTextLora(
      path, gufo::test_fixture::TextLoraMetadata("test"), factors);
  const gufo::hip::DeviceLoraModel model;
  const auto registration =
      gufo::hip::RegisterDeviceLora(model, path.string(), "test", sites);
  auto selection = std::make_shared<const gufo::ext::TextLoraSelection>(
      1, gufo::ext::TextLoraTerm{registration.handle, 1, {1, 1}});
  using Plan = gufo::hip::DeviceLoraPlan;
  DeviceBuffer<float> scratch(gufo::hip::kLoraScratchFloats);
  std::unique_ptr<Plan> plan, retired;
  const auto install = [&](auto next) {
    return Plan::Install(plan, retired, model, 2, next,
                         {scratch.data(), scratch.size()});
  };
  constexpr unsigned rows = 64;
  DeviceBuffer<float> x(std::vector<float>(rows * 4, 0.25F));
  DeviceBuffer<float> y(std::vector<float>(rows * 3, 0));
  const auto update = [&] {
    const Plan::Submission submitted{*plan, nullptr};
    for (unsigned site : {0U, 1U})
      plan->Add(site, x.data(), y.data(), rows, LowRankRegime::SmallRows,
                nullptr);
  };
  if (!install(selection) || !plan || retired)
    throw std::runtime_error("initial LoRA install failed");
  update();
  HIP_CHECK(hipStreamSynchronize(nullptr));
  {
    DeviceBuffer<float> other(1);
    PendingPeer peer;
    HIP_CHECK(hipMemsetAsync(other.data(), 0, sizeof(float), peer.stream));
    if (!install(nullptr) || plan || !retired)
      throw std::runtime_error("stock switch did not retire the LoRA plan");
    if (!install(selection) || !plan || retired)
      throw std::runtime_error(
          "LoRA reinstall did not replace the retired plan");
    if (hipStreamQuery(peer.stream) != hipErrorNotReady)
      throw std::runtime_error("LoRA switch drained an unrelated stream");
  }
  update();
  if (y.CopyToHost() != std::vector<float>(rows * 3, 2 * (5 + top) * 65536))
    throw std::runtime_error("incorrect back-to-back site updates");
}

// Checks that `adapter` packs each factor 16-byte aligned at its stored
// size, in pair order, and returns the pairs.
const std::vector<gufo::hip::DeviceLoraFactor>& CheckPacking(
    const gufo::hip::DeviceLoraAdapter& adapter) {
  const auto* base = static_cast<const std::byte*>(adapter.storage);
  std::size_t end = 0;
  for (const auto& pair : adapter.pairs)
    for (const auto [factor, count] :
         {std::pair{pair.a, std::size_t{pair.rank} * pair.inputs},
          std::pair{pair.b, std::size_t{pair.outputs} * pair.rank}}) {
      const auto* data =
          factor.half ? static_cast<const void*>(factor.half) : factor.single;
      const std::size_t start = (end + 15) / 16 * 16;
      if (!factor.half == !factor.single ||
          static_cast<const std::byte*>(data) != base + start)
        throw std::runtime_error("incorrect factor placement");
      end = start + count * (factor.half ? sizeof(__half) : sizeof(float));
    }
  if (adapter.bytes != end)
    throw std::runtime_error("incorrect resident factor bytes");
  return adapter.pairs;
}

// Packing of F16-exact factors: 4 + 3 halves, then pair 1's A after
// padding; 56 bytes in all.
void CheckFactorPacking(const std::filesystem::path& dir) {
  const auto path = dir / "packing.gguf";
  auto metadata = gufo::test_fixture::TextLoraMetadata("test");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  const gufo::test_fixture::FactorFixture factors[] = {
      {"a.weight.lora_a", {4, 1}},
      {"a.weight.lora_b", {1, 3}},
      {"b.weight.lora_a", {4, 1}},
      {"b.weight.lora_b", {1, 4}}};
  gufo::test_fixture::WriteTextLora(path, std::move(metadata), factors);
  const gufo::lora::TextSite sites[] = {
      {"a.weight", 0, gufo::lora::TextLayout::Dense, 4, 3},
      {"b.weight", 1, gufo::lora::TextLayout::Dense, 4, 4}};
  const auto registration = gufo::hip::RegisterDeviceLora(
      gufo::hip::DeviceLoraModel{}, path.string(), "test", sites);
  const auto& adapter =
      static_cast<const gufo::hip::DeviceLoraAdapter&>(*registration.handle);
  const auto& pairs = CheckPacking(adapter);
  if (pairs.size() != 2 || adapter.bytes != 56 ||
      !std::ranges::all_of(pairs,
                           [](const auto& p) { return p.a.half && p.b.half; }))
    throw std::runtime_error("F16-exact factors were not stored as half");
}

// Runs `f` with x86 denormals-are-zero set, as a host library may leave it,
// and restores the mode.
template<typename F>
auto WithDenormalsAreZero(F&& f) {
#if defined(__x86_64__) || defined(_M_X64)
  struct Restore {
    unsigned csr;
    ~Restore() { _mm_setcsr(csr); }
  } restore{_mm_getcsr()};
  _mm_setcsr(restore.csr | 0x0040U);
#endif
  return f();
}

// Check the storage choice and the resulting update through an installed plan.
void CheckFactorStorage(const std::filesystem::path& dir) {
  struct Case {
    const char* name;
    std::vector<float> a, b, x;
    float expected;
    bool a_half, b_half;
  };
  constexpr auto bf16 = gufo::core::GgmlType::kBF16;
  constexpr auto f16 = gufo::core::GgmlType::kF16;
  const auto check = [&](const char* file, float alpha,
                         gufo::core::GgmlType type, std::span<const Case> cases,
                         bool daz = false) {
    const auto path = dir / file;
    auto metadata = gufo::test_fixture::TextLoraMetadata("test");
    metadata.AddMetadataFloat32("adapter.lora.alpha", alpha);
    std::vector<gufo::test_fixture::FactorFixture> factors;
    std::vector<gufo::lora::TextSite> sites;
    for (const auto& c : cases) {
      const std::string name = std::string(c.name) + ".weight";
      factors.push_back({name + ".lora_a", {4, 1}, type, {}, c.a});
      factors.push_back({name + ".lora_b", {1, 4}, type, {}, c.b});
      sites.push_back({name, static_cast<std::uint32_t>(sites.size()),
                       gufo::lora::TextLayout::Dense, 4, 4});
    }
    gufo::test_fixture::WriteTextLora(path, std::move(metadata), factors);
    const gufo::hip::DeviceLoraModel model;
    const auto register_file = [&] {
      return gufo::hip::RegisterDeviceLora(model, path.string(), "test", sites);
    };
    const auto registration =
        daz ? WithDenormalsAreZero(register_file) : register_file();
    const auto& adapter =
        static_cast<const gufo::hip::DeviceLoraAdapter&>(*registration.handle);
    for (const auto& pair : CheckPacking(adapter)) {
      const auto& c = cases[pair.site];
      if (bool(pair.a.half) != c.a_half || bool(pair.b.half) != c.b_half)
        throw std::runtime_error(std::string(c.name) +
                                 ": incorrect factor storage type");
    }
    const auto selection = std::make_shared<const gufo::ext::TextLoraSelection>(
        1, gufo::ext::TextLoraTerm{
               registration.handle, 1,
               std::vector<float>(
                   cases.size(), gufo::lora::TextLoraMultiplier(1, alpha, 1))});
    std::unique_ptr<gufo::hip::DeviceLoraPlan> plan, retired;
    gufo::hip::DeviceLoraPlan::Install(plan, retired, model, cases.size(),
                                       selection, {});
    for (std::size_t site = 0; site < cases.size(); ++site) {
      DeviceBuffer<float> x(cases[site].x), y(std::vector<float>(4, 0));
      plan->Add(site, x.data(), y.data(), 1, LowRankRegime::SmallRows, nullptr);
      if (!gufo::test::dense_lora::BitEqual(
              y.CopyToHost(), std::vector<float>(4, cases[site].expected)))
        throw std::runtime_error(std::string(cases[site].name) +
                                 ": incorrect stored-factor update");
    }
  };
  // With a peak of 1.5 * 2^-15 the cutoff is 1.5 * 2^-26. Each
  // selected value rounds to zero in half, including the 2^-25 tie.
  const Case flush_cases[] = {
      {"below",
       {0x1p-26F, -0x1.8p-15F, 0, 0},
       {1},
       {1, 0, 0, 0},
       0,
       true,
       true},
      {"at", {-0x1.8p-26F, 0x1.8p-15F, 0, 0}, {1}, {1, 0, 0, 0}, 0, true, true},
      {"above",
       {-0x1p-25F, 0x1.8p-15F, 0, 0},
       {1},
       {1, 0, 0, 0},
       -0x1p-25F,
       false,
       true}};
  check("flush.gguf", 1, gufo::core::GgmlType::kF32, flush_cases);
  // BF16: 65536 overflows half and would erase 2^-10 if scaled; 2^64
  // overflows; 2^-75 rounds to zero.
  const Case bf16_cases[] = {
      {"mixed", {65536, 0x1p-10F, 0, 0}, {1024}, {0, 1, 0, 0}, 1, false, true},
      {"large",
       {0x1p64F, 0, 0, 0},
       {0x1p64F},
       {0x1p-8F, 0, 0, 0},
       0x1p120F,
       false,
       false},
      {"small",
       {0x1p-75F, 0, 0, 0},
       {0x1p-75F},
       {0x1p30F, 0, 0, 0},
       0x1p-120F,
       false,
       false}};
  check("bf16.gguf", 1, bf16, bf16_cases);
  // F16 file with the smallest subnormal and a tiny multiplier: stored as is.
  const Case f16_cases[] = {{"subnormal",
                             {0x1p-24F, 0, 0, 0},
                             {1},
                             {0x1p24F, 0, 0, 0},
                             0x1p-126F,
                             true,
                             true}};
  check("f16.gguf", 0x1p-126F, f16, f16_cases);
  // A float32 subnormal rounds to zero in half; registering with x86
  // denormals-are-zero set must still see it as nonzero.
  const Case denormal_cases[] = {{"denormal",
                                  {0x1p-130F, 0, 0, 0},
                                  {1024},
                                  {0x1p120F, 0, 0, 0},
                                  1,
                                  false,
                                  true}};
  check("denormal-f32.gguf", 1, gufo::core::GgmlType::kF32, denormal_cases,
        true);
  check("denormal-bf16.gguf", 1, bf16, denormal_cases, true);
}

// The FP64 oracle reads a float32 subnormal factor exactly, also with x86
// denormals-are-zero set (from CheckFactorStorage's file).
void CheckOracleUnderDaz(const std::filesystem::path& dir) {
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(
      (dir / "denormal-f32.gguf").string(), &error);
  if (!reader)
    throw std::runtime_error(error);
  const auto original = WithDenormalsAreZero([&] {
    return gufo::test::dense_lora::OriginalFactor(
        *reader->FindTensor("denormal.weight.lora_a"));
  });
  if (std::bit_cast<std::uint64_t>(original.at(0)) !=
      std::bit_cast<std::uint64_t>(0x1p-130))
    throw std::runtime_error("the oracle flushed a float32 subnormal factor");
}

// After reading, registration's upload allocates no host memory beyond
// bookkeeping: float32 tensors copy from the parsed values and half tensors
// convert in place. Expert stacks of 256 x 512 -> 2048 at rank 2, BF16, A
// and B in patterns of periods 3 and 5 so a misplaced or repeated block
// shows: one stack stays float32 (65536 overflows half), one is half.
void CheckUploadStaging(const std::filesystem::path& dir) {
  constexpr auto bf16 = gufo::core::GgmlType::kBF16;
  constexpr std::size_t kBookkeeping = std::size_t{64} << 10;
  const gufo::lora::TextSite sites[] = {
      {"a.weight", 0, gufo::lora::TextLayout::ExpertStack, 512, 2048, 256}};
  for (const bool half : {false, true}) {
    const float first = half ? 0.375F : 65536.0F;
    const std::vector<float> a_values{first, 1, -0.5F},
        b_values{2, first, -1, 0.75F, 0.125F};
    const auto path = dir / (half ? "staging-half.gguf" : "staging-f32.gguf");
    auto metadata = gufo::test_fixture::TextLoraMetadata("test");
    metadata.AddMetadataFloat32("adapter.lora.alpha", 2);
    const gufo::test_fixture::FactorFixture factors[] = {
        {"a.weight.lora_a", {512, 2, 256}, bf16, {}, a_values},
        {"a.weight.lora_b", {2, 2048, 256}, bf16, {}, b_values}};
    gufo::test_fixture::WriteTextLora(path, std::move(metadata), factors);
    auto parsed = gufo::lora::ReadTextAdapter(path, "test", sites, SIZE_MAX);
    const std::size_t base = live_bytes;
    peak_bytes = base;
    const auto registration = gufo::hip::UploadDeviceLora(
        gufo::hip::DeviceLoraModel{}, path.string(), sites, std::move(parsed));
    const std::size_t growth = peak_bytes - base;
    std::cout << (half ? "half" : "float32")
              << " expert stack: upload host peak " << growth
              << " bytes, limit " << kBookkeeping << "\n";
    if (growth > kBookkeeping)
      throw std::runtime_error("the upload staged " + std::to_string(growth) +
                               " host bytes");
    const auto& pair =
        static_cast<const gufo::hip::DeviceLoraAdapter&>(*registration.handle)
            .pairs.at(0);
    if (bool(pair.a.half) != half || bool(pair.b.half) != half)
      throw std::runtime_error("incorrect expert stack storage type");
    // Every stored value, through either path.
    constexpr std::size_t a_count = 512 * 2 * 256, b_count = 2 * 2048 * 256;
    for (const auto& [factor, values, count] :
         {std::tuple{pair.a, &a_values, a_count},
          std::tuple{pair.b, &b_values, b_count}}) {
      std::vector<float> got(count);
      if (half) {
        std::vector<__half> raw(count);
        HIP_CHECK(hipMemcpy(raw.data(), factor.half, count * sizeof(__half),
                            hipMemcpyDeviceToHost));
        std::ranges::transform(raw, got.begin(),
                               [](__half v) { return __half2float(v); });
      } else {
        HIP_CHECK(hipMemcpy(got.data(), factor.single, count * sizeof(float),
                            hipMemcpyDeviceToHost));
      }
      for (std::size_t i = 0; i < count; ++i)
        if (std::bit_cast<std::uint32_t>(got[i]) !=
            std::bit_cast<std::uint32_t>((*values)[i % values->size()]))
          throw std::runtime_error("incorrect uploaded expert stack value");
    }
  }
}

// A plan keeps its earlier snapshot identity unless a registered pair
// can use the tile.
void CheckPlanIdentity() {
  using gufo::lora::TextLayout;
  const gufo::hip::DeviceLoraModel model;
  // Hold the fingerprint and coefficients fixed to isolate the numerics tag.
  const std::string fingerprint(64, 'a');
  const auto check = [&](TextLayout layout, std::uint32_t in,
                         std::uint32_t rank, float a, std::string_view tag) {
    const unsigned experts = layout == TextLayout::ExpertStack ? 2 : 1;
    const gufo::lora::TextSite sites[] = {
        {"a.weight", 0, layout, in, 8, experts}};
    gufo::lora::TextAdapter adapter{fingerprint, {}, {}, 1, {}};
    adapter.pairs.push_back({0, rank,
                             std::vector<float>(in * rank * experts, a),
                             std::vector<float>(rank * 8 * experts, 1)});
    const auto registration = gufo::hip::UploadDeviceLora(
        model, "identity", sites, std::move(adapter));
    const auto selection = std::make_shared<const gufo::ext::TextLoraSelection>(
        1, gufo::ext::TextLoraTerm{registration.handle, 0.5F, {2}});
    std::unique_ptr<gufo::hip::DeviceLoraPlan> plan, retired;
    gufo::hip::DeviceLoraPlan::Install(plan, retired, model, 1, selection, {});
    gufo::crypto::Sha256Hasher hasher;
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size()});
    hasher.Update({reinterpret_cast<const std::uint8_t*>(fingerprint.data()),
                   fingerprint.size()});
    for (const float value : {0.5F, 2.0F})
      hasher.Update(
          {reinterpret_cast<const std::uint8_t*>(&value), sizeof(value)});
    if (!std::ranges::equal(plan->identity, hasher.Finish()))
      throw std::runtime_error("incorrect LoRA snapshot identity");
  };
  constexpr auto v1 = "gufo-device-lora-f16-v1";
  check(TextLayout::Dense, 16, 4, 1, v1);
  check(TextLayout::Dense, 16, 5, 65536, v1);
  check(TextLayout::Dense, 12, 5, 1, v1);
  check(TextLayout::Embedding, 16, 5, 1, v1);
  check(TextLayout::ExpertStack, 16, 4, 1, v1);
  check(TextLayout::ExpertStack, 16, 5, 65536, v1);
  check(TextLayout::ExpertStack, 12, 5, 1, v1);
  check(TextLayout::ExpertStack, 16, 5, 1, "gufo-device-lora-f16-v3");
  check(TextLayout::Dense, 16, 5, 1, "gufo-device-lora-f16-v2");
  check(TextLayout::Dense, 16, 512, 1, "gufo-device-lora-f16-v2");
  check(TextLayout::ExpertStack, 16, 512, 1, "gufo-device-lora-f16-v3");
}

// Output-row slicing for TP=2: each rank uploads only its contiguous slice of
// B (equal or uneven, dense or expert stack), keeps the full tensor's FitsHalf
// precision and numerics tag, and matches the unsliced update bit-for-bit.
void CheckOutputRowSlicing(const std::filesystem::path& dir) {
  using gufo::lora::TextLayout;
  using gufo::lora::TextSite;
  constexpr auto f32 = gufo::core::GgmlType::kF32;
  constexpr std::uint32_t kIn = 16, kOut = 128, kExperts = 4, kRank = 8;
  const auto fill = [](std::size_t n, int seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      const int q = static_cast<int>((i * 13 + seed * 7) % 15) - 7;
      v[i] = static_cast<float>(q) * 0.125F;
    }
    return v;
  };
  const auto a_dense = fill(kIn * kRank, 1);
  const auto b_dense = fill(kOut * kRank, 2);
  const auto a_exp = fill(kExperts * kIn * kRank, 3);
  const auto b_exp = fill(kExperts * kOut * kRank, 4);
  const gufo::test_fixture::FactorFixture factors[] = {
      {"dense.weight.lora_a", {kIn, kRank}, f32, {}, a_dense},
      {"dense.weight.lora_b", {kRank, kOut}, f32, {}, b_dense},
      {"exp.weight.lora_a", {kIn, kRank, kExperts}, f32, {}, a_exp},
      {"exp.weight.lora_b", {kRank, kOut, kExperts}, f32, {}, b_exp}};
  const auto path = dir / "sliced.gguf";
  gufo::test_fixture::WriteTextLora(
      path, gufo::test_fixture::TextLoraMetadata("test"), factors);

  const auto make_sites = [](bool sliced, std::uint64_t first,
                             std::uint64_t count) {
    return std::vector<TextSite>{{"dense.weight", 0, TextLayout::Dense, kIn,
                                  kOut, 1, sliced, first, count},
                                 {"exp.weight", 1, TextLayout::ExpertStack, kIn,
                                  kOut, kExperts, sliced, first, count}};
  };
  // Invalid slice bounds must be rejected.
  {
    bool rejected = false;
    try {
      (void)gufo::hip::RegisterDeviceLora(gufo::hip::DeviceLoraModel{},
                                          path.string(), "test",
                                          make_sites(true, 100, 32));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("out-of-bounds output slice was not rejected");
  }

  const auto install_plan = [&](const gufo::hip::DeviceLoraModel& model,
                                const gufo::ext::TextLoraRegistration& reg,
                                DeviceBuffer<float>& scratch) {
    auto sel = std::make_shared<const gufo::ext::TextLoraSelection>(
        1, gufo::ext::TextLoraTerm{reg.handle, 1.0F, {0.75F, -0.5F}});
    std::unique_ptr<gufo::hip::DeviceLoraPlan> plan, retired;
    gufo::hip::DeviceLoraPlan::Install(plan, retired, model, 2, sel,
                                       {scratch.data(), scratch.size()});
    return plan;
  };
  const auto bits_equal = [](std::span<const float> a,
                             std::span<const float> b) {
    if (a.size() != b.size())
      return false;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (std::bit_cast<std::uint32_t>(a[i]) !=
          std::bit_cast<std::uint32_t>(b[i]))
        return false;
    return true;
  };

  const gufo::hip::DeviceLoraModel model_full;
  const auto reg_full = gufo::hip::RegisterDeviceLora(
      model_full, path.string(), "test", make_sites(false, 0, 0));
  DeviceBuffer<float> scratch_full(gufo::hip::kLoraScratchFloats);
  const auto plan_full = install_plan(model_full, reg_full, scratch_full);

  // Equal split (64 + 64), uneven split (80 + 48), and empty slice (128 + 0).
  for (const std::uint64_t split :
       {std::uint64_t{64}, std::uint64_t{80}, std::uint64_t{128}}) {
    const gufo::hip::DeviceLoraModel model0, model1;
    const auto reg0 = gufo::hip::RegisterDeviceLora(
        model0, path.string(), "test", make_sites(true, 0, split));
    const auto reg1 = gufo::hip::RegisterDeviceLora(
        model1, path.string(), "test", make_sites(true, split, kOut - split));
    DeviceBuffer<float> scratch0(gufo::hip::kLoraScratchFloats);
    DeviceBuffer<float> scratch1(gufo::hip::kLoraScratchFloats);
    const auto plan0 = install_plan(model0, reg0, scratch0);
    const auto plan1 = install_plan(model1, reg1, scratch1);

    // Dense SmallRows (4 rows) and Matrix (20 rows), FP32 and FP16 inputs.
    for (const auto [rows, regime] : {std::pair{4U, LowRankRegime::SmallRows},
                                      std::pair{20U, LowRankRegime::Matrix}}) {
      const auto x_host = fill(rows * kIn, 5);
      std::vector<__half> x16_host(x_host.size());
      for (std::size_t i = 0; i < x_host.size(); ++i)
        x16_host[i] = __float2half(x_host[i]);
      const auto base_host = fill(rows * kOut, 6);
      std::vector<float> base0(rows * split), base1(rows * (kOut - split));
      for (std::uint32_t r = 0; r < rows; ++r) {
        std::copy_n(&base_host[r * kOut], split, &base0[r * split]);
        std::copy_n(&base_host[r * kOut + split], kOut - split,
                    &base1[r * (kOut - split)]);
      }
      for (const bool x_half : {false, true}) {
        DeviceBuffer<float> x_dev(x_host);
        DeviceBuffer<__half> x16_dev(x16_host);
        DeviceBuffer<float> y_full(base_host);
        DeviceBuffer<float> y0(base0);
        DeviceBuffer<float> y1(base1.empty() ? std::vector<float>{0.0F}
                                             : base1);
        const auto run_dense = [&](const gufo::hip::DeviceLoraPlan& plan,
                                   float* y) {
          const gufo::hip::DeviceLoraPlan::Submission sub{plan, nullptr};
          if (x_half)
            plan.AddFp16(0, x16_dev.data(), y, rows, regime, nullptr);
          else
            plan.Add(0, x_dev.data(), y, rows, regime, nullptr);
        };
        run_dense(*plan_full, y_full.data());
        run_dense(*plan0, y0.data());
        run_dense(*plan1, y1.data());
        HIP_CHECK(hipStreamSynchronize(nullptr));
        const auto got_full = y_full.CopyToHost();
        const auto got0 = y0.CopyToHost();
        const auto got1 = y1.CopyToHost();
        std::vector<float> joined(rows * kOut);
        for (std::uint32_t r = 0; r < rows; ++r) {
          std::copy_n(&got0[r * split], split, &joined[r * kOut]);
          if (kOut > split)
            std::copy_n(&got1[r * (kOut - split)], kOut - split,
                        &joined[r * kOut + split]);
        }
        if (!bits_equal(got_full, joined))
          throw std::runtime_error("sliced dense LoRA output differs");
      }
    }

    // ExpertStack AddIndexed (12 pairs) and AddSum (6 rows x group 2).
    constexpr std::uint32_t kRows = 6, kGroup = 2, kPairs = kRows * kGroup;
    const std::vector<int> experts_host{0, 3, 2, -1, 1, 2, 3, 0, -1, 1, 0, 2};
    const auto xe_host = fill(kPairs * kIn, 7);
    std::vector<__half> xe16_host(xe_host.size());
    for (std::size_t i = 0; i < xe_host.size(); ++i)
      xe16_host[i] = __float2half(xe_host[i]);
    DeviceBuffer<int> experts_dev(experts_host);
    DeviceBuffer<float> xe_dev(xe_host);
    DeviceBuffer<__half> xe16_dev(xe16_host);
    {
      const auto base_host = fill(kPairs * kOut, 8);
      std::vector<float> base0(kPairs * split), base1(kPairs * (kOut - split));
      for (std::uint32_t r = 0; r < kPairs; ++r) {
        std::copy_n(&base_host[r * kOut], split, &base0[r * split]);
        std::copy_n(&base_host[r * kOut + split], kOut - split,
                    &base1[r * (kOut - split)]);
      }
      DeviceBuffer<float> y_full(base_host);
      DeviceBuffer<float> y0(base0);
      DeviceBuffer<float> y1(base1.empty() ? std::vector<float>{0.0F} : base1);
      const gufo::hip::LowRankRoutes routes{.experts = experts_dev.data(),
                                            .weights = nullptr,
                                            .compact_to_pair = nullptr};
      for (const auto [p, y] : {std::pair{plan_full.get(), y_full.data()},
                                std::pair{plan0.get(), y0.data()},
                                std::pair{plan1.get(), y1.data()}}) {
        const gufo::hip::DeviceLoraPlan::Submission sub{*p, nullptr};
        p->AddIndexed(1, xe_dev.data(), y, kPairs, routes, nullptr);
      }
      HIP_CHECK(hipStreamSynchronize(nullptr));
      const auto got_full = y_full.CopyToHost();
      const auto got0 = y0.CopyToHost();
      const auto got1 = y1.CopyToHost();
      std::vector<float> joined(kPairs * kOut);
      for (std::uint32_t r = 0; r < kPairs; ++r) {
        std::copy_n(&got0[r * split], split, &joined[r * kOut]);
        if (kOut > split)
          std::copy_n(&got1[r * (kOut - split)], kOut - split,
                      &joined[r * kOut + split]);
      }
      if (!bits_equal(got_full, joined))
        throw std::runtime_error("sliced indexed LoRA output differs");
    }
    for (const bool x_half : {false, true}) {
      const auto base_host = fill(kRows * kOut, 9);
      std::vector<float> base0(kRows * split), base1(kRows * (kOut - split));
      for (std::uint32_t r = 0; r < kRows; ++r) {
        std::copy_n(&base_host[r * kOut], split, &base0[r * split]);
        std::copy_n(&base_host[r * kOut + split], kOut - split,
                    &base1[r * (kOut - split)]);
      }
      DeviceBuffer<float> y_full(base_host);
      DeviceBuffer<float> y0(base0);
      DeviceBuffer<float> y1(base1.empty() ? std::vector<float>{0.0F} : base1);
      for (const auto [p, y] : {std::pair{plan_full.get(), y_full.data()},
                                std::pair{plan0.get(), y0.data()},
                                std::pair{plan1.get(), y1.data()}}) {
        const gufo::hip::DeviceLoraPlan::Submission sub{*p, nullptr};
        p->AddSum(1,
                  x_half ? static_cast<const void*>(xe16_dev.data())
                         : static_cast<const void*>(xe_dev.data()),
                  x_half, y, kRows, kGroup, experts_dev.data(), nullptr);
      }
      HIP_CHECK(hipStreamSynchronize(nullptr));
      const auto got_full = y_full.CopyToHost();
      const auto got0 = y0.CopyToHost();
      const auto got1 = y1.CopyToHost();
      std::vector<float> joined(kRows * kOut);
      for (std::uint32_t r = 0; r < kRows; ++r) {
        std::copy_n(&got0[r * split], split, &joined[r * kOut]);
        if (kOut > split)
          std::copy_n(&got1[r * (kOut - split)], kOut - split,
                      &joined[r * kOut + split]);
      }
      if (!bits_equal(got_full, joined))
        throw std::runtime_error("sliced sum LoRA output differs");
    }
  }

  // FitsHalf parity across ranks: an overflow value only in rank 1's slice
  // must force F32 storage and identical numerics tags on BOTH ranks.
  {
    std::vector<float> b_mixed(kOut * kRank, 1.0F);
    b_mixed[100 * kRank] = 65536.0F;
    const gufo::test_fixture::FactorFixture mixed[] = {
        {"dense.weight.lora_a", {kIn, kRank}, f32, {}, a_dense},
        {"dense.weight.lora_b", {kRank, kOut}, f32, {}, b_mixed}};
    const auto mixed_path = dir / "sliced_mixed_precision.gguf";
    gufo::test_fixture::WriteTextLora(
        mixed_path, gufo::test_fixture::TextLoraMetadata("test"), mixed);
    const auto site = [](bool sliced, std::uint64_t first,
                         std::uint64_t count) {
      return std::vector<TextSite>{{"dense.weight", 0, TextLayout::Dense, kIn,
                                    kOut, 1, sliced, first, count}};
    };
    const auto r_full = gufo::hip::RegisterDeviceLora(
        gufo::hip::DeviceLoraModel{}, mixed_path.string(), "test",
        site(false, 0, 0));
    const auto r0 = gufo::hip::RegisterDeviceLora(gufo::hip::DeviceLoraModel{},
                                                  mixed_path.string(), "test",
                                                  site(true, 0, 64));
    const auto r1 = gufo::hip::RegisterDeviceLora(gufo::hip::DeviceLoraModel{},
                                                  mixed_path.string(), "test",
                                                  site(true, 64, 64));
    const auto& d_full =
        static_cast<const gufo::hip::DeviceLoraAdapter&>(*r_full.handle);
    const auto& d0 =
        static_cast<const gufo::hip::DeviceLoraAdapter&>(*r0.handle);
    const auto& d1 =
        static_cast<const gufo::hip::DeviceLoraAdapter&>(*r1.handle);
    if (d_full.pairs[0].b.half || d0.pairs[0].b.half || d1.pairs[0].b.half ||
        d0.numerics != d_full.numerics || d1.numerics != d_full.numerics)
      throw std::runtime_error(
          "sliced LoRA ranks disagreed on FitsHalf precision or numerics");
  }
}
}  // namespace

int main() {
  for (const bool half_factors : {true, false}) {
    CheckIndexed(half_factors);
    CheckEmbedding(half_factors);
    for (const std::uint32_t rank : {1U, 3U, 5U, 9U})
      for (const std::uint32_t group : {1U, 6U, 8U})
        CheckSum(half_factors, 36, 1030, rank, group);
    CheckSum(half_factors, 4100, 40, 2, 6);
    CheckSum(half_factors, 36, 40, gufo::hip::kLowRankMaxRank, 8);
  }
  for (const std::uint32_t rank : {5U, 65U, 128U, 256U, 512U}) {
    CheckIndexedTile(false, rank);
    CheckIndexedTile(true, rank);
  }
  CheckDenseSweep();
  CheckTile();
  CheckTileRange();
  CheckTileExact();
  CheckTileCancellation();
  CheckTileFallback();
  CheckRowPitch();
  TemporaryDirectory dir("gufo-low-rank-test");
  CheckSlotScratch(dir.path());
  CheckFactorPacking(dir.path());
  CheckFactorStorage(dir.path());
  CheckPlanIdentity();
  CheckOutputRowSlicing(dir.path());
  CheckOracleUnderDaz(dir.path());
  CheckUploadStaging(dir.path());
}
