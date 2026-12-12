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
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/lora/device_lora.hpp"
#include "src/runtime/lora/text_adapter.hpp"
#include "tests/fixtures/text_lora.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/hip_device_buffer.hpp"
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
                                {kIn, 65},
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
}

// The dense site widths (in, out) the supported text models declare.
constexpr std::pair<std::uint32_t, std::uint32_t> kSiteWidths[] = {
    {6144, 2560}, {640, 2560},  {6144, 5120}, {17408, 5120},
    {3072, 2304}, {1152, 2304}, {4096, 2048}, {512, 2048}};
// Around the kernel's 4-wide rank chunk, and its largest rank.
constexpr std::uint32_t kSweepRanks[] = {1, 3, 4, 5, 8, 16, 64};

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
          const auto a = Upload(a_values, half_factors),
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
            const auto alone = single.CopyToHost();
            ExpectDense(half ? x16_values : x, a_values, b_values, multiplier,
                        initial, alone, count, in, out, rank, what);
            // Both regimes share a plan identity. A change in accumulation
            // order can pass the FP64 tolerance and still break that promise.
            if (small)
              small_alone = alone;
            else if (std::memcmp(small_alone.data(), alone.data(),
                                 std::size_t{count} * out * sizeof(float)))
              throw std::runtime_error(what +
                                       ": small-row and matrix updates differ");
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
          }
        }
    }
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
void CheckSlotScratch(const std::filesystem::path& dir) {
  constexpr auto f32 = gufo::core::GgmlType::kF32;
  const gufo::test_fixture::FactorFixture factors[] = {
      {"a.weight.lora_a", {4, 5}, f32, {}, {65536}},
      {"a.weight.lora_b", {5, 3}, f32, {}, {1}},
      {"b.weight.lora_a", {4, 8}, f32, {}, {1}},
      {"b.weight.lora_b", {8, 3}, f32, {}, {65536}}};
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
  if (y.CopyToHost() != std::vector<float>(rows * 3, 2 * 13 * 65536))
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

// The snapshot identity names the factor numerics, so an FP32-factor build's
// identity for the same selection does not match.
void CheckPlanIdentity(const std::filesystem::path& dir) {
  const auto path = dir / "packing.gguf";  // From CheckFactorPacking.
  const gufo::lora::TextSite sites[] = {
      {"a.weight", 0, gufo::lora::TextLayout::Dense, 4, 3},
      {"b.weight", 1, gufo::lora::TextLayout::Dense, 4, 4}};
  const gufo::hip::DeviceLoraModel model;
  const auto registration =
      gufo::hip::RegisterDeviceLora(model, path.string(), "test", sites);
  const float scale = 0.5F;
  const std::vector<float> multipliers{2, 2};
  const auto selection = std::make_shared<const gufo::ext::TextLoraSelection>(
      1, gufo::ext::TextLoraTerm{registration.handle, scale, multipliers});
  std::unique_ptr<gufo::hip::DeviceLoraPlan> plan, retired;
  gufo::hip::DeviceLoraPlan::Install(plan, retired, model, 2, selection, {});
  // The FP32-factor build hashed the fingerprint and coefficients alone.
  gufo::crypto::Sha256Hasher fp32;
  const auto& fingerprint = registration.fingerprint;
  fp32.Update({reinterpret_cast<const std::uint8_t*>(fingerprint.data()),
               fingerprint.size()});
  for (const float value : {scale, multipliers[0], multipliers[1]})
    fp32.Update({reinterpret_cast<const std::uint8_t*>(&value), sizeof(value)});
  const auto old = fp32.Finish();
  if (plan->identity.size() != old.size() ||
      std::ranges::equal(plan->identity, old))
    throw std::runtime_error("the F16 plan kept the FP32 snapshot identity");
}
}  // namespace

int main() {
  for (const bool half_factors : {true, false}) {
    CheckIndexed(half_factors);
    CheckEmbedding(half_factors);
  }
  CheckDenseSweep();
  TemporaryDirectory dir("gufo-low-rank-test");
  CheckSlotScratch(dir.path());
  CheckFactorPacking(dir.path());
  CheckFactorStorage(dir.path());
  CheckPlanIdentity(dir.path());
  CheckOracleUnderDaz(dir.path());
  CheckUploadStaging(dir.path());
}
