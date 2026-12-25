// On-device check of gufo::npu::Qwen3Prefill with random weights: the K/V
// entries and states of a short sequence against a plain reference, and the
// bits of sequences that share a dispatch against those alone. Skips (77)
// without an NPU. Usage: npu_qwen3pre_device_test <qwen3pre dir>

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <vector>

#include "src/families/qwen/npu/qwen3_prefill.hpp"
#include "tests/families/qwen/npu_qwen3_reference.hpp"

namespace {

namespace npu = gufo::npu;
namespace test = gufo::test;
using Prefill = npu::Qwen3Prefill;
using Reference = test::Qwen3Reference;

constexpr std::size_t kWidth = Prefill::kHidden;

// All cache entries of a sequence of n rows and its last state.
struct Output {
  std::vector<std::uint16_t> entries;  // [layer][head][n][256]
  std::vector<float> state;
  bool operator==(const Output&) const = default;
};
Output Read(const Prefill& prefill, std::size_t s, int n) {
  constexpr std::size_t kCaches = Prefill::kLayers * Prefill::kKvHeads;
  const std::size_t size = std::size_t(n) * 2 * Prefill::kHeadDim;
  Output out{std::vector<std::uint16_t>(kCaches * size),
             std::vector<float>(kWidth)};
  for (std::size_t c = 0; c < kCaches; ++c)
    prefill.Kv(s, int(c / Prefill::kKvHeads), int(c % Prefill::kKvHeads), n,
               out.entries.data() + c * size);
  prefill.Hidden(s, n - 1, out.state.data());
  return out;
}

int Test(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: npu_qwen3pre_device_test <qwen3pre dir>\n");
    return 2;
  }
  if (npu::ProbeDevices().empty()) {
    std::printf("SKIP: no NPU\n");
    return 77;
  }
  npu::Device device;
  try {
    device = npu::Device::Open();
  } catch (const npu::Error& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }

  int failures = 0;
  std::mt19937_64 rng(5);
  const Reference reference(rng);
  Prefill prefill = Prefill::Open(device, argv[1]);
  for (int l = 0; l < Prefill::kLayers; ++l)
    prefill.SetLayer(l, reference.View<Prefill::Layer>(l));
  prefill.SetRopeTheta(Reference::kTheta);

  // Together they fill half of the largest shared run, one row over a
  // boundary where a sequence may start.
  const std::array<int, 4> lengths{5, 33, 64, 97};
  std::vector<std::vector<float>> rows;
  std::vector<Prefill::Sequence> sequences;
  std::normal_distribution<float> normal;
  for (const int n : lengths) {
    std::vector<float>& x = rows.emplace_back(std::size_t(n) * kWidth);
    for (float& v : x)
      v = normal(rng);
    sequences.push_back({x.data(), n});
  }
  if (Prefill::Together(lengths) != lengths.size() ||
      Prefill::Together(std::array{Prefill::kShared + 1, 1}) != 1 ||
      Prefill::Together(std::array{Prefill::kShared - 31, 1, 32}) != 1 ||
      Prefill::Together({}) != 0) {
    std::printf("FAIL: Together\n");
    ++failures;
  }

  // A run of 256 rows for all: the 5, 33 and 64 rows' own runs take 128.
  prefill.Run(sequences);
  std::vector<Output> together;
  for (std::size_t s = 0; s < sequences.size(); ++s)
    together.push_back(Read(prefill, s, lengths[s]));
  for (std::size_t s = 0; s < sequences.size(); ++s) {
    prefill.Run(std::span(sequences).subspan(s, 1));
    if (Read(prefill, 0, lengths[s]) != together[s]) {
      std::printf("FAIL: %d rows give other bits beside others\n", lengths[s]);
      ++failures;
    }
  }

  // The first sequence against the reference.
  Reference::Cache cache = Reference::EmptyCache();
  std::vector<float> state;
  const int n = lengths[0];
  for (int r = 0; r < n; ++r)
    state =
        reference.Forward({rows[0].begin() + std::ptrdiff_t(r * kWidth),
                           rows[0].begin() + std::ptrdiff_t((r + 1) * kWidth)},
                          cache);
  double worst = 0;
  for (int l = 0; l < Prefill::kLayers; ++l)
    for (int head = 0; head < Prefill::kKvHeads; ++head) {
      std::vector<float> got, expected;
      const auto* entries =
          together[0].entries.data() +
          std::size_t(l * Prefill::kKvHeads + head) * std::size_t(n) * 256;
      for (int p = 0; p < n; ++p)
        for (std::size_t d = 0; d < 256; ++d) {
          got.push_back(test::Float(entries[std::size_t(p) * 256 + d]));
          expected.push_back(
              cache[std::size_t(l)][Reference::Entry(p, head) + d]);
        }
      worst = std::max(worst, test::RelativeError(got, expected));
    }
  const double last = test::RelativeError(together[0].state, state);
  std::printf("K/V entries off by up to %.1e a head, the last state by %.1e\n",
              worst, last);
  failures += !(worst < 0.1) + !(last < 0.1);
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Test(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "npu_qwen3pre_device_test: %s\n", e.what());
    return 1;
  }
}
