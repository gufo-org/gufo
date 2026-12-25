// On-device check of gufo::npu::Qwen3Decoder and Qwen3CpuDraft with random
// weights: a pass over rows of two sequences against a plain reference; every
// row's bits in passes of 1, 8 and 16 rows and after the KV cache moved; and
// the drafter against the reference. Prints the time per pass. Skips (77)
// without an NPU. Usage: npu_qwen3dec_device_test <qwen3dec dir> [passes]

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "src/families/qwen/npu/qwen3_cpu_draft.hpp"
#include "src/families/qwen/npu/qwen3_decoder.hpp"
#include "tests/families/qwen/npu_qwen3_reference.hpp"

namespace {

namespace npu = gufo::npu;
namespace test = gufo::test;
using Decoder = npu::Qwen3Decoder;
using Reference = test::Qwen3Reference;

constexpr int kHeadRows = 5000;
constexpr std::size_t kWidth = Decoder::kHidden;

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

struct Output {
  Decoder::Top top;
  std::vector<float> hidden;
  bool operator==(const Output& other) const {
    return top.id == other.top.id && top.second_id == other.top.second_id &&
           top.logit == other.top.logit &&
           top.second_logit == other.top.second_logit && hidden == other.hidden;
  }
};

std::vector<Output> Run(Decoder& decoder, std::span<const float> rows,
                        std::span<const Decoder::Rows> parts,
                        bool draft = false) {
  decoder.Start(rows.data(), parts, {.draft = draft, .head_rows = kHeadRows});
  decoder.Wait();
  std::vector<Output> out(rows.size() / kWidth);
  for (std::size_t r = 0; r < out.size(); ++r) {
    out[r].top = decoder.top(int(r));
    out[r].hidden.resize(kWidth);
    decoder.Hidden(int(r), out[r].hidden.data());
  }
  return out;
}

// A row's state against the reference's, `h`, and its best token against the
// logits of the state itself: a draft's state is far enough from the
// reference's for another token to be the best.
void Check(const char* what, const Decoder::Top& top,
           std::span<const float> state, std::span<const float> h,
           const test::Matrix& head, double limit) {
  const std::vector<float> logits = head({state.begin(), state.end()});
  const auto best = std::ranges::max_element(logits);
  double power = 0;
  for (const float v : logits)
    power += double(v) * v;
  const double size = std::sqrt(power / double(logits.size()));
  const double state_error = test::RelativeError(state, h);
  const double behind =
      top.id < 0 ? INFINITY : (*best - logits[std::size_t(top.id)]) / size;
  const double off =
      top.id < 0 ? INFINITY
                 : std::abs(top.logit - logits[std::size_t(top.id)]) / size;
  std::printf("%s: state %.1e, best row %.1e behind, its logit %.1e off\n",
              what, state_error, behind, off);
  Expect(state_error < limit && behind < 0.01 && off < 0.01, what);
}

int Test(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: npu_qwen3dec_device_test <qwen3dec dir> [passes]\n");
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
  const int passes = argc > 2 ? std::atoi(argv[2]) : 20;

  std::mt19937_64 rng(5);
  const Reference reference(rng);
  const test::Matrix head(kHeadRows, kWidth, rng);
  const std::vector<float> norm = test::RandomNorm(kWidth, rng);
  Decoder decoder = Decoder::Open(
      device, argv[1],
      {.head_rows = kHeadRows, .draft = true, .capacity = 128, .sequences = 4});
  for (int l = 0; l < Decoder::kLayers; ++l)
    decoder.SetLayer(l, reference.View<Decoder::Layer>(l));
  decoder.SetHead(head.bits.data(), norm.data());
  decoder.SetRopeTheta(Reference::kTheta);

  // Two sequences with caches as a prefill would have left them.
  constexpr int kFirst = 0, kSecond = 2, kFirstHeld = 37, kSecondHeld = 3;
  std::normal_distribution<float> normal;
  const auto fill = [&](int sequence, int held) {
    Reference::Cache cache = Reference::EmptyCache();
    for (auto& layer : cache) {
      layer.resize(Reference::Entry(held, 0));
      for (float& v : layer)
        v = test::Float(test::Bf16(normal(rng)));
    }
    decoder.WriteKv(
        sequence, 0, held, [&](int layer, int kv_head, std::uint16_t* entries) {
          for (int p = 0; p < held; ++p)
            for (std::size_t d = 0; d < 256; ++d)
              *entries++ = test::Bf16(
                  cache[std::size_t(layer)][Reference::Entry(p, kv_head) + d]);
        });
    return cache;
  };
  Reference::Cache first = fill(kFirst, kFirstHeld),
                   second = fill(kSecond, kSecondHeld);
  const Reference::Cache first_held = first;

  // Ten rows of the first sequence, then six of the second.
  constexpr int kFirstRows = 10, kSecondRows = 6;
  std::vector<float> rows((kFirstRows + kSecondRows) * kWidth);
  for (float& v : rows)
    v = normal(rng);
  const auto row = [&](int r) {
    return std::span<const float>(rows).subspan(std::size_t(r) * kWidth,
                                                kWidth);
  };
  const std::array<Decoder::Rows, 2> parts{
      {{kFirst, kFirstHeld, kFirstRows}, {kSecond, kSecondHeld, kSecondRows}}};
  const std::vector<Output> together = Run(decoder, rows, parts);
  for (const int r : {0, 1, 2, kFirstRows, kFirstRows + 1}) {
    std::vector<float> h = reference.Forward({row(r).begin(), row(r).end()},
                                             r < kFirstRows ? first : second);
    std::vector<float> state = together[std::size_t(r)].hidden;
    test::RmsNorm(h, norm);
    test::RmsNorm(state, norm);
    Check("a pass", together[std::size_t(r)].top, state, h, head, 0.045);
  }

  // The same rows in passes of eight, and one by one.
  const auto split = [&](int count, const char* what) {
    bool same = true;
    for (int r = 0; r < kFirstRows + kSecondRows;) {
      const bool of_first = r < kFirstRows;
      const int end = of_first ? kFirstRows : kFirstRows + kSecondRows;
      const int n = std::min(count, end - r);
      const Decoder::Rows part{
          of_first ? kFirst : kSecond,
          of_first ? kFirstHeld + r : kSecondHeld + r - kFirstRows, n};
      const auto alone =
          Run(decoder,
              std::span<const float>(rows).subspan(std::size_t(r) * kWidth,
                                                   std::size_t(n) * kWidth),
              {&part, 1});
      same &= std::equal(alone.begin(), alone.end(), together.begin() + r);
      r += n;
    }
    Expect(same, what);
  };
  split(8, "passes of eight rows give other bits");
  split(1, "passes of one row give other bits");

  // The cache's entries elsewhere: in a larger one, and in another sequence.
  std::vector<std::uint16_t> k(std::size_t(Decoder::kLayers) *
                               Decoder::kKvHeads * kFirstHeld *
                               Decoder::kHeadDim),
      v(k.size());
  decoder.Save(kFirst, kFirstHeld, k.data(), v.data());
  const std::array<int, 6> kept{kFirstHeld, 0, kSecondHeld};
  decoder.Resize(6, 512, kept);
  Expect(decoder.sequences() == 6 && decoder.capacity() == 512, "Resize");
  Expect(Run(decoder, rows, parts) == together, "a moved cache changes bits");
  constexpr int kThird = 5;
  decoder.Restore(kThird, kFirstHeld, k.data(), v.data(), kFirstHeld);
  const Decoder::Rows restored{kThird, kFirstHeld, 1};
  Expect(Run(decoder, row(0), {&restored, 1})[0] == together[0],
         "a restored cache changes bits");

  // Positions that the first cache had no room for.
  constexpr int kFourth = 1, kFourthHeld = 300;
  Reference::Cache fourth = fill(kFourth, kFourthHeld);
  const Decoder::Rows far{kFourth, kFourthHeld, 1};
  const Output beyond = Run(decoder, row(0), {&far, 1})[0];
  {
    std::vector<float> h =
        reference.Forward({row(0).begin(), row(0).end()}, fourth);
    std::vector<float> state = beyond.hidden;
    test::RmsNorm(h, norm);
    test::RmsNorm(state, norm);
    Check("a pass in a larger cache", beyond.top, state, h, head, 0.045);
  }

  // A cache of more than 2 GiB, whose sequences take two passes.
  {
    const std::array<int, 6> held{kFirstHeld, kFourthHeld, kSecondHeld};
    decoder.Resize(8, Decoder::kMaxCapacity, held);
    Expect(decoder.together() == 4, "a large cache in one piece");
    decoder.Restore(kThird, kFirstHeld, k.data(), v.data(), kFirstHeld);
    const std::array<Decoder::Rows, 2> lone{
        {{kThird, kFirstHeld, 1}, {kThird + 2, 0, 1}}};
    std::vector<float> two(rows.begin(), rows.begin() + kWidth);
    two.insert(two.end(), row(1).begin(), row(1).end());
    Expect(Run(decoder, rows, parts) == together &&
               Run(decoder, row(0), {&far, 1})[0] == beyond &&
               Run(decoder, two, lone)[0] == together[0],
           "a large cache changes bits");
    decoder.Resize(6, 512, held);
    Expect(Run(decoder, rows, parts) == together,
           "a cache made smaller changes bits");
  }

  // Drafts: the NPU's, and the CPU's on the first sequence's cache.
  const Decoder::Rows draft_part{kFirst, kFirstHeld, 1};
  const Output draft = Run(decoder, row(0), {&draft_part, 1}, true)[0];
  Reference::Cache cache = first_held;
  std::vector<float> h =
      reference.Forward({row(0).begin(), row(0).end()}, cache);
  test::RmsNorm(h, norm);
  std::vector<float> state = draft.hidden;
  test::RmsNorm(state, norm);
  Check("a draft on the NPU", draft.top, state, h, head, 0.95);
  if (npu::Qwen3CpuDraft::Supported()) {
    npu::Qwen3CpuDraft drafter(decoder.DraftView());
    Run(decoder, rows, parts);  // leaves its entries for the drafter
    std::vector<float> drafted(kWidth), beside(kWidth);
    Decoder::Top top, ranked;
    drafter.Begin([&] {
      const npu::Qwen3CpuDraft::Row alone{kFirst, kFirstHeld, kFirstHeld,
                                          row(0).data()};
      const auto result = drafter.Run({&alone, 1});
      top = decoder.Best(result[0]);
      std::copy_n(result[0].hidden, kWidth, drafted.begin());
      const std::array<npu::Qwen3CpuDraft::Row, 2> both{
          {{kSecond, kSecondHeld, kSecondHeld, row(kFirstRows).data()}, alone}};
      std::copy_n(drafter.Run(both)[1].hidden, kWidth, beside.begin());
      ranked = decoder.Best(drafter.Rank(together[0].hidden.data(), 1)[0]);
    });
    drafter.Finish();
    Check("a draft on the CPU", top, drafted, h, head, 0.85);
    const double apart = test::RelativeError(drafted, state);
    std::printf("the drafts: %.1e apart\n", apart);
    Expect(apart < 0.05, "the drafts differ");
    Expect(beside == drafted, "a draft depends on the row beside it");
    Expect(ranked.id == together[0].top.id,
           "the drafter's head chooses another token");
  }

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < passes; ++i)
    Run(decoder, rows, parts);
  std::printf("%.2f ms per pass of %d rows\n",
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                      .count() /
                  std::max(passes, 1),
              kFirstRows + kSecondRows);
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Test(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "npu_qwen3dec_device_test: %s\n", e.what());
    return 1;
  }
}
