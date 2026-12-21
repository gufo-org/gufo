// Pass MODEL and a writable directory to retain the generated GGUF fixtures.
#include "tests/fixtures/text_lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/device_lora.hpp>
#include <iostream>

#include "src/models/inkling2/cache_adapter.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/models/inkling2/runner.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/support/hip_device_buffer.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::inkling2 {
struct LoraTestAccess {
  static auto& Plan(Session& s) { return *s.lora_; }
  static auto Scratch(Session& s) { return s.lora_scratch_; }
};
}  // namespace gufo::models::inkling2

namespace {
using namespace gufo;
using models::inkling2::Engine;
using test::DeviceBuffer;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;
constexpr unsigned kHidden = 2304, kVocab = 201024, kEmbed = 48;
constexpr std::array<int, 2> kExperts{111, 7}, kCompact{1, 0};
constexpr std::array<float, 2> kWeights{0.375F, 1.75F};
void Check(bool ok, const std::string& why) {
  if (!ok)
    throw std::runtime_error(why);
}
std::string Name(unsigned site) {
  return site == kEmbed
             ? "token_embd.weight"
             : "blk." + std::to_string(site / 2) +
                   (site % 2 ? ".ffn_down_exps.weight" : ".attn_output.weight");
}
unsigned Width(unsigned site) {
  return site == kEmbed ? kVocab : site % 2 ? 1152 : 3072;
}
void Write(const std::filesystem::path& path, bool mixed,
           bool embedding_only = false, bool experts_only = false) {
  auto meta = test_fixture::TextLoraMetadata("inkling2_loop");
  meta.AddMetadataFloat32("adapter.lora.alpha", 0.0009765625F);
  std::vector<test_fixture::FactorFixture> tensors;
  for (unsigned s = embedding_only ? kEmbed : 0; s <= kEmbed; ++s) {
    if (experts_only && s % 2 == 0)
      continue;
    // The first attention output and routed down projection tile at rank 16.
    const unsigned r = mixed ? 2 + s % 2 : (s <= 1 ? 16 : 1);
    std::vector<std::uint64_t> a{Width(s), r}, b{r, kHidden};
    if (s == kEmbed)
      std::swap(a[0], a[1]);
    else if (s % 2) {
      a.push_back(128);
      b.push_back(128);
    }
    tensors.push_back({Name(s) + ".lora_a", a});
    tensors.push_back({Name(s) + ".lora_b", b});
  }
  test_fixture::WriteTextLora(path, std::move(meta), tensors,
                              mixed ? 3103 : 3101);
}
struct Adapter {
  ext::TextLoraRegistration registration;
  std::unique_ptr<core::GgufReader> gguf;
  float scale;
};
Adapter Open(Engine& engine, const std::filesystem::path& path, float scale) {
  std::string why;
  auto reader = core::GgufReader::OpenFile(path.string(), &why);
  Check(bool(reader), why);
  return {engine.RegisterLora(path.string()), std::move(reader), scale};
}
Selection Select(std::span<const Adapter> files) {
  auto sel = std::make_shared<ext::TextLoraSelection>();
  for (const auto& f : files) {
    ext::TextLoraTerm term{f.registration.handle, f.scale, {}};
    for (const auto rank : f.registration.ranks)
      term.multipliers.push_back(f.scale * f.registration.alpha / rank);
    sel->push_back(std::move(term));
  }
  return sel;
}
double Near(double a, double b) {
  Check(std::isfinite(a) && std::abs(a - b) < 2e-6 * (1 + std::abs(b)),
        "LoRA arithmetic mismatch: " + std::to_string(a) + " vs " +
            std::to_string(b));
  return std::abs(a - b);
}
// Read the original GGUF by tensor name. The CPU never reads a device plan's
// factor indices, row map, converted coefficients or intermediate dot products.
std::vector<double> Reference(unsigned site, const std::vector<float>& x,
                              std::span<const Adapter> files,
                              std::span<const int> ids, bool weighted) {
  std::vector<double> y(ids.size() * kHidden);
  for (const auto& f : files) {
    const auto* at = f.gguf->FindTensor(Name(site) + ".lora_a");
    const auto* bt = f.gguf->FindTensor(Name(site) + ".lora_b");
    const auto rank = bt->dimensions[0];
    const auto* a = static_cast<const float*>(at->data);
    const auto* b = static_cast<const float*>(bt->data);
    for (std::size_t row = 0; row < ids.size(); ++row) {
      const auto n = Width(site);
      const std::size_t expert = site % 2 ? ids[row] : 0;
      for (std::size_t k = 0; k < rank; ++k) {
        double t = 0;
        if (site == kEmbed)
          t = a[static_cast<std::size_t>(ids[row]) * rank + k];
        else
          for (unsigned i = 0; i < n; ++i)
            t += double(a[(expert * rank + k) * n + i]) * x[row * n + i];
        for (unsigned o = 0; o < kHidden; ++o)
          y[row * kHidden + o] +=
              double(f.scale) *
              f.gguf->GetMetadataFloat32("adapter.lora.alpha").value() / rank *
              t * b[(expert * kHidden + o) * rank + k] *
              (weighted ? kWeights[row] : 1.0);
      }
    }
  }
  return y;
}
void Oracle(Engine& engine, std::span<const Adapter> files) {
  DeviceBuffer<float> scratch(hip::kLoraScratchFloats);
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, engine.lora_model(), 49,
                               Select(files), {scratch.data(), scratch.size()});
  const std::array<int, 2> tokens{199317, 283};
  DeviceBuffer<int> ids{std::span<const int>(kExperts)},
      compact{std::span<const int>(kCompact)},
      tok{std::span<const int>(tokens)};
  DeviceBuffer<float> weights{std::span<const float>(kWeights)};
  double worst = 0;
  for (unsigned site = 0; site <= kEmbed; ++site) {
    const unsigned n = Width(site);
    std::vector<float> x(site == kEmbed ? 0 : 2 * n);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>(
                 static_cast<int>((13 * i + 17 * (i / n) + site) % 67) - 31) /
             67;
    std::vector<float> rounded(x.size());
    std::transform(x.begin(), x.end(), rounded.begin(),
                   [](float v) { return __half2float(__float2half(v)); });
    auto check = [&](auto launch, bool weighted, bool fp16 = false) {
      std::vector<float> base((weighted ? 8 : 2) * kHidden);
      for (std::size_t i = 0; i < 2 * kHidden; ++i)
        base[i] = float((i * 7) % 19) / 64;
      DeviceBuffer<float> y(base);
      launch(y.data());
      auto got = y.CopyToHost();
      const auto want = Reference(site, fp16 ? rounded : x, files,
                                  site == kEmbed ? tokens : kExperts, weighted);
      for (std::size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst, Near(got[i], base[i] + want[i]));
      if (site % 2 && !weighted) {
        DeviceBuffer<float> sum{std::vector<float>(kHidden)};
        models::inkling2::hip::MoeCombine(nullptr, y.data(), weights.data(),
                                          sum.data(), kHidden, 1, 2);
        const auto combined = sum.CopyToHost();
        for (unsigned o = 0; o < kHidden; ++o) {
          double expected = 0;
          for (unsigned pair = 0; pair < 2; ++pair) {
            const auto idx = pair * kHidden + o;
            expected += kWeights[pair] * (base[idx] + want[idx]);
          }
          worst = std::max(worst, Near(combined[o], expected));
        }
      }
    };
    // The fast prefill keeps unweighted F16 pair rows and its tail weights
    // them. Each selected term rounds its update into the row in turn.
    auto check_pairs = [&](auto launch) {
      std::vector<__half> base(8 * kHidden, __float2half(0.0F));
      for (std::size_t i = 0; i < 2 * kHidden; ++i)
        base[i] = __float2half(float((i * 7) % 19) / 64);
      DeviceBuffer<__half> y(base);
      launch(y.data());
      const auto got = y.CopyToHost();
      std::vector<std::vector<double>> terms;
      for (std::size_t t = 0; t < files.size(); ++t)
        terms.push_back(
            Reference(site, rounded, files.subspan(t, 1), kExperts, false));
      for (std::size_t i = 0; i < 2 * kHidden; ++i) {
        // Half an F16 unit per rounding, at each partial sum.
        double expected = __half2float(base[i]), bound = 0;
        for (const auto& term : terms) {
          expected += term[i];
          bound += std::abs(expected) / 2048 + 2e-6 * (1 + std::abs(expected));
        }
        const double value = __half2float(got[i]);
        Check(std::isfinite(value) && std::abs(value - expected) <= bound,
              "LoRA F16 pair row mismatch: " + std::to_string(value) + " vs " +
                  std::to_string(expected));
      }
      // With zero residual and convolution weights, the real fast tail returns
      // its weighted eight-slot sum. Six of the slots are empty.
      std::vector<float> slot_weights(8);
      std::copy(kWeights.begin(), kWeights.end(), slot_weights.begin());
      DeviceBuffer<float> sw(slot_weights);
      DeviceBuffer<float> sum{std::vector<float>(kHidden)};
      DeviceBuffer<float> history{std::vector<float>(3 * kHidden)};
      DeviceBuffer<float> convolution{std::vector<float>(4 * kHidden)};
      models::inkling2::fast::MoeTail(
          nullptr, reinterpret_cast<const float*>(y.data()), history.data(),
          convolution.data(), sum.data(), 1, kHidden, 1.0F, sw.data());
      const auto combined = sum.CopyToHost();
      for (unsigned o = 0; o < kHidden; ++o) {
        double expected = 0;
        for (unsigned pair = 0; pair < 2; ++pair)
          expected += kWeights[pair] * __half2float(got[pair * kHidden + o]);
        worst = std::max(worst, Near(combined[o], expected));
      }
    };
    if (site == kEmbed) {
      check(
          [&](float* y) {
            plan->AddEmbedding(site, tok.data(), y, 2, nullptr);
          },
          false);
      continue;
    }
    DeviceBuffer<float> in(x);
    std::vector<__half> half(x.size());
    for (unsigned p = 0; p < 2; ++p)
      for (unsigned i = 0; i < n; ++i)
        half[p * n + i] = __float2half(x[(site % 2 ? kCompact[p] : p) * n + i]);
    DeviceBuffer<__half> h(half);
    if (site % 2) {
      check(
          [&](float* y) {
            plan->AddIndexed(site, in.data(), y, 2,
                             {ids.data(), nullptr, nullptr}, nullptr);
          },
          false);
      check(
          [&](float* y) {
            plan->AddIndexed(site, in.data(), y, 2,
                             {ids.data(), weights.data(), nullptr}, nullptr);
          },
          true);
      check_pairs([&](__half* y) {
        plan->AddIndexedFp16(site, h.data(), y, 2,
                             {ids.data(), nullptr, compact.data()}, nullptr);
      });
    } else {
      check(
          [&](float* y) {
            plan->Add(site, in.data(), y, 2,
                      ::gufo::hip::LowRankRegime::SmallRows, nullptr);
          },
          false);
      check(
          [&](float* y) {
            plan->AddFp16(site, h.data(), y, 2,
                          ::gufo::hip::LowRankRegime::SmallRows, nullptr);
          },
          false, true);
    }
  }
  std::cout
      << "49 sites, ranks 1/2/3/16, signed adapters; maximum absolute error "
      << worst << "\n";
}
// An inactive routed slot (expert -1) keeps its F32 or F16 row, and the
// valid slot beside it still takes its update.
void InactiveSlot(Engine& engine, std::span<const Adapter> files) {
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, engine.lora_model(), 49,
                               Select(files), {});
  const std::array<int, 2> experts{-1, 7};
  std::vector<float> x(2 * 1152), y(2 * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = float(int(i % 23) - 11) / 23;
  for (std::size_t i = 0; i < y.size(); ++i)
    y[i] = float((i * 7) % 19) / 64;
  std::vector<__half> xh(x.size()), yh(y.size());
  std::transform(x.begin(), x.end(), xh.begin(), __float2half);
  std::transform(y.begin(), y.end(), yh.begin(), __float2half);
  DeviceBuffer<int> ids{std::span<const int>(experts)};
  DeviceBuffer<float> in(x), out(y);
  DeviceBuffer<__half> in16(xh), out16(yh);
  plan->AddIndexed(1, in.data(), out.data(), 2, {ids.data(), nullptr, nullptr},
                   nullptr);
  plan->AddIndexedFp16(1, in16.data(), out16.data(), 2,
                       {ids.data(), nullptr, nullptr}, nullptr);
  const auto f32 = out.CopyToHost();
  const auto f16 = out16.CopyToHost();
  const auto bytes = kHidden * sizeof(__half);
  Check(std::equal(y.begin(), y.begin() + kHidden, f32.begin()) &&
            std::memcmp(f16.data(), yh.data(), bytes) == 0,
        "an inactive routed slot changed");
  Check(!std::equal(y.begin() + kHidden, y.end(), f32.begin() + kHidden) &&
            std::memcmp(f16.data() + kHidden, yh.data() + kHidden, bytes) != 0,
        "the slot beside an inactive one lost its update");
  std::cout << "inactive routed slot kept its rows; its neighbour updated\n";
}
void Sessions(Engine& engine, Selection active, const Adapter& embed,
              const core::GgufReader& target) {
  using namespace models::inkling2;
  const std::array<int, 4> prompt{134, 372, 1708, 291};
  auto slot = engine.NewSession();
  auto forward = [&](Selection sel, std::span<const int> ids,
                     std::span<const InputRows> rows = {}) {
    engine.Reset(*slot);
    engine.InstallLora(*slot, std::move(sel));
    engine.Forward(*slot, ids, {}, nullptr, rows);
    return slot->logits();
  };
  const auto embedding = Select({&embed, 1});
  const auto stock = forward(nullptr, prompt);
  const auto adapted = forward(active, prompt);
  Check(adapted != stock && forward(nullptr, prompt) == stock,
        "stock-active-stock slot reuse");
  engine.Reset(*slot);
  engine.InstallLora(*slot, active);
  PrefillYield cancel;
  int polls = 0;
  cancel.cancelled = [&] { return ++polls >= 3; };
  try {
    engine.Forward(*slot, prompt, {}, &cancel);
    throw std::runtime_error("prefill did not cancel");
  } catch (const PrefillCancelled&) {
  }
  Check(forward(nullptr, prompt) == stock,
        "stock reuse after active prefill cancellation");
  auto second = engine.NewSession();
  engine.InstallLora(*second, active);
  engine.Forward(*second, prompt);
  std::array<Session*, 2> lanes{slot.get(), second.get()};
  for (int order = 0; order < 2; ++order) {
    try {
      engine.DecodeBatch(lanes, std::array<int, 2>{23, 71});
      throw std::runtime_error("mixed batch accepted");
    } catch (const std::invalid_argument&) {
    }
    Check(slot->position() == prompt.size() &&
              second->position() == prompt.size(),
          "mixed batch advanced a session");
    std::swap(lanes[0], lanes[1]);
  }
  auto reference = engine.NewSession();
  engine.InstallLora(*reference, active);
  engine.Forward(*reference, prompt);
  // Only blk.0.attn_output splits decode. It must overwrite all 16 entries
  // of the slot's rank vector.
  const auto scratch = LoraTestAccess::Scratch(*reference);
  std::array<float, 16> t;
  HIP_CHECK(hipMemset(scratch.data(), 0xff, sizeof(t)));
  HIP_CHECK(hipStreamSynchronize(nullptr));
  engine.DecodeBatch(std::array{reference.get()}, std::array{23});
  HIP_CHECK(
      hipMemcpy(t.data(), scratch.data(), sizeof(t), hipMemcpyDeviceToHost));
  Check(std::ranges::all_of(t, [](float v) { return std::isfinite(v); }),
        "rank-16 attention decode did not write the split scratch");
  engine.DecodeBatch(std::array{reference.get()}, std::array{42});
  engine.InstallLora(*slot, active);
  for (bool verify : {false, true}) {
    for (int bad : {0, 1}) {
      for (auto* lane : lanes) {
        engine.Reset(*lane);
        engine.Forward(*lane, prompt);
      }
      std::array<std::exception_ptr, 2> failures;
      auto& check = LoraTestAccess::Plan(*lanes[0]).check_logits;
      if (verify) {
        check = bad ? test::PoisonLogit<3> : test::PoisonLogit<1>;
        std::span<const float> rows;
        engine.VerifyBatch(lanes, std::array<std::size_t, 2>{2, 2},
                           std::array{23, 71, 23, 71}, &rows, nullptr, {},
                           nullptr, failures);
        engine.CommitVerify(
            *lanes[1 - bad], 1,
            rows.subspan((1 - bad) * 2 * engine.config().n_vocab_text,
                         engine.config().n_vocab_text));
      } else {
        check = bad ? test::PoisonLogit<1> : test::PoisonLogit<0>;
        engine.DecodeBatch(lanes, std::array{23, 23}, failures);
      }
      check = ::gufo::hip::CheckLoraLogits;
      Check(failures[bad] && !failures[1 - bad],
            "nonfinite row affected a peer");
      engine.DecodeBatch(std::array{lanes[1 - bad]}, std::array{42});
      Check(lanes[1 - bad]->logits() == reference->logits(),
            "healthy continuation changed");
    }
  }
  // Rows verified under one selection never commit after a switch or Reset.
  for (bool reset : {false, true}) {
    engine.Reset(*second);
    engine.InstallLora(*second, active);
    engine.Forward(*second, prompt);
    std::span<const float> rows;
    engine.Verify(*second, std::array<std::int32_t, 2>{23, 71}, &rows);
    if (reset)
      engine.Reset(*second);
    else
      engine.InstallLora(*second, nullptr);
    bool committed = true;
    try {
      engine.CommitVerify(*second, 1, {});
    } catch (const std::runtime_error&) {
      committed = false;
    }
    Check(!committed, reset ? "verification committed after Reset"
                            : "adapted verification committed as stock");
  }
  engine.InstallLora(*second, active);
  auto modified = std::make_shared<ext::TextLoraSelection>(*active);
  modified->front().multipliers.front() *= 2;
  engine.InstallLora(*slot, modified);
  Check(!slot->SameSelection(*second),
        "different effective coefficients share a batch");

  // Inject an independently updated and normalized embedding as an image
  // row. The remainder of the real traversal must reproduce the text row.
  const auto& tensor = *target.FindTensor("token_embd.weight");
  const auto bytes = tensor.size_bytes / tensor.dimensions[1];
  const auto* raw =
      static_cast<const std::byte*>(tensor.data) + prompt[1] * bytes;
  DeviceBuffer<std::byte> packed{std::span(raw, bytes)};
  DeviceBuffer<int> zero{std::vector<int>{0}};
  DeviceBuffer<float> input(kHidden);
  models::inkling2::hip::EmbedRows(nullptr, static_cast<int>(tensor.type),
                                   packed.data(), kHidden, zero.data(), 1,
                                   input.data(), kHidden);
  const auto delta = Reference(kEmbed, {}, {&embed, 1}, {&prompt[1], 1}, false);
  auto host = input.CopyToHost();
  for (unsigned i = 0; i < kHidden; ++i)
    host[i] += static_cast<float>(delta[i]);
  input.CopyFrom(host);
  auto* norm = static_cast<const float*>(
      target.FindTensor("token_embd_norm.weight")->data);
  DeviceBuffer<float> weight{std::span(norm, kHidden)};
  models::inkling2::hip::RmsNorm(nullptr, input.data(), kHidden, weight.data(),
                                 input.data(), kHidden, kHidden, 1,
                                 engine.config().rms_eps);
  HIP_CHECK(hipStreamSynchronize(nullptr));
  const InputRows normalized{1, 1, input.data()};
  Check(forward(embedding, prompt) ==
            forward(embedding, prompt, {&normalized, 1}),
        "embedding must be updated before RMSNorm");
  std::vector<float> projected(kHidden);
  for (unsigned i = 0; i < kHidden; ++i)
    projected[i] = float(i % 17) / 17;
  DeviceBuffer<float> device(projected);
  const InputRows row{1, 1, device.data()};
  auto other = prompt;
  other[1] = 198765;
  const auto mixed = forward(embedding, prompt, {&row, 1});
  Check(mixed == forward(embedding, other, {&row, 1}) &&
            mixed != forward(nullptr, prompt, {&row, 1}),
        "projected row must replace the adapted lookup, while text remains "
        "adapted");
  std::cout << "slot reuse, cancellation after " << polls
            << " polls and image replacement passed\n";
}
// The fast routed-expert prefill keeps unweighted F16 pair rows, and from 512
// rows it uses 256-token tiles. Prefill stays bit-identical for any split
// across that boundary, with or without a selection.
void PrefillSplits(const std::shared_ptr<const core::GgufReader>& reader,
                   const std::filesystem::path& a,
                   const std::filesystem::path& b) {
  std::string why;
  auto engine = Engine::Create(reader, 1024, &why);
  Check(bool(engine), why);
  const std::array files{Open(*engine, a, 1.0F), Open(*engine, b, -0.5F)};
  const auto active = Select(files);
  std::vector<int> prompt(520);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<int>(100 + (i * 7919) % 150000);
  auto slot = engine->NewSession();
  auto run = [&](const Selection& sel, std::size_t first) {
    engine->Reset(*slot);
    engine->InstallLora(*slot, sel);
    const std::span<const int> ids(prompt);
    engine->Forward(*slot, ids.first(first));
    if (first < ids.size())
      engine->Forward(*slot, ids.subspan(first));
    return slot->logits();
  };
  for (const Selection& sel : {Selection{}, active}) {
    const auto whole = run(sel, prompt.size());
    for (const std::size_t first : {511U, 512U})
      Check(run(sel, first) == whole,
            std::string(sel ? "adapted" : "stock") + " prefill split at " +
                std::to_string(first) + " changed the logits");
  }
  Check(run(active, prompt.size()) != run(nullptr, prompt.size()),
        "the selection did not change 520-token prefill");
  std::cout << "520-token prefill identical across 511/512 splits\n";
}
// An in-pass checkpoint captures the routed-expert tail history from the
// adapted F16 pair rows and their routing weights. With an expert-only
// adapter, restoring an interior checkpoint equals stopping prefill there.
void InteriorCheckpoint(const std::shared_ptr<const core::GgufReader>& reader,
                        const std::filesystem::path& experts) {
  using namespace models::inkling2;
  std::string why;
  std::shared_ptr<Engine> shared = Engine::Create(reader, 1024, &why);
  Check(bool(shared), why);
  Inkling2CacheAdapter adapter(shared, cache::Identity{'l'}, false,
                               shared->ubatch());
  auto& engine = *adapter.engine_for_test();
  const auto file = Open(engine, experts, 1.0F);
  const auto active = Select({&file, 1});
  std::vector<int> ids(624);
  for (std::size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<int>(100 + (i * 6007) % 150000);
  const std::span<const int> all(ids), prompt = all.first(600),
                                       cont = all.subspan(600);
  constexpr std::size_t kBoundary = 300;
  Check(engine.CanCaptureInPass(0, prompt.size(), kBoundary),
        "interior boundary not capturable");
  struct : cache::MutationGuard {
    void BeforeOverwrite(cache::ComponentId, cache::Rows,
                         cache::Rows) override {}
    void BeforeRelease(cache::ComponentId, cache::Rows,
                       cache::Rows) noexcept override {}
  } guard;
  struct Null final : cache::Stream {
    cache::TransferResult Synchronize() noexcept override {
      return cache::TransferResult::kSucceeded;
    }
  } stream;
  auto done = [](cache::Completion c, const char* what) {
    Check(c.Wait() == cache::TransferResult::kSucceeded, what);
  };
  // The boundary logits, then every continuation row: a wrong restored
  // convolution history changes the first rows after the boundary.
  const auto vocab = engine.config().n_vocab_text;
  auto continue_from = [&](Session& session) {
    auto logits = session.logits();
    engine.Forward(session, cont,
                   [&](std::size_t, std::size_t count, const float* rows) {
                     logits.insert(logits.end(), rows, rows + count * vocab);
                   });
    Check(logits.size() == (1 + cont.size()) * vocab, "missing logit rows");
    return logits;
  };
  // Byte equality: -0 and +0 differ.
  auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  // The fresh reference: prefill stopped at the boundary, then the rest.
  auto reference = [&](const Selection& sel) {
    auto slot = adapter.CreateSlot(guard);
    auto& session = adapter.GetSession(*slot);
    engine.InstallLora(session, sel);
    engine.Forward(session, prompt.first(kBoundary));
    return continue_from(session);
  };
  const auto want = reference(active);
  Check(!same(want, reference(nullptr)), "the expert adapter changed nothing");
  auto source = adapter.CreateSlot(guard);
  engine.InstallLora(adapter.GetSession(*source), active);
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> data;
  const auto components = adapter.Components();
  const std::array<std::size_t, 1> bounds{kBoundary};
  const std::array<Block, 1> blocks{Block::kIdle};
  adapter.PrefillThrough(*source, prompt, bounds, blocks, [&](std::size_t) {
    positions = adapter.Positions(*source);
    for (std::size_t i = 0; i < components.size(); ++i) {
      const auto& d = components[i];
      auto& bytes = data.emplace_back();
      if (d.kind == cache::ComponentKind::kPrivateState) {
        bytes.resize(d.state_bytes);
        for (std::size_t off = 0; off < bytes.size(); off += 4096)
          done(adapter.CapturePrivatePiece(
                   *source, d.id, off,
                   std::span(bytes).subspan(
                       off, std::min<std::size_t>(4096, bytes.size() - off)),
                   stream),
               "private capture");
        continue;
      }
      const auto [lo, hi] =
          StateLayout::RestoreRange(d, positions[i].valid_rows);
      bytes.resize((hi - lo) * d.row_bytes);
      for (cache::Rows r = lo; r < hi; r += 256) {
        const auto e = std::min<cache::Rows>(r + 256, hi);
        done(
            adapter.CopyRowsOut(*source, d.id, r, e,
                                std::span(bytes).subspan((r - lo) * d.row_bytes,
                                                         (e - r) * d.row_bytes),
                                stream),
            "rows capture");
      }
    }
  });
  Check(positions.size() == components.size(), "checkpoint not delivered");
  auto restored = adapter.CreateSlot(guard);
  auto& session = adapter.GetSession(*restored);
  engine.InstallLora(session, active);
  adapter.BeginRestore(*restored, positions);
  for (std::size_t i = 0; i < components.size(); ++i) {
    const auto& d = components[i];
    if (d.kind == cache::ComponentKind::kPrivateState) {
      for (std::size_t off = 0; off < data[i].size(); off += 4096)
        done(adapter.LoadPrivatePiece(
                 *restored, d.id, off,
                 std::span<const std::byte>(data[i]).subspan(
                     off, std::min<std::size_t>(4096, data[i].size() - off)),
                 stream),
             "private load");
      continue;
    }
    const auto [lo, hi] = StateLayout::RestoreRange(d, positions[i].valid_rows);
    for (cache::Rows r = lo; r < hi; r += 256) {
      const auto e = std::min<cache::Rows>(r + 256, hi);
      done(
          adapter.CopyRowsIn(*restored, d.id, r, e,
                             std::span<const std::byte>(data[i]).subspan(
                                 (r - lo) * d.row_bytes, (e - r) * d.row_bytes),
                             stream),
          "rows load");
    }
  }
  Check(adapter.Validate(*restored, positions), "restore refused");
  Check(same(continue_from(session), want),
        "restored interior checkpoint differs from prefill");
  std::cout << "adapted interior checkpoint at " << kBoundary
            << " of 600 equals stopped prefill\n";
}

void RunnerBatches(const std::shared_ptr<const core::GgufReader>& reader,
                   const std::filesystem::path& fixture, const char* draft) {
  ext::TextRunnerOptions options;
  options.reader = reader;
  options.max_context = 32;
  options.session_count = 8;
  if (draft) {
    options.speculative.backend = ext::TextSpeculativeBackend::kDFlash;
    options.speculative.draft_model_path = draft;
  }
  std::string error;
  const auto runner =
      models::inkling2::CreateInkling2TextRunner(options, &error);
  Check(bool(runner), error);
  constexpr std::size_t cap = SIZE_MAX / 4;
  cache::ResourceLedger ledger({cap, cap, cap, cap});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& adapter = *resources->adapter;
  struct Guard final : cache::MutationGuard {
    void BeforeOverwrite(cache::ComponentId, cache::Rows,
                         cache::Rows) override {}
    void BeforeRelease(cache::ComponentId, cache::Rows,
                       cache::Rows) noexcept override {}
  } guard;
  std::vector<std::unique_ptr<cache::Slot>> slots;
  std::vector<std::unique_ptr<ext::TextRunnerState>> states;
  std::array<sampling::SamplerState, 8> samplers;
  std::vector<ext::TextRunnerDecode> lanes;
  for (auto& sampler : samplers) {
    slots.push_back(adapter.CreateSlot(guard));
    states.push_back(runner->BindComponentState(adapter, *slots.back()));
    runner->Prefill(*states.back(),
                    std::array<ext::TextRunnerToken, 2>{172, 47}, 0, 2);
    lanes.push_back({*states.back(), 1, sampler});
  }
  auto batch = [&](std::size_t width) {
    auto steps = runner->DecodeBatch(std::span(lanes).first(width));
    for (const auto& step : steps)
      if (step.failure)
        std::rethrow_exception(step.failure);
    return steps;
  };
  auto* capability = runner->TextLora();
  batch(2);
  batch(8);
  auto registration = capability->Register(fixture.string());
  batch(2);
  batch(8);
  ext::TextLoraTerm term{registration.handle, 1.0F, {}};
  for (auto rank : registration.ranks)
    term.multipliers.push_back(registration.alpha / rank);
  auto selection =
      std::make_shared<const ext::TextLoraSelection>(1, std::move(term));
  for (int i : {1, 2}) {
    capability->Install(*states[i], selection);
    Check(runner->CheckpointPosition(*states[i]) == 0,
          "changed selection retained continuation");
    runner->Prefill(*states[i], std::array<ext::TextRunnerToken, 2>{172, 47}, 0,
                    2);
  }
  capability->Install(
      *states[1], std::make_shared<const ext::TextLoraSelection>(*selection));
  Check(runner->CheckpointPosition(*states[1]) == 2,
        "equivalent selection lost continuation");
  // States 1 and 2 have identical adapted prefixes; 5 and 7 are stock peers.
  std::array<std::exception_ptr, 2> failures;
  const ext::TextRunnerAdvance mixed[] = {{*states[1], 23, &failures[0]},
                                          {*states[5], 71, &failures[1]}};
  runner->AdvanceBatch(mixed);
  for (const auto& failure : failures)
    if (failure)
      std::rethrow_exception(failure);
  runner->Advance(*states[2], 23);
  runner->Advance(*states[7], 71);
  auto& cache = static_cast<models::inkling2::Inkling2CacheAdapter&>(adapter);
  for (const auto& [lane, ref] : {std::pair{1, 2}, std::pair{5, 7}}) {
    Check(runner->CheckpointPosition(*states[lane]) ==
                  runner->CheckpointPosition(*states[ref]) &&
              cache.GetSession(*slots[lane]).logits() ==
                  cache.GetSession(*slots[ref]).logits(),
          "mixed advance differs from serial");
  }

  lanes[0].max_tokens = 0;
  auto steps = batch(3);
  Check(steps[0].selections.empty() && steps[1].selections.size() == 1 &&
            steps[2].selections.size() == 1,
        "zero-budget first lane influenced participating lanes");
  struct Foreign final : ext::TextRunnerState {
    void Invalidate() noexcept override {}
  } foreign;
  lanes[0] = {foreign, 1, samplers[0]};
  steps = runner->DecodeBatch(std::span(lanes).first(3));
  Check(bool(steps[0].failure) && !steps[1].failure && !steps[2].failure,
        "foreign first lane interrupted valid lanes");
  // Fill the first stock lane's context so selecting its next token stops.
  states[0]->Invalidate();
  runner->SetPromptContext(*states[0], nullptr);
  runner->ReconcileComponentState(*states[0], 0);
  std::vector<ext::TextRunnerToken> full(options.max_context, 172);
  runner->Prefill(*states[0], full, 0, full.size());
  lanes[0] = {*states[0], 2, samplers[0]};
  steps = batch(3);
  Check(steps[0].stop && !steps[1].selections.empty() &&
            !steps[2].selections.empty(),
        "stopped first lane interrupted adapted requests");
  // A nonfinite adapted step invalidates only its lane in the serial fallback.
  const auto stock_pos = runner->CheckpointPosition(*states[5]);
  auto& adapted = cache.GetSession(*slots[1]);
  auto& check_logits =
      models::inkling2::LoraTestAccess::Plan(adapted).check_logits;
  check_logits = test::PoisonLogit<0>;
  runner->AdvanceBatch(mixed);
  check_logits = hip::CheckLoraLogits;
  Check(failures[0] && !failures[1] &&
            runner->CheckpointPosition(*states[1]) == 0 &&
            runner->CheckpointPosition(*states[5]) == stock_pos + 1,
        "failed mixed advance corrupted a peer or retained the failed lane");

  const auto counting = runner->Tokenize("1, 2, 3, 4, 5, 6, 7, 8,");
  for (std::size_t budget : {1U, 5U}) {
    if (budget > 1 && !draft)
      continue;
    for (int bad : {0, 1}) {
      for (int i : {1, 2, 6}) {
        states[i]->Invalidate();
        runner->SetPromptContext(*states[i], nullptr);
        capability->Install(*states[i], selection);
        runner->Prefill(*states[i], counting, 0, counting.size());
        samplers[i] = sampling::SamplerState{};
      }
      auto& ss = static_cast<models::inkling2::Inkling2CacheAdapter&>(adapter)
                     .GetSession(*slots[1]);
      auto& check = models::inkling2::LoraTestAccess::Plan(ss).check_logits;
      check = bad ? test::PoisonLastLogit : test::PoisonLogit<0>;
      const ext::TextRunnerDecode peers[] = {{*states[1], budget, samplers[1]},
                                             {*states[2], budget, samplers[2]}};
      const auto result = runner->DecodeBatch(peers);
      check = hip::CheckLoraLogits;
      const int good = 1 - bad;
      Check(result[bad].failure && !result[good].failure &&
                !result[good].selections.empty() &&
                runner->CheckpointPosition(*states[1 + bad]) == 0,
            "nonfinite batch failed the wrong request");
      Check(budget == 1 || result[good].draft_tokens > 0,
            "DFlash2 failure test did not verify a proposal");
      for (const auto& got : result[good].selections) {
        const auto ref = runner->DecodeStep(*states[6], 1, samplers[6]);
        Check(ref.selections.size() == 1 &&
                  ref.selections.front().token == got.token,
              "nonfinite peer changed emitted token");
      }
      Check(runner->DecodeStep(*states[1 + good], 1, samplers[1 + good])
                    .selections.front()
                    .token == runner->DecodeStep(*states[6], 1, samplers[6])
                                  .selections.front()
                                  .token,
            "nonfinite peer changed next token");
      std::cout << "isolated bad lane " << bad << " draft rows "
                << result[good].draft_tokens << '\n';
    }
  }
  states[6].reset();
  // Release the leases while their slots still retain the adapted identity.
  for (int i : {1, 2})
    states[i].reset();
  lanes[0] = lanes[3];
  lanes[1] = lanes[5];
  const auto reference = runner->DecodeStep(*states[4], 1, samplers[4]);
  Check(batch(2)[0].selections.front().token ==
            reference.selections.front().token,
        "stock batch after active execution");
}
}  // namespace
int main(int argc, char** argv) try {
  const std::string model_path =
      argc > 1 ? std::string(argv[1])
               : gufo::testing::ModelPath(
                     "inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
                     "GUFO_INKLING2_MODEL")
                     .string();
  if (model_path.empty()) {
    std::cerr << "Set GUFO_MODELS_DIR or GUFO_INKLING2_MODEL to run the "
                 "external-weight LoRA oracle.\n";
    return 77;
  }
  const char* model = model_path.c_str();
  TemporaryDirectory temporary("gufo-inkling2-text-lora");
  const auto dir = argc > 2 ? std::filesystem::path(argv[2]) : temporary.path();
  std::filesystem::create_directories(dir);
  const auto a = dir / "fixture49.gguf", b = dir / "fixture-mixed.gguf",
             e = dir / "embedding.gguf", x = dir / "experts.gguf";
  Write(a, false);
  Write(b, true);
  Write(e, false, true);
  Write(x, false, false, true);
  if (std::string_view(model) == "--write-only")
    return 0;
  std::string why;
  core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::shared_ptr<const core::GgufReader> target =
      core::GgufReader::OpenFile(model, &why, open);
  Check(bool(target), why);
  const auto bad = dir / "unsupported-width.gguf";
  auto meta = test_fixture::TextLoraMetadata("test");
  meta.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  const test_fixture::FactorFixture factors[] = {{"a.weight.lora_a", {4, 1}},
                                                 {"a.weight.lora_b", {1, 3}},
                                                 {"b.weight.lora_a", {4, 1}},
                                                 {"b.weight.lora_b", {1, 4}}};
  test_fixture::WriteTextLora(bad, std::move(meta), factors, 31);
  std::array<lora::TextSite, 2> bad_sites{
      {{"a.weight", 0, lora::TextLayout::Dense, 4, 3},
       {"b.weight", 1, lora::TextLayout::Dense, 4, 4}}};
  for (const auto width : {5ULL, 1ULL << 32}) {
    bad_sites[0].inputs = width;
    try {
      (void)hip::RegisterDeviceLora(hip::DeviceLoraModel{}, bad.string(),
                                    "test", bad_sites);
      throw std::runtime_error("unsupported factor shape accepted");
    } catch (const std::invalid_argument& e) {
      Check(std::string_view(e.what()).find("factor dimensions") !=
                std::string_view::npos,
            e.what());
    }
  }
  auto engine = Engine::Create(target, 512, &why);
  Check(bool(engine), why);
  const auto undeclared = dir / "attn-k.gguf";
  const test_fixture::FactorFixture key_factors[] = {
      {"blk.0.attn_k.weight.lora_a", {4, 1}},
      {"blk.0.attn_k.weight.lora_b", {1, 4}}};
  test_fixture::WriteTextLora(
      undeclared, test_fixture::TextLoraMetadata("inkling2_loop"), key_factors);
  try {
    (void)engine->RegisterLora(undeclared.string());
    throw std::runtime_error("registered an undeclared attention input");
  } catch (const std::invalid_argument& error) {
    Check(
        std::string_view(error.what())
            .ends_with(
                "blk.0.attn_k.weight has no declared site (this model accepts "
                "factors only for attn_output, ffn_down_exps and token_embd)"),
        error.what());
  }
  std::array files{Open(*engine, a, 1.0F), Open(*engine, b, -0.5F)};
  auto embed = Open(*engine, e, 2);
  Oracle(*engine, files);
  InactiveSlot(*engine, files);
  if (argc > 3)
    Check(engine->AttachDrafter(argv[3], &why), why);
  Sessions(*engine, Select(files), embed, *target);
  engine.reset();
  PrefillSplits(target, a, b);
  InteriorCheckpoint(target, x);
  RunnerBatches(target, a, argc > 3 ? argv[3] : nullptr);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
