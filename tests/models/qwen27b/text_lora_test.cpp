// External-weight test. An optional second argument keeps the two generated
// adapters for repeating the same traffic through the CLI or HTTP.
#include "src/serving/text/text_lora.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "gufo/ext/speculative_verifier.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/runner.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/hip_device_buffer.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/model_path.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::hip {
class QwenGpuExecutorTestAccess {
public:
  static DeviceLoraPlan& Plan(const QwenGpuExecutor& e) { return *e.lora_; }
  static const QwenGpuArena& Arena(const QwenGpuExecutor& e) {
    return e.arena_;
  }
};
}  // namespace gufo::hip

namespace {
using namespace gufo;
using Executor = hip::QwenGpuExecutor;
using Access = hip::QwenGpuExecutorTestAccess;
using Model = std::shared_ptr<const hip::QwenGpuModel>;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;
using Token = tokenization::TokenId;
using test::DeviceBuffer;
using test_fixture::FactorFixture;

using namespace test::dense_lora;

// Every declared site; each layer's mixer output comes first.
std::vector<Site> Sites(const Model& model) {
  std::vector<Site> sites;
  const auto& c = model->GetConfig();
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    bool recurrent = !model->GetWeights().layers[i].is_full_attention;
    const auto prefix = "blk." + std::to_string(i) + ".";
    sites.push_back(
        {prefix + (recurrent ? "ssm_out.weight" : "attn_output.weight"), i,
         static_cast<std::uint32_t>(recurrent ? c.ssm_inner_size
                                              : c.AttentionSize()),
         c.hidden_size, recurrent, false,
         hip::LoraSite(i, hip::kLoraMixerOut)});
    sites.push_back({prefix + "ffn_down.weight", i, c.intermediate_size,
                     c.hidden_size, false, true,
                     hip::LoraSite(i, hip::kLoraFfnDown)});
    const auto input = [&](const char* name, hip::LoraSlot slot,
                           std::uint32_t outputs) {
      sites.push_back({prefix + name, i, c.hidden_size, outputs, false, false,
                       hip::LoraSite(i, slot)});
    };
    input("ffn_gate.weight", hip::kLoraFfnGate, c.intermediate_size);
    input("ffn_up.weight", hip::kLoraFfnUp, c.intermediate_size);
    if (recurrent) {
      input("attn_qkv.weight", hip::kLoraSsmQkv, c.SsmQkvSize());
      input("attn_gate.weight", hip::kLoraSsmGate, c.ssm_inner_size);
      input("ssm_alpha.weight", hip::kLoraSsmAlpha, c.ssm_time_step_rank);
      input("ssm_beta.weight", hip::kLoraSsmBeta, c.ssm_time_step_rank);
    } else {
      const auto kv = c.num_key_value_heads * c.head_dim;
      input("attn_q.weight", hip::kLoraAttnQ, 2 * c.AttentionSize());
      input("attn_k.weight", hip::kLoraAttnK, kv);
      input("attn_v.weight", hip::kLoraAttnV, kv);
    }
  }
  return sites;
}

Adapter Fixture(const Model& model, std::span<const Site> sites,
                const std::filesystem::path& path, unsigned seed, float scale,
                unsigned rank = 0) {
  WriteDenseFixture(
      model->Reader().GetMetadataString("general.architecture").value(), sites,
      path, seed, rank);
  std::string error;
  auto reader = core::GgufReader::OpenFile(path.string(), &error);
  Require(bool(reader), error);
  return {std::move(reader), hip::RegisterQwenLora(*model, path.string()),
          scale};
}
// An ablation steering vector of seeded powers of two on every layer, which
// steers both of a layer's residual writes.
Adapter Steering(const Model& model, const std::filesystem::path& path) {
  const auto& c = model->GetConfig();
  test_fixture::GgufBuilder metadata;
  metadata.AddMetadataString("general.architecture", "controlvector");
  std::vector<FactorFixture> directions;
  for (std::uint32_t i = 0; i < c.num_layers; ++i)
    directions.push_back({"direction." + std::to_string(i), {c.hidden_size}});
  test_fixture::WriteTextLora(path, std::move(metadata), directions, 59);
  return {nullptr,
          hip::RegisterQwenSteering(*model, path.string(),
                                    ext::TextAdapterKind::kSteeringAblation),
          1};
}
// `selection` with the steering term appended.
Selection Steered(const Selection& selection, const Adapter& steering) {
  auto terms = selection ? std::make_shared<ext::TextLoraSelection>(*selection)
                         : std::make_shared<ext::TextLoraSelection>();
  terms->push_back(Select(std::span(&steering, 1))->front());
  return terms;
}
// The host constructs a whole registry before publishing it. A failed final
// file must release both the device allocation and the runner's resident claim.
void CheckRegistration(const Model& model, const std::filesystem::path& path,
                       std::size_t bytes) {
  auto runner = models::qwen::CreateQwenTextRunner(
      model, 64, nullptr, {}, speculative::DFlashDraftPolicy::kFixed, {}, {});
  const auto resident = [&] {
    return runner->ResourceClaim().resident_weights_bytes.value();
  };
  // Exactly three widest replay rings fit before the factor upload. Holding
  // capacity fixed avoids depending on the machine's current free memory.
  const auto& config = model->GetConfig();
  auto ordinary = runner->ResourceClaim();
  const auto wide =
      hip::QwenGpuArena::SsmReplayLogBytes(config,
                                           Executor::kMaxWideVerificationRows) -
      hip::QwenGpuArena::SsmReplayLogBytes(config, hip::kSsmReplayCapacity);
  ordinary.state_capacity_bytes =
      3 * (*ordinary.per_request_state_bytes +
           *ordinary.temporary_scratch_bytes + wide);
  Require(models::qwen::FitVerifierRows(config, 3, ordinary) == 64,
          "stock fit at boundary");
  *ordinary.state_capacity_bytes -= bytes;
  Require(models::qwen::FitVerifierRows(config, 3, ordinary) == 32 &&
              models::qwen::FitVerifierRows(config, 1, ordinary) == 64,
          "resident factors must narrow the three-session verifier");
  // A slot can acquire a high-rank adapter after creation. Its fixed
  // reservation must already fit, even with no adapter or only rank one.
  const auto state = hip::QwenGpuArena::DeclareState(
      config, 64, hip::QwenExecutionPolicy::Production());
  const auto fixed = state.Bytes(mem::StateBytes::kSize) -
                     state.ContextBytes(mem::StateBytes::kSize);
  Require(fixed == 64 * hip::kLowRankMaxRank * sizeof(float),
          "missing fixed rank vectors");
  // 27B at 64 rows, excluding LoRA, executor sampling and verification.
  constexpr std::size_t kArenaScratchBeforeLora = 213455104;
  const auto arena = hip::QwenGpuArena::EstimateMemoryUsage(config, 64);
  Require(arena.temporary_scratch_bytes == kArenaScratchBeforeLora + fixed,
          "arena must charge split scratch exactly once");
  const auto capacity = *ordinary.per_request_state_bytes +
                        *ordinary.temporary_scratch_bytes - fixed;
  const auto check_fit = [&] {
    auto claim = runner->ResourceClaim();
    claim.state_capacity_bytes = capacity;
    auto omitted = claim;
    *omitted.temporary_scratch_bytes -= fixed;
    Require(models::qwen::FitVerifierRows(config, 1, omitted) ==
                    hip::kSsmReplayCapacity &&
                !models::qwen::FitVerifierRows(config, 1, claim),
            "a slot must account for split scratch before admission");
    *claim.state_capacity_bytes += fixed;
    Require(models::qwen::FitVerifierRows(config, 1, claim) ==
                hip::kSsmReplayCapacity,
            "one slot with split scratch should fit exactly");
  };
  check_fit();
  {
    const auto low = path.parent_path() / "rank-one.gguf";
    const auto sites = Sites(model);
    WriteDenseFixture(
        model->Reader().GetMetadataString("general.architecture").value(),
        std::span(sites).first(1), low, 3, 1);
    const auto control = runner->TextLora()->Register(low.string());
    Require(control.ranks.size() == 1 && control.ranks.front() == 1,
            "expected rank-one control");
    check_fit();
  }
  std::cout << "fixed LoRA scratch " << fixed
            << " bytes required for stock and rank-one slots\n";
  auto baseline = resident();
  ext::TextLoraOptions options{{{path.string(), 1}}, true};
  {
    server::TextLoraRegistry registry(*runner, options);
    check_fit();
    Require(!registry.Admit({})->terms && resident() == baseline + bytes,
            "zero defaults must retain exactly the widened factors");
  }
  Require(resident() == baseline, "destroyed registry still charged");
  options.files.push_back({path.string() + ".missing", 1});
  try {
    server::TextLoraRegistry invalid(*runner, options);
    throw std::runtime_error("registered missing final adapter");
  } catch (const std::invalid_argument& e) {
    Require(std::string_view(e.what()).find(options.files.back().path) !=
                std::string_view::npos,
            e.what());
  }
  Require(resident() == baseline, "partial registration still charged");
}

// A model loaded at the address of an unloaded one refuses the factors
// registered on its predecessor.
void CheckReloadIdentity(const std::filesystem::path& dir) {
  const auto path = dir / "reload.gguf";
  auto metadata = test_fixture::TextLoraMetadata("test");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  const FactorFixture factors[] = {{"a.weight.lora_a", {4, 1}},
                                   {"a.weight.lora_b", {1, 4}}};
  test_fixture::WriteTextLora(path, std::move(metadata), factors, 31);
  const lora::TextSite sites[] = {
      {"a.weight", 0, lora::TextLayout::Dense, 4, 4}};
  std::optional<hip::DeviceLoraModel> model(std::in_place);
  const auto registration =
      hip::RegisterDeviceLora(*model, path.string(), "test", sites);
  const void* address = &*model;
  model.emplace();
  Require(&*model == address, "reload moved the model identity");
  const auto selection = std::make_shared<const ext::TextLoraSelection>(
      1, ext::TextLoraTerm{registration.handle, 1, {1}});
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  try {
    (void)hip::DeviceLoraPlan::Install(plan, retired, *model, 1, selection, {});
    throw std::runtime_error(
        "reloaded model accepted its predecessor's factors");
  } catch (const std::invalid_argument&) {
  }
  std::cout << "reload at the same address refused the old registration\n";
}

// Registrations on one runner run one at a time, and each counts once.
void CheckSerializedRegistrations() {
  hip::ResidentLoraFactors factors;
  std::atomic<int> registering{0}, overlaps{0};
  std::mutex kept_mutex;
  std::vector<ext::TextLoraRegistration> kept;
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i)
    threads.emplace_back([&] {
      auto registration = factors.Track([&] {
        overlaps += registering++ != 0;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        --registering;
        auto adapter = std::make_shared<hip::DeviceLoraAdapter>();
        adapter->bytes = 3;
        ext::TextLoraRegistration registration;
        registration.handle = std::move(adapter);
        return registration;
      });
      const std::lock_guard lock(kept_mutex);
      kept.push_back(std::move(registration));
    });
  for (auto& thread : threads)
    thread.join();
  Require(overlaps == 0 && factors.Bytes() == 12,
          "registrations on one runner overlapped");
  std::cout << "four concurrent registrations ran one at a time\n";
}

struct Guard final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

// A new wrapper of a slot that an unfinished prefill populated through an
// earlier wrapper must still reset the slot when the selection changes.
void CheckRebindAfterPartialPrefill(const Model& model, Selection selection) {
  auto runner = models::qwen::CreateQwenTextRunner(
      model, 128, nullptr, {}, speculative::DFlashDraftPolicy::kFixed, {}, {});
  constexpr std::size_t cap = SIZE_MAX / 4;
  cache::ResourceLedger ledger({cap, cap, cap, cap});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& adapter =
      static_cast<models::qwen::ContinuationAdapter&>(*resources->adapter);
  Guard guard;
  auto* capability = runner->TextLora();
  const auto prompt =
      model->GetTokenizer().Encode("List the colors in a rainbow.");
  auto used = adapter.CreateSlot(guard), fresh = adapter.CreateSlot(guard);
  {
    auto state = runner->BindComponentState(adapter, *used);
    capability->Install(*state, selection);
    Require(!runner->Prefill(*state, prompt, 0, prompt.size() - 1).decode_ready,
            "partial prefill computed a frontier");
  }
  auto rebound = runner->BindComponentState(adapter, *used);
  auto reference = runner->BindComponentState(adapter, *fresh);
  capability->Install(*rebound, nullptr);
  for (auto* state : {rebound.get(), reference.get()})
    Require(runner->Prefill(*state, prompt, 0, prompt.size()).decode_ready,
            "stock prefill did not reach the frontier");
  Require(BitEqual(adapter.GetExecutor(*used).CopyLastLogits(),
                   adapter.GetExecutor(*fresh).CopyLastLogits()),
          "rebound slot kept partial adapted prefill state");
  std::cout << "rebound partially prefilled slot reset on a selection change; "
               "stock replay byte-equal to a fresh slot\n";
}

// A switch the slot refused to reset, here inside a checkpoint consumer, has
// already installed its plan. Retrying it, even through a new binding, must
// still reset the slot.
void CheckRefusedSwitch(const Model& model, Selection selection) {
  auto runner = models::qwen::CreateQwenTextRunner(
      model, 128, nullptr, {}, speculative::DFlashDraftPolicy::kFixed, {}, {});
  constexpr std::size_t cap = SIZE_MAX / 4;
  cache::ResourceLedger ledger({cap, cap, cap, cap});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& adapter =
      static_cast<models::qwen::ContinuationAdapter&>(*resources->adapter);
  Guard guard;
  auto* capability = runner->TextLora();
  const auto prompt =
      model->GetTokenizer().Encode("List the colors in a rainbow.");
  auto used = adapter.CreateSlot(guard), fresh = adapter.CreateSlot(guard);
  auto state = runner->BindComponentState(adapter, *used);
  auto reference = runner->BindComponentState(adapter, *fresh);
  capability->Install(*state, selection);
  Require(runner->Prefill(*state, prompt, 0, prompt.size()).decode_ready,
          "adapted prefill did not reach the frontier");
  bool refused = false;
  adapter.CaptureAtBoundary(*used, [&] {
    try {
      capability->Install(*state, nullptr);
    } catch (const std::runtime_error&) {
      refused = true;
    }
  });
  Require(refused, "busy slot accepted a selection change");
  state.reset();
  state = runner->BindComponentState(adapter, *used);
  capability->Install(*state, nullptr);
  for (auto* st : {state.get(), reference.get()})
    Require(runner->Prefill(*st, prompt, 0, prompt.size()).decode_ready,
            "stock prefill did not reach the frontier");
  Require(BitEqual(adapter.GetExecutor(*used).CopyLastLogits(),
                   adapter.GetExecutor(*fresh).CopyLastLogits()),
          "retried switch kept the refused selection's rows");
  std::cout << "refused selection switch reset on a rebound retry; stock "
               "replay byte-equal to a fresh slot\n";
}

void CheckDFlashRetry(const Model& model, Selection selection,
                      const char* draft_path) {
  std::string error;
  auto reader = core::GgufReader::OpenFile(draft_path, &error);
  Require(bool(reader), error);
  auto draft =
      hip::QwenDFlashGpuModel::Create(std::move(reader), model, &error);
  Require(bool(draft), error);
  speculative::SpeculativeOptions options;
  options.use_batched_verification = true;
  options.retain_frontier_logits = true;
  auto runner = models::qwen::CreateQwenTextRunner(
      model, 128, draft, options, speculative::DFlashDraftPolicy::kFixed, {},
      {});
  constexpr std::size_t cap = SIZE_MAX / 4;
  cache::ResourceLedger ledger({cap, cap, cap, cap});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& adapter = *resources->adapter;
  Guard guard;
  auto* capability = runner->TextLora();
  auto prompt = model->GetTokenizer().Encode("List the colors in a rainbow.");
  for (int order : {0, 1}) {
    std::vector<std::unique_ptr<cache::Slot>> slots;
    std::vector<std::unique_ptr<ext::TextRunnerState>> states;
    std::vector<sampling::SamplerState> samplers;
    for (int i = 0; i < 4; ++i) {
      slots.push_back(adapter.CreateSlot(guard));
      states.push_back(runner->BindComponentState(adapter, *slots.back()));
      auto& st = *states.back();
      const bool active = i % 2 == order;
      if (active)
        capability->Install(st, selection);
      runner->Prefill(st, prompt, 0, prompt.size());
      if (active) {
        capability->Install(
            st, std::make_shared<const ext::TextLoraSelection>(*selection));
        Require(runner->CheckpointPosition(st) == prompt.size(),
                "equivalent selection lost its frontier");
      }
      sampling::SamplingConfig config;
      config.temperature = 0.7F;
      config.seed = 41 + i % 2;
      samplers.emplace_back(config);
    }
    const ext::TextRunnerDecode batch[] = {{*states[0], 3, samplers[0]},
                                           {*states[1], 3, samplers[1]}};
    try {
      (void)runner->DecodeBatch(batch);
      throw std::runtime_error("mixed DFlash batch accepted");
    } catch (const std::invalid_argument&) {
    }
    for (int i : {0, 1}) {
      const auto got = runner->DecodeStep(*states[i], 3, samplers[i]);
      const auto ref = runner->DecodeStep(*states[i + 2], 3, samplers[i + 2]);
      Require(!got.failure && !ref.failure && !got.selections.empty() &&
                  std::ranges::equal(got.selections, ref.selections, {},
                                     &ext::TextDecodeSelection::token,
                                     &ext::TextDecodeSelection::token) &&
                  samplers[i].rng_state() == samplers[i + 2].rng_state(),
              "mixed rejection changed sampled retry");
    }
    capability->Install(*states[order], nullptr);
    Require(runner->CheckpointPosition(*states[order]) == 0,
            "changed selection retained stale frontier");
    // Both lanes verify two target rows. Corrupt only one target result.
    for (int i : {0, 1, 2}) {
      states[i]->Invalidate();
      capability->Install(*states[i], selection);
      runner->Prefill(*states[i], prompt, 0, prompt.size());
      samplers[i] = sampling::SamplerState{};
    }
    auto& first =
        static_cast<models::qwen::ContinuationAdapter&>(adapter).GetExecutor(
            *slots[0]);
    auto& check = Access::Plan(first).check_logits;
    check = order ? test::PoisonLastLogit : test::PoisonLogit<0>;
    const auto failed = runner->DecodeBatch(batch);
    check = hip::CheckLoraLogits;
    const int healthy = 1 - order;
    Require(failed[order].failure && !failed[healthy].failure &&
                runner->CheckpointPosition(*states[order]) == 0,
            "DFlash nonfinite failure escaped its request");
    const auto reference = runner->DecodeStep(*states[2], 3, samplers[2]);
    Require(std::ranges::equal(failed[healthy].selections, reference.selections,
                               {}, &ext::TextDecodeSelection::token,
                               &ext::TextDecodeSelection::token),
            "DFlash healthy output changed");
    Require(runner->DecodeStep(*states[healthy], 1, samplers[healthy])
                    .selections.front()
                    .token == runner->DecodeStep(*states[2], 1, samplers[2])
                                  .selections.front()
                                  .token,
            "DFlash healthy continuation changed");
    for (int i : {0, 1, 2}) {
      capability->Install(*states[i], nullptr);
      runner->Prefill(*states[i], prompt, 0, prompt.size());
    }
    capability->Install(*states[order + 2], selection);
    states[order + 2].reset();  // Its idle slot retains the adapted selection.
    const int stock = 1 - order;
    states[stock + 2]->Invalidate();
    capability->Install(*states[stock + 2], nullptr);
    runner->Prefill(*states[stock + 2], prompt, 0, prompt.size());
    samplers[stock + 2] = samplers[stock];
    const ext::TextRunnerDecode peers[] = {
        {*states[stock], 2, samplers[stock]},
        {*states[stock + 2], 2, samplers[stock + 2]}};
    const auto steps = runner->DecodeBatch(peers);
    Require(steps.size() == 2 && !steps[0].failure && !steps[1].failure &&
                !steps[0].selections.empty() &&
                std::ranges::equal(steps[0].selections, steps[1].selections, {},
                                   &ext::TextDecodeSelection::token,
                                   &ext::TextDecodeSelection::token),
            "idle adapted slot changed a stock batch");
  }
}

void CheckSites(const Model& model, const std::vector<Site>& sites,
                std::span<const Adapter> adapters) {
  Executor executor(model, 64);
  executor.InstallLora(Select(adapters));
  // The shared oracle indexes the plan in `sites` order.
  auto& plan = Access::Plan(executor);
  decltype(plan.sites) ordered;
  for (const auto& site : sites)
    ordered.push_back(plan.sites.at(site.id));
  plan.sites = std::move(ordered);
  CheckSites(plan, sites, adapters);
}

void CheckRecurrentBasis(const Model& model, const Site& site,
                         std::span<const Adapter> adapters) {
  const auto& c = model->GetConfig();
  const auto keys = c.ssm_group_count, heads = c.ssm_time_step_rank,
             dim = c.ssm_state_size;
  const auto inner = heads * dim;
  const auto row = MakeGdnOracleRow(
      keys, heads, dim, [](double x) { return x / (1 + std::exp(-x)); });
  DeviceBuffer<float> input(row.qkv), g(row.gate),
      conv(std::vector<float>(4 * row.qkv.size())),
      rec(std::vector<float>(heads * dim * dim)), cv(row.qkv.size()),
      raw(inner), kq(3 * keys), ab(2 * heads);
  hip::LaunchBatchedSSMConvRecurrenceRowSplit(
      input.data(), nullptr,
      hip::QwenRecurrentStateIo::InPlace(conv.data(), rec.data()), cv.data(),
      nullptr, nullptr, nullptr, nullptr, nullptr, g.data(), raw.data(),
      nullptr, kq.data(), ab.data(), 0, 1, row.qkv.size(), keys, heads, dim,
      dim, nullptr);
  Executor executor(model, 64);
  executor.InstallLora(Select(adapters));
  CheckGdnUpdate(Access::Plan(executor), site, adapters, row, raw.data());
}

double CheckSwiGLU(std::span<const float> gate, std::span<const float> up,
                   std::span<const float> actual) {
  Require(
      !gate.empty() && gate.size() == up.size() && gate.size() == actual.size(),
      "missing SwiGLU readback");
  double worst = 0;
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const double expected =
        gate[i] / (1.0 + std::exp(-double(gate[i]))) * up[i];
    const auto ratio =
        std::abs(actual[i] - expected) / (1e-7 + 5e-7 * std::abs(expected));
    if (!(ratio <= 1))
      throw std::runtime_error("SwiGLU activation differs from FP64");
    worst = std::max(worst, ratio);
  }
  return worst;
}

void CheckSwiGLUPrimal() {
  constexpr std::size_t rows = 5, width = 512;
  Generator gen(0xDF27);
  std::vector<float> gate(rows * width), up(rows * width);
  for (std::size_t i = 0; i < gate.size(); ++i) {
    gate[i] = 5 * gen.Next();
    up[i] = 2 * gen.Next() + 1;
  }
  DeviceBuffer<float> g(gate), u(up), primal(gate.size());
  DeviceBuffer<std::uint8_t> q8(hip::QuantizedActivationBytes(rows, width));
  hip::LaunchSwiGLUQuantizeQ8_1WithPrimal(g.data(), u.data(), q8.data(),
                                          primal.data(), rows, width, nullptr);
  const auto actual = primal.CopyToHost();
  const double worst = CheckSwiGLU(gate, up, actual);
  std::cout << "SwiGLU primal coordinates=" << actual.size()
            << " worst error/tolerance=" << worst << '\n';
}

void CheckDecodeEquality(const Model& model, Selection selection) {
  constexpr std::size_t steps = 8;
  constexpr std::uint32_t taps[] = {1, 16, 31, 46, 61};
  auto session = [&] {
    auto e = std::make_unique<Executor>(model, 128);
    e->SetPromptHiddenCapture(true, taps);
    e->InstallLora(selection);
    return e;
  };
  const std::array texts{
      model->GetTokenizer().Encode(
          "The side path adds a low-rank update beside three projections of "
          "every layer of the trunk. Each row of a batch must come out exactly "
          "as it does alone."),
      model->GetTokenizer().Encode(
          "A baker weighs the water and flour separately. She folds the dough "
          "twice before leaving it to rise, then divides each loaf into equal "
          "pieces.")};
  struct Lane {
    std::unique_ptr<Executor> executor;
    std::uint32_t start;
    std::span<const Token> prefix, proposals;
    std::vector<std::vector<float>> logits, features;
  };
  auto lane = [&](int index, std::uint32_t start) {
    auto tokens = std::span(texts[index]);
    Require(tokens.size() >= start + steps, "short teacher-forcing fixture");
    Lane l{session(), start, tokens.first(start), tokens.subspan(start, steps),
           {},        {}};
    auto& e = *l.executor;
    (void)e.ForwardPromptBatch(l.prefix);
    for (std::size_t i = 0; i < steps; ++i) {
      (void)e.ForwardToken(l.proposals[i], start + i);
      auto logits = e.CopyLastLogits();
      auto features = e.CopyLastHidden();
      l.logits.emplace_back(logits.begin(), logits.end());
      l.features.emplace_back(features.begin(), features.end());
    }
    e.Reset();
    (void)e.ForwardPromptBatch(l.prefix);
    return l;
  };
  std::array lanes{lane(0, 15), lane(1, 11)};
  const auto check_chain = [&](Lane& l, std::span<const Token> predicted) {
    const auto hidden = l.executor->GetVerificationHiddenStates();
    const auto width = l.features.front().size();
    for (std::size_t i = 0; i < predicted.size(); ++i)
      Require(BitEqual(l.executor->CopyVerificationLogits(i), l.logits[i]) &&
                  BitEqual(hidden.subspan(i * width, width), l.features[i]) &&
                  predicted[i] ==
                      static_cast<Token>(std::ranges::max_element(l.logits[i]) -
                                         l.logits[i].begin()),
              "verification row disagrees with its lane's scalar reference");
  };
  auto& a = lanes[0];
  auto& b = lanes[1];
  a.executor->SaveState(a.start);
  const auto singleton =
      a.executor->ForwardVerificationChunk(a.proposals, a.start, true);
  Require(singleton.size() == steps, "incomplete singleton verification");
  check_chain(a, singleton);
  a.executor->Reset();
  (void)a.executor->ForwardPromptBatch(a.prefix);
  for (std::size_t i = 0; i < steps; ++i) {
    const hip::QwenGpuBatchItem items[] = {
        {a.executor.get(), a.proposals[i],
         static_cast<std::uint32_t>(a.start + i)},
        {b.executor.get(), b.proposals[i],
         static_cast<std::uint32_t>(b.start + i)}};
    (void)Executor::ForwardTokenBatch(items);
    for (const auto& l : lanes)
      Require(BitEqual(l.executor->CopyLastLogits(), l.logits[i]) &&
                  BitEqual(l.executor->CopyLastHidden(), l.features[i]),
              "batched decode differs from its lane's scalar reference");
  }
  for (auto& l : lanes) {
    l.executor->Reset();
    (void)l.executor->ForwardPromptBatch(l.prefix);
    l.executor->SaveState(l.start);
  }
  const hip::QwenGpuVerificationItem chains[] = {
      {a.executor.get(), a.proposals.first(3), a.start, true},
      {b.executor.get(), b.proposals.first(5), b.start, true}};
  const auto predictions = Executor::ForwardVerificationBatch(chains);
  for (std::size_t j = 0; j < lanes.size(); ++j) {
    auto& l = lanes[j];
    Require(predictions.at(j).size() == chains[j].tokens.size(),
            "incomplete verification");
    check_chain(l, predictions[j]);
    const unsigned committed = j == 0 ? 1 : 4;
    l.executor->RestoreState();
    Require(Access::Arena(*l.executor)
                .CanReplaySsmPosition(l.start + committed - 1),
            "rollback would recompute instead of replaying");
    l.executor->CommitVerificationChunk(l.proposals.first(committed), l.start);
    (void)l.executor->ForwardToken(l.proposals[committed], l.start + committed);
    Require(BitEqual(l.executor->CopyLastLogits(), l.logits[committed]) &&
                BitEqual(l.executor->CopyLastHidden(), l.features[committed]),
            "adapted rollback changed the continuing row");
  }
  for (const bool verify : {false, true}) {
    for (const int bad : {0, 1}) {
      for (auto& l : lanes) {
        l.executor->Reset();
        (void)l.executor->ForwardPromptBatch(l.prefix);
        if (verify)
          l.executor->SaveState(l.start);
      }
      std::exception_ptr failures[2];
      auto& check = Access::Plan(*a.executor).check_logits;
      if (verify) {
        check = bad ? test::PoisonLogit<4> : test::PoisonLogit<1>;
        auto batch = std::to_array(chains);
        for (int i : {0, 1})
          batch[i].failure = &failures[i];
        const auto rows = Executor::ForwardVerificationBatch(batch);
        auto& good = lanes[1 - bad];
        check_chain(good, rows[1 - bad]);
        good.executor->RestoreState();
        good.executor->CommitVerificationChunk(good.proposals.first(1),
                                               good.start);
      } else {
        check = bad ? test::PoisonLogit<1> : test::PoisonLogit<0>;
        const hip::QwenGpuBatchItem batch[] = {
            {a.executor.get(), a.proposals[0], a.start, &failures[0]},
            {b.executor.get(), b.proposals[0], b.start, &failures[1]}};
        (void)Executor::ForwardTokenBatch(batch);
      }
      check = hip::CheckLoraLogits;
      Require(failures[bad] && !failures[1 - bad],
              "nonfinite row affected a peer");
      auto& good = lanes[1 - bad];
      (void)good.executor->ForwardToken(good.proposals[1], good.start + 1);
      Require(BitEqual(good.executor->CopyLastLogits(), good.logits[1]),
              "healthy continuation changed");
    }
  }
  b.executor->InstallLora(nullptr);
  const auto rejected = [](auto call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("accepted mixed stock and adapted executors");
  };
  std::array<hip::QwenGpuBatchItem, 2> items{
      {{a.executor.get(), a.proposals[0], a.start},
       {b.executor.get(), b.proposals[0], b.start}}};
  std::array mixed{chains[0], chains[1]};
  for (unsigned order = 0; order < 2; ++order) {
    rejected([&] { (void)Executor::ForwardTokenBatch(items); });
    rejected([&] { (void)Executor::ForwardVerificationBatch(mixed); });
    std::ranges::reverse(items);
    std::ranges::reverse(mixed);
  }
  std::cout << "distinct scalar lanes: 8 singleton, 16 batched, 3+5 "
               "verification, 2 rollback continuations, 4 mixed rejections\n";
}

// Varied rows: one repeated sentence drives the model into a regime where
// stock prefill itself strays far from decoding. Empty when too short.
std::vector<Token> PrefillTokens(const gufo::hip::QwenGpuModel& model) {
  std::string text;
  for (int i = 0; text.size() < 8000; ++i) {
    static constexpr const char* kColours[] = {"red", "green", "blue", "amber",
                                               "grey"};
    text += "Item " + std::to_string(i) + ": the " + kColours[i % 5] +
            " box on shelf " + std::to_string(i * 7 % 13) + " holds " +
            std::to_string(i * 11 % 17) + " stones and " +
            std::to_string(i * 3 % 7) + " keys. ";
  }
  const auto encoded = model.GetTokenizer().Encode(text);
  if (encoded.size() < 1025) {
    std::cerr << "prefill fixture has too few tokens\n";
    return {};
  }
  return {encoded.begin(), encoded.begin() + 1025};
}

void CheckCancelledPrefill(const Model& model,
                           std::span<const Adapter> adapters) {
  Executor slot(model, 256);
  auto tokens = PrefillTokens(*model);
  auto prompt = std::span(tokens).first(128);
  (void)slot.ForwardPromptBatch(prompt);
  const auto logits = slot.CopyLastLogits();
  const std::vector<float> stock(logits.begin(), logits.end());
  slot.Reset();
  slot.InstallLora(Select(adapters));
  unsigned polls = 0;
  bool pending = false;
  slot.SetCancellationCheck([&] {
    if (++polls != 6)
      return false;
    pending = hipStreamQuery(Access::Arena(slot).stream) == hipErrorNotReady;
    return true;
  });
  try {
    (void)slot.ForwardPromptBatch(prompt);
    throw std::runtime_error("active prefill ignored cancellation");
  } catch (const hip::QwenPrefillCancelled&) {
    Require(pending, "prefill cancellation must interrupt queued GPU work");
  }
  slot.SetCancellationCheck({});
  slot.Reset();
  slot.InstallLora(nullptr);
  (void)slot.ForwardPromptBatch(prompt);
  Require(BitEqual(slot.CopyLastLogits(), stock),
          "stock reuse after interrupted active prefill changed logits");
  std::cout << "cancelled active prefill before first token with pending work; "
               "stock reuse byte-equal\n";
}

struct LayerState {
  std::vector<float> x, y;
};
// The site's input as its projection read it and its FP32 projection, at the
// next layer's boundary.
LayerState Capture(const Model& model, const Site& site, Selection selection,
                   std::span<const Token> tokens, bool half) {
  Executor executor(model, 2048);
  executor.InstallLora(std::move(selection));
  LayerState result;
  executor.SetPrefillYieldLayers({site.layer + 1}, [&] {
    const auto& arena = Access::Arena(executor);
    auto copy = [&](const float* device, std::uint32_t width) {
      std::vector<float> result(tokens.size() * width);
      HIP_CHECK(hipMemcpy(result.data(), device, result.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      return result;
    };
    if (half) {
      // The FP16 SwiGLU output, or the FP16 mixer output in the scratch.
      std::vector<__half> encoded(tokens.size() * site.inputs);
      HIP_CHECK(hipMemcpy(
          encoded.data(), site.down ? arena.d_ffn_up : arena.d_scratch_bf16,
          encoded.size() * sizeof(__half), hipMemcpyDeviceToHost));
      for (auto h : encoded)
        result.x.push_back(__half2float(h));
    } else {
      result.x =
          copy(site.down ? arena.d_ffn_act : arena.d_ssm_out, site.inputs);
    }
    result.y =
        copy(site.down ? arena.d_ffn_out : arena.d_attn_out, site.outputs);
  });
  (void)executor.ForwardPromptBatch(tokens);
  return result;
}

void CheckPrefill(const Model& model, const std::vector<Site>& sites,
                  std::span<const Adapter> adapters,
                  const std::filesystem::path& dir) {
  const auto tokens = PrefillTokens(*model);
  const bool low_bit =
      model->GetWeights().layers.front().ffn_gate.type != core::GgmlType::kQ8_0;
  // Each site at a low rank the original kernel serves, then at rank 16,
  // which takes the F16 tile with either input.
  for (const auto [kind, rank] :
       std::initializer_list<std::pair<const char*, unsigned>>{
           {"ssm_out", 1},
           {"attn_output", 1},
           {"ffn_down", 3},
           {"ssm_out", 16},
           {"attn_output", 16},
           {"ffn_down", 16}}) {
    const auto& site = *std::ranges::find_if(sites, [&](const Site& s) {
      return s.name.find(kind) != std::string::npos;
    });
    std::array one{
        Fixture(model, std::span(&site, 1), dir / "one.gguf", 1323, 1, rank)};
    // A stock half pass adds the projection into the residual in one GEMM.
    // The half baseline installs the site at scale zero, which keeps the
    // FP32 projection apart.
    auto zero = std::make_shared<ext::TextLoraSelection>(*Select(one));
    for (auto& term : *zero) {
      term.scale = 0;
      std::ranges::fill(term.multipliers, 0.0F);
    }
    for (const auto rows : {64U, 1025U}) {
      const bool half = low_bit && rows >= 1024;
      if (rows >= 1024 && !half)
        continue;
      auto prompt = std::span(tokens).first(rows);
      auto base = Capture(model, site, half ? zero : nullptr, prompt, half);
      auto sum = Capture(model, site, Select(one), prompt, half);
      Require(!sum.x.empty() && !base.y.empty(),
              "prefill checkpoint did not fire");
      // The FFN norm then reuses the scratch's first rows x hidden halves;
      // the mixer rows past them, the last tile's included, still hold the
      // input their projection read.
      const std::size_t first =
          half && !site.down
              ? (rows * site.outputs + site.inputs - 1) / site.inputs
              : 0;
      Require(first < rows, "no prefill rows to check");
      const auto x = std::span(sum.x).subspan(first * site.inputs);
      const auto y = std::span(base.y).subspan(first * site.outputs);
      const auto actual = std::span(sum.y).subspan(first * site.outputs);
      const double ratio =
          ErrorRatio(site, one, x, y, actual, hip::LowRankRegime::Matrix, half);
      auto control =
          ErrorRatio(site, one, x, y, y, hip::LowRankRegime::Matrix, half);
      std::cout << "prefill " << site.name << " rank "
                << one[0].registration.ranks.at(0) << " rows=" << rows
                << " checked from row " << first << " worst=" << ratio
                << " omitted update=" << control << '\n';
      Require(ratio <= 1 && control > 1, "prefill projection mismatch");
    }
  }
  // Capture disables the final-layer row crop. Include both sides of the tile
  // edge.
  const std::array final_layer{model->GetConfig().num_layers - 1U};
  for (auto rows : {1024U, 1025U}) {
    auto prompt = std::span(tokens).first(rows);
    auto run = [&](bool full) {
      Executor e(model, 2048);
      e.InstallLora(Select(adapters));
      if (full)
        e.SetPromptHiddenCapture(true, final_layer);
      (void)e.ForwardPromptBatch(prompt);
      auto l = e.CopyLastLogits();
      return std::vector<float>(l.begin(), l.end());
    };
    Require(BitEqual(run(false), run(true)),
            "capture changed final prefill logits at " + std::to_string(rows));
    std::cout << (low_bit ? "cropped/full" : "capture on/off")
              << " logits byte-equal rows=" << rows << '\n';
  }
  // Below the FP16 route a prompt split in two continues the same rows, stock
  // and adapted.
  for (const auto& selection : {Selection{}, Select(adapters)}) {
    const auto prompt = std::span(tokens).first(128);
    auto run = [&](std::uint32_t split) {
      Executor e(model, 2048);
      e.InstallLora(selection);
      if (split)
        (void)e.ForwardPromptBatch(prompt.first(split), 0, false);
      (void)e.ForwardPromptBatch(prompt.subspan(split), split, true);
      auto l = e.CopyLastLogits();
      return std::vector<float>(l.begin(), l.end());
    };
    Require(BitEqual(run(0), run(63)), "63 + 65 rows differ from 128");
  }
  std::cout << "stock and adapted 63 + 65 logits byte-equal to 128 rows\n";
}

// A hook negates some projection rows: factor A holds those rows of the
// site's own base weight W and B = -2 I writes them back, so the adapted
// projection there is stock - 2 (W x) = -stock. The stock projection is the
// oracle for A x, whatever form of the normed rows the update read. Each
// readback follows the projection's consumer, so it also shows that the
// update landed once and first. Negating part of a query or key head keeps
// its RMS, and RoPE leaves the non-rotary coordinates alone, so exactly those
// coordinates come out negated. The gate half of attn_q is copied as is, and
// a negated value head negates the context of the query heads that read it.
// A recurrent input's buffer cannot show that the recurrence read it, so its
// probe also requires the layer's output to change.
struct Readback {
  float* hip::QwenGpuArena::* buffer;
  std::uint32_t width, first, count;  // count == 0: the rows must change.
};
struct Hook {
  std::string name;
  hip::LoraSlot slot;
  std::uint32_t layer, outputs;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> rows;  // first, count
  std::vector<Readback> readbacks;
  unsigned group;  // Hooks of a group share one adapter.
};

// One file with each hook's pair, selected with unit multipliers.
Selection RegisterHooks(const Model& model, std::span<const Hook> hooks,
                        unsigned group, const std::filesystem::path& path) {
  const std::uint64_t hidden = model->GetConfig().hidden_size;
  std::vector<FactorFixture> factors;
  for (const auto& hook : hooks) {
    if (hook.group != group)
      continue;
    const auto* w = model->Reader().FindTensor(hook.name);
    Require(
        w && w->dimensions == std::vector<std::uint64_t>{hidden, hook.outputs},
        hook.name + " base shape");
    const auto row_bytes = core::EncodedSizeBytes(w->type, hidden);
    std::vector<std::uint32_t> rows;
    for (const auto [first, count] : hook.rows)
      for (std::uint32_t k = 0; k < count; ++k)
        rows.push_back(first + k);
    const std::uint64_t rank = rows.size();
    std::vector<float> a(rank * hidden), b(hook.outputs * rank);
    for (std::size_t k = 0; k < rank; ++k) {
      Require(quant::DequantizeRow(
                  w->type,
                  static_cast<const std::byte*>(w->data) + rows[k] * row_bytes,
                  a.data() + k * hidden, hidden),
              hook.name + " row dequantization");
      b[rows[k] * rank + k] = -2;
    }
    factors.push_back({hook.name + ".lora_a",
                       {hidden, rank},
                       core::GgmlType::kF32,
                       {},
                       std::move(a)});
    factors.push_back({hook.name + ".lora_b",
                       {rank, hook.outputs},
                       core::GgmlType::kF32,
                       {},
                       std::move(b)});
  }
  auto metadata = test_fixture::TextLoraMetadata(
      model->Reader().GetMetadataString("general.architecture").value());
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  test_fixture::WriteTextLora(path, std::move(metadata), factors);
  const auto registration = hip::RegisterQwenLora(*model, path.string());
  return std::make_shared<const ext::TextLoraSelection>(
      1, ext::TextLoraTerm{registration.handle, 1,
                           std::vector<float>(registration.ranks.size(), 1)});
}

std::vector<float> CopyRows(const float* device, std::size_t count) {
  std::vector<float> host(count);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host.data(), device, count * sizeof(float),
                      hipMemcpyDeviceToHost));
  return host;
}

using Captures = std::vector<std::vector<std::vector<float>>>;

// Every readback after one prompt pass: the last layer's after the pass,
// with the final-layer row crop off, others at the next layer's boundary.
Captures PrefillHooks(const Model& model, Selection selection,
                      std::span<const Token> prompt,
                      std::span<const Hook> hooks) {
  const auto last = model->GetConfig().num_layers - 1;
  const std::array final_layer{last};
  Executor executor(model, 2048);
  executor.InstallLora(std::move(selection));
  executor.SetPromptHiddenCapture(true, final_layer);
  const auto& arena = Access::Arena(executor);
  Captures captures(hooks.size());
  const auto copy = [&](std::uint32_t layer) {
    for (std::size_t i = 0; i < hooks.size(); ++i)
      if (hooks[i].layer == layer)
        for (const auto& r : hooks[i].readbacks)
          captures[i].push_back(
              CopyRows(arena.*r.buffer, prompt.size() * r.width));
  };
  std::vector<std::uint32_t> boundaries;
  for (const auto& hook : hooks)
    if (hook.layer != last)
      boundaries.push_back(hook.layer + 1);
  std::ranges::sort(boundaries);
  boundaries.erase(std::ranges::unique(boundaries).begin(), boundaries.end());
  std::uint32_t boundary = 0;
  executor.SetPrefillYieldLayers(boundaries,
                                 [&] { copy(boundaries[boundary++] - 1); });
  (void)executor.ForwardPromptBatch(prompt);
  copy(last);
  return captures;
}

// Every readback after one decode row, or one batched row per lane. The last
// layer's buffers survive the step. Layer 0's qkv, alpha and beta come from
// the replay log, which the recurrence fills as it reads them; its gate has
// no surviving decode buffer.
Captures DecodeHooks(const Model& model, Selection selection,
                     std::span<const Token> tokens, std::span<const Hook> hooks,
                     bool batched) {
  constexpr std::array<std::uint32_t, 2> starts{40, 33};
  const std::size_t lanes = batched ? 2 : 1;
  std::vector<std::unique_ptr<Executor>> executors;
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    auto& e = *executors.emplace_back(std::make_unique<Executor>(model, 128));
    e.InstallLora(selection);
    (void)e.ForwardPromptBatch(tokens.first(starts[lane]));
    e.SaveState(starts[lane]);
  }
  if (batched) {
    const hip::QwenGpuBatchItem items[] = {
        {executors[0].get(), tokens[starts[0]], starts[0]},
        {executors[1].get(), tokens[starts[1]], starts[1]}};
    (void)Executor::ForwardTokenBatch(items);
  } else {
    (void)executors[0]->ForwardToken(tokens[starts[0]], starts[0]);
  }
  const auto& c = model->GetConfig();
  Captures captures(hooks.size());
  for (std::size_t i = 0; i < hooks.size(); ++i) {
    const auto& hook = hooks[i];
    if (hook.layer == c.num_layers - 1) {
      for (const auto& r : hook.readbacks)
        captures[i].push_back(
            CopyRows(Access::Arena(*executors[0]).*r.buffer, lanes * r.width));
      continue;
    }
    if (hook.slot == hip::kLoraSsmGate)
      continue;
    auto& rows = captures[i].emplace_back();
    for (std::size_t lane = 0; lane < lanes; ++lane) {
      const auto replay = Access::Arena(*executors[lane]).GetSsmReplayCapture();
      const auto entry =
          std::size_t{c.SsmLayerIndex(hook.layer)} * replay.capacity +
          (starts[lane] & (replay.capacity - 1));
      const float* log = hook.slot == hip::kLoraSsmQkv     ? replay.qkv
                         : hook.slot == hip::kLoraSsmAlpha ? replay.alpha
                                                           : replay.beta;
      const auto row = CopyRows(log + entry * hook.outputs, hook.outputs);
      rows.insert(rows.end(), row.begin(), row.end());
    }
  }
  return captures;
}

// Relative L2 error of the adapted change against negating the readback's
// columns [first, first + count), or for a count of zero, the relative change.
double HookError(const Readback& r, std::span<const float> stock,
                 std::span<const float> adapted) {
  Require(!stock.empty() && stock.size() == adapted.size(), "capture missing");
  double error_sq = 0, expected_sq = 0;
  for (std::size_t i = 0; i < stock.size(); ++i) {
    const auto column = i % r.width;
    const double expected =
        column - r.first < r.count ? -2 * static_cast<double>(stock[i]) : 0;
    const double delta = static_cast<double>(adapted[i]) - stock[i];
    error_sq += (delta - expected) * (delta - expected);
    expected_sq += r.count ? expected * expected
                           : static_cast<double>(stock[i]) * stock[i];
  }
  Require(expected_sq > 0, "uninformative hook");
  return std::sqrt(error_sq / expected_sq);
}

// The final layer sees the same FFN input on both passes. Negate partly
// overlapping rows of the two projections, then check the activation from
// those updated projections. A late add changes the buffers but not SwiGLU.
void CheckFfnHooks(const Model& model, const std::filesystem::path& dir) {
  using A = hip::QwenGpuArena;
  const auto& c = model->GetConfig();
  const auto last = c.num_layers - 1, width = c.intermediate_size;
  const auto prefix = "blk." + std::to_string(last) + ".";
  const std::vector<Hook> hooks{
      {prefix + "ffn_gate.weight",
       hip::kLoraFfnGate,
       last,
       width,
       {{0, 128}},
       {{&A::d_ffn_gate, width, 0, 128}, {&A::d_ffn_act, width, 0, 0}},
       0},
      {prefix + "ffn_up.weight",
       hip::kLoraFfnUp,
       last,
       width,
       {{64, 128}},
       {{&A::d_ffn_up, width, 64, 128}},
       1}};
  const auto gate = RegisterHooks(model, hooks, 0, dir / "gate.gguf");
  const auto up = RegisterHooks(model, hooks, 1, dir / "up.gguf");
  // A down term makes the Q8 quantizer retain the FP32 activation.
  const Site down{prefix + "ffn_down.weight",
                  last,
                  width,
                  c.hidden_size,
                  false,
                  true,
                  hip::LoraSite(last, hip::kLoraFfnDown)};
  const std::array probe{
      Fixture(model, std::span(&down, 1), dir / "down.gguf", 1323, 0, 1)};
  auto gate_up = std::make_shared<ext::TextLoraSelection>(*gate);
  gate_up->push_back(up->front());
  auto with_down = std::make_shared<ext::TextLoraSelection>(*gate_up);
  with_down->push_back(Select(probe)->front());
  auto zero = std::make_shared<ext::TextLoraSelection>(*with_down);
  for (auto& term : *zero) {
    term.scale = 0;
    std::ranges::fill(term.multipliers, 0.0F);
  }

  const auto tokens = PrefillTokens(*model);
  const auto check = [&](const char* pass, const Captures& base,
                         const Captures& adapted) {
    for (unsigned i : {0, 1}) {
      const auto error =
          HookError(hooks[i].readbacks[0], base[i][0], adapted[i][0]);
      std::cout << pass << " " << hooks[i].name << " relative error " << error
                << '\n';
      Require(error < 0.05, hooks[i].name + " update missing or incorrect");
    }
    const auto worst = CheckSwiGLU(adapted[0][0], adapted[1][0], adapted[0][1]);
    std::cout << pass << " SwiGLU rows=" << adapted[0][1].size() / width
              << " worst error/tolerance=" << worst << '\n';
  };
  for (const auto rows : {64U, 1025U}) {
    const auto prompt = std::span(tokens).first(rows);
    check("prefill", PrefillHooks(model, zero, prompt, hooks),
          PrefillHooks(model, with_down, prompt, hooks));

    // Without hidden capture the final FP16 tile is cropped. Gate and up
    // must reach the logits even when no down term needs the activation.
    const auto logits = [&](Selection selection) {
      Executor e(model, 2048);
      e.InstallLora(std::move(selection));
      (void)e.ForwardPromptBatch(prompt);
      const auto result = e.CopyLastLogits();
      return std::vector<float>(result.begin(), result.end());
    };
    const auto only = logits(gate_up);
    Require(BitEqual(only, logits(with_down)),
            "gate/up prefill depends on a zero down term");
    Require(!BitEqual(only, logits(nullptr)),
            "gate/up prefill without a down term left logits unchanged");
  }
  for (const bool batched : {false, true}) {
    const auto base = DecodeHooks(model, zero, tokens, hooks, batched);
    const auto adapted = DecodeHooks(model, with_down, tokens, hooks, batched);
    check(batched ? "batched decode" : "decode", base, adapted);
    // Either site alone must also split the fused projection.
    for (unsigned i : {0, 1}) {
      const auto single =
          DecodeHooks(model, i ? up : gate, tokens, hooks, batched);
      Require(BitEqual(single[i][0], adapted[i][0]) &&
                  BitEqual(single[1 - i][0], base[1 - i][0]),
              hooks[i].name + " alone changed the wrong projection");
      CheckSwiGLU(single[0][0], single[1][0], single[0][1]);
    }
  }
}

// Zero updates force the split norm, projections and SwiGLU without
// changing the base arithmetic, including the final FP16 tile.
// One rank-1 update at the last layer's FFN up, beside the steering vector,
// which steers that layer too. The pair differs from each term alone after
// prefill and after the next decode step. Returns the pair's selection.
Selection CheckSteeredInput(const Model& model, std::span<const Site> sites,
                            const Adapter& steering,
                            const std::filesystem::path& dir) {
  const auto layer = model->GetConfig().num_layers - 1;
  const auto up = std::ranges::find(
      sites, hip::LoraSite(layer, hip::kLoraFfnUp), &Site::id);
  Require(up != sites.end(), "no last-layer FFN up site");
  const std::array input{
      Fixture(model, std::span(&*up, 1), dir / "up.gguf", 1323, 1, 1)};
  const auto tokens = PrefillTokens(*model);
  const auto run = [&](Selection selection) {
    Executor e(model, 128);
    e.InstallLora(std::move(selection));
    (void)e.ForwardPromptBatch(std::span(tokens).first(64));
    std::array<std::vector<float>, 2> logits;
    auto l = e.CopyLastLogits();
    logits[0].assign(l.begin(), l.end());
    (void)e.ForwardToken(tokens.front(), 64);
    l = e.CopyLastLogits();
    logits[1].assign(l.begin(), l.end());
    return logits;
  };
  const auto both = Steered(Select(input), steering);
  const auto alone = run(Select(input));
  const auto steered = run(Steered(nullptr, steering));
  const auto combined = run(both);
  for (const int phase : {0, 1})
    Require(!BitEqual(combined[phase], alone[phase]) &&
                !BitEqual(combined[phase], steered[phase]),
            std::string(phase ? "decode" : "prefill") +
                ": a steered input update equals one of its terms alone");
  std::cout << "last-layer FFN up with steering differs from each term "
               "alone in prefill and decode\n";
  return both;
}
// Steering on the same layers sees the stock projections: zero input updates
// leave steered logits byte-equal too.
void CheckZeroInputUpdate(const Model& model, const std::filesystem::path& dir,
                          const Adapter& steering) {
  const auto& c = model->GetConfig();
  const std::uint64_t hidden = c.hidden_size;
  std::vector<FactorFixture> factors;
  const auto add = [&](const std::string& name, std::uint64_t outputs) {
    factors.push_back(
        {name + ".lora_a", {hidden, 1}, core::GgmlType::kF32, {}, {0.01F}});
    factors.push_back(
        {name + ".lora_b", {1, outputs}, core::GgmlType::kF32, {}, {0.0F}});
  };
  add("blk.0.ssm_alpha.weight", c.ssm_time_step_rank);
  add("blk." + std::to_string(c.num_layers - 1) + ".attn_q.weight",
      2 * c.AttentionSize());
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const auto prefix = "blk." + std::to_string(i) + ".";
    add(prefix + "ffn_gate.weight", c.intermediate_size);
    add(prefix + "ffn_up.weight", c.intermediate_size);
  }
  auto metadata = test_fixture::TextLoraMetadata(
      model->Reader().GetMetadataString("general.architecture").value());
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  const auto path = dir / "zero-inputs.gguf";
  test_fixture::WriteTextLora(path, std::move(metadata), factors);
  const auto registration = hip::RegisterQwenLora(*model, path.string());
  const auto zero = std::make_shared<const ext::TextLoraSelection>(
      1, ext::TextLoraTerm{registration.handle, 1,
                           std::vector<float>(registration.ranks.size(), 1)});
  const auto tokens = PrefillTokens(*model);
  for (const auto rows : {64U, 128U, 1025U}) {
    auto run = [&](Selection selection) {
      Executor e(model, 2048);
      e.InstallLora(std::move(selection));
      (void)e.ForwardPromptBatch(std::span(tokens).first(rows));
      auto l = e.CopyLastLogits();
      std::vector<float> logits(l.begin(), l.end());
      (void)e.ForwardToken(tokens.front(), rows);
      l = e.CopyLastLogits();
      logits.insert(logits.end(), l.begin(), l.end());
      return logits;
    };
    const auto stock = run(nullptr);
    Require(BitEqual(stock, run(zero)),
            "zero input update changed logits at " + std::to_string(rows));
    const auto steered = run(Steered(nullptr, steering));
    Require(
        !BitEqual(stock, steered) &&
            BitEqual(steered, run(Steered(zero, steering))),
        "zero input update changed steered logits at " + std::to_string(rows));
    std::cout << "zero input updates byte-equal to stock and to steering "
                 "alone at "
              << rows << " rows and next decode\n";
  }
}

// Each input update reads the rows its projection read and lands in that
// projection's output, in file row order, before anything consumes it: on
// the prefill FP32 or Q8 route (64 rows) and FP16 route (1,025 rows on
// low-bit targets), in decode and in batched decode. The attention probes are
// at the last layer and the recurrent ones at layer 0. Upstream rows are
// stock. Query and key probes change the context, so the value probe has its
// own adapter.
void CheckInputHooks(const Model& model, const std::filesystem::path& dir) {
  using A = hip::QwenGpuArena;
  const auto& c = model->GetConfig();
  const auto last = c.num_layers - 1;
  const auto dim = c.head_dim,
             group = c.num_attention_heads / c.num_key_value_heads;
  const auto attention = c.AttentionSize(), kv = c.num_key_value_heads * dim,
             qkv = c.SsmQkvSize(), inner = c.ssm_inner_size,
             heads = c.ssm_time_step_rank;
  Require(model->GetWeights().layers[last].is_full_attention &&
              !model->GetWeights().layers[0].is_full_attention,
          "unexpected layer pattern");
  const auto block = [](std::uint32_t layer, const char* tensor) {
    return "blk." + std::to_string(layer) + "." + tensor;
  };
  // Half of query head 0's non-rotary coordinates with its whole gate, half
  // of key head 2's non-rotary coordinates and value head 1; recurrent rows in
  // the value channels of qkv, in the gate and in each control, each with its
  // own adapter so that the layer output shows each one was read.
  const auto rotary = c.rotary_dim, plain = (dim - rotary) / 2;
  Require(plain > 0, "no non-rotary coordinates");
  const Readback output{&A::d_hidden, c.hidden_size, 0, 0};
  const std::vector<Hook> hooks{
      {block(last, "attn_q.weight"),
       hip::kLoraAttnQ,
       last,
       2 * attention,
       {{rotary, plain}, {dim, dim}},
       {{&A::d_q, attention, rotary, plain},
        {&A::d_ssm_gate, attention, 0, dim}},
       0},
      {block(last, "attn_k.weight"),
       hip::kLoraAttnK,
       last,
       kv,
       {{2 * dim + rotary, plain}},
       {{&A::d_k, kv, 2 * dim + rotary, plain}},
       0},
      {block(last, "attn_v.weight"),
       hip::kLoraAttnV,
       last,
       kv,
       {{dim, dim}},
       {{&A::d_ssm_out, attention, group * dim, group * dim}},
       1},
      {block(0, "attn_qkv.weight"),
       hip::kLoraSsmQkv,
       0,
       qkv,
       {{qkv - inner, dim}},
       {{&A::d_ssm_qkv, qkv, qkv - inner, dim}, output},
       2},
      {block(0, "attn_gate.weight"),
       hip::kLoraSsmGate,
       0,
       inner,
       {{dim, dim}},
       {{&A::d_ssm_gate, inner, dim, dim}, output},
       3},
      {block(0, "ssm_alpha.weight"),
       hip::kLoraSsmAlpha,
       0,
       heads,
       {{8, 16}},
       {{&A::d_alpha_buf, heads, 8, 16}, output},
       4},
      {block(0, "ssm_beta.weight"),
       hip::kLoraSsmBeta,
       0,
       heads,
       {{24, 16}},
       {{&A::d_beta_buf, heads, 24, 16}, output},
       5}};
  std::vector<Selection> groups;
  for (unsigned g = 0; g < 6; ++g)
    groups.push_back(RegisterHooks(
        model, hooks, g, dir / ("hook-" + std::to_string(g) + ".gguf")));
  const auto tokens = PrefillTokens(*model);
  Require(!tokens.empty(), "no hook prompt");
  double worst = 0;
  unsigned checks = 0;
  const auto compare = [&](const std::string& pass, const Captures& stock,
                           const std::vector<Captures>& adapted) {
    for (std::size_t i = 0; i < hooks.size(); ++i) {
      const auto& hook = hooks[i];
      const auto& rows = adapted[hook.group][i];
      Require(rows.size() == stock[i].size(), hook.name + " readbacks");
      for (std::size_t j = 0; j < rows.size(); ++j) {
        const auto& r = hook.readbacks[j];
        const double error = HookError(r, stock[i][j], rows[j]);
        std::cout << "hook " << hook.name << " readback " << j << ' ' << pass
                  << " rows " << rows[j].size() / r.width
                  << (r.count ? " relative error " : " output change ") << error
                  << '\n';
        if (!r.count) {
          Require(error > 1e-3,
                  "the recurrence ignored " + hook.name + " (" + pass + ")");
          continue;
        }
        Require(error < 0.05, "hook of " + hook.name + " (" + pass +
                                  ") did not read or land on its projection");
        worst = std::max(worst, error);
        ++checks;
      }
    }
  };
  for (const auto rows : {64U, 1025U}) {
    const auto prompt = std::span(tokens).first(rows);
    std::vector<Captures> adapted;
    for (const auto& selection : groups)
      adapted.push_back(PrefillHooks(model, selection, prompt, hooks));
    compare("prefill", PrefillHooks(model, nullptr, prompt, hooks), adapted);
  }
  for (const bool batched : {false, true}) {
    std::vector<Captures> adapted;
    for (const auto& selection : groups)
      adapted.push_back(DecodeHooks(model, selection, tokens, hooks, batched));
    compare(batched ? "batched decode" : "decode",
            DecodeHooks(model, nullptr, tokens, hooks, batched), adapted);
  }
  std::cout << "input hooks: " << checks << " readbacks, worst " << worst
            << " limit 0.05; recurrent inputs changed the layer output\n";
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string path_store =
      gufo::testing::ModelPath("qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                               "GUFO_QWEN27B_MODEL")
          .string();
  const char* path =
      argc > 1 ? argv[1] : (path_store.empty() ? nullptr : path_store.c_str());
  if (!path) {
    std::cout << "Set GUFO_MODELS_DIR or GUFO_QWEN27B_MODEL to run the "
                 "external-weight LoRA oracle.\n";
    return 77;
  }
  std::string error;
  auto reader = core::GgufReader::OpenFile(path, &error);
  Require(bool(reader), error);
  auto model = hip::QwenGpuModel::CreateFromGguf(std::move(reader), &error);
  Require(bool(model), error);
  TemporaryDirectory temporary("gufo-qwen27-text-lora");
  const auto dir = argc > 2 ? std::filesystem::path(argv[2]) : temporary.path();
  std::filesystem::create_directories(dir);
  const auto sites = Sites(model);
  std::array adapters{Fixture(model, sites, dir / "a.gguf", 1323, 1),
                      Fixture(model, sites, dir / "b.gguf", 17, -0.5F)};
  const auto& allocation = static_cast<const hip::DeviceLoraAdapter&>(
      *adapters.front().registration.handle);
  if (argc > 3)
    CheckDFlashRetry(model, Select(adapters), argv[3]);
  CheckRegistration(model, dir / "a.gguf", allocation.bytes);
  CheckSerializedRegistrations();
  CheckReloadIdentity(dir);
  CheckSwiGLUPrimal();
  CheckSites(model, sites, adapters);
  CheckRecurrentBasis(model, sites.front(), adapters);
  const auto steering = Steering(model, dir / "steering.gguf");
  CheckDecodeEquality(model, Select(adapters));
  CheckDecodeEquality(model, CheckSteeredInput(model, sites, steering, dir));
  CheckCancelledPrefill(model, adapters);
  CheckRebindAfterPartialPrefill(model, Select(adapters));
  CheckRefusedSwitch(model, Select(adapters));
  CheckPrefill(model, sites, adapters, dir);
  CheckFfnHooks(model, dir);
  CheckZeroInputUpdate(model, dir, steering);
  CheckInputHooks(model, dir);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
