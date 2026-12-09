#include "src/serving/text/reasoning_loop_guard.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/text/text_model_runner.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"

namespace {

using gufo::ext::InitialOutputState;
using gufo::sampling::ReasoningBudget;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::TokenId;
using gufo::server::ParseReasoningLoopRecovery;
using gufo::server::ReasoningLoopGuard;
using gufo::server::ReasoningLoopRecovery;
using gufo::server::ReasoningLoopRecoveryName;
using gufo::server::ReasoningRepeatCoverage;
using gufo::server::TextDecodeSelection;
using gufo::server::TextDecodeStep;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillStep;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDecode;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerMeasuredResources;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

constexpr TextRunnerToken kTokThinkOpen = 0;
constexpr TextRunnerToken kTokThinkClose = 1;
constexpr TextRunnerToken kTokToolCall = 2;
constexpr TextRunnerToken kTokSpace = 3;
constexpr TextRunnerToken kTokWrapCue = 4;
constexpr TextRunnerToken kTokLoopChunk = 5;
constexpr TextRunnerToken kTokAnswer = 6;
constexpr TextRunnerToken kTokEos = 7;
constexpr TextRunnerToken kTokUniqueBase = 8;
constexpr std::uint32_t kVocabSize = 4096;

constexpr std::string_view kLoopChunkText =
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu ";

struct LoopState final : TextRunnerState {
  LoopState(gufo::cache::testing::FakeAdapter& adapter_in,
            gufo::cache::Slot& slot_in)
      : adapter(adapter_in), slot(slot_in) {}

  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override {
    (void)adapter.Invalidate(slot);
    position = 0;
    emitted = 0;
    saw_close = false;
    emitted_after_close = false;
    looping = false;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = 64, .temporary_scratch_bytes = 16};
  }

  gufo::cache::testing::FakeAdapter& adapter;
  gufo::cache::Slot& slot;
  std::size_t position{0};
  std::size_t emitted{0};
  bool saw_close{false};
  bool emitted_after_close{false};
  bool looping{false};
};

// Fake runner that emits repeating 12-word chunks for prompt {10} and unique
// words for prompt {20}. Once the sampler forces </think>, it emits
// kTokAnswer and then stops with kTokEos.
class LoopFakeRunner final : public TextModelRunner {
public:
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "loop-fake",
        .state_abi = "loop-fake-v1",
        .max_context = 8192,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .multi_token_decode = true,
                .batched_multi_token_decode = true,
            },
        .sampling_defaults = std::nullopt,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    TextRunnerResourceClaim claim;
    claim.resident_weights_bytes = std::nullopt;
    claim.state_capacity_bytes = 1024;
    claim.per_request_state_bytes = 64;
    claim.temporary_scratch_bytes = 16;
    claim.retained_snapshot_capacity_bytes = 1U << 25;
    claim.requires_device_runtime_lock = false;
    return claim;
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1},
        {.kind = TextExecutionPlanKind::kBatched, .physical_width = 2},
    };
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return kVocabSize;
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    if (text == "<think>")
      return {kTokThinkOpen};
    if (text == "</think>")
      return {kTokThinkClose};
    if (text == "<tool_call>")
      return {kTokToolCall};
    return Tokenize(text);
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    if (text == gufo::server::kReasoningLoopWrapCue)
      return {kTokWrapCue};
    return {kTokSpace};
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const gufo::server::ChatRequest&) const override {
    return std::vector<TextRunnerToken>{10};
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto token : tokens)
      out += TokenPiece(token);
    return out;
  }

  [[nodiscard]] static std::string TokenPiece(TextRunnerToken token) {
    switch (token) {
      case kTokThinkOpen:
        return "<think>";
      case kTokThinkClose:
        return "</think>";
      case kTokToolCall:
        return "<tool_call>";
      case kTokSpace:
        return " ";
      case kTokWrapCue:
        return std::string(gufo::server::kReasoningLoopWrapCue);
      case kTokLoopChunk:
        return std::string(kLoopChunkText);
      case kTokAnswer:
        return "FINAL_ANSWER";
      case kTokEos:
        return "";
      default:
        return "unique" + std::to_string(token) + " ";
    }
  }

  [[nodiscard]] std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return gufo::server::testing::MakeFakeCacheResources(
        ledger, std::make_unique<gufo::cache::testing::FakeAdapter>(16),
        {.private_blocks = 512,
         .row_backing_bytes = 64,
         .total_row_bytes = 1U << 20});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    return std::make_unique<LoopState>(
        dynamic_cast<gufo::cache::testing::FakeAdapter&>(adapter), slot);
  }

  void ReconcileComponentState(TextRunnerState&, std::size_t) const override {}

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& s = dynamic_cast<LoopState&>(state);
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const auto rows = prompt.subspan(offset, consumed);
    s.adapter.Append(s.slot, rows, rows);
    s.position += consumed;
    s.looping = !prompt.empty() && prompt.front() == 10;
    return {.consumed_tokens = consumed,
            .decode_ready = s.position == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, SamplerState& sampler) const override {
    auto& s = dynamic_cast<LoopState&>(state);
    TextRunnerToken tok = kTokEos;
    if (const auto forced = sampler.ForcedToken()) {
      tok = *forced;
    } else if (s.saw_close) {
      tok = s.emitted_after_close ? kTokEos : kTokAnswer;
    } else if (s.looping) {
      tok = kTokLoopChunk;
    } else {
      tok = static_cast<TextRunnerToken>(kTokUniqueBase + (s.emitted % 3500));
    }
    if (tok == kTokEos)
      return {.stop = true, .token = 0, .piece = {}, .logprobs = std::nullopt};
    return {.stop = false,
            .token = tok,
            .piece = TokenPiece(tok),
            .logprobs = std::nullopt};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<LoopState&>(state);
    s.adapter.Append(s.slot, std::span(&token, 1), std::span(&token, 1));
    ++s.position;
    ++s.emitted;
    if (token == kTokThinkClose)
      s.saw_close = true;
    else if (s.saw_close && token == kTokAnswer)
      s.emitted_after_close = true;
  }

  // Emits 7 tokens per speculative decode step so the 512-token check
  // boundary is crossed mid-step.
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      SamplerState& sampler) const override {
    auto& s = dynamic_cast<LoopState&>(state);
    SamplerState working = sampler;
    TextDecodeStep step;
    const std::size_t count = std::min<std::size_t>(max_tokens, 7);
    for (std::size_t i = 0; i < count; ++i) {
      TextRunnerToken tok = kTokEos;
      if (const auto forced = working.ForcedToken()) {
        tok = *forced;
      } else if (s.saw_close) {
        tok = s.emitted_after_close ? kTokEos : kTokAnswer;
      } else if (s.looping) {
        tok = kTokLoopChunk;
      } else {
        tok = static_cast<TextRunnerToken>(kTokUniqueBase + (s.emitted % 3500));
      }
      if (tok == kTokEos) {
        step.stop = true;
        break;
      }
      working.Accept(tok);
      Advance(state, tok);
      step.selections.push_back({.stop = false,
                                 .token = tok,
                                 .piece = TokenPiece(tok),
                                 .logprobs = std::nullopt});
    }
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    std::vector<TextDecodeStep> steps;
    steps.reserve(decodes.size());
    for (const auto& item : decodes) {
      auto step =
          DecodeStep(item.state.get(), item.max_tokens, item.sampler.get());
      step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                             .physical_width = decodes.size()};
      steps.push_back(std::move(step));
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const LoopState&>(state).position;
  }
};

void TestParseModes() {
  Expect(ParseReasoningLoopRecovery("off") == ReasoningLoopRecovery::kOff,
         "parse off");
  Expect(ParseReasoningLoopRecovery("wrap") == ReasoningLoopRecovery::kWrap,
         "parse wrap");
  Expect(!ParseReasoningLoopRecovery("stop").has_value(), "reject unknown");
  Expect(!ParseReasoningLoopRecovery("").has_value(), "reject empty");
  Expect(std::string_view(
             ReasoningLoopRecoveryName(ReasoningLoopRecovery::kOff)) == "off",
         "name off");
  Expect(std::string_view(
             ReasoningLoopRecoveryName(ReasoningLoopRecovery::kWrap)) == "wrap",
         "name wrap");
}

void TestRepeatCoverage() {
  // Short text under 2,000 words never triggers.
  std::string short_loop;
  for (int i = 0; i < 40; ++i)
    short_loop += kLoopChunkText;
  Expect(ReasoningRepeatCoverage(short_loop) == 0.0,
         "short repeating text below window returns 0.0");

  // Repeated 12-word passages over 2,000+ words hit near-1.0 coverage.
  std::string long_loop;
  for (int i = 0; i < 200; ++i)
    long_loop += (i % 2 == 0)
                     ? "Alpha beta gamma delta epsilon zeta eta theta iota "
                       "kappa lambda mu. "
                     : "alpha BETA gamma delta epsilon zeta eta theta iota "
                       "kappa lambda mu. ";
  Expect(ReasoningRepeatCoverage(long_loop) >= 0.99,
         "case-insensitive repeated passages detect loop");

  // Clean non-repeating long reasoning stays well below threshold.
  std::string clean;
  clean.reserve(32000);
  for (int i = 0; i < 3200; ++i)
    clean += "step" + std::to_string(i) + " ";
  Expect(ReasoningRepeatCoverage(clean) == 0.0,
         "clean unique long reasoning has 0.0 coverage");

  // Periodic character tail (one long word cycling an 11-char pattern).
  std::string periodic;
  while (periodic.size() < 2600)
    periodic += "01234567891";
  Expect(ReasoningRepeatCoverage(periodic) == 1.0,
         "periodic character tail returns 1.0");

  // Non-periodic long single word does not false-trigger.
  std::string non_periodic;
  for (int i = 0; i < 700; ++i)
    non_periodic += std::to_string(i) + "x";
  Expect(ReasoningRepeatCoverage(non_periodic) == 0.0,
         "non-periodic single token returns 0.0");
}

void TestGuardLifecycle() {
  LoopFakeRunner runner;

  // Off mode and content initial states never arm.
  Expect(!ReasoningLoopGuard::Create(ReasoningLoopRecovery::kOff, runner,
                                     InitialOutputState::kReasoning)
              .active(),
         "kOff stays inactive");
  Expect(!ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                     InitialOutputState::kContent)
              .active(),
         "kContent stays inactive");
  Expect(!ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                     InitialOutputState::kContentAfterReasoning)
              .active(),
         "kContentAfterReasoning stays inactive");
  Expect(!ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                     std::nullopt)
              .active(),
         "nullopt initial stays inactive");

  // kAuto ignores blank tokens before <think>, arms on <think>, and disarms
  // on any non-blank non-opener token.
  {
    auto auto_disarm = ReasoningLoopGuard::Create(
        ReasoningLoopRecovery::kWrap, runner, InitialOutputState::kAuto);
    Expect(auto_disarm.active(), "kAuto starts waiting for opener");
    auto_disarm.Observe(kTokSpace, " ");
    Expect(auto_disarm.active(), "kAuto stays armed across blank tokens");
    auto_disarm.Observe(kTokAnswer, "FINAL_ANSWER");
    Expect(!auto_disarm.active(), "kAuto disarms on direct content");
  }
  {
    auto auto_open = ReasoningLoopGuard::Create(
        ReasoningLoopRecovery::kWrap, runner, InitialOutputState::kAuto, 16);
    auto_open.Observe(kTokSpace, " ");
    auto_open.Observe(kTokThinkOpen, "<think>");
    Expect(auto_open.active(), "kAuto opens on <think>");
    SamplerState sampler(SamplingConfig{});
    for (int i = 0; i < 180; ++i) {
      sampler.Accept(kTokLoopChunk);
      auto_open.Observe(kTokLoopChunk, kLoopChunkText);
    }
    Expect(auto_open.MaybeTrigger(sampler), "kAuto triggers after opening");
    Expect(auto_open.triggered() && !auto_open.active(),
           "guard triggers once and disarms");
    Expect(sampler.ForcedToken() == kTokWrapCue,
           "forces wrap cue before </think>");
    Expect(!auto_open.MaybeTrigger(sampler), "never triggers twice");
  }

  // Disarms on </think> token, <tool_call> token, and spelled </think> text.
  for (const auto stopper : {kTokThinkClose, kTokToolCall}) {
    auto g = ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                        InitialOutputState::kReasoning);
    g.Observe(kTokLoopChunk, kLoopChunkText);
    g.Observe(stopper, LoopFakeRunner::TokenPiece(stopper));
    Expect(!g.active(), "disarms on closing control token");
  }
  {
    auto g = ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                        InitialOutputState::kReasoning);
    g.Observe(kTokUniqueBase, "</thi");
    Expect(g.active(), "partial close keeps guard active");
    g.Observe(kTokUniqueBase + 1, "nk>");
    Expect(!g.active(), "spelled </think> across pieces disarms guard");
  }

  // Explicit reasoning_budget already forcing disarms guard without overriding.
  {
    auto g = ReasoningLoopGuard::Create(ReasoningLoopRecovery::kWrap, runner,
                                        InitialOutputState::kReasoning, 16);
    SamplingConfig cfg;
    auto explicit_budget = std::make_shared<ReasoningBudget>();
    explicit_budget->tokens = 0;
    explicit_budget->forced = {kTokThinkClose};
    explicit_budget->ends = {kTokThinkClose};
    cfg.reasoning_budget = explicit_budget;
    SamplerState sampler(cfg);
    Expect(sampler.ForcedToken() == kTokThinkClose,
           "explicit budget already forcing");
    for (int i = 0; i < 180; ++i)
      g.Observe(kTokLoopChunk, kLoopChunkText);
    Expect(!g.MaybeTrigger(sampler), "does not override active forced budget");
    Expect(!g.active() && !g.triggered(), "disarmed cleanly");
    Expect(sampler.ForcedToken() == kTokThinkClose,
           "explicit budget forced token preserved");
  }
}

void TestPoolSerialAndBatchedWrap() {
  auto runner = std::make_shared<LoopFakeRunner>();
  TextRunnerPool pool(runner, 2, std::nullopt, {},
                      ReasoningLoopRecovery::kWrap);

  // Serial speculative decode (7 tokens/step crossing the 512-token boundary).
  {
    auto req =
        pool.Acquire({10}, SamplingConfig{}, {}, {}, false, 0, true, false,
                     nullptr, {}, 0, false, InitialOutputState::kReasoning);
    const auto prefill = req.Prefill(16);
    Expect(prefill.decode_ready, "serial prefill ready");
    std::vector<TextRunnerToken> emitted;
    bool stopped = false;
    for (int step_idx = 0; step_idx < 100 && !stopped; ++step_idx) {
      const auto step = req.DecodeStep(64);
      for (const auto& sel : step.selections)
        emitted.push_back(sel.token);
      stopped = step.stop;
    }
    Expect(stopped, "looping serial request wraps and reaches EOS");
    Expect(req.reasoning_loop_wrapped(), "serial request flagged wrapped");
    Expect(emitted.size() >= 515 && emitted.size() < 540,
           "triggered right at the first 512-token speculative step boundary");
    const std::size_t n = emitted.size();
    Expect(emitted[n - 3] == kTokWrapCue && emitted[n - 2] == kTokThinkClose &&
               emitted[n - 1] == kTokAnswer,
           "emitted wrap cue, </think>, and final answer in order");
    (void)req.Commit();
  }

  // Batched 2-session decode: one looping session + one clean sibling.
  {
    auto loop_req =
        pool.Acquire({10}, SamplingConfig{}, {}, {}, false, 0, true, false,
                     nullptr, {}, 0, false, InitialOutputState::kReasoning);
    auto clean_req =
        pool.Acquire({20}, SamplingConfig{}, {}, {}, false, 0, true, false,
                     nullptr, {}, 0, false, InitialOutputState::kReasoning);
    Expect(
        loop_req.Prefill(16).decode_ready && clean_req.Prefill(16).decode_ready,
        "batched prefills ready");
    const auto plan = pool.SelectDecodePlan(2);
    std::vector<TextRunnerToken> loop_tokens;
    std::vector<TextRunnerToken> clean_tokens;
    bool loop_stopped = false;
    for (int round = 0; round < 90 && !loop_stopped; ++round) {
      std::array<TextRunnerPool::Request*, 2> batch{&loop_req, &clean_req};
      std::array<std::size_t, 2> limits{64, 64};
      const auto steps = pool.DecodeBatch(batch, limits, plan);
      for (const auto& sel : steps[0].selections)
        loop_tokens.push_back(sel.token);
      for (const auto& sel : steps[1].selections)
        clean_tokens.push_back(sel.token);
      loop_stopped = steps[0].stop;
      Expect(!steps[1].stop, "clean sibling stays active");
    }
    Expect(loop_stopped && loop_req.reasoning_loop_wrapped(),
           "batched looping session wrapped and finished");
    Expect(!clean_req.reasoning_loop_wrapped(), "clean sibling never wrapped");
    for (const auto tok : clean_tokens) {
      Expect(tok != kTokWrapCue && tok != kTokThinkClose,
             "clean sibling received zero forced wrap tokens");
    }
    const std::size_t n = loop_tokens.size();
    Expect(loop_tokens[n - 3] == kTokWrapCue &&
               loop_tokens[n - 2] == kTokThinkClose &&
               loop_tokens[n - 1] == kTokAnswer,
           "batched looping session ended with wrap cue, </think>, answer");
    (void)loop_req.Commit();
    (void)clean_req.Cancel();
  }
}

}  // namespace

int main() {
  TestParseModes();
  TestRepeatCoverage();
  TestGuardLifecycle();
  TestPoolSerialAndBatchedWrap();
  std::cout << "reasoning_loop_guard_test passed\n";
  return 0;
}
