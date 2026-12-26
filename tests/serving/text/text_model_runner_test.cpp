#include "src/serving/text/text_model_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <semaphore>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/vision/prompt.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/speculative_settings.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/runtime/constraint/typed_tagged_syntax.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"
#include "tests/support/temporary_directory.hpp"

using gufo::tokenization::kImEnd;
using gufo::tokenization::kImStart;

namespace {

using gufo::server::ChatRequest;
using gufo::server::TextDecodeSelection;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillStep;
using gufo::server::TextRunnerAdvance;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerDiskCacheOptions;
using gufo::server::TextRunnerMeasuredResources;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerRamCacheOptions;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

struct FakeStats {
  bool fail_after_advance{false};
  std::size_t states_created{0};
  std::size_t invalidations{0};
  std::size_t snapshot_restores{0};
  std::size_t snapshot_size_queries{0};
  std::size_t snapshot_captures{0};
  std::size_t cancellation_bindings{0};
  std::size_t cancellation_clears{0};
  std::vector<std::vector<TextRunnerToken>> prepared_prefixes;
  std::vector<std::size_t> prefill_spans;
  std::vector<TextRunnerToken> advanced_tokens;
  std::vector<std::vector<TextRunnerToken>> advanced_batches;
};

// What a checkpoint restores besides the adapter's rows.
struct FakeFrontier {
  std::size_t position{0};
  std::size_t decode_count{0};
  std::optional<TextRunnerToken> frontier;
};

class ObservedAdapter final : public gufo::cache::testing::FakeAdapter {
public:
  explicit ObservedAdapter(std::shared_ptr<FakeStats> stats)
      : FakeAdapter(16), stats_(std::move(stats)) {}
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard& guard) override {
    ++stats_->states_created;
    return FakeAdapter::CreateSlot(guard);
  }
  void BeginRestore(
      gufo::cache::Slot& slot,
      std::span<const gufo::cache::ComponentPosition> positions) override {
    ++stats_->snapshot_restores;
    FakeAdapter::BeginRestore(slot, positions);
  }
  gufo::cache::Completion CapturePrivatePiece(
      const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
      std::size_t offset, std::span<std::byte> bytes,
      gufo::cache::Stream& stream) override {
    if (offset == 0)
      ++stats_->snapshot_captures;
    return FakeAdapter::CapturePrivatePiece(slot, id, offset, bytes, stream);
  }
  bool Invalidate(gufo::cache::Slot& slot) noexcept override {
    ++stats_->invalidations;
    return FakeAdapter::Invalidate(slot);
  }

private:
  std::shared_ptr<FakeStats> stats_;
};

class FakeState final : public TextRunnerState, public FakeFrontier {
public:
  FakeState(std::shared_ptr<FakeStats> stats, std::size_t measured_bytes,
            gufo::cache::testing::FakeAdapter& adapter, gufo::cache::Slot& slot)
      : adapter(adapter),
        slot(slot),
        stats_(std::move(stats)),
        measured_bytes_(measured_bytes) {}

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    cancellation_armed = static_cast<bool>(is_cancelled);
    if (is_cancelled) {
      ++stats_->cancellation_bindings;
    } else {
      ++stats_->cancellation_clears;
    }
  }

  bool cancellation_armed{false};

  void Invalidate() noexcept override {
    (void)adapter.Invalidate(slot);
    static_cast<FakeFrontier&>(*this) = {};
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {
        .per_request_state_bytes = measured_bytes_,
        .temporary_scratch_bytes = 16,
    };
  }

  gufo::cache::testing::FakeAdapter& adapter;
  gufo::cache::Slot& slot;

private:
  std::shared_ptr<FakeStats> stats_;
  std::size_t measured_bytes_;
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

class FakeRunner : public TextModelRunner {
public:
  FakeRunner(std::shared_ptr<FakeStats> stats, std::size_t measured_bytes = 64,
             std::size_t state_capacity_bytes = 256,
             std::size_t retained_snapshot_capacity_bytes = 1U << 25)
      : stats_(std::move(stats)),
        measured_bytes_(measured_bytes),
        state_capacity_bytes_(state_capacity_bytes),
        retained_snapshot_capacity_bytes_(retained_snapshot_capacity_bytes) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "fake-model",
        .state_abi = "fake-state-v1",
        .max_context = 64,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = state_capacity_bytes_,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 16,
        .retained_snapshot_capacity_bytes = retained_snapshot_capacity_bytes_,
        .retained_snapshot_ceiling_bytes = retained_snapshot_ceiling_bytes,
        .requires_device_runtime_lock = false,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
        {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 2,
        },
        {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 4,
        },
        {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 8,
        },
    };
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(text.size());
    for (const char value : text) {
      tokens.push_back(static_cast<unsigned char>(value));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (request.messages.empty()) {
      return std::nullopt;
    }
    return Tokenize(request.messages.front().content);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      text += std::to_string(token);
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return gufo::server::testing::MakeFakeCacheResources(
        ledger, std::make_unique<ObservedAdapter>(stats_),
        {.private_blocks = 512,
         .row_backing_bytes = 64,
         .total_row_bytes = 1U << 20});
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    auto state = std::make_unique<FakeState>(
        stats_, measured_bytes_,
        dynamic_cast<gufo::cache::testing::FakeAdapter&>(adapter), slot);
    Recall(*state);
    return state;
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t) const override {
    Recall(RequireFakeState(state));
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& fake = RequireFakeState(state);
    if (fake.position != prefix.size()) {
      throw std::logic_error("fake retained prefix position mismatch");
    }
    stats_->prepared_prefixes.emplace_back(prefix.begin(), prefix.end());
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || offset >= prompt.size()) {
      throw std::logic_error("invalid fake prefill position");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    stats_->prefill_spans.push_back(consumed);
    const auto rows = prompt.subspan(offset, consumed);
    fake.adapter.Append(fake.slot, rows, rows);
    fake.position += consumed;
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = 90;
    }
    Remember(fake);
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, gufo::sampling::SamplerState&) const override {
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("fake state has no decode frontier");
    }
    if (fake.decode_count == 2) {
      return {
          .stop = true,
          .token = 0,
          .piece = {},
      };
    }
    const TextRunnerToken token =
        *fake.frontier + static_cast<TextRunnerToken>(fake.decode_count);
    return {
        .token = token,
        .piece = std::to_string(token),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& fake = RequireFakeState(state);
    stats_->advanced_tokens.push_back(token);
    fake.adapter.Append(fake.slot, {&token, 1}, {&token, 1});
    ++fake.position;
    ++fake.decode_count;
    Remember(fake);
    if (stats_->fail_after_advance)
      throw std::runtime_error("injected failure after state mutation");
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(advances.size());
    for (const auto& advance : advances) {
      tokens.push_back(advance.token);
    }
    stats_->advanced_batches.push_back(std::move(tokens));
    for (const auto& advance : advances) {
      Advance(advance.state.get(), advance.token);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFakeState(state).position;
  }

protected:
  void Remember(const FakeState& state) const {
    frontiers_[state.adapter.RecurrentHash(state.slot)] = state;
  }
  void Recall(FakeState& state) const {
    const auto found = frontiers_.find(state.adapter.RecurrentHash(state.slot));
    static_cast<FakeFrontier&>(state) =
        found == frontiers_.end() ? FakeFrontier{} : found->second;
  }
  std::shared_ptr<FakeStats> stats_;
  std::size_t measured_bytes_;
  std::size_t state_capacity_bytes_;
  std::size_t retained_snapshot_capacity_bytes_;
  mutable std::unordered_map<std::uint64_t, FakeFrontier> frontiers_;

public:
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;

private:
};

using SnapshotRunner = FakeRunner;

void TestPromptCountingValidatesCapabilitiesBeforeInference() {
  const auto stats = std::make_shared<FakeStats>();
  FakeRunner runner(stats);
  ChatRequest request;
  Expect(!runner.CountPromptTokens(request),
         "unsupported template has no count");
  gufo::tokenization::ChatMessage message;
  message.role = gufo::tokenization::ChatRole::kUser;
  message.content = std::string(runner.Descriptor().max_context + 1, 'x');
  request.messages.push_back(message);
  Expect(runner.CountPromptTokens(request) == message.content.size(),
         "counting accepts text beyond the execution context");
  // A text renderer can ignore images. Counting must reject them first,
  // including images carried by a tool result.
  for (const auto role : {gufo::tokenization::ChatRole::kUser,
                          gufo::tokenization::ChatRole::kTool}) {
    auto& input = request.messages.front();
    input.role = role;
    input.images = {{0, std::make_shared<const std::vector<std::uint8_t>>(
                            std::initializer_list<std::uint8_t>{1})}};
    bool rejected = false;
    try {
      (void)runner.CountPromptTokens(request);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected,
           "text-only counting rejects images instead of dropping them");
  }
  Expect(stats->states_created == 0 && stats->prefill_spans.empty() &&
             stats->advanced_tokens.empty(),
         "counting never creates execution state or runs inference");
}

void TestBoundedPrefillDecodeAndPrefixReuse() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SnapshotRunner>(stats);
  TextRunnerPool pool(runner, 1);

  Expect(pool.runner().Descriptor().model_id == "fake-model",
         "pool exposes the validated runner");
  Expect(pool.capacity() == 1, "pool exposes its bounded capacity");

  {
    auto request = pool.Acquire({1, 2, 3, 4});
    Expect(static_cast<bool>(request), "cold request acquires state");
    Expect(!request.cache_hit(), "first request is a miss");
    Expect(request.cached_prompt_tokens() == 0,
           "cold request starts at token zero");

    const auto first = request.Prefill(2);
    Expect(first.consumed_tokens == 2 && !first.decode_ready,
           "first prefill obeys its input budget");
    const auto second = request.Prefill(8);
    Expect(second.consumed_tokens == 2 && second.decode_ready,
           "second prefill reaches the decode frontier");

    const auto token_0 = request.SelectNext();
    Expect(!token_0.stop && token_0.token == 90,
           "first frontier token is selected");
    request.Advance();
    const auto token_1 = request.SelectNext();
    Expect(!token_1.stop && token_1.token == 91,
           "second frontier token is selected");
    request.Advance();
    Expect(request.SelectNext().stop,
           "runner reports an explicit stop boundary");
    request.Commit();
  }

  {
    auto extension = pool.Acquire({1, 2, 3, 4, 90, 91, 7, 8});
    Expect(extension.cache_hit(), "exact extension reuses opaque state");
    Expect(extension.cached_prompt_tokens() == 6,
           "cache boundary includes advanced decode tokens");
    Expect(
        stats->prepared_prefixes ==
            std::vector<std::vector<TextRunnerToken>>({{1, 2, 3, 4, 90, 91}}),
        "runner prepares retained metadata before suffix prefill");
    const auto suffix = extension.Prefill(16);
    Expect(suffix.consumed_tokens == 2 && suffix.decode_ready,
           "only the uncached suffix is prefetched");
    extension.Invalidate();
  }

  Expect(stats->prefill_spans == std::vector<std::size_t>({2, 2, 2}),
         "runner receives deterministic bounded prefill work units");
  Expect(stats->advanced_tokens == std::vector<TextRunnerToken>({90, 91}),
         "runner receives one decode advance per emitted token");
}

/// A long leading system message gets a branch point at its end, so the
/// next conversation repeating it resumes there. A read-only request and a
/// disabled cache plan none, so their first prefill pass is not split.
void TestSharedPrefixCheckpoint() {
  class LongRunner final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
      auto descriptor = FakeRunner::Descriptor();
      descriptor.max_context = 2048;
      return descriptor;
    }
  };
  const auto prefill = [](TextRunnerPool& pool,
                          std::vector<TextRunnerToken> prompt, bool capture) {
    const gufo::sampling::SamplingConfig sampling;
    auto request = pool.Acquire(std::move(prompt), sampling, {}, {}, true, 0,
                                true, true, nullptr, {}, 0, capture, {}, 1100);
    while (!request.Prefill(4096).decode_ready) {
    }
    request.Commit();
  };
  const std::vector<TextRunnerToken> prompt(1200, 7);
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<LongRunner>(stats), 1);
    prefill(pool, prompt, true);
    Expect(stats->prefill_spans == std::vector<std::size_t>({1100, 100}),
           "the first prefill pass ends at the shared prefix");
    auto repeated = prompt;
    repeated.resize(1100);
    repeated.resize(1250, 9);  // the same instructions, a new message
    auto next = pool.Acquire(repeated);
    Expect(next.cached_prompt_tokens() == 1100,
           "a new conversation resumes at the shared prefix's end");
    next.Invalidate();
  }
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<LongRunner>(stats), 1);
    prefill(pool, prompt, false);
    Expect(stats->prefill_spans == std::vector<std::size_t>({1200}),
           "a read-only request does not split its pass for a branch point");
  }
  {
    auto stats = std::make_shared<FakeStats>();
    TextRunnerPool pool(std::make_shared<LongRunner>(stats), 1, std::nullopt,
                        TextRunnerRamCacheOptions{.enabled = false});
    prefill(pool, prompt, true);
    Expect(stats->prefill_spans == std::vector<std::size_t>({1200}),
           "a disabled cache does not split the pass for a branch point");
  }
}

void TestAbandonedRequestRollsBackState() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  std::size_t before_release = 0;
  {
    auto request = pool.Acquire({4, 5, 6});
    (void)request.Prefill(3);
    before_release = stats->invalidations;
  }
  Expect(stats->invalidations > before_release,
         "abandoned request invalidates partially executed state");

  auto retry = pool.Acquire({4, 5, 6, 7});
  Expect(!retry.cache_hit(), "rolled-back state is not reusable");
  retry.Invalidate();
}

void TestRequestBindsAndClearsCancellation() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  auto request = pool.Acquire({4, 5, 6}, [] { return false; });
  Expect(stats->cancellation_bindings == 1,
         "request binds its cancellation check to opaque state");
  request.Invalidate();
  Expect(stats->cancellation_clears >= 1,
         "request clears its cancellation check before releasing state");
}

void TestBatchedAdvancePreservesIndependentRequests() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 2);

  auto first = pool.Acquire({1});
  auto second = pool.Acquire({2});
  Expect(first.Prefill(1).decode_ready && second.Prefill(1).decode_ready,
         "independent requests reach their decode frontiers");
  Expect(first.SelectNext().token == 90 && second.SelectNext().token == 90,
         "independent requests select their pending tokens");

  const auto plan = pool.SelectDecodePlan(2);
  Expect(
      plan.kind == TextExecutionPlanKind::kBatched && plan.physical_width == 2,
      "two ready requests select W=2");

  std::array<TextRunnerPool::Request*, 2> requests{&first, &second};
  pool.AdvanceBatch(requests, plan);
  Expect(stats->advanced_batches ==
             std::vector<std::vector<TextRunnerToken>>{{90, 90}},
         "one batched runner call receives both request tokens");

  Expect(first.SelectNext().token == 91 && second.SelectNext().token == 91,
         "batched advance independently updates both request states");
  first.Invalidate();
  second.Invalidate();
}

void TestDecodeSubmissionRows() {
  namespace metrics = gufo::server::testing;
  constexpr auto name = "gufo_decode_submission_rows";
  const auto count = metrics::HistogramCount(name);
  const auto sum = metrics::HistogramSum(name);
  const auto bucket = [](int limit) {
    return metrics::Unsigned("gufo_decode_submission_rows_bucket{le=\"" +
                             std::to_string(limit) + "\"}");
  };
  const auto singles = bucket(1);
  const auto small = bucket(4);
  const auto total = bucket(8);

  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<FakeRunner>(stats, 64, 1024), 8);
  const auto plan = pool.SelectDecodePlan(8);
  TextRunnerToken prompt = 0;
  for (const auto width : {8U, 8U, 4U, 1U}) {
    std::vector<TextRunnerPool::Request> requests;
    std::vector<TextRunnerPool::Request*> rows;
    requests.reserve(width);
    for (std::size_t i = 0; i < width; ++i) {
      auto& request = requests.emplace_back(pool.Acquire({++prompt}));
      Expect(request.Prefill(1).decode_ready && !request.SelectNext().stop,
             "row ready to advance");
      rows.push_back(&request);
    }
    if (width == 1) {
      requests.front().Advance();
    } else {
      // The four-row submission also uses the width-eight plan.
      pool.AdvanceBatch(rows, plan);
    }
  }
  Expect(metrics::HistogramCount(name) - count == 4 &&
             metrics::HistogramSum(name) - sum == 21,
         "count each advance once and sum the rows submitted to the runner");
  Expect(bucket(1) - singles == 1 && bucket(4) - small == 2 &&
             bucket(8) - total == 4,
         "bucket submitted rows independently of the plan width");
}

void TestReasoningDelimitersFollowTheRunner() {
  class MarkupRunner final : public FakeRunner {
  public:
    MarkupRunner(std::optional<gufo::ext::ReasoningTags> tags,
                 std::optional<gufo::ext::ReasoningMarkup> markup)
        : FakeRunner(std::make_shared<FakeStats>()),
          tags_(std::move(tags)),
          markup_(std::move(markup)) {}
    gufo::ext::ReasoningTags ReasoningBudgetTags() const override {
      return tags_ ? *tags_ : FakeRunner::ReasoningBudgetTags();
    }
    gufo::ext::ReasoningMarkup ReasoningDelimiters() const override {
      return markup_ ? *markup_ : FakeRunner::ReasoningDelimiters();
    }

  private:
    std::optional<gufo::ext::ReasoningTags> tags_;
    std::optional<gufo::ext::ReasoningMarkup> markup_;
  };
  using Markup = gufo::ext::ReasoningMarkup;
  Expect(MarkupRunner({}, {}).ReasoningDelimiters() ==
             Markup{"<think>", "</think>"},
         "the default delimiters are the classic think pair");
  Expect(MarkupRunner(
             gufo::ext::ReasoningTags{
                 "<think>", "\n</think>", {"</think>", "<tool_call>"}},
             {})
                 .ReasoningDelimiters() == Markup{"<think>", "</think>"},
         "default delimiters follow the first budget end, not the forced text");
  Expect(MarkupRunner(gufo::ext::ReasoningTags{"<a>", "<b>", {"<b>"}}, {})
                 .ReasoningDelimiters() == Markup{"<a>", "<b>"},
         "default delimiters follow the declared budget tags");
  Expect(MarkupRunner(gufo::ext::ReasoningTags{}, {}).ReasoningDelimiters() ==
             Markup{"<think>", "</think>"},
         "undeclared budget tags keep the classic framing");
  const Markup custom{"[[ponder>>\n", "<<ponder]]"};
  Expect(MarkupRunner({}, custom).ReasoningDelimiters() == custom,
         "a runner declares multi-token delimiters beyond its budget tags");
  bool rejected = false;
  try {
    TextRunnerPool pool(
        std::make_shared<MarkupRunner>(std::nullopt, Markup{"<a>", ""}), 1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "an empty close delimiter is rejected at load");
  rejected = false;
  try {
    TextRunnerPool pool(
        std::make_shared<MarkupRunner>(std::nullopt, Markup{"\n<a>", "</a>"}),
        1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "an open delimiter with leading whitespace is rejected");

  // An automatic budget waits for the output's own opener, ignoring the
  // opener of an earlier turn in the prompt.
  class BudgetRunner final : public FakeRunner {
  public:
    BudgetRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    gufo::ext::ReasoningTags ReasoningBudgetTags() const override {
      return {"7", "8", {"8"}};
    }
    std::vector<TextRunnerToken> TokenizeControl(
        std::string_view text) const override {
      return {static_cast<TextRunnerToken>(text.front() - '0')};
    }
  };
  const BudgetRunner budget_runner;
  const std::vector<TextRunnerToken> prompt{1, 7, 2};
  const auto automatic = budget_runner.BuildReasoningBudget(
      4, prompt, gufo::ext::InitialOutputState::kAuto);
  Expect(automatic && automatic->opener == 7 && automatic->prompt.empty(),
         "an automatic budget starts at the output's opener");
  const auto opened = budget_runner.BuildReasoningBudget(4, prompt);
  Expect(opened && !opened->opener &&
             opened->prompt == std::vector<TextRunnerToken>{2},
         "a prompt-opened budget counts the prompt's open block");
  const std::vector<TextRunnerToken> history{7, 2, 8, 1};
  const auto closed = budget_runner.BuildReasoningBudget(4, history);
  Expect(closed && closed->prompt.empty(),
         "a closed history block consumes no budget");
}

void TestResourceClaimsAreValidatedBeforeAllocation() {
  auto stats = std::make_shared<FakeStats>();
  std::string message;
  try {
    auto runner = std::make_shared<FakeRunner>(stats, 64, 159);
    TextRunnerPool pool(runner, 2);
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  Expect(!message.empty(), "aggregate request-state claim must fit capacity");
  Expect(message.find("2 sessions at 64-token context") != std::string::npos &&
             message.find("need 80 bytes") != std::string::npos &&
             message.find("only 159 bytes") != std::string::npos &&
             message.find("at most 1 session fits") != std::string::npos,
         "capacity rejection reports the claim and the sessions that fit");
  Expect(stats->states_created == 0,
         "invalid resource claim is rejected before state allocation");
}

std::size_t RegularFiles(const std::filesystem::path& directory) {
  std::size_t files = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(directory))
    files += entry.is_regular_file();
  return files;
}

/// A client that rewrites the assistant turn, as one that drops reasoning
/// does, diverges after the previous turn's stable boundary. Each warm turn
/// must therefore checkpoint its own boundary: if only the reused frontier is
/// retained, every later turn falls back to the same early position and the
/// re-prefilled tail grows for the rest of the conversation.
/// Evicting a retained prefix because the entry table is full is not routine:
/// it means the server is configured below its workload and is doing avoidable
/// full re-prefills. It must be visible, unlike exact replacement.
void TestRamCacheOptionParsing() {
  using gufo::server::ParseRamCacheOption;
  std::string error;
  const auto off = ParseRamCacheOption("off", &error);
  Expect(off && !off->enabled, "off disables the RAM cache");
  const auto automatic = ParseRamCacheOption("0", &error);
  Expect(automatic && automatic->enabled && automatic->capacity_bytes == 0,
         "0 still selects the automatic budget");
  const auto explicit_bytes = ParseRamCacheOption("17179869184", &error);
  Expect(explicit_bytes && explicit_bytes->enabled &&
             explicit_bytes->capacity_bytes == std::size_t{16} << 30,
         "a byte count is an explicit budget");
  for (const std::string_view bad :
       {"", "OFF", "Off", " off", "off ", "none", "-1", "+5", "1.5", "16G",
        "0x10", "99999999999999999999999"}) {
    error.clear();
    Expect(!ParseRamCacheOption(bad, &error),
           "an unclear value is rejected: " + std::string(bad));
    Expect(error.find("off") != std::string::npos &&
               error.find("--cache-ram-bytes") != std::string::npos,
           "the error names the option and the off value");
  }
  Expect(!ParseRamCacheOption("nope", nullptr),
         "a caller may ignore the error text");
}

/// Off keeps no snapshot at all: nothing is captured or refused, the log says
/// so, and a session still reuses its own live state.
void TestMeminfoAvailableExcludesFreeCma() {
  using gufo::server::MeminfoAvailableBytes;
  constexpr std::uint64_t kib = 1024;
  // Ubuntu 26.04's KHO scratch reports free CMA pages with CmaTotal 0.
  Expect(MeminfoAvailableBytes("MemTotal:       131072000 kB\n"
                               "MemAvailable:   100000000 kB\n"
                               "CmaTotal:               0 kB\n"
                               "CmaFree:         13034628 kB\n") ==
             (100000000 - 13034628) * kib,
         "free CMA pages are not available for snapshots");
  Expect(MeminfoAvailableBytes("MemAvailable:   8000000 kB\n") == 8000000 * kib,
         "MemAvailable is used unchanged without a CmaFree line");
  Expect(
      MeminfoAvailableBytes("CmaFree:  9000 kB\nMemAvailable:  4000 kB\n") == 0,
      "free CMA beyond MemAvailable saturates at zero");
  Expect(!MeminfoAvailableBytes("MemTotal:  4000 kB\nCmaFree:  10 kB\n"),
         "missing MemAvailable keeps the caller's fallback");
}

void TestMeminfoByteRange() {
  constexpr std::uint64_t first_overflow = std::uint64_t{1} << 54;
  constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
  const auto meminfo = [](std::uint64_t available, std::uint64_t cma_free) {
    return "MemAvailable: " + std::to_string(available) +
           " kB\nCmaFree: " + std::to_string(cma_free) + " kB\n";
  };

  const auto boundary = meminfo(first_overflow, first_overflow - 1);
  const auto sample = gufo::ext::MeminfoSample(boundary);
  Expect(sample && sample->available == max_bytes &&
             sample->cma_free == max_bytes - 1023,
         "only the unrepresentable byte count saturates");
  Expect(gufo::ext::MeminfoAvailableBytes(boundary) == 1024,
         "preserve a KiB of usable memory across the byte limit");

  const auto above = meminfo(first_overflow + 1, first_overflow);
  const auto large = gufo::ext::MeminfoSample(above);
  Expect(large && large->available == max_bytes && large->cma_free == max_bytes,
         "both oversized sample fields saturate");
  Expect(gufo::ext::MeminfoAvailableBytes(above) == 1024,
         "subtract free CMA before converting the difference to bytes");
  Expect(
      gufo::ext::MeminfoAvailableBytes(meminfo(first_overflow, 0)) == max_bytes,
      "an unrepresentable difference saturates");
  Expect(gufo::ext::MeminfoAvailableBytes(
             meminfo(first_overflow - 1, first_overflow)) == 0,
         "free CMA above available memory leaves zero usable bytes");
}

/// The host reserve and free CMA pages overlap (#1198): the OS keeps its
/// reserve in pages pins cannot take, so the ceiling subtracts the larger of
/// the two, never their sum, and still never counts CMA pages as pinnable.
/// --cache-ram-reserve-bytes replaces the 4 GiB reserve, and the automatic
/// budget becomes everything above it instead of half.
void TestConfiguredHostReserve() {
  using gufo::ext::HostMemorySample;
  using gufo::ext::HostReserveShortfallBytes;
  using gufo::ext::SnapshotBudgetBytes;
  using gufo::ext::SnapshotCeilingBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  const HostMemorySample host{.available = 100 * gib};
  const auto default_floor = gufo::mem::HostFreeFloorBytes();
  Expect(!gufo::mem::HostReserveConfigured() &&
             gufo::mem::HostReserveBytes() == 4 * gib,
         "the reserve defaults to 4 GiB");
  Expect(SnapshotBudgetBytes(host) == 50 * gib,
         "without a reserve the automatic budget is half");

  gufo::mem::SetHostReserveBytes(16 * gib);
  Expect(gufo::mem::HostReserveConfigured() &&
             gufo::mem::HostReserveBytes() == 16 * gib,
         "the configured reserve applies");
  Expect(SnapshotCeilingBytes(host) == 84 * gib &&
             SnapshotBudgetBytes(host) == 84 * gib,
         "a configured reserve leaves the rest to the cache");
  Expect(HostReserveShortfallBytes(HostMemorySample{.available = 10 * gib}) ==
             6 * gib,
         "pressure is measured against the configured reserve");
  Expect(gufo::mem::HostFreeFloorBytes() == default_floor + 12 * gib,
         "a larger reserve raises the growth floor");

  gufo::mem::SetHostReserveBytes(1 * gib);
  Expect(SnapshotBudgetBytes(host) == 99 * gib,
         "a small reserve gives the cache nearly all available RAM");
  Expect(gufo::mem::HostFreeFloorBytes() == default_floor,
         "a smaller reserve keeps the free-page floor");

  gufo::mem::SetHostReserveBytes(std::nullopt);
  Expect(!gufo::mem::HostReserveConfigured() &&
             SnapshotBudgetBytes(host) == 50 * gib,
         "clearing the reserve restores the default");
}

/// CMA pages that hold page cache are no more pinnable than free ones
/// (#2096). The DeepSeek V4.1 Flash report: 8.7 GiB of KHO scratch, CmaTotal
/// 0, held 8.2 GiB of page cache at the load, which MemAvailable counted, so
/// the streamed expert cache grew into the memory images still needed.
void TestPinnableExcludesCmaPageCache() {
  using gufo::ext::CmaPageCacheBytes;
  using gufo::ext::HostMemorySample;
  using gufo::ext::MeminfoAvailableBytes;
  using gufo::ext::MeminfoSample;
  using gufo::ext::PinnableBytes;
  using gufo::ext::SnapshotCeilingBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  constexpr std::uint64_t kib = 1024;

  const auto parsed = MeminfoSample(
      "MemTotal:       131144000 kB\n"
      "MemAvailable:   111664788 kB\n"
      "Active(file):     2000000 kB\n"
      "Inactive(file):   9000000 kB\n"
      "CmaTotal:               0 kB\n"
      "CmaFree:           515472 kB\n");
  Expect(parsed && parsed->file == 11000000 * kib &&
             parsed->cma_free == 515472 * kib &&
             parsed->cma_area == 515472 * kib,
         "file pages parse; KHO scratch's area is at least its free pages");
  Expect(CmaPageCacheBytes(*parsed) == 0,
         "text alone cannot tell how much page cache KHO scratch holds");

  // Once this process has seen the scratch drain (SampleHostMemory), its
  // used pages count as CMA pages too, as far as page cache reaches.
  HostMemorySample learned = *parsed;
  learned.cma_area = 35 * gib / 4;  // 8.75 GiB
  const std::uint64_t cma_cache = learned.cma_area - learned.cma_free;
  Expect(CmaPageCacheBytes(learned) == cma_cache,
         "used CMA pages may all hold page cache");
  Expect(PinnableBytes(learned) == learned.available - learned.cma_area,
         "neither free nor cached CMA pages are pinnable");
  Expect(SnapshotCeilingBytes(learned) == learned.available - learned.cma_area,
         "CMA pages beyond the reserve keep the reserve");
  learned.file = 1 * gib;
  Expect(CmaPageCacheBytes(learned) == 1 * gib &&
             PinnableBytes(learned) ==
                 learned.available - learned.cma_free - 1 * gib,
         "CMA pages hold no more page cache than the host has");

  // The failure: the scratch drained to 8.83 GiB free, the GPU took the rest.
  HostMemorySample drained{.available = 8 * gib,
                           .cma_free = 8 * gib,
                           .cma_area = 9 * gib,
                           .file = 4 * gib};
  Expect(PinnableBytes(drained) == 0,
         "a host whose available memory is all CMA pages has none to pin");

  // Without CMA, or with all of it free, nothing changes.
  const HostMemorySample none{.available = 40 * gib, .file = 20 * gib};
  Expect(CmaPageCacheBytes(none) == 0 && PinnableBytes(none) == 40 * gib,
         "no CMA area leaves page cache available");
  const HostMemorySample free_area{.available = 40 * gib,
                                   .cma_free = 8 * gib,
                                   .cma_area = 8 * gib,
                                   .file = 20 * gib};
  Expect(PinnableBytes(free_area) == 32 * gib,
         "an all-free CMA area is subtracted once");

  // A registered CMA area is known from CmaTotal without draining.
  Expect(MeminfoAvailableBytes("MemAvailable:   10485760 kB\n"
                               "Inactive(file):  8388608 kB\n"
                               "CmaTotal:        4194304 kB\n"
                               "CmaFree:         1048576 kB\n") == 6 * gib,
         "CmaTotal bounds the page cache in CMA pages");
  Expect(MeminfoAvailableBytes("MemAvailable:   10485760 kB\n"
                               "Active(file):    1048576 kB\n"
                               "CmaTotal:        4194304 kB\n"
                               "CmaFree:         1048576 kB\n") == 8 * gib,
         "page cache bounds it when there is less");

  const auto live = gufo::ext::SampleHostMemory();
  Expect(live.cma_area >= live.cma_free,
         "a live sample's CMA area covers its free pages");
}

void TestSnapshotCeilingOverlapsCmaWithReserve() {
  using gufo::ext::HostMemorySample;
  using gufo::ext::MeminfoSample;
  using gufo::ext::PinnableBytes;
  using gufo::ext::SnapshotBudgetBytes;
  using gufo::ext::SnapshotCeilingBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  constexpr std::uint64_t reserve = gufo::server::kHostSnapshotHeadroomBytes;
  // A cold boot on Ubuntu 26.04: 8.74 GiB of KHO scratch reported as CmaFree.
  const auto parsed = MeminfoSample(
      "MemTotal:       131072000 kB\n"
      "MemAvailable:    9437184 kB\n"
      "CmaTotal:               0 kB\n"
      "CmaFree:         9164288 kB\n");
  Expect(parsed && parsed->available == 9437184ULL * 1024 &&
             parsed->cma_free == 9164288ULL * 1024,
         "MemAvailable and CmaFree parse in bytes");
  Expect(
      parsed->cgroup_available == std::numeric_limits<std::uint64_t>::max() &&
          parsed->outstanding == 0,
      "parsed meminfo has no cgroup limit or outstanding state");
  Expect(!MeminfoSample("MemTotal: 4000 kB\nCmaFree: 10 kB\n"),
         "missing MemAvailable keeps the caller's fallback");
  Expect(MeminfoSample("MemAvailable: 8 kB\n")->cma_free == 0,
         "no CmaFree line means no free CMA pages");

  // 40 GiB available, 8 GiB of it free CMA: pins may take 32 GiB, the OS
  // keeps the 8 GiB of CMA pages, which covers its 4 GiB reserve.
  HostMemorySample kho{.available = 40 * gib, .cma_free = 8 * gib};
  Expect(SnapshotCeilingBytes(kho) == 32 * gib,
         "free CMA pages larger than the reserve are subtracted once");
  Expect(PinnableBytes(kho) == 32 * gib && SnapshotBudgetBytes(kho) == 16 * gib,
         "the automatic budget stays half of the non-CMA pages");
  // Less free CMA than the reserve: the reserve decides.
  HostMemorySample small{.available = 40 * gib, .cma_free = 1 * gib};
  Expect(SnapshotCeilingBytes(small) == 40 * gib - reserve,
         "a reserve larger than free CMA is subtracted once");
  // Without CMA the ceiling is unchanged from before #1198.
  HostMemorySample none{.available = 40 * gib};
  Expect(SnapshotCeilingBytes(none) == 36 * gib,
         "no CMA leaves available minus the reserve");
  // CmaFree beyond MemAvailable leaves nothing for pins.
  HostMemorySample over{.available = 4 * gib, .cma_free = 9 * gib};
  Expect(SnapshotCeilingBytes(over) == 0 && PinnableBytes(over) == 0,
         "free CMA beyond MemAvailable saturates at zero");

  // A cgroup limit gives no CMA credit: its own reserve applies in full.
  HostMemorySample limited = kho;
  limited.cgroup_available = 20 * gib;
  Expect(SnapshotCeilingBytes(limited) == 20 * gib - reserve,
         "a cgroup limit keeps the full reserve below it");
  Expect(PinnableBytes(limited) == 20 * gib,
         "a cgroup limit bounds pinnable memory");
  limited.cgroup_available = 2 * gib;
  Expect(SnapshotCeilingBytes(limited) == 0,
         "a cgroup below the reserve leaves no ceiling");

  // Outstanding state comes off after the reserve, as before.
  HostMemorySample promised = kho;
  promised.outstanding = 10 * gib;
  Expect(SnapshotCeilingBytes(promised) == 22 * gib &&
             PinnableBytes(promised) == 22 * gib,
         "outstanding state is promised away");
  promised.outstanding = 50 * gib;
  Expect(SnapshotCeilingBytes(promised) == 0 && PinnableBytes(promised) == 0,
         "outstanding state beyond available saturates at zero");

  // The shortfall below the reserve (#932): memory in use, not promises.
  using gufo::ext::HostReserveShortfallBytes;
  Expect(HostReserveShortfallBytes(none) == 0 &&
             HostReserveShortfallBytes(kho) == 0,
         "a host above its reserve has no shortfall");
  HostMemorySample pressed{.available = 3 * gib};
  Expect(HostReserveShortfallBytes(pressed) == reserve - 3 * gib,
         "a host below its reserve is short by the difference");
  pressed.cma_free = 2 * gib;
  Expect(HostReserveShortfallBytes(pressed) == reserve - 3 * gib,
         "free CMA within the reserve does not deepen it");
  HostMemorySample kho_full{.available = 9 * gib, .cma_free = 8 * gib};
  Expect(HostReserveShortfallBytes(kho_full) == 0,
         "a full cache on a KHO host leaves its reserve in CMA pages");
  kho_full.available = 7 * gib;
  Expect(HostReserveShortfallBytes(kho_full) == 1 * gib,
         "free CMA larger than the reserve is the reserve");
  HostMemorySample owed{.available = 10 * gib, .outstanding = 30 * gib};
  Expect(HostReserveShortfallBytes(owed) == 0,
         "state promised to sessions is not memory in use");
  HostMemorySample contained = kho;
  contained.cgroup_available = 0;
  Expect(HostReserveShortfallBytes(contained) == 0,
         "a cgroup limit does not make a shortfall: state pages ignore it");

  // The refusal log names each figure and the ceiling.
  const auto text = gufo::ext::DescribeHostMemory(kho);
  Expect(text.find("host_available_bytes=" + std::to_string(40 * gib)) !=
                 std::string::npos &&
             text.find("cma_free_bytes=" + std::to_string(8 * gib)) !=
                 std::string::npos &&
             text.find("host_reserve_bytes=" + std::to_string(reserve)) !=
                 std::string::npos &&
             text.find("host_ceiling_bytes=" + std::to_string(32 * gib)) !=
                 std::string::npos &&
             text.find("cgroup_available_bytes") == std::string::npos,
         "the description names available, CMA, reserve and ceiling");
  Expect(gufo::ext::DescribeHostMemory(limited).find("cgroup_available_bytes=" +
                                                     std::to_string(2 * gib)) !=
             std::string::npos,
         "a cgroup limit is described when present");
}

/// Under a memory cgroup, session state (GTT) is budgeted where the kernel
/// charges it (#2030). Readings follow the report: Strix Halo with 188 GiB of
/// RAM and a 172 GiB GTT limit, gufo in an LXC container with
/// memory.max = 72 GiB whose /proc/meminfo is LXCFS's view of the cgroup.
void TestSnapshotCeilingBudgetsStateWhereCharged() {
  using gufo::ext::HostMemorySample;
  using gufo::ext::PinnableBytes;
  using gufo::ext::SnapshotCeilingBytes;
  using gufo::ext::SnapshotCeilingTerms;
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  constexpr auto unbounded = std::numeric_limits<std::uint64_t>::max();
  constexpr std::uint64_t reserve = gufo::server::kHostSnapshotHeadroomBytes;

  // No cgroup limit: GTT figures and the charge answer change nothing.
  HostMemorySample host{.available = 100 * gib, .outstanding = 40 * gib};
  const auto host_ceiling = SnapshotCeilingBytes(host);
  Expect(host_ceiling == 100 * gib - reserve - 40 * gib,
         "without a cgroup the ceiling is available less reserve and state");
  HostMemorySample host_gtt = host;
  host_gtt.gtt_total = 172 * gib;
  host_gtt.gtt_used = 171 * gib;
  host_gtt.gtt_charged = false;
  host_gtt.meminfo_is_cgroup_view = true;
  Expect(SnapshotCeilingBytes(host_gtt) == host_ceiling &&
             PinnableBytes(host_gtt) == PinnableBytes(host),
         "without a cgroup limit GTT and the charge answer are ignored");
  const auto host_terms = SnapshotCeilingTerms(host_gtt, reserve);
  Expect(host_terms.cgroup == unbounded && host_terms.gtt == unbounded,
         "without a cgroup only the host term applies");

  // memory.max = 72 GiB, at admission: 44,854 MiB promised to sessions,
  // the container's cgroup room 63,916 MiB. Today's ceiling comes out at the
  // reported 14.6 GiB, trimming a 32 GiB request.
  HostMemorySample lxc{.available = 72817 * mib,
                       .outstanding = 44854 * mib,
                       .total = 72 * gib,
                       .meminfo_is_cgroup_view = true,
                       .cgroup_limit = 72 * gib,
                       .gtt_total = 172 * gib,
                       .gtt_used = 60 * gib};
  lxc.cgroup_available = 63916 * mib;
  Expect(SnapshotCeilingBytes(lxc) == 14966 * mib,
         "until the charge is measured, state comes off the cgroup room");
  HostMemorySample charged = lxc;
  charged.gtt_charged = true;
  Expect(SnapshotCeilingBytes(charged) == 14966 * mib,
         "a kernel that charges GTT keeps today's subtraction");

  HostMemorySample uncharged = lxc;
  uncharged.gtt_charged = false;
  const auto terms = SnapshotCeilingTerms(uncharged, reserve);
  Expect(terms.host == unbounded,
         "the container's MemAvailable is the cgroup's, not the host's");
  Expect(terms.cgroup == 63916 * mib - reserve,
         "state not charged to the cgroup leaves its room to the cache");
  Expect(terms.gtt == 172 * gib - 60 * gib - reserve - 44854 * mib,
         "state is budgeted against GTT headroom instead");
  Expect(SnapshotCeilingBytes(uncharged) == 63916 * mib - reserve &&
             SnapshotCeilingBytes(uncharged) >= 32 * gib,
         "the 72 GiB container grants the 32 GiB request");
  Expect(PinnableBytes(uncharged) == 63916 * mib,
         "pinnable memory follows the same terms without the reserve");

  // A systemd scope: /proc/meminfo is the host's, so MemAvailable still
  // bounds state there.
  HostMemorySample scope = uncharged;
  scope.meminfo_is_cgroup_view = false;
  scope.available = 50 * gib;
  Expect(SnapshotCeilingBytes(scope) == 50 * gib - reserve - 44854 * mib,
         "host MemAvailable less state still bounds a scope");

  // Overcommit: a 172 GiB container sees far more than the host has; the
  // host's other GPU servers hold GTT the container cannot see otherwise.
  HostMemorySample roomy{.available = 140 * gib,
                         .total = 172 * gib,
                         .meminfo_is_cgroup_view = true,
                         .cgroup_limit = 172 * gib,
                         .gtt_total = 172 * gib,
                         .gtt_used = 160 * gib,
                         .gtt_charged = false};
  roomy.cgroup_available = 140 * gib;
  Expect(SnapshotCeilingBytes(roomy) == 8 * gib,
         "GTT headroom clamps an overcommitted container");
  roomy.gtt_charged = true;
  Expect(SnapshotCeilingBytes(roomy) == 8 * gib,
         "GTT headroom clamps whether or not GTT is charged");
  roomy.gtt_charged = std::nullopt;
  roomy.outstanding = 6 * gib;
  Expect(
      SnapshotCeilingBytes(roomy) == 2 * gib && PinnableBytes(roomy) == 6 * gib,
      "outstanding state comes off GTT headroom");
  roomy.gtt_total = 0;
  Expect(SnapshotCeilingBytes(roomy) == 140 * gib - reserve - 6 * gib,
         "without GTT figures the cgroup and host terms decide");

  // A Kubernetes pod (#2159): memory.max = 93 GiB, /proc/meminfo the host's,
  // 20 GiB of GTT with 15.6 GiB used by session state. A heap that small
  // leaves the caches in pinned and managed host memory, which the GTT
  // figures do not count, so free GTT does not bound them.
  HostMemorySample pod{.available = 102 * gib,
                       .total = 128 * gib,
                       .cgroup_limit = 93 * gib,
                       .gtt_total = 20 * gib,
                       .gtt_used = 15613 * mib,
                       .gtt_charged = false};
  pod.cgroup_available = 92 * gib;
  const auto pod_terms = SnapshotCeilingTerms(pod, reserve);
  Expect(pod_terms.gtt == unbounded,
         "with the host's /proc/meminfo free GTT does not bound host memory");
  Expect(SnapshotCeilingBytes(pod) == 92 * gib - reserve &&
             PinnableBytes(pod) == 92 * gib,
         "the pod's caches get its cgroup room");
  pod.gtt_charged = std::nullopt;
  pod.outstanding = 4 * gib;
  Expect(SnapshotCeilingBytes(pod) == 92 * gib - reserve - 4 * gib,
         "until the charge is measured, state comes off the cgroup room");
  // GTT that covers host memory (within the background floor) makes the
  // caches device pages, which GTT counts: free GTT bounds them again.
  HostMemorySample covered = pod;
  covered.gtt_total = 120 * gib;
  covered.gtt_used = 110 * gib;
  Expect(SnapshotCeilingTerms(covered, reserve).gtt ==
                 10 * gib - reserve - 4 * gib &&
             SnapshotCeilingBytes(covered) == 10 * gib - reserve - 4 * gib,
         "where the heap covers host memory free GTT bounds the caches");
  covered.total = 0;
  Expect(SnapshotCeilingTerms(covered, reserve).gtt ==
             10 * gib - reserve - 4 * gib,
         "without MemTotal the GTT term stays");

  // A 96 GiB carve-out holds session state in VRAM: GTT headroom bounds the
  // ceiling but takes no state, and the host term stays.
  HostMemorySample carve = uncharged;
  carve.vram_total = 96 * gib;
  carve.gtt_total = 64 * gib;
  carve.gtt_used = 2 * gib;
  const auto carve_terms = SnapshotCeilingTerms(carve, reserve);
  Expect(carve_terms.gtt == 62 * gib - reserve,
         "state in a carve-out does not come off GTT headroom");
  Expect(carve_terms.host == 72817 * mib - reserve - 44854 * mib,
         "with state outside GTT the host term still applies");

  // The ceiling reproduces from the description: every term is named.
  const auto text = gufo::ext::DescribeHostMemory(uncharged);
  for (const auto& field :
       {"cgroup_limit_bytes=" + std::to_string(72 * gib),
        "cgroup_available_bytes=" + std::to_string(63916 * mib),
        "gtt_total_bytes=" + std::to_string(172 * gib),
        "gtt_used_bytes=" + std::to_string(60 * gib),
        std::string("gtt_charged=no"), std::string("meminfo_cgroup_view=yes"),
        "outstanding_state_bytes=" + std::to_string(44854 * mib),
        "cgroup_term_bytes=" + std::to_string(terms.cgroup),
        "gtt_term_bytes=" + std::to_string(terms.gtt),
        "host_ceiling_bytes=" + std::to_string(63916 * mib - reserve)})
    Expect(text.find(field) != std::string::npos,
           "the description names " + field);
  Expect(text.find("host_term_bytes") == std::string::npos,
         "a term that does not apply is not described");
  Expect(gufo::ext::DescribeHostMemory(lxc).find("gtt_charged=unknown") !=
             std::string::npos,
         "an unmeasured charge is described as unknown");
}

/// The charge is judged from the process's own GTT against its cgroup's
/// memory other than anonymous and file pages, so pinned host memory (Gufo's
/// pinned anonymous pages, or hipHostMalloc shared memory) stays out of it.
void TestGttChargeDetection() {
  using gufo::ext::DrmFdinfoGtt;
  using gufo::ext::DrmFdinfoNpu;
  using gufo::ext::GttChargedToCgroup;
  using gufo::ext::GttChargeReading;
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  const GttChargeReading base{.process_gtt = 0, .cgroup_other = 5 * mib};
  Expect(!GttChargedToCgroup(base,
                             {.process_gtt = 1 * gib, .cgroup_other = 5 * mib}),
         "small GTT growth decides nothing");
  // Kernel 7.3.7, 10 GiB hipMalloc under memory.max = 6 GiB.
  Expect(GttChargedToCgroup(base, {.process_gtt = 10 * gib,
                                   .cgroup_other = 50 * mib}) == false,
         "a flat cgroup beside growing GTT is not charged");
  Expect(GttChargedToCgroup(
             base, {.process_gtt = 10 * gib, .cgroup_other = 10 * gib}) == true,
         "a cgroup growing with GTT is charged");
  Expect(GttChargedToCgroup(base, {.process_gtt = 4 * gib,
                                   .cgroup_other = 2 * gib + 5 * mib}) == true,
         "half the growth counts as charged");
  Expect(!GttChargedToCgroup({.process_gtt = 8 * gib, .cgroup_other = 0},
                             {.process_gtt = 1 * gib, .cgroup_other = 0}),
         "freed GTT decides nothing");

  const auto amdgpu = DrmFdinfoGtt(
      "pos:\t0\nflags:\t02100002\n"
      "drm-driver:\tamdgpu\n"
      "drm-pdev:\t0000:c5:00.0\n"
      "drm-client-id:\t2957\n"
      "drm-total-gtt:\t4202496 KiB\n"
      "drm-total-vram:\t512 KiB\n");
  Expect(amdgpu && amdgpu->bytes == 4202496ULL << 10,
         "amdgpu fdinfo reports its GTT in KiB");
  Expect(amdgpu && amdgpu->client == "0000:c5:00.0/2957",
         "a descriptor names its DRM client, so duplicates count once");
  const auto unnamed =
      DrmFdinfoGtt("drm-driver:\tamdgpu\ndrm-total-gtt:\t3 MiB\n");
  Expect(unnamed && unnamed->bytes == 3 * mib && unnamed->client.empty(),
         "MiB units scale; a file without a client id has no key");
  Expect(DrmFdinfoGtt("drm-driver:\tamdgpu\ndrm-total-gtt:\t4097\n")->bytes ==
             4097,
         "a figure without a unit is in bytes");
  // As kernel 7.3.7 writes it. RssShmem had 1404284 KiB beside ROCm's 64 MiB.
  const std::string npu =
      "drm-driver:\tamdxdna_accel_driver\ndrm-client-id:\t46762\n"
      "drm-pdev:\t0000:c3:00.1\n"
      "amdxdna_accel_driver-heap-alloc:\t231344 KiB\n"
      "amdxdna_accel_driver-internal-alloc:\t256 MiB\n"
      "amdxdna_accel_driver-external-alloc:\t1142136 KiB\n"
      "drm-total-memory:\t1635608 KiB\ndrm-shared-memory:\t0\n";
  Expect(DrmFdinfoNpu(npu) && DrmFdinfoNpu(npu)->bytes == 1404264ULL << 10 &&
             DrmFdinfoNpu(npu)->client == "0000:c3:00.1/46762",
         "amdxdna fdinfo reports its buffers once");
  Expect(!DrmFdinfoGtt(npu) &&
             !DrmFdinfoNpu("drm-driver:\tamdgpu\ndrm-total-memory:\t3 MiB\n"),
         "each driver is counted by its own reader");
  Expect(!DrmFdinfoGtt("drm-driver:\ti915\ndrm-total-gtt:\t3 MiB\n"),
         "other drivers are not counted");
  Expect(!DrmFdinfoGtt("pos:\t0\nflags:\t02\n"),
         "files that are not DRM have no GTT");

  using gufo::ext::ProcMeminfoIsLxcfs;
  const std::string proc =
      "50 45 0:47 / /proc rw,nosuid,nodev,noexec,relatime shared:17 - proc "
      "proc rw\n";
  Expect(!ProcMeminfoIsLxcfs(proc),
         "a host's /proc/meminfo is the kernel's, whatever its memory.max");
  Expect(ProcMeminfoIsLxcfs(proc +
                            "123 50 0:52 /proc/meminfo /proc/meminfo "
                            "rw,nosuid,nodev,relatime master:1 - fuse.lxcfs "
                            "lxcfs rw,user_id=0,group_id=0,allow_other\n"),
         "LXCFS mounted over /proc/meminfo is the cgroup's view");
  Expect(ProcMeminfoIsLxcfs("88 50 0:40 /proc/meminfo /proc/meminfo rw - fuse "
                            "lxcfs rw\n"),
         "a plain fuse mount from lxcfs counts too");
  Expect(!ProcMeminfoIsLxcfs("88 50 0:40 /proc/cpuinfo /proc/cpuinfo rw - "
                             "fuse.lxcfs lxcfs rw\n"),
         "only the meminfo mount matters");
}

void TestCgroupAvailableCountsReclaimableCache() {
  namespace fs = std::filesystem;
  using gufo::server::CgroupAvailableBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  const auto root =
      fs::temp_directory_path() /
      ("gufo_cgroup_test_" + std::to_string(gufo::platform::ProcessId()));
  fs::remove_all(root);
  const auto write = [&](const fs::path& dir, const char* name,
                         const std::string& text) {
    fs::create_directories(root / dir);
    std::ofstream(root / dir / name) << text << "\n";
  };
  const auto level = [&](const fs::path& dir, const std::string& max,
                         std::uint64_t current,
                         std::optional<std::uint64_t> inactive_file) {
    write(dir, "memory.max", max);
    write(dir, "memory.current", std::to_string(current));
    fs::remove(root / dir / "memory.stat");
    if (inactive_file)
      write(dir, "memory.stat",
            "anon 1\ninactive_file " + std::to_string(*inactive_file) +
                "\nactive_file 5");
  };
  const std::string member = "0::/pod/ctr\n";
  const auto host = 500 * gib;

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 33 * gib,
         "inactive file pages count as available");
  Expect(CgroupAvailableBytes(root, member, 10 * gib) == 10 * gib,
         "host MemAvailable still bounds the result");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, std::nullopt);
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "missing memory.stat keeps memory.current as used");
  const auto stat = [&](const std::string& text) {
    write("pod/ctr", "memory.stat", text);
  };
  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  stat("anon 1\nactive_file 5\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "memory.stat without inactive_file keeps memory.current as used");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty lots\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed memory.stat value is ignored");
  stat("inactive_file notanumber\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed inactive_file value is ignored");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty " +
       std::to_string(3 * gib) + "\nfile_writeback " + std::to_string(1 * gib) +
       "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 29 * gib,
         "dirty and writeback pages stay charged");
  stat("inactive_file " + std::to_string(2 * gib) + "\nfile_dirty " +
       std::to_string(5 * gib) + "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "dirty pages beyond inactive_file reclaim nothing");

  level("pod/ctr", std::to_string(80 * gib), 10 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 80 * gib,
         "inactive file larger than current saturates");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  level("pod", std::to_string(40 * gib), 30 * gib, 5 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "a tighter parent limit wins");
  {
    const auto memory = gufo::ext::ReadCgroupMemory(root, member);
    Expect(memory.available == 15 * gib && memory.limit == 40 * gib &&
               memory.charged == 30 * gib && memory.reclaimable == 5 * gib,
           "the binding level's figures are reported");
    Expect(memory.limits == std::vector<std::uint64_t>{80 * gib, 40 * gib},
           "every limit on the path is listed, own cgroup first");
    Expect(!memory.other, "without a file line no other memory is known");
    stat("anon " + std::to_string(4 * gib) + "\nfile " +
         std::to_string(20 * gib) + "\ninactive_file " +
         std::to_string(32 * gib) + "\n");
    Expect(gufo::ext::ReadCgroupMemory(root, member).other == 55 * gib,
           "own memory.current less anonymous and file pages is other");
    level("pod/ctr", "max", 9 * gib, std::nullopt);
    stat("anon " + std::to_string(3 * gib) + "\nfile " +
         std::to_string(1 * gib) + "\n");
    const auto unlimited_own = gufo::ext::ReadCgroupMemory(root, member);
    Expect(unlimited_own.other == 5 * gib &&
               unlimited_own.limits == std::vector<std::uint64_t>{40 * gib},
           "an unlimited own cgroup still reports its other memory");
    fs::remove_all(root / "pod");
    level("pod/ctr", "max", 9 * gib, std::nullopt);
    stat("anon " + std::to_string(3 * gib) + "\nfile " +
         std::to_string(1 * gib) + "\n");
    write("pod", "memory.max", "max");
    write("pod", "memory.current", std::to_string(9 * gib));
    Expect(!gufo::ext::ReadCgroupMemory(root, member).other,
           "without a limit on the path, memory.stat is not read");
    level("pod", std::to_string(40 * gib), 30 * gib, 5 * gib);
  }

  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "an unlimited level defers to its ancestors");
  fs::remove_all(root / "pod");
  level("", "max", 79 * gib, 32 * gib);
  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == host,
         "unlimited cgroups leave host availability unchanged");
  level("", std::to_string(16 * gib), 4 * gib, 0);
  Expect(CgroupAvailableBytes(root, "0::/\n", host) == 12 * gib,
         "root membership reads the root's limit");
  Expect(CgroupAvailableBytes(root, "0:://\n", host) == host,
         "a rooted remainder supplies no cgroup limit");
  fs::remove_all(root);
}

void TestPreparedConstraintVocabularyKeepsGrammarBehavior() {
  // Startup preparation changes when the vocabulary is built, not
  // what it allows: one build, reused by every binding, with the same masks
  // and accepted states as a runner that builds it for its first request.
  class VocabularyRunner final : public FakeRunner {
  public:
    VocabularyRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      ++builds;
      // Single bytes, a few multi-byte pieces and a stop token.
      static const std::vector<std::string> extra{"{\"", "\":", "\",\"",
                                                  "ab",  "12",  "\"}"};
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          128 + extra.size() + 1, [](std::uint32_t id) {
            if (id < 128)
              return gufo::sampling::ConstraintVocabulary::Piece{
                  std::string(1, static_cast<char>(id)), false};
            if (id < 128 + extra.size())
              return gufo::sampling::ConstraintVocabulary::Piece{
                  extra[id - 128], false};
            return gufo::sampling::ConstraintVocabulary::Piece{"", true};
          });
    }
    mutable std::size_t builds{0};
  };
  const VocabularyRunner prepared;
  const VocabularyRunner lazy;
  const auto size = prepared.PrepareConstraintVocabulary();
  Expect(size == 135 && prepared.PrepareConstraintVocabulary() == size &&
             prepared.builds == 1,
         "preparation builds the vocabulary once");
  const auto grammar = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{"keyword":{"type":"string"},)"
          R"("n":{"type":"integer"}},"required":["keyword","n"],)"
          R"("additionalProperties":false})"),
      false);
  const auto other = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = prepared.BindConstraint(grammar);
  Expect(prepared.BindConstraint(other)->vocabulary == binding->vocabulary &&
             prepared.builds == 1,
         "constrained requests reuse the prepared vocabulary");
  const auto reference = lazy.BindConstraint(grammar);
  Expect(lazy.builds == 1, "without preparation the first binding builds it");
  // {"keyword":"ab","n":12} in mixed single- and multi-byte pieces.
  const std::vector<std::uint32_t> tokens{128, 'k', 'e', 'y', 'w', 'o',
                                          'r', 'd', 129, '"', 131, 130,
                                          'n', 129, 132, '}'};
  auto state = grammar->Start();
  auto expected = grammar->Start();
  for (const auto token : tokens) {
    const auto mask = binding->Allowed(state);
    Expect(*mask == *reference->Allowed(expected) && (*mask)[token],
           "a prepared vocabulary allows the same tokens");
    state = binding->vocabulary->Accept(*grammar, state, token);
    expected = reference->vocabulary->Accept(*grammar, expected, token);
  }
  Expect(grammar->Complete(state) && grammar->Complete(expected) &&
             *binding->Allowed(state) == *reference->Allowed(expected),
         "both bindings complete the same output");
}

void TestServerInstructionsAreFraming() {
  using namespace gufo::tokenization;
  class ConstraintRunner final : public FakeRunner {
  public:
    explicit ConstraintRunner(gufo::sampling::JsonConstraint::ToolFormat format,
                              std::string dialect = {})
        : FakeRunner(std::make_shared<FakeStats>()),
          format_(format),
          dialect_(std::move(dialect)) {}
    gufo::sampling::JsonConstraint::ToolFormat ToolFormat() const override {
      return format_;
    }
    std::string ToolDialectId() const override {
      return dialect_.empty() ? FakeRunner::ToolDialectId() : dialect_;
    }
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }

  private:
    gufo::sampling::JsonConstraint::ToolFormat format_;
    std::string dialect_;
  };
  // Only runners without a native call syntax use the JSON envelope and its
  // instruction; a native runner never switches syntax for a schema (#383).
  const ConstraintRunner runner(
      gufo::sampling::JsonConstraint::ToolFormat::kJson);
  const ConstraintRunner native_runner(
      gufo::sampling::JsonConstraint::ToolFormat::kQwen);
  // The typed-tagged block shape reaches runners as a provider dialect, which
  // reports no built-in format.
  gufo::ext::RegisterToolDialect({
      .markers = {"<｜DSML｜tool_calls>"},
      .scan_tool_calls = [](std::string_view, std::span<const std::string_view>,
                            std::vector<gufo::ext::ScannedToolCall>*,
                            std::vector<std::pair<std::size_t, std::size_t>>*,
                            bool) {},
      .id = "typed-tagged-block",
      .syntax = gufo::sampling::test::TypedTaggedBlockSyntax(),
  });
  for (const std::string dialect : {"qwen", "typed-tagged-block"}) {
    const bool qwen = dialect == "qwen";
    const auto format =
        qwen ? std::optional(gufo::sampling::JsonConstraint::ToolFormat::kQwen)
             : std::nullopt;
    const ConstraintRunner plain_runner(
        format.value_or(gufo::sampling::JsonConstraint::ToolFormat::kJson),
        qwen ? std::string() : dialect);
    Expect(plain_runner.ToolDialectId() == dialect,
           "the runner publishes its dialect identity");
    for (const bool json : {false, true}) {
      ChatRequest request;
      if (json)
        request.response_format = gufo::sampling::JsonConstraint::Compile(
            gufo::json::parse(
                R"({"type":"object","properties":{},"additionalProperties":false})"),
            false);
      gufo::sampling::SamplingConfig sampling;
      std::optional<gufo::sampling::JsonConstraint::ToolFormat> observed;
      std::string observed_dialect;
      const auto constrained = gufo::server::ConstrainChatRequest(
          request, plain_runner, &sampling, &observed, &observed_dialect);
      Expect(observed == format && observed_dialect == dialect &&
                 constrained.has_value() == json,
             "plain and JSON answers retain the native output dialect");
    }
  }
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  std::unordered_map<std::string, TokenId> specials;
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<think>", "</think>", "<tool_call>",
           "</tool_call>"}) {
    specials.emplace(token, vocab.size());
    vocab.emplace_back(token);
  }
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocab, {}, specials, &error);
  Expect(tokenizer != nullptr, "instruction tokenizer fixture initializes");
  ChatTemplateOptions options;
  options.enable_thinking = false;
  for (
      const auto schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n</｜DSML｜parameter>\\"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})"}) {
    for (const auto role :
         {ChatRole::kUser, ChatRole::kSystem, ChatRole::kDeveloper}) {
      for (const bool literal_client_tags : {false, true}) {
        ChatRequest request;
        request.reasoning.enabled = false;
        request.tool_choice = ChatRequest::ToolChoice::kRequired;
        request.tools = {{.name = "record", .parameters_json = schema}};
        const std::string client = literal_client_tags
                                       ? "Client <tool_call>example</tool_call>"
                                       : "Be concise.  ";
        if (role != ChatRole::kUser)
          request.messages.emplace_back(role, client);
        request.messages.emplace_back(
            ChatRole::kUser, role == ChatRole::kUser ? client : "Call record.");
        gufo::sampling::SamplingConfig sampling;
        std::optional<gufo::sampling::JsonConstraint::ToolFormat> format;
        const auto constrained = gufo::server::ConstrainChatRequest(
            request, runner, &sampling, &format);
        Expect(
            constrained &&
                format == gufo::sampling::JsonConstraint::ToolFormat::kJson &&
                sampling.constraint,
            "the actual request path selects and binds the JSON fallback");
        Expect(constrained->messages.front().content ==
                   (role == ChatRole::kUser ? "" : client),
               "server instructions do not mutate client system/developer "
               "content");
        Expect(request.messages.front().content == client,
               "constraint construction leaves the original request untouched");
        const auto& instruction = constrained->messages.front().framing_suffix;
        Expect(instruction.find("<tool_call>") != std::string::npos &&
                   instruction.find("</tool_call>") != std::string::npos,
               "JSON fallback uses the server framing field");
        const auto prepared = gufo::models::qwen::vision::Prepare(
            *tokenizer, constrained->messages, constrained->tools, options, {},
            8192);
        auto without = constrained->messages;
        without.front().framing_suffix.clear();
        const auto baseline = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, without, constrained->tools, options);
        Expect(baseline.has_value(), "client-only template encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"}) {
          const auto id = *tokenizer->FindSpecialToken(tag);
          Expect(
              std::count(prepared.tokens.begin(), prepared.tokens.end(), id) ==
                  std::count(baseline->begin(), baseline->end(), id) + 1,
              "each server delimiter is exactly one special token, including "
              "beside literal client tags");
        }
        const auto client_only = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, request.messages, options);
        Expect(client_only.has_value(), "client tag control encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"})
          Expect(std::count(client_only->begin(), client_only->end(),
                            *tokenizer->FindSpecialToken(tag)) == 0,
                 "client-supplied delimiter spellings remain ordinary text");
        if (!literal_client_tags) {
          auto legacy = constrained->messages;
          legacy.front().content += legacy.front().framing_suffix;
          legacy.front().framing_suffix.clear();
          const auto rendered =
              QwenChatTemplate::Render(legacy, constrained->tools, options);
          TokenizerOptions framing;
          framing.parse_special_tokens = true;
          Expect(rendered &&
                     prepared.tokens == tokenizer->Encode(*rendered, framing),
                 "the full fallback prompt exactly matches main's legacy "
                 "instruction tokenization");
        }
      }
    }
  }
  // JSON-object prompts, schema prompts and their optional descriptions use
  // the same framing field. Native tools add no instruction or prompt work.
  for (const bool schema : {false, true}) {
    ChatRequest request(
        {{ChatRole::kSystem, "Client <tool_call>literal</tool_call>"},
         {ChatRole::kUser, "Return JSON."}});
    request.reasoning.enabled = false;
    request.response_format =
        schema
            ? gufo::sampling::JsonConstraint::Compile(
                  gufo::json::parse(
                      R"({"type":"object","properties":{"text":{"type":"string","const":"<tool_call>"}},"required":["text"],"additionalProperties":false})"),
                  true)
            : gufo::sampling::JsonConstraint::Object();
    request.response_format_description = "Describe <tool_call> in the schema.";
    gufo::sampling::SamplingConfig sampling;
    auto constrained =
        gufo::server::ConstrainChatRequest(request, runner, &sampling);
    Expect(constrained &&
               constrained->messages.front().content ==
                   request.messages.front().content &&
               constrained->messages.front().framing_suffix.find(
                   request.response_format_description + "\n\n" +
                   request.response_format->prompt()) != std::string::npos,
           "response formats and descriptions are separated from client "
           "message content");
    const auto tokens = QwenChatTemplate::RenderAndTokenize(
        *tokenizer, constrained->messages, options);
    Expect(tokens && std::count(tokens->begin(), tokens->end(),
                                *tokenizer->FindSpecialToken("<tool_call>")) ==
                         (schema ? 2 : 1),
           "generated description/schema instruction tags retain framing token "
           "identity");
  }
  ChatRequest native({{ChatRole::kUser, "Call record."}});
  native.reasoning.enabled = false;
  native.tools = {
      {.name = "record",
       .parameters_json =
           R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
  gufo::sampling::SamplingConfig sampling;
  const auto constrained =
      gufo::server::ConstrainChatRequest(native, native_runner, &sampling);
  Expect(constrained && constrained->messages.front().framing_suffix.empty(),
         "native constraints add no instruction or change to the prompt");
  // Schemas native tags cannot enforce exactly, beside an ordinary neighbor,
  // under every tool choice: the request stays native as in llama.cpp, so the
  // prompt is the client's own and needs no extra prefill.
  for (
      const auto* schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})",
       R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"text":{"type":"string"}},"required":["text"]})",
       R"({"type":"object","properties":{"date":{"type":"string","pattern":"^[0-9]{4}$"}}})",
       R"({"type":"object","properties":{"v":{"oneOf":[{"type":"string"},{"type":"integer"}]}}})",
       R"({"type":"object","properties":{"v":{"allOf":[{"type":"string"},{"minLength":1}]}}})",
       R"({"type":"object","properties":{"v":{"not":{"type":"null"}}}})",
       R"({"type":"object","properties":{"v":{"type":"string"}},"additionalProperties":true})",
       R"({"type":"object","properties":{"o":{"type":"object","properties":{"x":{"type":"integer"}}}}})"}) {
    for (const auto choice :
         {ChatRequest::ToolChoice::kAuto, ChatRequest::ToolChoice::kRequired}) {
      for (const bool strict : {false, true}) {
        ChatRequest request({{ChatRole::kSystem, "Be concise."},
                             {ChatRole::kUser, "Call record."}});
        request.reasoning.enabled = false;
        request.tool_choice = choice;
        const std::string definition =
            std::string(
                R"({"type":"function","function":{"name":"record","strict":)") +
            (strict ? "true" : "false") + R"(,"parameters":)" + schema + "}}";
        request.tools = {
            {.name = "bash",
             .parameters_json =
                 R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})"},
            {.name = "record",
             .parameters_json = schema,
             .definition_json = definition}};
        gufo::sampling::SamplingConfig sampled;
        std::optional<gufo::sampling::JsonConstraint::ToolFormat> format;
        std::optional<ChatRequest> result;
        try {
          result = gufo::server::ConstrainChatRequest(request, native_runner,
                                                      &sampled, &format);
        } catch (const std::invalid_argument&) {
          // An impossible strict schema is rejected before generation.
          Expect(strict, "only strict schemas may be rejected");
          continue;
        }
        Expect(
            result &&
                format == gufo::sampling::JsonConstraint::ToolFormat::kQwen &&
                sampled.constraint,
            "a native runner keeps native calls for every schema");
        Expect(result->messages.front().framing_suffix.empty() &&
                   result->messages.front().content == "Be concise.",
               "a native runner adds no tool instruction to the prompt");
      }
    }
  }
}

}  // namespace

// A dialect absent from ToolFormat: identity, grammar and parser come from
// its registration alone.
void ScanNothing(std::string_view, std::span<const std::string_view>,
                 std::vector<gufo::ext::ScannedToolCall>*,
                 std::vector<std::pair<std::size_t, std::size_t>>*, bool) {}

void TestProviderToolDialectSelection() {
  using Constraint = gufo::sampling::JsonConstraint;
  const Constraint::ToolSyntax syntax{
      .open = "<<invoke:",
      .name_suffix = ">>",
      .close = "<</invoke>>",
      .name_delimiters = ">",
      .values = {.string_open = "«",
                 .string_close = "»",
                 .bare_keys = true,
                 .whitespace = false,
                 .sorted_keys = true},
  };
  gufo::ext::RegisterToolDialect({
      .markers = {"<<invoke:"},
      .scan_tool_calls = &ScanNothing,
      .id = "ledger-runner",
      .syntax = syntax,
  });
  const auto rejects = [](gufo::ext::ToolDialect dialect) {
    try {
      gufo::ext::RegisterToolDialect(std::move(dialect));
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Expect(rejects({.markers = {"<tool_call>"},
                  .scan_tool_calls = &ScanNothing,
                  .id = "qwen",
                  .syntax = syntax}),
         "host-parsed identities cannot be registered");
  Expect(rejects({.markers = {"[[call"},
                  .scan_tool_calls = &ScanNothing,
                  .id = "bracket",
                  .syntax = syntax}),
         "markers must contain '<'");
  Expect(rejects({.markers = {"<<call:"},
                  .scan_tool_calls = &ScanNothing,
                  .id = "mismatch",
                  .syntax = syntax}),
         "the grammar's opener must be a parser marker");
  Expect(rejects({.markers = {"<<invoke:"}, .id = "noscan", .syntax = syntax}),
         "a dialect needs a parser");
  Expect(rejects({.markers = {"<<invoke:"},
                  .scan_tool_calls = &ScanNothing,
                  .id = "nogrammar"}),
         "a dialect needs a grammar");
  Expect(gufo::ext::FindToolDialect("ledger-runner") != nullptr &&
             gufo::ext::FindToolDialect("ledger-runner")->syntax == syntax,
         "registered dialects are found by identity");

  class DialectRunner final : public FakeRunner {
  public:
    explicit DialectRunner(
        std::string id, std::optional<gufo::ext::ReasoningMarkup> markup = {},
        gufo::ext::InitialOutputState initial =
            gufo::ext::InitialOutputState::kAuto)
        : FakeRunner(std::make_shared<FakeStats>()),
          id_(std::move(id)),
          markup_(std::move(markup)),
          initial_(initial) {}
    std::string ToolDialectId() const override { return id_; }
    gufo::ext::ReasoningMarkup ReasoningDelimiters() const override {
      return markup_ ? *markup_ : FakeRunner::ReasoningDelimiters();
    }
    gufo::ext::InitialOutputState InitialOutputState(
        const ChatRequest&) const override {
      return initial_;
    }
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }

  private:
    std::string id_;
    std::optional<gufo::ext::ReasoningMarkup> markup_;
    gufo::ext::InitialOutputState initial_;
  };
  const auto accepts = [](const Constraint& grammar, std::string_view text) {
    auto state = grammar.Start();
    for (const unsigned char byte : text) {
      state = grammar.Advance(state, byte);
      if (state.empty())
        return false;
    }
    return grammar.Complete(state);
  };
  const DialectRunner runner("ledger-runner");
  Expect(FakeRunner(std::make_shared<FakeStats>()).ToolDialectId() == "json",
         "existing runners keep the identity of their format");
  const std::string call = "<<invoke:record>>{text:«hi»}<</invoke>>";
  for (const auto choice :
       {ChatRequest::ToolChoice::kRequired, ChatRequest::ToolChoice::kAuto,
        ChatRequest::ToolChoice::kNone}) {
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.tool_choice = choice;
    request.tools = {
        {.name = "record",
         .parameters_json =
             R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
    gufo::sampling::SamplingConfig sampling;
    std::optional<Constraint::ToolFormat> format{Constraint::ToolFormat::kQwen};
    std::string dialect;
    const auto constrained = gufo::server::ConstrainChatRequest(
        request, runner, &sampling, &format, &dialect);
    Expect(dialect == "ledger-runner" && !format,
           "the runner's identity selects the provider dialect");
    if (choice == ChatRequest::ToolChoice::kNone) {
      Expect(!constrained && !sampling.constraint,
             "tool_choice none without earlier calls leaves the output "
             "unconstrained");
      continue;
    }
    Expect(constrained && sampling.constraint &&
               constrained->messages.size() == 1 &&
               constrained->messages.front().framing_suffix.empty(),
           "a native dialect constrains without a JSON instruction");
    const auto& grammar = *sampling.constraint->grammar;
    Expect(accepts(grammar, call),
           "the provider grammar constrains the request");
    Expect(
        accepts(
            grammar,
            R"(<tool_call>{"name":"record","arguments":{"text":"hi"}}</tool_call>)") ==
            (choice == ChatRequest::ToolChoice::kAuto),
        "the JSON envelope is no call of this dialect, only prose");
    Expect(accepts(grammar, "Plain answer.") ==
               (choice == ChatRequest::ToolChoice::kAuto),
           "only automatic tool choice admits a plain answer");
  }
  // A request that allows no calls after earlier ones (Open WebUI ends tool
  // loops with tools [] and tool_choice "none") keeps its prompt and bans the
  // dialect's call marker.
  for (const bool declared : {true, false}) {
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    auto& assistant = request.messages.emplace_back(
        gufo::tokenization::ChatRole::kAssistant, "");
    assistant.tool_calls.push_back({.id = "c1", .name = "record"});
    request.messages.emplace_back(gufo::tokenization::ChatRole::kTool, "error");
    if (declared) {
      request.tool_choice = ChatRequest::ToolChoice::kNone;
      request.tools = {
          {.name = "record", .parameters_json = R"({"type":"object"})"}};
    }
    gufo::sampling::SamplingConfig sampling;
    std::optional<Constraint::ToolFormat> format;
    const auto constrained =
        gufo::server::ConstrainChatRequest(request, runner, &sampling, &format);
    Expect(constrained && sampling.constraint &&
               constrained->messages.size() == request.messages.size() &&
               std::ranges::all_of(constrained->messages,
                                   [](const auto& message) {
                                     return message.framing_suffix.empty();
                                   }),
           "a history with calls keeps the prompt and constrains the output");
    const auto& grammar = *sampling.constraint->grammar;
    Expect(accepts(grammar, "Plain answer.") &&
               accepts(grammar, "A <<invoke is only text."),
           "a request without calls admits text");
    Expect(!accepts(grammar, call) && !accepts(grammar, "See " + call),
           "a request without calls bans the dialect's call marker");
  }
  // ToolGrammarSyntax and ReasoningGrammarMarkers select the grammar's
  // spelling; parsing keeps the published dialect.
  {
    class RawRunner final : public FakeRunner {
    public:
      RawRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
      std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
      BuildConstraintVocabulary() const override {
        return std::make_shared<gufo::sampling::ConstraintVocabulary>(
            256, [](std::uint32_t id) {
              return gufo::sampling::ConstraintVocabulary::Piece{
                  std::string(1, static_cast<char>(id)), false};
            });
      }
      std::optional<Constraint::ToolSyntax> ToolGrammarSyntax(
          const ChatRequest&) const override {
        return syntax_;
      }
      std::optional<gufo::ext::ReasoningMarkup> ReasoningGrammarMarkers(
          const ChatRequest&) const override {
        return gufo::ext::ReasoningMarkup{"[[raw>>", "<<raw]]"};
      }
      Constraint::ToolSyntax syntax_;
    };
    RawRunner raw;
    raw.syntax_ = syntax;
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.tool_choice = ChatRequest::ToolChoice::kRequired;
    request.tools = {
        {.name = "record",
         .parameters_json =
             R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
    gufo::sampling::SamplingConfig sampling;
    std::optional<Constraint::ToolFormat> format;
    std::string dialect;
    const auto constrained = gufo::server::ConstrainChatRequest(
        request, raw, &sampling, &format, &dialect);
    Expect(dialect == "json" && format == Constraint::ToolFormat::kJson,
           "parsing keeps the published dialect");
    Expect(constrained && constrained->messages.front().framing_suffix.empty(),
           "a native grammar syntax adds no JSON-call instruction");
    const auto& grammar = *sampling.constraint->grammar;
    Expect(
        accepts(grammar, call) && accepts(grammar, "[[raw>>x<<raw]]" + call) &&
            !accepts(grammar, "<think>x</think>" + call) &&
            !accepts(
                grammar,
                R"(<tool_call>{"name":"record","arguments":{"text":"hi"}}</tool_call>)"),
        "the grammar is written in the model's own spelling");
    // A Qwen spelling without framing newlines (MiMo's) makes every byte of
    // a value data for the response parsers (#2020).
    Expect(!gufo::server::QwenVerbatimValues(raw, request),
           "a non-Qwen grammar spelling keeps Qwen framing");
    raw.syntax_ = Constraint::Syntax(Constraint::ToolFormat::kQwen);
    Expect(!gufo::server::QwenVerbatimValues(raw, request),
           "Qwen's own spelling frames values with newlines");
    Expect(!gufo::server::QwenCompactCallHeader(raw, request),
           "Qwen's own header ends reasoning after a newline");
    raw.syntax_.name_prefix = "<function=";
    raw.syntax_.name_suffix = ">";
    raw.syntax_.close = "</function></tool_call>";
    raw.syntax_.tagged->raw_value_open = ">";
    raw.syntax_.tagged->typed_value_open = ">";
    raw.syntax_.tagged->value_close = "</parameter>";
    Expect(gufo::server::QwenVerbatimValues(raw, request),
           "a compact Qwen spelling writes values verbatim");
    Expect(gufo::server::QwenCompactCallHeader(raw, request),
           "a compact Qwen header ends reasoning without a newline");
    raw.syntax_.reasoning_header = false;
    Expect(!gufo::server::QwenCompactCallHeader(raw, request),
           "a grammar whose headers never end reasoning has none to parse");
  }
  // Under the ban, a grammar close that extends the parser's is strict, the
  // thought is required and the parser's close ends the answer: Inkling's
  // close is a text block's framing, which a call block never writes, so a
  // call would otherwise pass as reasoning or follow the answer.
  {
    class BlockRunner final : public FakeRunner {
    public:
      BlockRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
      std::string ToolDialectId() const override { return "ledger-runner"; }
      std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
      BuildConstraintVocabulary() const override {
        return std::make_shared<gufo::sampling::ConstraintVocabulary>(
            256, [](std::uint32_t id) {
              return gufo::sampling::ConstraintVocabulary::Piece{
                  std::string(1, static_cast<char>(id)), false};
            });
      }
      gufo::ext::ReasoningMarkup ReasoningDelimiters() const override {
        return {"[[raw>>", "<<raw]]"};
      }
      std::optional<gufo::ext::ReasoningMarkup> ReasoningGrammarMarkers(
          const ChatRequest&) const override {
        return gufo::ext::ReasoningMarkup{"[[raw>>", "<<raw]]<<text>>"};
      }
    };
    const BlockRunner block;
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    auto& assistant = request.messages.emplace_back(
        gufo::tokenization::ChatRole::kAssistant, "");
    assistant.tool_calls.push_back({.id = "c1", .name = "record"});
    request.messages.emplace_back(gufo::tokenization::ChatRole::kTool, "error");
    gufo::sampling::SamplingConfig sampling;
    (void)gufo::server::ConstrainChatRequest(request, block, &sampling);
    const auto& grammar = *sampling.constraint->grammar;
    Expect(accepts(grammar, "[[raw>>Use <<invoke: again?<<raw]]<<text>>No.") &&
               accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>"),
           "a banned answer is a thought, then a text block");
    Expect(
        accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>No.<<raw]]") &&
            !accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>No.<<raw]]record") &&
            !accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>No.<<raw]]" + call),
        "the parser's close ends the banned answer");
    Expect(!accepts(grammar, "[[raw>>Plan.<<raw]]record" + call) &&
               !accepts(grammar, "[[raw>>Plan.<<raw]]" + call) &&
               !accepts(grammar, "[[raw>>Plan.<<raw]]<<text>>Now " + call) &&
               !accepts(grammar, "record" + call) &&
               !accepts(grammar, "Plain answer."),
           "a call block is banned before or after the thought");
  }
  // The reasoning phase of the grammar uses the runner's delimiters.
  const auto constrain = [](const DialectRunner& reasoner, bool tools,
                            std::optional<bool> enabled = {}) {
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.reasoning.enabled = enabled;
    if (tools) {
      request.tool_choice = ChatRequest::ToolChoice::kRequired;
      request.tools = {
          {.name = "record",
           .parameters_json =
               R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
    } else {
      request.response_format = Constraint::Object();
    }
    gufo::sampling::SamplingConfig sampling;
    (void)gufo::server::ConstrainChatRequest(request, reasoner, &sampling);
    return sampling.constraint->grammar;
  };
  const gufo::ext::ReasoningMarkup ponder{"[[ponder>>\n", "<<ponder]]"};
  using Initial = gufo::ext::InitialOutputState;
  for (const bool tools : {true, false}) {
    const std::string answer = tools ? call : R"({"x":1})";
    const auto opened = constrain(
        DialectRunner("ledger-runner", ponder, Initial::kReasoning), tools);
    Expect(accepts(*opened, "Plan.<<ponder]]" + answer),
           "prompt-opened reasoning ends at the provider's close");
    Expect(!accepts(*opened, "Plan.</think>" + answer + "</think>"),
           "the classic close does not end provider reasoning");
    const auto automatic = constrain(
        DialectRunner("ledger-runner", ponder, Initial::kAuto), tools);
    Expect(accepts(*automatic, "[[ponder>>\nPlan.<<ponder]]" + answer) &&
               accepts(*automatic, answer),
           "the model may open reasoning with the provider's opener");
    Expect(!accepts(*automatic, "<think>\nPlan.</think>" + answer) &&
               !accepts(*automatic, "[[ponder>>Plan.<<ponder]]" + answer),
           "other reasoning framing is no reasoning of this provider");
    // A runner that cannot turn reasoning off keeps kAuto when the request
    // disables it (Inkling's lowest effort still thinks); one that can closes
    // it in the prompt and reports content (below).
    const auto disabled = constrain(
        DialectRunner("ledger-runner", ponder, Initial::kAuto), tools, false);
    Expect(
        accepts(*disabled, "[[ponder>>\nPlan.<<ponder]]" + answer) &&
            accepts(*disabled, answer),
        "kAuto keeps the model's own reasoning when the request disables it");
    for (const auto initial :
         {Initial::kContent, Initial::kContentAfterReasoning}) {
      const auto content =
          constrain(DialectRunner("ledger-runner", ponder, initial), tools);
      Expect(!accepts(*content, "[[ponder>>\nPlan.<<ponder]]" + answer) &&
                 accepts(*content, answer),
             "content output admits no reasoning phase");
    }
  }
  // The default markup builds the same reasoning grammar as before.
  {
    const DialectRunner classic("json", std::nullopt, Initial::kReasoning);
    const auto grammar = constrain(classic, false);
    Expect(grammar == Constraint::WithReasoning(Constraint::Object()),
           "default reasoning markup keeps the classic grammar");
  }
  bool rejected = false;
  try {
    gufo::sampling::SamplingConfig sampling;
    (void)gufo::server::ConstrainChatRequest(
        ChatRequest{}, DialectRunner("unregistered"), &sampling);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Expect(rejected, "an unknown identity is a request error");
  rejected = false;
  try {
    TextRunnerPool pool(std::make_shared<DialectRunner>("unregistered"), 1);
  } catch (const std::invalid_argument& error) {
    rejected = std::string_view(error.what()).find("unregistered") !=
               std::string_view::npos;
  }
  Expect(rejected, "an unknown identity is rejected at load");
  TextRunnerPool pool(std::make_shared<DialectRunner>("ledger-runner"), 1);
}

void LegacyResourceClaimAggregateKeepsItsFields() {
  // Public pre-admission aggregate order: adding optional claims must not
  // reinterpret snapshot capacities or the device-lock requirement.
  const gufo::ext::TextRunnerResourceClaim claim{1, 2, 3, 4, 5, 6, true};
  Expect(claim.resident_weights_bytes == 1 && claim.state_capacity_bytes == 2 &&
             claim.per_request_state_bytes == 3 &&
             claim.temporary_scratch_bytes == 4 &&
             claim.retained_snapshot_capacity_bytes == 5 &&
             claim.retained_snapshot_ceiling_bytes == 6 &&
             claim.requires_device_runtime_lock,
         "legacy aggregate values retain their original fields");
  Expect(!claim.prompt_state_bytes_per_token &&
             !claim.prompt_admission_budget_bytes &&
             !claim.prompt_admission_available_bytes,
         "legacy aggregate initializers leave prompt admission disabled");
  Expect(!claim.expert_cache.store &&
             !claim.expert_cache.prompt_cache_share_per_session_bytes,
         "legacy aggregate initializers stream no experts");
}

void ExpertCacheClaimBoundsTheAutomaticBudget() {
  // The store is incomplete here; only its address is compared, never used.
  std::byte storage{};
  auto* store = reinterpret_cast<gufo::expert_stream::Store*>(&storage);
  gufo::ext::TextRunnerResourceClaim claim{};
  claim.retained_snapshot_capacity_bytes = 10u << 20;
  Expect(!claim.expert_cache.store &&
             gufo::ext::AutomaticRetainedBytes(claim, 4) == (10u << 20),
         "a runner without streamed experts keeps its automatic budget");
  claim.expert_cache.prompt_cache_share_per_session_bytes = 1u << 20;
  Expect(gufo::ext::AutomaticRetainedBytes(claim, 4) == (10u << 20),
         "a share without a store is ignored");
  claim.expert_cache.store = store;
  Expect(gufo::ext::AutomaticRetainedBytes(claim, 1) == (1u << 20) &&
             gufo::ext::AutomaticRetainedBytes(claim, 3) == (3u << 20),
         "the share scales with the sessions");
  Expect(gufo::ext::AutomaticRetainedBytes(claim, 16) == (10u << 20),
         "the share never raises the measured budget");
  claim.expert_cache.prompt_cache_share_per_session_bytes.reset();
  Expect(gufo::ext::AutomaticRetainedBytes(claim, 2) == (10u << 20),
         "a store without a share keeps the automatic budget");
}

// The load log names the drafter that runs, whoever chose it.
void SpeculationLogNamesTheDrafter() {
  using gufo::server::SpeculationLogFields;
  gufo::ext::TextSpeculativeConfig config;
  Expect(SpeculationLogFields(config, std::nullopt) ==
             "speculative=off draft_limit=7",
         "no speculation");
  Expect(SpeculationLogFields(config, 0) == "speculative=off draft_limit=0",
         "a runner that does not draft");
  Expect(SpeculationLogFields(config, 5) == "speculative=package draft_limit=5",
         "a package's own drafter");
  config.backend = gufo::ext::TextSpeculativeBackend::kDFlash;
  config.max_draft_tokens = 4;
  config.draft_policy = "adaptive";
  Expect(SpeculationLogFields(config, std::nullopt) ==
             "speculative=dflash2 draft_limit=4 draft_policy=adaptive",
         "a selected backend");
}

int main() {
  SpeculationLogNamesTheDrafter();
  LegacyResourceClaimAggregateKeepsItsFields();
  ExpertCacheClaimBoundsTheAutomaticBudget();
  TestPromptCountingValidatesCapabilitiesBeforeInference();
  TestServerInstructionsAreFraming();
  TestReasoningDelimitersFollowTheRunner();
  TestProviderToolDialectSelection();
  TestPreparedConstraintVocabularyKeepsGrammarBehavior();
  TestBoundedPrefillDecodeAndPrefixReuse();
  TestSharedPrefixCheckpoint();
  TestAbandonedRequestRollsBackState();
  TestRequestBindsAndClearsCancellation();
  TestBatchedAdvancePreservesIndependentRequests();
  TestDecodeSubmissionRows();
  TestResourceClaimsAreValidatedBeforeAllocation();
  TestRamCacheOptionParsing();
  TestMeminfoAvailableExcludesFreeCma();
  TestMeminfoByteRange();
  TestSnapshotCeilingOverlapsCmaWithReserve();
  TestPinnableExcludesCmaPageCache();
  TestConfiguredHostReserve();
  TestCgroupAvailableCountsReclaimableCache();
  TestSnapshotCeilingBudgetsStateWhereCharged();
  TestGttChargeDetection();
  std::cout << "All text model runner tests passed\n";
  return 0;
}
