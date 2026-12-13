#include "src/serving/text/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <semaphore>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/cli/runner_cli.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/lora/text_adapter.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/text/decode_round.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/stop_sequences.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"

namespace {
thread_local bool fail_prompt_enqueue_allocation{};
}
// Arm only the submitting thread, after its live-headroom sample. Worker
// allocations remain unaffected and the next queue allocation fails once.
void* operator new(std::size_t bytes) {
  if (std::exchange(fail_prompt_enqueue_allocation, false))
    throw std::bad_alloc();
  if (void* memory = std::malloc(bytes ? bytes : 1))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace {

using gufo::server::ChatRequest;
using gufo::server::TextDecodeSelection;
using gufo::server::TextDecodeStep;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextGenerationError;
using gufo::server::TextGenerationErrorCode;
using gufo::server::TextGenerationScheduler;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillStep;
using gufo::server::TextRequestMetadata;
using gufo::server::TextRequestPhase;
using gufo::server::TextRunnerAdvance;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerPrefill;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;
using gufo::server::TextSchedulerPolicy;

constexpr auto kTestTimeout = std::chrono::seconds{5};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

void TestPublicationWaitUsesRecentSubstantialPrefill() {
  using gufo::server::detail::PublicationWaitEstimate;
  PublicationWaitEstimate estimate;
  Expect(!estimate.Limit(55000),
         "an uncalibrated model must not park admission");
  for (const auto milliseconds :
       {0.0, -1.0, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()})
    estimate.Observe(4096, milliseconds);
  estimate.Observe(32, 500);
  estimate.Observe(4096, 0.1);
  Expect(!estimate.Limit(55000),
         "invalid timings and tiny/overhead-dominated work cannot calibrate");

  estimate.Observe(55022, 32643.778743);
  const auto limit = estimate.Limit(55017);
  Expect(limit && limit->count() > 32640 && limit->count() < 32644,
         "the reproduced prefix gain costs about 32.64s, not 120s");
  Expect(estimate.Limit(0)->count() == 0,
         "no remaining saved prefill work permits no wait");
  Expect(estimate.Limit(10000000) == PublicationWaitEstimate::kMaximumWait,
         "large recomputation estimates retain the absolute ceiling");

  // Recent fast prefill must displace slow startup work rather than retain a
  // process-lifetime average. Token/time weighting ignores sample boundaries.
  for (int i = 0; i < 16; ++i)
    estimate.Observe(4096, 100);
  Expect(estimate.Limit(8192)->count() == 200,
         "recent prefill replaces stale startup measurements");
  PublicationWaitEstimate other_model;
  Expect(!other_model.Limit(8192), "another model/pool starts uncalibrated");
}

enum class EventKind : std::uint8_t {
  kPrefill,
  kPrefillBatch,
  kAdvance,
  kYield,
  kResume,
};

struct Event {
  EventKind kind;
  TextRunnerToken label;
  std::size_t index;
  std::size_t count;
};

struct FakeControl {
  gufo::sampling::TextModelPreset sampling_preset{
      gufo::sampling::TextModelPreset::kUnspecified};
  std::optional<gufo::sampling::TextSamplingDefaults> sampling_defaults;
  void Log(Event event) {
    const std::lock_guard<std::mutex> lock(mutex);
    events.push_back(event);
    condition.notify_all();
  }

  void WaitForAdvance(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return advance_gate_entered && advance_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked decode advance");
  }

  void WaitForPrefill(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return prefill_gate_entered && prefill_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked prefill");
  }

  void ReleaseAdvance() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_advance = true;
    }
    condition.notify_all();
  }

  void ReleasePrefill() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_prefill = true;
    }
    condition.notify_all();
  }

  void RecordInvalidation() {
    invalidations.fetch_add(1, std::memory_order_relaxed);
    condition.notify_all();
  }

  void WaitForInvalidations(std::size_t count) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool reached = condition.wait_for(lock, kTestTimeout, [&] {
      return invalidations.load(std::memory_order_relaxed) >= count;
    });
    Expect(reached, "timed out waiting for state invalidation");
  }

  [[nodiscard]] std::vector<Event> Events() const {
    const std::lock_guard<std::mutex> lock(mutex);
    return events;
  }

  [[nodiscard]] std::vector<std::vector<TextRunnerToken>> AdvanceBatches()
      const {
    const std::lock_guard<std::mutex> lock(mutex);
    return advance_batches;
  }

  mutable std::mutex mutex;
  std::condition_variable condition;
  std::vector<Event> events;
  std::vector<std::vector<TextRunnerToken>> advance_batches;
  std::optional<TextRunnerToken> block_advance_label;
  // The labelled request's advance that blocks, counted from its first.
  std::size_t block_advance_at{0};
  std::optional<TextRunnerToken> block_prefill_label;
  std::optional<TextRunnerToken> throw_advance_label;
  std::optional<TextRunnerToken> throw_held_text_label;
  std::atomic<bool> device_usable{true};
  std::atomic<std::size_t> device_probes{0};
  std::atomic<std::size_t> idle_probes{0};
  std::atomic<std::size_t> idle_calls{0};
  std::atomic<TextModelRunner::DeviceProbeStatus> idle_probe_status{
      TextModelRunner::DeviceProbeStatus::kUsable};
  TextRunnerToken advance_gate_label{0};
  TextRunnerToken prefill_gate_label{0};
  bool advance_gate_entered{false};
  bool prefill_gate_entered{false};
  bool release_advance{false};
  bool release_prefill{false};
  std::atomic<std::size_t> invalidations{0};
  std::atomic<std::size_t> states_created{0};
  bool structured_output{false};
  // Constraint vocabulary pieces replacing a token's one-byte default.
  std::map<std::uint32_t, std::string> constraint_pieces;
  bool vocabulary_failure{false};
  std::atomic<std::size_t> vocabulary_builds{0};
  std::atomic<std::size_t> decode_calls{0};
  std::optional<std::size_t> prompt_state_bytes_per_token;
  std::optional<std::size_t> prompt_admission_budget_bytes;
  std::function<std::size_t()> prompt_admission_available_bytes;
  std::atomic<std::size_t> batch_preparations{0};
  std::atomic<std::int64_t> first_request_advance_ns{0};
  bool incremental_prefill{true};
  std::size_t prefill_capacity{std::numeric_limits<std::size_t>::max()};
  bool supports_batched_advance{false};
  std::size_t max_batch_width{4};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool accepts_prompt_context{false};
  bool multi_token_decode{false};
  bool constrained_multi_token_decode{false};
  bool batched_multi_token_decode{false};
  bool batched_prefill{false};
  std::size_t batch_prefill_rows{16};
  // Shares under this many rows keep their own pass, as a runner whose fused
  // routes differ from a serial pass of that width asks.
  std::size_t batched_prefill_min_rows{0};
  // Shared passes to refuse before the first one runs, as an engine that
  // cannot map its wide scratch does.
  std::atomic<int> refuse_batched_prefill{0};
  // Runs inside every shared pass, before its rows.
  std::function<void()> during_prefill_batch;
  std::size_t actual_batch_width{4};
  bool prefix_reuse{true};
  bool preview_first_token{false};
  std::atomic<unsigned> previews{0};
  std::optional<gufo::ext::TextSchedulingProfile> scheduling;
  // Without `scheduling`, an unsplit profile of this many pass tokens, the
  // scheduler's prompt unit: passes beside decoders take one unit.
  std::size_t unit_tokens{gufo::sched::kPrefillUnitTokens};
  // Optional gate after a prefill enters and before it updates state.
  std::function<void(TextRunnerToken)> before_prefill;
  // Runs on the scheduler thread before each yield of a layered pass.
  std::function<void()> before_yield;
  // Each decode advance inside a yield takes this long.
  std::chrono::milliseconds yield_advance_delay{0};
  // Every decode advance takes this many microseconds.
  std::atomic<unsigned> advance_delay_us{0};
  // Runs where a restore copies its first rows in; set before the scheduler
  // starts.
  std::function<void()> restore_callback;
  // Whether restores may copy beside decode (a restore queue of its own).
  bool restore_beside_decode{true};
  std::atomic<bool> yielding{false};
  std::vector<std::string> output_pieces;
  // Text the fake's pieces hold back (HeldText); "*" marks a selected token
  // not advanced yet.
  std::string held_text;
  std::uint32_t max_context{128};
  std::optional<std::size_t> stop_after;
  std::optional<std::size_t> eos_after;
  // Requests share nothing unless asked; a capture observer implies it.
  bool snapshots{false};
  std::function<void()> snapshot_callback;
  // Like `snapshot_callback`, with the label of the request that captures.
  std::function<void(TextRunnerToken)> labeled_snapshot_callback;
  // Each slot's request label, set by its prefill; guarded by `mutex`.
  std::map<const void*, TextRunnerToken> slot_labels;
  [[nodiscard]] TextRunnerToken SlotLabel(const void* slot) const {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = slot_labels.find(slot);
    return found == slot_labels.end() ? 0 : found->second;
  }
  // Shared session state (#715): with `shared_full_sessions`, sessions keep
  // demand-mapped state of kFakeStateRowBytes per token in accounts, and
  // the runner's capacity holds that many sessions at full context beside
  // `shared_fixed_bytes` of fixed state each.
  std::optional<std::size_t> shared_full_sessions;
  std::size_t shared_fixed_bytes{0};
  std::mutex accounts_mutex;
  std::map<const void*, std::shared_ptr<gufo::mem::StateAccount>> accounts;
  std::shared_ptr<gufo::mem::StateAccount> AccountFor(const void* slot);
  [[nodiscard]] bool Retains() const {
    return snapshots || bool(snapshot_callback) ||
           bool(labeled_snapshot_callback);
  }
};

// 1,024 tokens per 2 MiB page.
constexpr std::size_t kFakeStateRowBytes = gufo::mem::kPageBytes / 1024;

std::shared_ptr<gufo::mem::StateAccount> FakeControl::AccountFor(
    const void* slot) {
  if (!shared_full_sessions)
    return nullptr;
  const std::lock_guard lock(accounts_mutex);
  auto& account = accounts[slot];
  if (!account) {
    account = std::make_shared<gufo::mem::StateAccount>();
    const gufo::mem::RegionShape shape{.row_bytes = kFakeStateRowBytes,
                                       .rows = max_context};
    // Trimming unmaps what the rows no longer need, as a region does.
    account->AddRegion(
        shape, 1, [raw = account.get(), shape](std::size_t rows) {
          const auto keep = gufo::mem::RegionPageBytes(shape, rows);
          const auto mapped = raw->mapped_bytes();
          if (mapped > keep)
            raw->OnUnmap(mapped - keep);
        });
  }
  return account;
}

// What a checkpoint restores besides the adapter's rows.
struct FakeFrontier {
  TextRunnerToken label{0};
  std::size_t position{0};
  std::size_t decode_count{0};
  std::optional<TextRunnerToken> frontier;
};

class ObservedAdapter final : public gufo::cache::testing::FakeAdapter {
public:
  explicit ObservedAdapter(std::shared_ptr<FakeControl> control)
      : FakeAdapter(64), control_(std::move(control)) {}
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard& guard) override {
    control_->states_created.fetch_add(1, std::memory_order_relaxed);
    return FakeAdapter::CreateSlot(guard);
  }
  bool Invalidate(gufo::cache::Slot& slot) noexcept override {
    // Assigning a cold slot also resets it; only discarded work counts.
    bool executed = true;
    try {
      executed = Positions(slot).front().valid_rows != 0;
    } catch (...) {
    }
    if (executed)
      control_->RecordInvalidation();
    return FakeAdapter::Invalidate(slot);
  }
  gufo::cache::Completion CopyRowsIn(gufo::cache::Slot& slot,
                                     gufo::cache::ComponentId id,
                                     gufo::cache::Rows first,
                                     gufo::cache::Rows end,
                                     std::span<const std::byte> bytes,
                                     gufo::cache::Stream& stream) override {
    if (first == 0 && control_->restore_callback)
      control_->restore_callback();
    return FakeAdapter::CopyRowsIn(slot, id, first, end, bytes, stream);
  }
  gufo::cache::Completion CapturePrivatePiece(
      const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
      std::size_t offset, std::span<std::byte> bytes,
      gufo::cache::Stream& stream) override {
    if (offset == 0 && control_->snapshot_callback)
      control_->snapshot_callback();
    if (offset == 0 && control_->labeled_snapshot_callback)
      control_->labeled_snapshot_callback(control_->SlotLabel(&slot));
    return FakeAdapter::CapturePrivatePiece(slot, id, offset, bytes, stream);
  }

private:
  std::shared_ptr<FakeControl> control_;
};

class FakeState final : public TextRunnerState, public FakeFrontier {
public:
  FakeState(gufo::cache::testing::FakeAdapter& adapter, gufo::cache::Slot& slot)
      : adapter(adapter), slot(slot) {}

  void Invalidate() noexcept override {
    (void)adapter.Invalidate(slot);
    static_cast<FakeFrontier&>(*this) = {};
  }
  [[nodiscard]] std::shared_ptr<gufo::mem::StateAccount> state_account()
      const override {
    return account;
  }
  // Maps the rows the position reached, as a model's write choke point
  // does: past what the shared budget allows it fails.
  void MapRows() const {
    if (!account)
      return;
    const auto target = account->BytesFor(position);
    const auto mapped = account->mapped_bytes();
    if (target > mapped && !account->OnMap(target - mapped))
      throw std::runtime_error("state memory exhausted");
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    cancellation = check;
  }

  gufo::cache::testing::FakeAdapter& adapter;
  gufo::cache::Slot& slot;
  std::shared_ptr<gufo::mem::StateAccount> account;
  CancellationCheck cancellation;
  // Executor selection survives lease facade destruction.
  const int* installed_delta{};
  int AdapterDelta() const { return installed_delta ? *installed_delta : 0; }
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

class FakeRunner : public TextModelRunner,
                   public gufo::ext::experimental::TextPrefillBatch {
public:
  explicit FakeRunner(std::shared_ptr<FakeControl> control)
      : control_(std::move(control)) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "scheduler-fake",
        .state_abi = "scheduler-fake-v1",
        .max_context = control_->max_context,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = control_->incremental_prefill,
                .final_token_advance_required =
                    control_->final_token_advance_required,
                .incremental_text_is_exact =
                    control_->incremental_text_is_exact,
                .multi_token_decode = control_->multi_token_decode,
                .batched_multi_token_decode =
                    control_->batched_multi_token_decode,
                .batched_multi_token_decode_max_width = 4,
                .prefix_reuse = control_->prefix_reuse && control_->Retains(),
                .constrained_multi_token_decode =
                    control_->constrained_multi_token_decode,
            },
        .sampling_defaults = control_->sampling_defaults,
        .sampling_preset = control_->sampling_preset,
        .scheduling =
            control_->scheduling.value_or(gufo::ext::TextSchedulingProfile{
                .pass_tokens = control_->unit_tokens}),
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    if (control_->shared_full_sessions) {
      const std::size_t demand = control_->max_context * kFakeStateRowBytes;
      const std::size_t session = demand + control_->shared_fixed_bytes;
      return {
          .resident_weights_bytes = 0,
          .state_capacity_bytes = *control_->shared_full_sessions * session,
          .per_request_state_bytes = session,
          .temporary_scratch_bytes = 0,
          .retained_snapshot_capacity_bytes = 1U << 25,
          .requires_device_runtime_lock = true,
          .demand_mapped_state_bytes = demand,
      };
    }
    return {
        .resident_weights_bytes = 0,
        .state_capacity_bytes = 8 * 64,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = 1U << 25,
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = control_->prompt_state_bytes_per_token,
        .prompt_admission_budget_bytes =
            control_->prompt_admission_budget_bytes,
        .prompt_admission_available_bytes =
            control_->prompt_admission_available_bytes,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{{
        .kind = TextExecutionPlanKind::kSerial,
        .physical_width = 1,
    }};
    if (control_->supports_batched_advance) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = 2,
      });
      if (control_->max_batch_width >= 4)
        plans.push_back({
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 4,
        });
    }
    return plans;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return {static_cast<TextRunnerToken>(text.size())};
  }

  [[nodiscard]] std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    if (!control_->structured_output)
      return TextModelRunner::BuildConstraintVocabulary();
    if (control_->vocabulary_failure)
      throw std::runtime_error("vocabulary build failed");
    control_->vocabulary_builds.fetch_add(1, std::memory_order_relaxed);
    return std::make_shared<gufo::sampling::ConstraintVocabulary>(
        256, [&pieces = control_->constraint_pieces](std::uint32_t id) {
          const auto found = pieces.find(id);
          return gufo::sampling::ConstraintVocabulary::Piece{
              found != pieces.end() ? found->second
                                    : std::string(1, static_cast<char>(id)),
              false};
        });
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::nullopt;
  }

  void SetPromptContext(TextRunnerState& state,
                        std::shared_ptr<const gufo::server::TextPromptContext>
                            context) const override {
    if (!control_->accepts_prompt_context)
      TextModelRunner::SetPromptContext(state, std::move(context));
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    control_->decode_calls.fetch_add(1, std::memory_order_relaxed);
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (!text.empty()) {
        text.push_back(',');
      }
      text += std::to_string(token);
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return gufo::server::testing::MakeFakeCacheResources(
        ledger, std::make_unique<ObservedAdapter>(control_),
        {.private_blocks = 512,
         .row_backing_bytes = 1024,
         .total_row_bytes = 1U << 24,
         .restore_beside_decode = control_->restore_beside_decode});
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    auto state = std::make_unique<FakeState>(
        dynamic_cast<gufo::cache::testing::FakeAdapter&>(adapter), slot);
    state->account = control_->AccountFor(&slot);
    Recall(*state);
    return state;
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t) const override {
    Recall(RequireFakeState(state));
  }

  void PrepareBatchExecution(TextRunnerState& state) const override {
    (void)RequireFakeState(state);
    control_->batch_preparations.fetch_add(1, std::memory_order_relaxed);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || prompt.empty()) {
      throw std::logic_error("invalid scheduler fake prefill");
    }
    fake.label = prompt.front();
    const std::size_t consumed = std::min(
        {max_input_tokens, prompt.size() - offset, control_->prefill_capacity});

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      control_->slot_labels[&fake.slot] = fake.label;
      control_->events.push_back({
          .kind = EventKind::kPrefill,
          .label = fake.label,
          .index = fake.position,
          .count = consumed,
      });
      if (control_->block_prefill_label == fake.label &&
          !control_->prefill_gate_entered) {
        control_->prefill_gate_entered = true;
        control_->prefill_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_prefill; });
        if (!released) {
          throw std::runtime_error("prefill gate timed out");
        }
      }
    }

    if (control_->before_prefill)
      control_->before_prefill(fake.label);

    // Layer groups: the host decodes other sessions between them.
    for (std::size_t group = 1; group < fake.prefill_yield_groups(); ++group) {
      control_->Log({.kind = EventKind::kYield,
                     .label = fake.label,
                     .index = fake.position,
                     .count = group});
      if (control_->before_yield)
        control_->before_yield();
      control_->yielding = true;
      fake.YieldPrefill();
      control_->yielding = false;
      control_->Log({.kind = EventKind::kResume,
                     .label = fake.label,
                     .index = fake.position,
                     .count = group});
    }

    const auto rows = prompt.subspan(offset, consumed);
    fake.adapter.Append(fake.slot, rows, rows);
    fake.position += consumed;
    fake.MapRows();
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = fake.label * 100 + fake.AdapterDelta();
    }
    Remember(fake);
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] std::size_t BatchPrefillRows() const override {
    return control_->batched_prefill ? control_->batch_prefill_rows : 0;
  }

  [[nodiscard]] std::size_t BatchPrefillMinRows() const override {
    return control_->batched_prefill_min_rows;
  }

  [[nodiscard]] std::vector<TextPrefillStep> PrefillBatch(
      std::span<const TextRunnerPrefill> prefills) const override {
    if (!control_->batched_prefill || prefills.size() < 2)
      throw std::invalid_argument("the fake does not share this pass");
    if (control_->refuse_batched_prefill > 0) {
      --control_->refuse_batched_prefill;
      throw std::invalid_argument("injected shared prefill refusal");
    }
    control_->Log({.kind = EventKind::kPrefillBatch,
                   .label = 0,
                   .index = 0,
                   .count = prefills.size()});
    // Inside the pass, as a model checks each session's cancellation while
    // it runs that session's rows.
    if (control_->during_prefill_batch)
      control_->during_prefill_batch();
    for (const auto& prefill : prefills) {
      const auto& fake = RequireFakeState(prefill.state.get());
      if (fake.cancellation && fake.cancellation())
        throw std::runtime_error("generation cancelled");
    }
    std::vector<TextPrefillStep> steps(prefills.size());
    for (std::size_t i = 0; i < prefills.size(); ++i) {
      auto& fake = RequireFakeState(prefills[i].state.get());
      const auto prompt = prefills[i].prompt;
      const auto offset = prefills[i].offset;
      if (offset != fake.position || prompt.empty())
        throw std::logic_error("invalid scheduler fake prefill");
      fake.label = prompt.front();
      const std::size_t consumed =
          std::min({prefills[i].limit, prompt.size() - offset,
                    control_->prefill_capacity});
      {
        const std::lock_guard<std::mutex> lock(control_->mutex);
        control_->slot_labels[&fake.slot] = fake.label;
        control_->events.push_back({
            .kind = EventKind::kPrefill,
            .label = fake.label,
            .index = fake.position,
            .count = consumed,
        });
      }
      const auto rows = prompt.subspan(offset, consumed);
      fake.adapter.Append(fake.slot, rows, rows);
      fake.position += consumed;
      fake.MapRows();
      const bool ready = fake.position == prompt.size();
      if (ready)
        fake.frontier = fake.label * 100;
      Remember(fake);
      steps[i] = {.consumed_tokens = consumed, .decode_ready = ready};
    }
    return steps;
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      gufo::sampling::SamplerState& sampler) const override {
    const auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no frontier");
    }
    auto probabilities = sampler.config().logprobs
                             ? std::optional(gufo::sampling::TokenLogprobs{
                                   {*fake.frontier, -0.25}, {}})
                             : std::nullopt;
    if (control_->stop_after && fake.decode_count >= *control_->stop_after)
      return {.stop = true, .logprobs = probabilities};
    if (control_->eos_after && fake.decode_count >= *control_->eos_after &&
        fake.stop_at_eos())
      return {.stop = true};
    if (!control_->output_pieces.empty()) {
      const auto index =
          static_cast<std::size_t>(*fake.frontier - fake.label * 100);
      if (index >= control_->output_pieces.size())
        return {.stop = true};
      return {.token = *fake.frontier,
              .piece = control_->output_pieces[index],
              .logprobs = probabilities};
    }
    return {
        .stop = false,
        .token = *fake.frontier,
        .piece = std::to_string(*fake.frontier),
        .logprobs = probabilities,
    };
  }

  [[nodiscard]] std::string HeldText(
      const TextRunnerState& state,
      std::optional<TextRunnerToken> unadvanced) const override {
    if (control_->throw_held_text_label == RequireFakeState(state).label)
      throw std::runtime_error("injected held text failure");
    if (control_->held_text.empty())
      return {};
    return control_->held_text + (unadvanced ? "*" : "");
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state,
      gufo::sampling::SamplerState& sampler) const override {
    if (!control_->preview_first_token)
      return std::nullopt;
    control_->previews.fetch_add(1);
    return SelectNext(state, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    const auto started = std::chrono::steady_clock::now();
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value() || token != *fake.frontier) {
      throw std::logic_error("scheduler fake frontier mismatch");
    }
    if (control_->yielding)
      std::this_thread::sleep_for(control_->yield_advance_delay);
    if (const auto delay = control_->advance_delay_us.load())
      std::this_thread::sleep_for(std::chrono::microseconds(delay));

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      if (control_->block_advance_label == fake.label &&
          fake.decode_count == control_->block_advance_at &&
          !control_->advance_gate_entered) {
        control_->advance_gate_entered = true;
        control_->advance_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_advance; });
        if (!released) {
          throw std::runtime_error("advance gate timed out");
        }
      }
      if (control_->throw_advance_label == fake.label) {
        throw std::runtime_error("injected scheduler runner failure");
      }
      control_->events.push_back({
          .kind = EventKind::kAdvance,
          .label = fake.label,
          .index = fake.decode_count,
          .count = 1,
      });
    }

    fake.adapter.Append(fake.slot, {&token, 1}, {&token, 1});
    ++fake.position;
    fake.MapRows();
    ++fake.decode_count;
    fake.frontier = fake.installed_delta
                        ? fake.label * 100 + fake.AdapterDelta() +
                              static_cast<TextRunnerToken>(fake.decode_count)
                        : token + 1;
    Remember(fake);
    if (fake.label == 1)
      control_->first_request_advance_ns.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - started)
              .count(),
          std::memory_order_relaxed);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler) const override {
    if (!control_->multi_token_decode &&
        !control_->constrained_multi_token_decode) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no multi-token frontier");
    }
    if (!control_->multi_token_decode &&
        (!sampler.HasConstraint() || sampler.config().uses_random_sampling()))
      throw std::logic_error(
          "host sent an unconstrained request to DecodeStep");
    const std::size_t count = std::min<std::size_t>(max_tokens, 3);
    TextDecodeStep step;
    step.selections.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      auto selection = SelectNext(state, sampler);
      if (selection.stop) {
        step.stop = true;
        step.terminal_logprobs = selection.logprobs;
        break;
      }
      Advance(state, selection.token);
      step.selections.push_back(std::move(selection));
    }
    step.draft_rounds = 1;
    step.draft_tokens = count + 1;
    step.draft_accepted_tokens = count;
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const gufo::server::TextRunnerDecode> decodes) const override {
    auto steps = TextModelRunner::DecodeBatch(decodes);
    const auto width = std::min(control_->actual_batch_width, decodes.size());
    for (auto& step : steps) {
      step.execution_plan = {.kind = width > 1 ? TextExecutionPlanKind::kBatched
                                               : TextExecutionPlanKind::kSerial,
                             .physical_width = width};
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> labels;
    labels.reserve(advances.size());
    for (const auto& advance : advances) {
      labels.push_back(RequireFakeState(advance.state.get()).label);
    }
    {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      control_->advance_batches.push_back(std::move(labels));
    }
    TextModelRunner::AdvanceBatch(advances);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFakeState(state).position;
  }

  void Idle() const override {
    control_->idle_calls.fetch_add(1, std::memory_order_relaxed);
    control_->condition.notify_all();
  }

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    control_->idle_probes.fetch_add(1, std::memory_order_relaxed);
    control_->condition.notify_all();
    return control_->idle_probe_status.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool DeviceUsable() const override {
    control_->device_probes.fetch_add(1, std::memory_order_relaxed);
    return control_->device_usable.load(std::memory_order_relaxed);
  }

private:
  void Remember(const FakeState& state) const {
    const std::lock_guard lock(frontier_mutex_);
    frontiers_[state.adapter.RecurrentHash(state.slot)] = state;
  }
  void Recall(FakeState& state) const {
    const std::lock_guard lock(frontier_mutex_);
    const auto found = frontiers_.find(state.adapter.RecurrentHash(state.slot));
    static_cast<FakeFrontier&>(state) =
        found == frontiers_.end() ? FakeFrontier{} : found->second;
  }
  std::shared_ptr<FakeControl> control_;
  mutable std::mutex frontier_mutex_;
  mutable std::unordered_map<std::uint64_t, FakeFrontier> frontiers_;
};

class AdapterRunner final : public FakeRunner,
                            public gufo::ext::TextLoraCapability {
public:
  using FakeRunner::FakeRunner;
  gufo::ext::TextLoraCapability* TextLora() override { return this; }
  std::vector<std::size_t> finalized;
  void FinalizeRegistration(std::size_t sessions) override {
    finalized.push_back(sessions);
  }
  struct Handle : gufo::ext::TextLoraHandle {
    int delta;
    explicit Handle(int d) : delta(d) {}
  };
  gufo::ext::TextLoraRegistration Register(const std::string& path) override {
    // "max" and "over": one pair at the largest rank and one above it.
    if (path == "max" || path == "over")
      return {std::make_shared<Handle>(0),
              std::string(64, 'c'),
              path,
              {},
              0,
              {gufo::lora::kTextLoraMaxRank + (path == "over" ? 1U : 0U)},
              gufo::ext::TextAdapterKind::kLora,
              {}};
    if (path != "a" && path != "b")
      throw std::invalid_argument("unrecognized fake adapter");
    return {std::make_shared<Handle>(path == "a" ? 10 : 20),
            std::string(64, path.front()),
            path,
            "prefix",
            4,
            {2, 4, 16}};
  }
  gufo::ext::TextLoraRegistration RegisterSteering(
      const std::string& path, gufo::ext::TextAdapterKind kind) override {
    // "wrong-kind" and "with-ranks" return registrations the registry must
    // refuse: another kind than requested, and LoRA ranks on a steering file.
    if (path != "s" && path != "wrong-kind" && path != "with-ranks")
      throw std::invalid_argument("unrecognized fake steering vector");
    gufo::ext::TextLoraRegistration result{
        std::make_shared<Handle>(100), std::string(64, 'c'), {}, {}, 0, {}};
    result.kind = kind;
    if (path == "wrong-kind")
      result.kind = kind == gufo::ext::TextAdapterKind::kSteeringAddition
                        ? gufo::ext::TextAdapterKind::kSteeringAblation
                        : gufo::ext::TextAdapterKind::kSteeringAddition;
    if (path == "with-ranks")
      result.ranks = {4};
    result.warnings = {"fake hint"};
    return result;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    auto state = FakeRunner::BindComponentState(adapter, slot);
    RequireFakeState(*state).installed_delta = &slot_deltas_[&slot];
    return state;
  }
  void Install(TextRunnerState& state,
               std::shared_ptr<const gufo::ext::TextLoraSelection> selection)
      const override {
    int delta = 0;
    if (selection)
      for (const auto& term : *selection)
        delta += static_cast<int>(
            dynamic_cast<const Handle&>(*term.handle).delta *
            (term.multipliers.empty() ? term.scale : term.multipliers.at(0)));
    slot_deltas_.at(&RequireFakeState(state).slot) = delta;
  }
  // Prompt preparation fails this many more times.
  mutable std::atomic<int> render_failures{0};
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    if (render_failures.fetch_sub(1) > 0)
      return std::nullopt;
    return std::vector<TextRunnerToken>{1};
  }
  void AdvanceBatch(std::span<const TextRunnerAdvance> rows) const override {
    for (const auto& row : rows)
      Expect(RequireFakeState(row.state.get()).AdapterDelta() ==
                 RequireFakeState(rows.front().state.get()).AdapterDelta(),
             "mixed selections in physical batch");
    FakeRunner::AdvanceBatch(rows);
  }

private:
  mutable std::map<const gufo::cache::Slot*, int> slot_deltas_;
};

std::unique_ptr<TextGenerationScheduler> MakeScheduler(
    const std::shared_ptr<FakeControl>& control, std::size_t capacity,
    std::size_t unit_tokens = 0, TextSchedulerPolicy scheduler_policy = {}) {
  if (unit_tokens != 0) {
    scheduler_policy.prefill_unit_tokens = unit_tokens;
    control->unit_tokens = unit_tokens;
  }
  auto runner = std::make_shared<FakeRunner>(control);
  auto pool = std::make_shared<TextRunnerPool>(std::move(runner), capacity);
  return std::make_unique<TextGenerationScheduler>(std::move(pool),
                                                   scheduler_policy);
}

std::size_t EventIndex(std::span<const Event> events, EventKind kind,
                       TextRunnerToken label, std::size_t occurrence = 0) {
  std::size_t seen = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind == kind && events[index].label == label) {
      if (seen == occurrence) {
        return index;
      }
      ++seen;
    }
  }
  return events.size();
}

std::vector<TextRunnerToken> ExpectedTokens(TextRunnerToken label,
                                            std::size_t count) {
  std::vector<TextRunnerToken> tokens;
  tokens.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens.push_back(label * 100 + static_cast<TextRunnerToken>(index));
  }
  return tokens;
}

TextRequestMetadata ClientMetadata(std::string client_id) {
  return {
      .client_id = std::move(client_id),
      .deadline = std::nullopt,
      .request_start = TextGenerationScheduler::Clock::now(),
  };
}

std::vector<TextRunnerToken> SharedPrompt(std::size_t shared,
                                          TextRunnerToken tail_start,
                                          std::size_t tail) {
  std::vector<TextRunnerToken> prompt{1};
  for (std::size_t index = 1; index < shared; ++index)
    prompt.push_back(1000 + static_cast<TextRunnerToken>(index));
  for (std::size_t index = 0; index < tail; ++index)
    prompt.push_back(tail_start + static_cast<TextRunnerToken>(index));
  return prompt;
}

std::shared_ptr<FakeControl> SharedPrefixControl(bool snapshots) {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 256;
  if (snapshots)
    control->snapshot_callback = [] {};
  return control;
}

void TestConcurrentSharedPrefixesPrefillOnce() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  const auto leader_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(leader_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  // Arrivals while the leader prefills: an identical prompt, one diverging
  // after the shared system prompt, and one sharing too little to wait for.
  auto identical = scheduler->Submit(leader_prompt, 2, 0.0F);
  auto diverging = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  auto unrelated = scheduler->Submit(SharedPrompt(100, 9000, 900), 2, 0.0F);
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = identical.Wait();
  const auto d = diverging.Wait();
  const auto e = unrelated.Wait();
  for (const auto* result : {&a, &b, &d, &e})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "shared-prefix waiting preserves every output");
  Expect(a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
         "the leader prefills its prompt without waiting");
  Expect(b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 &&
             b.shared_prefix_wait_ms > 0.0,
         "an identical arrival restores the leader's last prefill position");
  Expect(
      d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 &&
          d.shared_prefix_wait_ms > 0.0,
      "a diverging arrival restores the shared prefix and prefills its tail");
  Expect(e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 &&
             e.shared_prefix_wait_ms == 0.0,
         "a short shared prefix is prefilled without waiting");
}

void TestQueuedPromptsShareOnePrefillPass() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 4;
  control->batched_prefill = true;
  control->batch_prefill_rows = 32;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto prompt = [](TextRunnerToken label) {
    std::vector<TextRunnerToken> tokens{label};
    for (std::size_t index = 1; index < 9; ++index)
      tokens.push_back(2000 + label * 10 + index);
    return tokens;
  };
  // The first prompt holds the worker mid-chunk; the other three queue
  // behind it and share every later pass with it.
  auto first = scheduler->Submit(prompt(2), 2, 0.0F);
  control->WaitForPrefill(2);
  auto second = scheduler->Submit(prompt(3), 2, 0.0F);
  auto third = scheduler->Submit(prompt(4), 2, 0.0F);
  auto fourth = scheduler->Submit(prompt(5), 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(2, 2),
         "the gated prompt keeps its output");
  for (const auto [request, label] : {std::pair{&second, TextRunnerToken{3}},
                                      std::pair{&third, TextRunnerToken{4}},
                                      std::pair{&fourth, TextRunnerToken{5}}}) {
    const auto result = request->Wait();
    Expect(result.tokens == ExpectedTokens(label, 2),
           "a batched prompt keeps its output");
    Expect(result.prefill_tokens == 9, "a batched prompt prefills once");
  }
  std::size_t batches = 0;
  std::size_t widest = 0;
  for (const auto& event : control->Events()) {
    if (event.kind != EventKind::kPrefillBatch)
      continue;
    ++batches;
    widest = std::max(widest, event.count);
  }
  Expect(batches >= 2 && widest == 4,
         "the queued prompts share their prefill passes");
}

// A runner whose fused routes differ from a serial pass below one vector
// batch keeps such a request out of every shared pass, so its rows always
// come from the serial route.
void TestNarrowShareKeepsItsOwnPass() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 4;
  control->batched_prefill = true;
  control->batch_prefill_rows = 32;
  control->batched_prefill_min_rows = 9;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto prompt = [](TextRunnerToken label, std::size_t tokens) {
    std::vector<TextRunnerToken> out{label};
    for (std::size_t index = 1; index < tokens; ++index)
      out.push_back(2000 + label * 10 + index);
    return out;
  };
  auto wide = scheduler->Submit(prompt(2, 9), 2, 0.0F);
  control->WaitForPrefill(2);
  auto narrow = scheduler->Submit(prompt(3, 8), 2, 0.0F);
  control->ReleasePrefill();
  Expect(wide.Wait().tokens == ExpectedTokens(2, 2),
         "the wide prompt keeps its output");
  const auto narrow_result = narrow.Wait();
  Expect(narrow_result.tokens == ExpectedTokens(3, 2),
         "the narrow prompt keeps its output");
  Expect(narrow_result.prefill_tokens == 8,
         "the narrow prompt prefills once, on its own");
  std::size_t batches = 0;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefillBatch)
      ++batches;
  Expect(batches == 0, "a share under the runner's minimum keeps its own pass");
}

// A shared pass the engine refuses before feeding anything leaves every
// session where it was, so the scheduler retries the front request alone and
// the rest keep their places.
void TestRefusedSharedPrefillFallsBackToSerial() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 4;
  control->batched_prefill = true;
  control->batch_prefill_rows = 32;
  control->refuse_batched_prefill = 1;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto prompt = [](TextRunnerToken label) {
    std::vector<TextRunnerToken> tokens{label};
    for (std::size_t index = 1; index < 9; ++index)
      tokens.push_back(2000 + label * 10 + index);
    return tokens;
  };
  auto first = scheduler->Submit(prompt(2), 2, 0.0F);
  control->WaitForPrefill(2);
  auto second = scheduler->Submit(prompt(3), 2, 0.0F);
  auto third = scheduler->Submit(prompt(4), 2, 0.0F);
  auto fourth = scheduler->Submit(prompt(5), 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(2, 2),
         "the gated prompt keeps its output across a refused shared pass");
  for (const auto [request, label] : {std::pair{&second, TextRunnerToken{3}},
                                      std::pair{&third, TextRunnerToken{4}},
                                      std::pair{&fourth, TextRunnerToken{5}}}) {
    const auto result = request->Wait();
    Expect(result.tokens == ExpectedTokens(label, 2),
           "a prompt behind a refused shared pass keeps its output");
    Expect(result.prefill_tokens == 9,
           "a prompt behind a refused shared pass prefills once");
    Expect(result.prefill_fallback_reason == "shared_prefill_unavailable",
           "a refused shared pass records why it degraded");
  }
  Expect(control->refuse_batched_prefill == 0,
         "the refused pass was attempted once");
}

// A request cancelled while a shared pass runs its rows must not fail the
// peers in that pass: the pass finishes, as a serial step that retains its
// frontier does, and the cancelled request completes after it.
void TestCancelledShareDoesNotFailItsPeers() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->batched_prefill = true;
  control->batch_prefill_rows = 32;
  control->block_prefill_label = 2;
  std::atomic<bool> cancel{false};
  // The gated prompt is still prefilling when the others join it, so no
  // decoder holds the shared pass back.
  control->prefill_capacity = 4;
  control->during_prefill_batch = [&] { cancel = true; };
  auto scheduler = MakeScheduler(control, 4);
  const auto prompt = [](TextRunnerToken label) {
    std::vector<TextRunnerToken> tokens{label};
    for (std::size_t index = 1; index < 9; ++index)
      tokens.push_back(2000 + label * 10 + index);
    return tokens;
  };
  auto first = scheduler->Submit(prompt(2), 2, 0.0F);
  control->WaitForPrefill(2);
  auto second = scheduler->Submit(prompt(3), 2, 0.0F);
  auto cancelled =
      scheduler->Submit(prompt(4), 2, 0.0F, [&] { return cancel.load(); });
  auto fourth = scheduler->Submit(prompt(5), 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(2, 2),
         "the gated prompt keeps its output");
  for (const auto [request, label] : {std::pair{&second, TextRunnerToken{3}},
                                      std::pair{&fourth, TextRunnerToken{5}}}) {
    const auto result = request->Wait();
    Expect(!result.cancelled && result.tokens == ExpectedTokens(label, 2),
           "a peer of a cancelled share keeps its output");
  }
  Expect(cancelled.Wait().cancelled,
         "the share cancelled during the pass completes as cancelled");
  Expect(cancel.load(), "the shared pass ran");
}

// A shared pass runs past the prompt's stable boundary, which it cannot
// capture in place. The complete prompt is still captured: an unchanged
// retry of a batched prompt reuses as much as after a serial prefill.
void TestSharedPrefillKeepsCompletePromptSnapshot() {
  std::vector<std::size_t> retry_cached;
  std::vector<std::size_t> batches;
  for (const bool batched : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->batched_prefill = batched;
    control->batch_prefill_rows = 32;
    control->prefill_capacity = 4;
    control->snapshots = true;
    control->block_prefill_label = 2;
    auto scheduler = MakeScheduler(control, 4);
    const auto prompt = [](TextRunnerToken label) {
      std::vector<TextRunnerToken> tokens{label};
      for (std::size_t index = 1; index < 9; ++index)
        tokens.push_back(2000 + label * 10 + index);
      return tokens;
    };
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.cache_prefix_tokens = 5;
    auto first = scheduler->Submit(prompt(2), 2, 0.0F, {}, false, metadata);
    control->WaitForPrefill(2);
    std::vector<TextGenerationScheduler::Request> queued;
    for (const TextRunnerToken label : {3, 4, 5})
      queued.push_back(
          scheduler->Submit(prompt(label), 2, 0.0F, {}, false, metadata));
    control->ReleasePrefill();
    (void)first.Wait();
    for (auto& request : queued)
      (void)request.Wait();
    std::size_t shared = 0;
    for (const auto& event : control->Events())
      shared += event.kind == EventKind::kPrefillBatch;
    batches.push_back(shared);
    const auto retry =
        scheduler->Submit(prompt(4), 2, 0.0F, {}, false, metadata).Wait();
    Expect(retry.tokens == ExpectedTokens(4, 2), "the retry keeps its output");
    retry_cached.push_back(retry.cached_prompt_tokens);
  }
  Expect(batches[0] == 0 && batches[1] != 0,
         "only the batched run shares a prefill pass");
  Expect(retry_cached[0] > 5 && retry_cached[1] == retry_cached[0],
         "an unchanged retry of a batched prompt reuses the complete prompt");
}

// A shared pass ends at the prompt's stable boundary and captures it, as a
// serial prefill does. A next turn that rewrites everything after the
// boundary, as a client dropping reasoning sends, reuses it either way. A
// tail under the runner's minimum width keeps its request out of the shared
// pass, since the serial pass captures the boundary in place.
void TestSharedPrefillCapturesStableBoundary() {
  struct Case {
    std::size_t min_rows;
    std::size_t prompt_tokens;
    std::size_t boundary;
    bool shared;
  };
  for (const auto& test :
       {Case{0, 9, 5, true}, Case{9, 20, 10, true}, Case{9, 20, 15, false}}) {
    std::vector<std::size_t> next_cached;
    std::vector<std::size_t> batches;
    for (const bool batched : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 4096;
      control->batched_prefill = batched;
      control->batched_prefill_min_rows = test.min_rows;
      control->batch_prefill_rows = 64;
      control->prefill_capacity = 4;
      control->snapshots = true;
      control->block_prefill_label = 2;
      auto scheduler = MakeScheduler(control, 4);
      const auto prompt = [&](TextRunnerToken label) {
        std::vector<TextRunnerToken> tokens{label};
        for (std::size_t index = 1; index < test.prompt_tokens; ++index)
          tokens.push_back(2000 + label * 100 + index);
        return tokens;
      };
      TextGenerationScheduler::RequestMetadata metadata;
      metadata.cache_prefix_tokens = test.boundary;
      auto first = scheduler->Submit(prompt(2), 2, 0.0F, {}, false, metadata);
      control->WaitForPrefill(2);
      std::vector<TextGenerationScheduler::Request> queued;
      for (const TextRunnerToken label : {3, 4, 5})
        queued.push_back(
            scheduler->Submit(prompt(label), 2, 0.0F, {}, false, metadata));
      control->ReleasePrefill();
      (void)first.Wait();
      for (auto& request : queued)
        (void)request.Wait();
      std::size_t shared = 0;
      for (const auto& event : control->Events())
        shared += event.kind == EventKind::kPrefillBatch;
      batches.push_back(shared);
      auto next = prompt(4);
      next.resize(test.boundary);
      for (const TextRunnerToken token : {7001, 7002, 7003, 7004})
        next.push_back(token);
      const auto result =
          scheduler->Submit(next, 2, 0.0F, {}, false, metadata).Wait();
      Expect(result.tokens == ExpectedTokens(4, 2),
             "the rewritten turn keeps its output");
      next_cached.push_back(result.cached_prompt_tokens);
    }
    Expect(batches[0] == 0 && (batches[1] != 0) == test.shared,
           "a shared pass forms unless the boundary leaves a narrow tail");
    Expect(next_cached[0] == test.boundary && next_cached[1] == next_cached[0],
           "a rewritten turn after a shared pass reuses the stable boundary");
  }
}

// The leader is cancelled while the worker is still inside its first prefill
// chunk, before the follower can be admitted, so the follower never waits.
void TestLeaderCancelledBeforeFollowerIsAdmitted() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  leader.Cancel();
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = follower.Wait();
  Expect(a.cancelled, "the leader is cancelled");
  Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
             b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
         "a follower admitted after its leader's cancellation prefills alone");
}

void TestParkedFollowerSurvivesLeaderCancellation() {
  for (const bool fail_capture : {false, true}) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        if (!release.try_acquire_for(kTestTimeout))
          throw std::runtime_error("shared snapshot gate timed out");
        if (fail_capture)
          throw std::runtime_error("injected shared snapshot failure");
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto prompt = SharedPrompt(1200, 7000, 100);
    auto leader = scheduler->Submit(prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto follower = scheduler->Submit(prompt, 2, 0.0F);
    control->ReleasePrefill();

    // This fresh short prompt has no grid or fallback snapshot at 1299.
    // Only the parked follower asks the leader to capture that boundary.
    const bool capturing = entered.try_acquire_for(kTestTimeout);
    const auto events = control->Events();
    const bool at_shared_boundary =
        !events.empty() && events.back().kind == EventKind::kPrefill &&
        events.back().index + events.back().count == prompt.size() - 1;
    leader.Cancel();
    release.release();
    Expect(capturing && at_shared_boundary,
           "the follower is parked before its leader is cancelled");

    auto completed = std::async(std::launch::async, [&] {
      return std::pair{leader.Wait(), follower.Wait()};
    });
    Expect(completed.wait_for(kTestTimeout) == std::future_status::ready,
           "a parked follower is released after leader cancellation");
    const auto [a, b] = completed.get();
    Expect(a.cancelled && a.tokens.empty(),
           "the leader is cancelled before completing prefill");
    Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
               b.shared_prefix_wait_ms > 0.0 &&
               b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
           "the parked follower completes with exact prompt accounting");
    Expect(b.cached_prompt_tokens == (fail_capture ? 0 : prompt.size() - 1),
           "only a successfully captured shared checkpoint is reused");

    auto next = std::async(std::launch::async, [&] {
      return scheduler->Submit({2, 20, 21}, 2, 0.0F).Wait();
    });
    Expect(next.wait_for(kTestTimeout) == std::future_status::ready,
           "leader cancellation leaves capacity for an independent request");
    const auto next_result = next.get();
    Expect(!next_result.cancelled && next_result.tokens == ExpectedTokens(2, 2),
           "the independent request completes with its own state");
  }
}

void TestSharedPrefixWaitRequiresPrefixReuse() {
  auto control = SharedPrefixControl(false);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto b = follower.Wait();
  Expect(b.tokens == ExpectedTokens(1, 2) && b.shared_prefix_wait_ms == 0.0 &&
             b.prefill_tokens == prompt.size(),
         "runners without prefix reuse never park concurrent requests");
}

// A read-only resident shares no checkpoint. A request whose prompt it shares
// longest still parks behind the capturing peer that shares a shorter prefix,
// instead of picking the read-only one and prefilling alone.
void TestSharedPrefixWaitSkipsReadOnlyLeader() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  TextGenerationScheduler::RequestMetadata read_only;
  read_only.cache_capture = false;
  const auto prompt = SharedPrompt(1200, 8000, 100);
  auto reader = scheduler->Submit(prompt, 2, 0.0F, {}, false, read_only);
  control->WaitForPrefill(1);
  auto peer = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  const auto r = reader.Wait();
  const auto p = peer.Wait();
  const auto f = follower.Wait();
  for (const auto* result : {&r, &p, &f})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "read-only peers preserve every output");
  Expect(p.shared_prefix_wait_ms == 0.0 && p.prefill_tokens == 1300,
         "nobody parks behind a read-only request");
  Expect(f.cached_prompt_tokens == 1200 && f.shared_prefix_wait_ms > 0.0,
         "a peer parks behind the capturing request, not the read-only one");
}

// A scheduled read-only request captures no checkpoint and keeps no frontier,
// so the same prompt sent next reuses nothing.
void TestReadOnlyRequestRetainsNothing() {
  std::atomic<unsigned> captures{0};
  auto control = SharedPrefixControl(false);
  control->snapshot_callback = [&] { captures.fetch_add(1); };
  auto scheduler = MakeScheduler(control, 1);
  TextGenerationScheduler::RequestMetadata read_only;
  read_only.cache_capture = false;
  const auto prompt = SharedPrompt(1200, 7000, 100);
  const auto first =
      scheduler->Submit(prompt, 2, 0.0F, {}, false, read_only).Wait();
  Expect(captures.load() == 0, "a read-only request captures nothing");
  const auto second = scheduler->Submit(prompt, 2, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(1, 2) &&
             second.tokens == ExpectedTokens(1, 2),
         "read-only output matches");
  Expect(second.cached_prompt_tokens == 0,
         "a read-only request leaves no checkpoint or frontier to reuse");
  Expect(first.prefill_tokens == prompt.size(),
         "a read-only request prefills its whole prompt cold");
}

void TestParkedFollowersReserveVisibleSessions() {
  namespace metrics = gufo::server::testing;
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("shared snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2);
  const auto processing_before = metrics::RequestsProcessing();
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "shared checkpoint capture starts");
  auto third = scheduler->Submit({2, 20}, 2, 0.0F);
  bool exceeded_capacity = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < deadline) {
    exceeded_capacity |= metrics::RequestsProcessing() - processing_before > 2;
    std::this_thread::yield();
  }
  const auto states = scheduler->SessionStates();
  const bool reserved = states.size() == 2 && states[0].processing &&
                        states[1].processing &&
                        states[0].request_id == leader.id() &&
                        states[1].request_id == follower.id();
  const bool queued = third.phase() == TextRequestPhase::kQueued;
  release.release();
  (void)leader.Wait();
  const auto reused = follower.Wait();
  const auto independent = third.Wait();
  Expect(!exceeded_capacity && reserved && queued,
         "parked followers reserve sessions and keep newer arrivals queued");
  Expect(reused.cached_prompt_tokens > 0 &&
             independent.tokens == ExpectedTokens(2, 2),
         "reserved followers resume and then release admission capacity");
}

void TestRetainedHistoryBeatsSharedPrefixWait() {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 3);
  const auto history = SharedPrompt(1200, 7000, 100);
  (void)scheduler->Submit(history, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  // The next turn of the retained conversation shares more with its own
  // checkpoint than with the leader, so it must not wait for the leader.
  auto next_turn = history;
  next_turn.insert(next_turn.end(), {9001, 9002, 9003});
  auto continuation = scheduler->Submit(next_turn, 2, 0.0F);
  control->ReleasePrefill();
  const auto c = continuation.Wait();
  (void)leader.Wait();
  Expect(c.shared_prefix_wait_ms == 0.0 &&
             c.cached_prompt_tokens >= history.size(),
         "a longer retained prefix is reused without waiting");
}

void TestAwaitedCheckpointSurvivesCachePressure() {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 2);
  // Fill every checkpoint record with unrelated conversations, as on a
  // long-running server. Optional copies can no longer be admitted.
  for (TextRunnerToken label = 2; label < 200; ++label)
    (void)scheduler->Submit({label, 1, 2}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto result = follower.Wait();
  Expect(result.shared_prefix_wait_ms > 0.0 &&
             result.cached_prompt_tokens == 1200 &&
             result.prefill_tokens == 100,
         "a checkpoint peers wait for is retained under cache pressure");
}

void TestIdlePrefillUsesBulkWorkUnit() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 1, 2);

  const auto result = scheduler->Submit({7, 70, 71, 72, 73}, 2, 0.0F).Wait();

  const auto events = control->Events();
  Expect(events.front().kind == EventKind::kPrefill &&
             events.front().label == 7 && events.front().count == 5,
         "decode-idle prefill consumes the complete prompt");
  Expect(result.prefill_chunks == 1 && result.prefill_tokens == 5,
         "decode-idle prefill metrics report one bulk work unit");
  Expect(result.active_decode_prefill_chunks == 0,
         "decode-idle prefill is not counted as active-decode work");
  Expect(result.requested_logical_concurrency == 1 &&
             result.physical_execution_width == 1 &&
             result.execution_plan == "serial-c1",
         "C=1 telemetry reports immediate serial dispatch");
}

void TestRunnerCanSkipUnusedFinalAdvance() {
  auto control = std::make_shared<FakeControl>();
  control->final_token_advance_required = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.tokens == ExpectedTokens(7, 2),
         "skipped final advance preserves emitted tokens");

  std::size_t advances = 0;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kAdvance && event.label == 7) {
      ++advances;
    }
  }
  Expect(advances == 1,
         "runner skips the unused frontier computation after the final token");
}

// A retained frontier covers a capped reply in both decode modes, so the next
// turn continues the same executed history and prefills only its own tokens.
void TestRetainedCappedReplyExecutesFinalToken() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->final_token_advance_required = false;
    control->multi_token_decode = multi;
    control->snapshots = true;
    auto scheduler = MakeScheduler(control, 1);

    const auto capped = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
    Expect(capped.tokens == ExpectedTokens(7, 2) &&
               capped.finish_reason == Finish::kLength,
           "a capped request emits its complete token budget");
    std::size_t advances = 0;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kAdvance && event.label == 7) {
        ++advances;
      }
    }
    Expect(advances == 2,
           "a retained capped request executes each emitted token once");

    const auto next = scheduler->Submit({7, 70, 700, 701, 71}, 1, 0.0F).Wait();
    Expect(next.cache_hit && next.cached_prompt_tokens == 4 &&
               next.prefill_tokens == 1,
           "the next turn reuses the complete capped reply");
  }
}

void TestRunnerCanReuseExactIncrementalText() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.text == "700701",
         "exact incremental pieces form the final response text");
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "exact incremental text avoids duplicate final decoding");
}

// An armed `--trace` records each finished request under the HTTP request id
// bound where it was submitted: the prompt as the runner decodes it, the
// effective limits and sampling, the cache outcome and the raw output.
void TestGenerationTraceRecordsPromptAndOutput() {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);
  (void)scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "an unarmed trace decodes no prompt");

  const auto path = fs::temp_directory_path() /
                    ("gufo-scheduler-trace-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  Expect(!Trace::Open(path.string()).has_value(), "trace file opens");
  gufo::sampling::SamplingConfig sampling;
  sampling.temperature = 0.7F;
  sampling.top_k = 4;
  sampling.seed = 9;
  TextGenerationScheduler::Result result;
  {
    const Trace::RequestScope scope("r42");
    result = scheduler->Submit({7, 8}, 2, sampling).Wait();
  }
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 1,
         "an armed trace decodes the prompt once");
  control->throw_advance_label = 9;
  bool failed = false;
  {
    const Trace::RequestScope scope("r43");
    try {
      (void)scheduler->Submit({9}, 2, sampling).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
  }
  Trace::Close();
  Expect(failed, "the injected runner failure reaches the consumer");

  std::vector<gufo::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      records.push_back(gufo::json::parse(line));
    }
  }
  fs::remove(path);
  Expect(records.size() == 2, "one generation record per request");
  const auto& record = records.front();
  Expect(record.member_str("event") == "generation" &&
             record.member_str("request") == "r42",
         "the record names the bound HTTP request");
  Expect(record.member_str("prompt") == "7,8",
         "the prompt is recorded as the runner decodes it");
  Expect(!result.text.empty() && record.member_str("output") == result.text,
         "the output is the generated text before transport parsing");
  Expect(record.member_size("max_tokens") == 2 &&
             record.member_size("prompt_tokens") == 2 &&
             record.member_size("generated_tokens") == result.tokens.size(),
         "the record carries the effective limits and counts");
  const auto* recorded_sampling = record.find("sampling");
  Expect(recorded_sampling != nullptr &&
             recorded_sampling->find("temperature")->as_double() == 0.7 &&
             recorded_sampling->member_size("top_k") == 4 &&
             recorded_sampling->member_size("seed") == 9 &&
             !recorded_sampling->find("constrained")->as_bool(),
         "the record carries the effective sampling");
  Expect(record.member_str("cache") == "miss" &&
             record.member_str("finish") == "length" &&
             record.find("error") == nullptr,
         "the record carries the cache outcome and finish");
  const auto& failure = records.back();
  Expect(failure.member_str("request") == "r43" &&
             failure.member_str("prompt") == "9" &&
             failure.member_str("error") == "injected scheduler runner failure",
         "a failed request still records its prompt and the failure");
}

void TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto first = scheduler->Submit({7}, 5, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(7, 5),
         "multi-token decode preserves the generated trajectory");
  Expect(first.draft_rounds == 2 && first.draft_tokens == 7 &&
             first.draft_accepted_tokens == 5,
         "multi-token decode reports accumulated draft statistics");
  Expect(!first.cache_hit,
         "multi-token state starts without continuation reuse");
  control->WaitForInvalidations(1);

  const auto second = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(!second.cache_hit,
         "runner-disabled prefix reuse cannot retain speculative state");
}

// #1774: a runner without multi-token decode takes multi-token steps only for
// greedy constrained requests decoding alone; others keep one-token steps.
void TestConstrainedMultiTokenDecodeRoutesGreedyConstrainedRequests() {
  auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  // The fake decodes 100, 101, ... after prompt {1}: spell "{}".
  control->constraint_pieces = {{100, "{"}, {101, "}"}};
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  const auto greedy = scheduler->Submit({1}, 2, constrained).Wait();
  Expect(greedy.tokens == ExpectedTokens(1, 2),
         "constrained multi-token steps keep the trajectory");
  Expect(greedy.draft_rounds == 1,
         "a greedy constrained request decodes through DecodeStep");

  const auto plain = scheduler->Submit({1}, 2, 0.0F).Wait();
  Expect(plain.tokens == ExpectedTokens(1, 2) && plain.draft_rounds == 0,
         "an unconstrained request keeps one-token steps");

  auto sampled = constrained;
  sampled.temperature = 0.7F;
  sampled.seed = 3;
  const auto drawn = scheduler->Submit({1}, 2, sampled).Wait();
  Expect(drawn.tokens == ExpectedTokens(1, 2) && drawn.draft_rounds == 0,
         "a sampled constrained request keeps one-token steps");
}

// Constrained requests' multi-token steps publish their previewed first
// tokens, then wait for their prompt snapshots; the plain batched step that
// resumes them together advances those tokens without publishing them again.
void TestPreviewedTokensJoinPlainBatch() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  control->preview_first_token = true;
  control->supports_batched_advance = true;
  control->constraint_pieces = {{100, "{"}, {101, "}"}, {200, "{"}, {201, "}"}};
  // Both complete-prompt captures (after the previews) wait for the test.
  std::counting_semaphore<2> entered(0), release(0);
  std::atomic<unsigned> held{0};
  control->snapshot_callback = [&] {
    if (control->previews.load() != 0 && held.fetch_add(1) < 2) {
      entered.release();
      release.acquire();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  auto a = scheduler->Submit({1, 10}, 2, constrained);
  auto b = scheduler->Submit({2, 20}, 2, constrained);
  Expect(entered.try_acquire_for(kTestTimeout) &&
             entered.try_acquire_for(kTestTimeout),
         "both captures start after their previews");
  release.release(2);
  const auto ra = a.Wait();
  const auto rb = b.Wait();
  Expect(ra.tokens == ExpectedTokens(1, 2) && rb.tokens == ExpectedTokens(2, 2),
         "each previewed token is published once");
}

// As above, with a previewed stop: the preview already published its terminal
// logprobs, so the plain batch completes the request without publishing them
// again.
void TestPreviewedStopsJoinPlainBatch() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  control->preview_first_token = true;
  control->supports_batched_advance = true;
  control->stop_after = 0;
  std::counting_semaphore<2> entered(0), release(0);
  std::atomic<unsigned> held{0};
  control->snapshot_callback = [&] {
    if (control->previews.load() != 0 && held.fetch_add(1) < 2) {
      entered.release();
      release.acquire();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  gufo::sampling::SamplingConfig constrained;
  constrained.logprobs = 2;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  auto a = scheduler->Submit({1, 10}, 2, constrained);
  auto b = scheduler->Submit({2, 20}, 2, constrained);
  Expect(entered.try_acquire_for(kTestTimeout) &&
             entered.try_acquire_for(kTestTimeout),
         "both captures start after their previewed stops");
  release.release(2);
  const auto ra = a.Wait();
  const auto rb = b.Wait();
  Expect(ra.tokens.empty() && rb.tokens.empty() &&
             ra.finish_reason == Finish::kStop &&
             rb.finish_reason == Finish::kStop,
         "previewed stops end their requests");
  Expect(ra.logprobs.size() == 1 && rb.logprobs.size() == 1,
         "each previewed stop publishes its terminal logprobs once");
}

void TestRequestTotalsDoNotNeedAConsumer() {
  namespace metrics = gufo::server::testing;
  const auto wait_terminal =
      [](const TextGenerationScheduler::Request& request) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (request.phase() != TextRequestPhase::kTerminal) {
          Expect(std::chrono::steady_clock::now() < deadline,
                 "request reaches terminal without a consumer");
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      };
  {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    auto scheduler = MakeScheduler(control, 1);
    gufo::server::RecordServerMetrics(
        scheduler->Submit({1, 10}, 1, 0.0F).Wait());
    const auto cached_before = metrics::TotalCachedPromptTokens();
    // Never waited on, like a stream whose first write fails.
    auto abandoned = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    wait_terminal(abandoned);
    Expect(metrics::TotalCachedPromptTokens() - cached_before == 3,
           "a finished request counts before anyone reads it");
    abandoned = {};
    const auto consumed = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F).Wait();
    gufo::server::RecordServerMetrics(consumed);
    Expect(metrics::TotalCachedPromptTokens() - cached_before ==
               3 + consumed.cached_prompt_tokens,
           "reading the result does not count it again");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->incremental_prefill = false;
    control->multi_token_decode = true;
    control->prefix_reuse = false;
    auto scheduler = MakeScheduler(control, 1);
    const auto rounds_before = metrics::TotalDraftRounds();
    const auto drafts_before = metrics::TotalDraftTokens();
    const auto accepted_before = metrics::TotalDraftAcceptedTokens();
    auto request = scheduler->Submit({7}, 5, 0.0F);
    wait_terminal(request);
    Expect(metrics::TotalDraftRounds() - rounds_before == 2 &&
               metrics::TotalDraftTokens() - drafts_before == 7 &&
               metrics::TotalDraftAcceptedTokens() - accepted_before == 5,
           "draft totals count at completion");
  }
}

void TestMultiTokenRunnerCanSwitchToBatchedExecution() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto request_b = scheduler->Submit({2, 20}, 4, 0.0F);
  control->ReleasePrefill();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 4) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "batched speculative-capable requests preserve both trajectories");
  Expect(result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "speculative-capable requests can use the physical W2 plan");
  Expect(result_a.draft_rounds == 0 && result_b.draft_rounds == 0 &&
             result_a.draft_tokens == 0 && result_b.draft_tokens == 0,
         "target batching bypasses per-request draft steps");
  Expect(control->batch_preparations.load(std::memory_order_relaxed) >= 2,
         "both resident states are prepared before target batching");
}

void TestBatchFailureIsolation() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->throw_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto failed = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto healthy = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    bool threw = false;
    try {
      (void)failed.Wait();
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, "failed batch member reports its error");
    const auto result = healthy.Wait();
    Expect(result.tokens == ExpectedTokens(2, 12),
           "a failing batch member must not fail or corrupt a healthy peer");
  }
}

void TestBatchCompletionFailureIsolation() {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  control->throw_held_text_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  auto failed = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto healthy = scheduler->Submit({2}, 4, 0.0F);
  control->ReleasePrefill();
  bool reported = false;
  try {
    (void)failed.Wait();
  } catch (const std::runtime_error& error) {
    reported = std::string_view(error.what()) == "injected held text failure";
  }
  Expect(reported, "a batch reports its own completion error");
  const auto result = healthy.Wait();
  Expect(result.tokens == ExpectedTokens(2, 4) &&
             result.execution_plan == "batched-w2",
         "a batch peer finishes after another lane's completion error");
}

void TestBatchDeviceLossFailsSuccessfulPeers() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    // A later failed lane must be classified before the earlier successful
    // lane commits and releases its state on the same unusable context.
    control->throw_advance_label = 2;
    control->device_usable = false;
    auto scheduler = MakeScheduler(control, 2);
    // AR gives the first decoder one advance before admitting the peer;
    // multi-token batching assembles the initial cohort before decoding.
    const std::size_t max_tokens = speculative ? 1 : 2;
    auto first = scheduler->Submit({1}, max_tokens, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, max_tokens, 0.0F);
    control->ReleasePrefill();
    for (auto* request : {&first, &second}) {
      bool lost = false;
      try {
        (void)request->Wait();
      } catch (const TextGenerationError& error) {
        lost = error.code() == TextGenerationErrorCode::kDeviceLost;
      }
      Expect(lost,
             "device loss fails the entire batch before committing peers");
    }
    Expect(control->device_probes == 1 && scheduler->device_lost(),
           "batch loss probes once and remains sticky");
  }
}

double SlotSample(std::string_view family, std::size_t slot) {
  return std::stod(gufo::server::testing::Sample(
      std::string(family) + "{slot=\"" + std::to_string(slot) + "\"}"));
}

struct SlotTotals {
  double prompt_tokens{0.0};
  double prefill_seconds{0.0};
  double generated_tokens{0.0};
  double decode_seconds{0.0};
};

SlotTotals SlotSamples(std::size_t slot) {
  return {SlotSample("gufo_slot_prompt_tokens_total", slot),
          SlotSample("gufo_slot_prefill_seconds_total", slot),
          SlotSample("gufo_slot_generated_tokens_total", slot),
          SlotSample("gufo_slot_decode_seconds_total", slot)};
}

bool NearlyEqual(double left, double right) {
  return std::abs(left - right) <=
         1e-9 * std::max({1.0, std::abs(left), std::abs(right)});
}

void TestModelOwnedBatchMetrics() {
  for (const std::size_t actual_width : {1U, 2U}) {
    namespace metrics = gufo::server::testing;
    const auto prompt_before = metrics::TotalPromptTokens();
    const auto generated_before = metrics::TotalGenTokens();
    const auto rounds_before = metrics::TotalDraftRounds();
    (void)gufo::server::Metrics().Slots(2);
    const auto slot_tokens = [] {
      return SlotSample("gufo_slot_generated_tokens_total", 0) +
             SlotSample("gufo_slot_generated_tokens_total", 1);
    };
    const auto slot_before = slot_tokens();
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    control->actual_batch_width = actual_width;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto first = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    for (const auto& result : {first.Wait(), second.Wait()}) {
      Expect(
          result.physical_execution_width == actual_width &&
              result.execution_plan ==
                  (actual_width == 1 ? "serial-fallback" : "batched-w2"),
          "scheduler reports the runner's actual subgroup or serial execution");
      Expect(result.draft_rounds == 4,
             "each batched request reports its own verification rounds");
      Expect(result.token_metrics_recorded, "scheduled tokens counted live");
      gufo::server::RecordServerMetrics(result);
    }
    Expect(metrics::TotalPromptTokens() - prompt_before == 2 &&
               metrics::TotalGenTokens() - generated_before == 24 &&
               metrics::TotalDraftRounds() - rounds_before == 8 &&
               slot_tokens() - slot_before == 24,
           "speculative batches and HTTP completion count each token once");
  }
}

void TestSessionMetrics() {
  namespace metrics = gufo::server::testing;
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto slot0 = SlotSamples(0);
  const auto slot1 = SlotSamples(1);
  const auto prompt_before = metrics::TotalPromptTokens();
  const auto generated_before = metrics::TotalGenTokens();
  const auto prefill_before = metrics::TotalPromptSeconds();
  const auto decode_before = metrics::TotalGenSeconds();

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto second = scheduler->Submit({2, 20, 21}, 4, 0.0F);
  const auto states = scheduler->SessionStates();
  Expect(states[0].prefill_ms > 0.0 &&
             SlotSamples(0).prompt_tokens - slot0.prompt_tokens == 2 &&
             SlotSamples(0).generated_tokens - slot0.generated_tokens == 1 &&
             SlotSamples(0).prefill_seconds > slot0.prefill_seconds,
         "a running session's counters and /slots times advance live");
  control->ReleaseAdvance();
  const auto first_result = first.Wait();
  const auto second_result = second.Wait();

  const auto after0 = SlotSamples(0);
  const auto after1 = SlotSamples(1);
  Expect(after0.prompt_tokens - slot0.prompt_tokens == 2 &&
             after0.generated_tokens - slot0.generated_tokens == 8 &&
             after1.prompt_tokens - slot1.prompt_tokens == 3 &&
             after1.generated_tokens - slot1.generated_tokens == 4,
         "each session counts its own request's tokens");
  Expect(NearlyEqual(after0.prefill_seconds - slot0.prefill_seconds,
                     first_result.prefill_ms / 1e3) &&
             NearlyEqual(after0.decode_seconds - slot0.decode_seconds,
                         first_result.decode_ms / 1e3) &&
             NearlyEqual(after1.prefill_seconds - slot1.prefill_seconds,
                         second_result.prefill_ms / 1e3) &&
             NearlyEqual(after1.decode_seconds - slot1.decode_seconds,
                         second_result.decode_ms / 1e3),
         "each session's seconds equal its request's timings");
  Expect(metrics::TotalPromptTokens() - prompt_before == 5 &&
             metrics::TotalGenTokens() - generated_before == 12 &&
             NearlyEqual(metrics::TotalPromptSeconds() - prefill_before,
                         after0.prefill_seconds - slot0.prefill_seconds +
                             after1.prefill_seconds - slot1.prefill_seconds) &&
             NearlyEqual(metrics::TotalGenSeconds() - decode_before,
                         after0.decode_seconds - slot0.decode_seconds +
                             after1.decode_seconds - slot1.decode_seconds),
         "session counters sum to the aggregate counters");
  Expect(scheduler->SessionStates()[0].decode_ms == 0.0 &&
             scheduler->SessionStates()[1].prefill_ms == 0.0,
         "idle sessions report no request time");
}

void TestSessionSecondsLiveAndOnFailure() {
  namespace metrics = gufo::server::testing;
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_advance_at = 2;
    auto scheduler = MakeScheduler(control, 1);
    const auto before = SlotSamples(0);
    auto request = scheduler->Submit({1, 10}, 6, 0.0F);
    control->WaitForAdvance(1);
    const auto live = SlotSamples(0);
    const auto state = scheduler->SessionStates()[0];
    Expect(state.decode_ms > 0.0 &&
               NearlyEqual(live.decode_seconds - before.decode_seconds,
                           state.decode_ms / 1e3),
           "a running session's decode seconds advance after each step");
    control->ReleaseAdvance();
    (void)request.Wait();
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->throw_advance_label = 2;
    auto scheduler = MakeScheduler(control, 1);
    const auto before = SlotSamples(0);
    const auto generated_before = metrics::TotalGenTokens();
    const auto decode_before = metrics::TotalGenSeconds();
    bool failed = false;
    try {
      (void)scheduler->Submit({2, 20}, 4, 0.0F).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
    const auto after = SlotSamples(0);
    Expect(failed && after.decode_seconds > before.decode_seconds &&
               after.generated_tokens - before.generated_tokens ==
                   static_cast<double>(metrics::TotalGenTokens() -
                                       generated_before) &&
               metrics::TotalGenSeconds() == decode_before,
           "a failed request keeps its session seconds and tokens, while "
           "the aggregate seconds omit it");
  }
}

void TestRequestLatencyMetrics() {
  namespace metrics = gufo::server::testing;
  constexpr auto kQueue = "gufo_request_queue_seconds";
  constexpr auto kFirstToken = "gufo_time_to_first_token_seconds";
  constexpr auto kE2e = "gufo_e2e_request_latency_seconds";
  constexpr auto kTpot = "gufo_time_per_output_token_seconds";
  constexpr auto kItl = "gufo_inter_token_latency_seconds";
  constexpr auto kPrefill = "gufo_request_prefill_time_seconds";
  constexpr auto kDecode = "gufo_request_decode_time_seconds";
  const auto queue_count = metrics::HistogramCount(kQueue);
  const auto queue_sum = metrics::HistogramSum(kQueue);
  const auto first_count = metrics::HistogramCount(kFirstToken);
  const auto first_sum = metrics::HistogramSum(kFirstToken);
  const auto e2e_count = metrics::HistogramCount(kE2e);
  const auto e2e_sum = metrics::HistogramSum(kE2e);
  const auto tpot_count = metrics::HistogramCount(kTpot);
  const auto tpot_sum = metrics::HistogramSum(kTpot);
  const auto itl_count = metrics::HistogramCount(kItl);
  const auto itl_sum = metrics::HistogramSum(kItl);
  const auto prefill_count = metrics::HistogramCount(kPrefill);
  const auto prefill_sum = metrics::HistogramSum(kPrefill);
  const auto decode_count = metrics::HistogramCount(kDecode);
  const auto decode_sum = metrics::HistogramSum(kDecode);
  auto control = std::make_shared<FakeControl>();
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 1);
  auto first = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2}, 1, 0.0F);
  const auto held_from = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const auto held_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - held_from)
                           .count();
  control->ReleasePrefill();
  const auto first_result = first.Wait();
  const auto second_result = second.Wait();
  const double expected_queue =
      (first_result.queue_ms + second_result.queue_ms) / 1e3;
  const double expected_first =
      (first_result.ttft_ms + second_result.ttft_ms) / 1e3;
  Expect(metrics::HistogramCount(kQueue) - queue_count == 2 &&
             metrics::HistogramCount(kFirstToken) - first_count == 2,
         "each request is observed once in each latency histogram");
  Expect(std::abs(metrics::HistogramSum(kQueue) - queue_sum - expected_queue) <
                 1e-6 &&
             std::abs(metrics::HistogramSum(kFirstToken) - first_sum -
                      expected_first) < 1e-6,
         "histogram sums match the per-request queue and first-token times");
  Expect(second_result.queue_ms >= held_ms,
         "the request that waited for the only session queued at least as "
         "long as the prefill was held");
  Expect(metrics::HistogramCount(kE2e) - e2e_count == 2 &&
             metrics::HistogramSum(kE2e) - e2e_sum >= expected_first - 1e-6,
         "end-to-end latency includes time to first token for both requests");
  const auto expected_interval = first_result.mean_inter_token_ms / 1e3;
  Expect(metrics::HistogramCount(kTpot) - tpot_count == 1 &&
             metrics::HistogramCount(kItl) - itl_count == 1 &&
             std::abs(metrics::HistogramSum(kTpot) - tpot_sum -
                      expected_interval) < 1e-6 &&
             std::abs(metrics::HistogramSum(kItl) - itl_sum -
                      expected_interval) < 1e-6,
         "only the two-token request contributes an interval and TPOT");
  Expect(metrics::HistogramCount(kPrefill) - prefill_count == 2 &&
             metrics::HistogramCount(kDecode) - decode_count == 2 &&
             std::abs(metrics::HistogramSum(kPrefill) - prefill_sum -
                      (first_result.prefill_ms + second_result.prefill_ms) /
                          1e3) < 1e-6 &&
             std::abs(metrics::HistogramSum(kDecode) - decode_sum -
                      (first_result.decode_ms + second_result.decode_ms) /
                          1e3) < 1e-6,
         "prefill and decode histograms record measured phase times");
}

void TestRequestDistributionMetrics() {
  namespace metrics = gufo::server::testing;
  constexpr auto kPrompt = "gufo_request_prompt_tokens";
  constexpr auto kGenerated = "gufo_request_generation_tokens";
  constexpr auto kN = "gufo_request_params_n";
  constexpr auto kMax = "gufo_request_params_max_tokens";
  constexpr auto kLogical = "gufo_prompt_tokens_total";
  constexpr auto kQueries = "gufo_prefix_cache_queries_total";
  constexpr auto kHits = "gufo_prefix_cache_hits_total";
  constexpr auto kLength =
      "gufo_request_success_total{finished_reason=\"length\"}";
  constexpr auto kStop = "gufo_request_success_total{finished_reason=\"stop\"}";
  const auto prompt_count = metrics::HistogramCount(kPrompt);
  const auto prompt_sum = metrics::HistogramSum(kPrompt);
  const auto generated_count = metrics::HistogramCount(kGenerated);
  const auto generated_sum = metrics::HistogramSum(kGenerated);
  const auto n_count = metrics::HistogramCount(kN);
  const auto n_sum = metrics::HistogramSum(kN);
  const auto max_count = metrics::HistogramCount(kMax);
  const auto max_sum = metrics::HistogramSum(kMax);
  const auto logical = metrics::Unsigned(kLogical);
  const auto queries = metrics::Unsigned(kQueries);
  const auto hits = metrics::Unsigned(kHits);
  const auto length = metrics::Unsigned(kLength);
  const auto stop = metrics::Unsigned(kStop);

  auto control = std::make_shared<FakeControl>();
  control->snapshots = true;
  control->stop_after = 3;
  auto scheduler = MakeScheduler(control, 1);
  const auto cold = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  const auto warm = scheduler->Submit({7, 70, 700, 701, 71}, 999, 0.0F).Wait();
  auto uncached_metadata = TextGenerationScheduler::RequestMetadata{};
  uncached_metadata.cache_prompt = false;
  const auto uncached =
      scheduler->Submit({8}, 0, 0.0F, {}, false, uncached_metadata).Wait();
  Expect(cold.cached_prompt_tokens == 0 && warm.cached_prompt_tokens == 4 &&
             uncached.cached_prompt_tokens == 0,
         "the requests exercise a miss, a hit and disabled prefix reuse");
  Expect(metrics::HistogramCount(kPrompt) - prompt_count == 3 &&
             metrics::HistogramSum(kPrompt) - prompt_sum == 8 &&
             metrics::HistogramCount(kGenerated) - generated_count == 3 &&
             metrics::HistogramSum(kGenerated) - generated_sum ==
                 cold.completion_tokens + warm.completion_tokens +
                     uncached.completion_tokens,
         "completed request lengths include cached prompt and actual output");
  Expect(metrics::HistogramCount(kN) - n_count == 3 &&
             metrics::HistogramSum(kN) - n_sum == 3 &&
             metrics::HistogramCount(kMax) - max_count == 2 &&
             metrics::HistogramSum(kMax) - max_sum == 1001,
         "max tokens preserves positive limits before engine caps");
  Expect(metrics::Unsigned(kLogical) - logical == 8 &&
             metrics::Unsigned(kQueries) - queries == 7 &&
             metrics::Unsigned(kHits) - hits == 4,
         "prefix metrics count cache-enabled admissions and actual reuse");
  Expect(metrics::Unsigned(kLength) - length == 1 &&
             metrics::Unsigned(kStop) - stop == 2,
         "each successful request contributes its engine finish reason");
  Expect(metrics::Unsigned("gufo_request_preemptions_total") == 0,
         "ordinary scheduling exposes an initial zero preemption counter");
}

void TestMultiResidentPrefillUsesBoundedWorkUnits() {
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 3;
    auto scheduler = MakeScheduler(control, capacity, 2);
    const auto result =
        scheduler->Submit({7, 70, 71, 72, 73, 74, 75}, 2, 0.0F).Wait();
    std::vector<std::size_t> chunks;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kPrefill && event.label == 7)
        chunks.push_back(event.count);
    }
    // Alone, the runner's own geometry; while a spare session could admit an
    // arrival, the profile's pass (two tokens here), which it waits for.
    const auto expected = capacity == 1
                              ? std::vector<std::size_t>({3, 3, 1})
                              : std::vector<std::size_t>({2, 2, 2, 1});
    Expect(chunks == expected,
           "idle prefill keeps model geometry unless a spare slot could admit");
    Expect(result.prefill_chunks == expected.size() &&
               result.active_decode_prefill_chunks == 0,
           "model-sized work units still yield for admission and cancellation");
  }
}

void TestArrivalDoesNotWaitForAnotherLongChunk() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = speculative;
    control->prefill_capacity = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2, 2);
    auto long_request = scheduler->Submit(
        {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 4, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2}, 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1),
           "the arrival produces its independent first token");
    Expect(long_request.Wait().tokens == ExpectedTokens(1, 4),
           "the interrupted prefill retains its trajectory");
    const auto events = control->Events();
    const auto second_long = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(EventIndex(events, EventKind::kPrefill, 2) < second_long,
           "a newcomer prefills before another chunk of the previous request");
    Expect(EventIndex(events, EventKind::kAdvance, 2) < second_long,
           "a ready short request does not wait to batch with a distant peer");
  }
}

void TestEqualLongPrefillsGoInArrivalOrder() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit(
      {2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2),
         "ordered prefills preserve both outputs");
  const auto events = control->Events();
  std::size_t last_first = 0;
  for (std::size_t index = 0; index < events.size(); ++index)
    if (events[index].kind == EventKind::kPrefill && events[index].label == 1)
      last_first = index;
  Expect(last_first < EventIndex(events, EventKind::kPrefill, 2),
         "the older prompt, now the shorter, finishes before the newcomer");
  Expect(events[EventIndex(events, EventKind::kPrefill, 1, 1)].count == 4,
         "a waiting long prefill keeps wide chunks before a decoder is ready");
}

void TestLongPrefillAgesPastShorterArrivals() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 8;
  control->block_prefill_label = 1;
  auto scheduler =
      MakeScheduler(control, 2, 2, {.max_pending_requests_per_client = 16});
  const auto prompt = [](TextRunnerToken label, std::size_t tokens) {
    std::vector<TextRunnerToken> tokens_of(tokens, 7);
    tokens_of.front() = label;
    return tokens_of;
  };
  auto long_request = scheduler->Submit(prompt(1, 10), 1, 0.0F);
  control->WaitForPrefill(1);
  // Shorter prompts keep arriving: each takes the free session as the one
  // before it ends, and each is shorter than the long prompt's remaining 8.
  std::vector<TextGenerationScheduler::Request> shorter;
  for (TextRunnerToken label = 2; label <= 7; ++label)
    shorter.push_back(scheduler->Submit(prompt(label, 5), 1, 0.0F));
  control->ReleasePrefill();
  Expect(long_request.Wait().tokens.size() == 1, "the long prompt completes");
  for (auto& request : shorter)
    Expect(request.Wait().tokens.size() == 1, "every shorter prompt completes");
  const auto events = control->Events();
  // Four of them prefill 20 tokens, twice its remaining 8: it goes next.
  const auto resumed = EventIndex(events, EventKind::kPrefill, 1, 1);
  Expect(EventIndex(events, EventKind::kPrefill, 5) < resumed &&
             resumed < EventIndex(events, EventKind::kPrefill, 6),
         "a long prompt ages past a stream of shorter ones");
}

void TestShortArrivalBehindWaitingPrefill() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26}, 2, 0.0F);
  auto short_request = scheduler->Submit({3}, 1, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2) &&
             short_request.Wait().tokens == ExpectedTokens(3, 1),
         "three independent requests preserve their outputs");
  const auto events = control->Events();
  const auto second_start = EventIndex(events, EventKind::kPrefill, 2);
  Expect(EventIndex(events, EventKind::kPrefill, 3) < second_start &&
             EventIndex(events, EventKind::kAdvance, 3) <
                 EventIndex(events, EventKind::kPrefill, 1, 1),
         "the short newcomer prefills first and gets its first token");
  Expect(second_start < EventIndex(events, EventKind::kPrefill, 1, 1),
         "the shorter remaining prompt goes before the older, longer one");
}

void TestDecodeActivePrefillIsBounded(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens),
         "active decoder preserves its isolated trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "chunked prefill preserves the new request trajectory");

  const auto events = control->Events();
  std::size_t previous_b_prefill = events.size();
  std::size_t b_prefill_chunks = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 2) {
      continue;
    }
    Expect(events[index].count <= 2,
           "active-decode prefill respects its token budget");
    if (previous_b_prefill != events.size()) {
      bool a_advanced = false;
      for (std::size_t between = previous_b_prefill + 1; between < index;
           ++between) {
        a_advanced =
            a_advanced || (events[between].kind == EventKind::kAdvance &&
                           events[between].label == 1);
      }
      Expect(a_advanced, "an active decoder advances between prefill chunks");
    }
    previous_b_prefill = index;
    ++b_prefill_chunks;
  }
  Expect(b_prefill_chunks == 4,
         "long active-decode prompt is split into bounded chunks");
  Expect(result_b.prefill_chunks == 4 && result_b.prefill_tokens == 7 &&
             result_b.active_decode_prefill_chunks == 4 &&
             result_b.max_prefill_chunk_tokens == 2 &&
             result_b.max_consecutive_active_prefill_chunks == 1,
         "chunk metrics capture the selected active-decode policy");
}

void TestPrefillYieldsToEveryDueDecoder(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  // Hold A before it can finish while the submitting thread is descheduled.
  // Queue both peers before releasing it, so both decoders are still due
  // between C's prefill chunks, regardless of host scheduling.
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, output_tokens, 0.0F);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens) &&
             result_b.tokens == ExpectedTokens(2, output_tokens) &&
             result_c.tokens == ExpectedTokens(3, 2),
         "all mixed prefill/decode trajectories remain isolated");

  const auto events = control->Events();
  std::size_t previous_c_prefill = events.size();
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 3) {
      continue;
    }
    if (previous_c_prefill != events.size()) {
      bool a_advanced = false;
      bool b_advanced = false;
      for (std::size_t between = previous_c_prefill + 1; between < index;
           ++between) {
        if (events[between].kind == EventKind::kAdvance) {
          a_advanced = a_advanced || events[between].label == 1;
          b_advanced = b_advanced || events[between].label == 2;
        }
      }
      Expect(a_advanced && b_advanced,
             "every due decoder advances before another prefill chunk");
    }
    previous_c_prefill = index;
  }
  Expect(result_c.max_consecutive_active_prefill_chunks == 1,
         "scheduler never runs consecutive chunks while decode is due");
}

void TestNonIncrementalRunnerFallsBackSafely() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 8),
         "fallback preserves the active decoder trajectory");
  const auto result_b = request_b.Wait();
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "fallback preserves the admitted request trajectory");
  Expect(
      !result_b.incremental_prefill_supported && result_b.prefill_chunks == 1 &&
          result_b.max_prefill_chunk_tokens == 5 &&
          result_b.prefill_fallback_reason == "incremental_prefill_unavailable",
      "non-incremental runners report their full-prefill fallback");
}

// Decoder advances inside each of a request's yields.
std::vector<std::vector<TextRunnerToken>> AdvancesPerYield(
    std::span<const Event> events, TextRunnerToken prompt) {
  std::vector<std::vector<TextRunnerToken>> rounds;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kYield ||
        events[index].label != prompt)
      continue;
    auto& round = rounds.emplace_back();
    for (std::size_t next = index + 1;
         next < events.size() && events[next].kind != EventKind::kResume;
         ++next)
      if (events[next].kind == EventKind::kAdvance)
        round.push_back(events[next].label);
  }
  return rounds;
}

void TestRunnerWithoutProfileIsRejected() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = gufo::ext::TextSchedulingProfile{};
  bool rejected = false;
  try {
    (void)MakeScheduler(control, 2);
  } catch (const std::invalid_argument& error) {
    rejected = std::string_view(error.what()).find("scheduling profile") !=
               std::string_view::npos;
  }
  Expect(rejected, "a runner without a scheduling profile is rejected");
  for (auto profile : {gufo::ext::TextSchedulingProfile{.pass_tokens = 4,
                                                        .max_layer_groups = 0},
                       gufo::ext::TextSchedulingProfile{
                           .pass_tokens = 4, .max_yield_decode_width = 0}}) {
    control->scheduling = profile;
    rejected = false;
    try {
      (void)MakeScheduler(control, 2);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected, "an incomplete scheduling profile is rejected");
  }
}

void TestLayeredPrefillDecodesBetweenGroups() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 30) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "layered prefill preserves both trajectories");

  const auto events = control->Events();
  std::size_t passes = 0;
  for (const auto& event : events) {
    if (event.kind == EventKind::kPrefill && event.label == 2) {
      Expect(event.count <= 4, "a profiled pass keeps the profile's width");
      ++passes;
    }
  }
  Expect(passes == 2, "a profiled prompt takes full-width passes");
  // Uncalibrated, each pass is split into the most groups: two yields, each
  // advancing the decoder once.
  const auto rounds = AdvancesPerYield(events, 2);
  Expect(rounds.size() == 4, "each pass yields between its layer groups");
  for (const auto& round : rounds)
    Expect(round == std::vector<TextRunnerToken>{1},
           "each yield runs one decode round for the other session");
  Expect(result_b.max_prefill_layer_groups == 3 &&
             result_b.prefill_yield_rounds == 4 &&
             result_b.active_decode_prefill_chunks == 2 &&
             result_b.max_prefill_chunk_tokens == 4,
         "layered prefill metrics describe the split passes");
  Expect(result_a.max_prefill_layer_groups == 1 &&
             result_a.prefill_yield_rounds == 0,
         "a lone prompt runs unsplit");
}

void TestOnePassPromptPrefillsBeforeLongerPeer() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);

  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  // Both arrive while the decoder runs: the long prompt first, then one that
  // a single pass finishes.
  auto long_prompt =
      scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 2, 0.0F);
  auto short_prompt = scheduler->Submit({3, 30, 31}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30) &&
             long_prompt.Wait().tokens == ExpectedTokens(2, 2) &&
             short_prompt.Wait().tokens == ExpectedTokens(3, 2),
         "reordered prompts keep their trajectories");
  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill && event.label != 1)
      prefill_order.push_back(event.label);
  Expect(!prefill_order.empty() && prefill_order.front() == 3,
         "beside a decoder, a prompt one pass finishes goes before a longer "
         "peer");
}

void TestLayeredPrefillTimeExcludesYieldRounds() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->yield_advance_delay = std::chrono::milliseconds(25);
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  (void)request_a.Wait();
  const auto result_b = request_b.Wait();
  // Four rounds of at least 25 ms ran inside the prompt's passes; the fake
  // passes themselves take microseconds.
  Expect(result_b.prefill_yield_rounds == 4 && result_b.prefill_ms < 50.0,
         "a prompt's prefill time excludes the decode rounds between groups");
}

void TestLayeredPrefillAloneRunsUnsplit() {
  // With one session nobody can join: one pass. With a spare session, passes
  // of the profile's width, so an arrival waits for one. Neither yields.
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->scheduling = gufo::ext::TextSchedulingProfile{
        .pass_tokens = 4, .max_layer_groups = 3};
    auto scheduler = MakeScheduler(control, capacity, 2);
    const auto result =
        scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F).Wait();
    Expect(result.tokens == ExpectedTokens(2, 2) &&
               result.prefill_chunks == capacity &&
               result.max_prefill_layer_groups == 1,
           "a lone prompt keeps unsplit passes");
    for (const auto& event : control->Events())
      Expect(event.kind != EventKind::kYield, "a lone prompt never yields");
  }
}

void TestDecoderFinishesInsideYield() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 8, .max_layer_groups = 4};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto request_a = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 2) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "a decoder may complete inside a yield");
  // A needs one more token after its gated first one, so the first yield
  // finishes it and the later yields find no decoder.
  const auto rounds = AdvancesPerYield(control->Events(), 2);
  Expect(rounds.size() == 3 && rounds[0] == std::vector<TextRunnerToken>{1} &&
             rounds[1].empty() && rounds[2].empty(),
         "yields after the last decoder finished decode nothing");
  Expect(result_b.prefill_yield_rounds == 1,
         "only rounds that decoded are counted");
}

void TestOrdinaryAdapterRound() {
  // Odd rows use A, even rows use B. Survivors remain runnable in turn order.
  std::deque<int> rows{1, 2, 3, 4, 5, 6};
  std::size_t remaining = 0;
  auto take = [&](auto eligible) {
    std::vector<int> batch;
    gufo::server::detail::TakeCompatibleDecoders(
        rows, remaining, rows.size(), batch, eligible,
        [](int a, int b) { return a % 2 == b % 2; },
        [](std::size_t) { return std::size_t{2}; });
    rows.insert(rows.end(), batch.begin(), batch.end());
    return batch;
  };
  auto any = [](int) { return true; };
  std::vector<int> turns;
  while (turns.size() < 6) {
    auto batch = take(any);
    turns.insert(turns.end(), batch.begin(), batch.end());
  }
  Expect(turns == std::vector<int>{1, 3, 2, 4, 5, 6},
         "six distinct turns before any repeat");
  rows = {1, 2, 3, 4, 5, 6};
  remaining = 0;
  Expect(take([](int r) { return r == 2 || r == 6; }) == std::vector<int>{2, 6},
         "ordinary due-only group skips non-due peers");
  rows.push_back(7);
  Expect(take([](int r) { return r == 7; }) == std::vector<int>{7} &&
             remaining == 4,
         "new due arrival does not consume an outstanding turn");
  gufo::server::detail::RetireStoppedDecoders(
      rows, remaining, rows.size(), [](int r) { return r == 3 || r == 6; });
  Expect(take(any) == std::vector<int>{1, 5} &&
             take(any) == std::vector<int>{4} && remaining == 0,
         "cancellation on either side preserves the round");
}

void TestOrdinaryAdapterTurnsOnRunner() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->max_batch_width = 2;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 6));
  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 6; ++label) {
    TextRequestMetadata metadata{};
    const ext::TextLoraScale scale{(label - 1) % 2, 1};
    metadata.lora = registry.Admit(std::span(&scale, 1));
    requests.push_back(
        scheduler.Submit({label}, 40, 0.f, {}, false, std::move(metadata)));
    if (label == 1)
      control->WaitForPrefill(label);
  }
  control->ReleasePrefill();
  for (auto& r : requests)
    Expect(r.Wait().completion_tokens == 40, "all six decoders complete");

  // After the arrival round settles, only ordinary decode remains. Every
  // six-turn window contains all six live rows until one finishes.
  std::set<TextRunnerToken> started;
  std::vector<TextRunnerToken> turns;
  for (const auto& event : control->Events()) {
    if (event.kind != EventKind::kAdvance)
      continue;
    if (started.size() == 6)
      turns.push_back(event.label);
    started.insert(event.label);
    if (event.index == 39)
      break;
  }
  Expect(turns.size() >= 18, "six survivors run for several ordinary rounds");
  for (std::size_t i = 6; i + 6 <= turns.size(); ++i)
    Expect(std::set<TextRunnerToken>(turns.begin() + i, turns.begin() + i + 6)
                   .size() == 6,
           "each ordinary round steps six distinct live rows");
}

// Steering vectors register beside LoRA files in one ID sequence; their
// terms carry the scale alone and get their own cache identity.
void TestSteeringSharesLoraSelection() {
  using namespace gufo;
  using Kind = ext::TextAdapterKind;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(
      *runner, {{{"a", 1}, {"s", 2, Kind::kSteeringAblation}}, false});
  const auto list = registry.List();
  Expect(list.size() == 2 && list[0].kind == Kind::kLora &&
             list[1].kind == Kind::kSteeringAblation && list[1].scale == 2,
         "steering entries list in argument order with their kind");
  const ext::TextLoraScale steer{1, 0.5F}, lora{0, 0.5F};
  const auto steered = registry.Admit(std::span(&steer, 1));
  const auto adapted = registry.Admit(std::span(&lora, 1));
  Expect(steered && steered->terms && steered->terms->size() == 1 &&
             steered->terms->front().multipliers.empty() &&
             steered->terms->front().scale == 0.5F,
         "a steering term carries its scale and no multipliers");
  Expect(steered->identity != adapted->identity,
         "steering and LoRA selections own distinct cache identities");
  const auto check = [](const server::LoraSnapshot& selection,
                        std::string_view cache, std::string_view snapshot) {
    crypto::Sha256Hasher hash;
    hash.Update(
        {reinterpret_cast<const std::uint8_t*>(cache.data()), cache.size()});
    hash.Update(std::array<std::uint8_t, 8>{});
    hash.Update(selection->identity);
    const server::RequestLora request(selection, nullptr);
    Expect(std::ranges::equal(request.Selection(), hash.Finish()) &&
               hip::PlanTags(*selection->terms).snapshot == snapshot,
           "only selections with pairs use the factor numerics");
    return request.Selection();
  };
  check(steered, "gufo-text-lora-fp32-v1", "");
  constexpr auto cache = "gufo-text-lora-f16-v1";
  constexpr auto snapshot = "gufo-device-lora-f16-v1";
  check(adapted, cache, snapshot);
  const auto mixed = [&](float pair_scale, float steer_scale) {
    const ext::TextLoraScale scales[] = {{0, pair_scale}, {1, steer_scale}};
    return check(registry.Admit(scales), cache, snapshot);
  };
  const auto both = mixed(1, 1);
  Expect(both != mixed(0.5F, 1) && both != mixed(1, 0.5F),
         "the mixed cache identity tracks both coefficients");
  const ext::TextLoraScale off{1, 0};
  Expect(!registry.Admit(std::span(&off, 1))->terms,
         "a zero steering scale selects stock");
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 2));
  TextRequestMetadata metadata{};
  metadata.lora = steered;
  Expect(scheduler.Submit({1}, 4, 0.f, {}, false, std::move(metadata))
                 .Wait()
                 .completion_tokens == 4,
         "a steered request completes");
  // The fake accepts these paths; only the registry's own checks refuse them.
  for (const char* path : {"wrong-kind", "with-ranks"}) {
    std::string error;
    try {
      server::TextLoraRegistry wrong(
          *runner, {{{path, 1, Kind::kSteeringAddition}}, false});
    } catch (const std::invalid_argument& e) {
      error = e.what();
    }
    Expect(
        error.find("invalid steering vector registration") != std::string::npos,
        "a steering registration of another kind or with ranks is "
        "rejected");
  }
}

// A caller without an adapter snapshot runs stock on a slot an adapted
// request used before.
void TestRequestWithoutSnapshotClearsSelection() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 1));
  TextRequestMetadata adapted{};
  adapted.lora = registry.Admit({});
  Expect(scheduler.Submit({1}, 1, 0.f, {}, false, std::move(adapted))
                 .Wait()
                 .tokens == std::vector<TextRunnerToken>{120},
         "the adapted request samples 120");
  Expect(scheduler.Submit({2}, 1, 0.f).Wait().tokens == ExpectedTokens(2, 1),
         "a request without a snapshot runs stock");
}

// A chat whose prompt preparation fails at start prepares again when waited,
// with the selection admitted at its start.
void TestDeferredChatKeepsItsSelection() {
  using namespace gufo;
  for (const bool inherit : {true, false}) {
    auto control = std::make_shared<FakeControl>();
    auto runner = std::make_shared<AdapterRunner>(control);
    auto backend = std::make_shared<server::InferenceBackend>();
    std::string error;
    Expect(backend->load(runner, &error, 1, {}, {}, {}, {{{"a", 1}}, false}),
           error);
    ChatRequest chat;
    chat.messages.emplace_back(ext::ChatRole::kUser, std::string("x"));
    if (!inherit)
      chat.lora = {{0, 1}};
    runner->render_failures = 1;
    sampling::SamplingConfig greedy;
    greedy.temperature = 0;
    auto generation = backend->start_chat(chat, 1, greedy);
    const ext::TextLoraScale half{0, 0.5F};
    backend->replace_lora(std::span(&half, 1));
    // The request owns what it needs once the backend is released.
    backend.reset();
    Expect(generation->Wait().tokens == std::vector<tokenization::TokenId>{120},
           "a deferred chat keeps the selection admitted at its start");
  }
}

// The registry accepts the largest rank the device kernels take and refuses
// one above it.
void TestLoraRankBound() {
  auto runner =
      std::make_shared<AdapterRunner>(std::make_shared<FakeControl>());
  gufo::server::TextLoraRegistry registry(*runner, {{{"max", 1}}, false});
  bool refused = false;
  try {
    gufo::server::TextLoraRegistry over(*runner, {{{"over", 1}}, false});
  } catch (const std::invalid_argument& e) {
    refused =
        std::string_view(e.what()) == "over: invalid text LoRA registration";
  }
  Expect(refused, "a registration above the largest rank was accepted");
}

void TestStockSchedulerWithIdleRegistration() {
  auto run = [](bool registered) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    auto runner = std::make_shared<AdapterRunner>(control);
    gufo::ext::TextLoraOptions options;
    if (registered)
      options.files.push_back({"a", 0});
    gufo::server::TextLoraRegistry registry(*runner, options);
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 3));
    std::array<unsigned, 3> polls{};
    auto submit = [&](TextRunnerToken label) {
      TextRequestMetadata metadata{};
      metadata.lora = registry.Admit({});
      return scheduler.Submit(
          {label}, 8, 0.f,
          [&, label] {
            ++polls[label - 1];
            return false;
          },
          false, std::move(metadata));
    };
    auto first = submit(1);
    control->WaitForPrefill(1);
    auto second = submit(2);
    auto third = submit(3);
    control->ReleasePrefill();
    for (auto* r : {&first, &second, &third})
      Expect(r->Wait().completion_tokens == 8, "stock traffic completes");
    auto batches = control->AdvanceBatches();
    auto preparations = control->batch_preparations.load();
    Expect(!batches.empty() && preparations && polls[0],
           "stock workload exercises all observations");
    // How often the first request polls while its prefill is held depends on
    // timing; the requests admitted behind it poll deterministically.
    return std::tuple{std::move(batches), polls[1], polls[2], preparations};
  };
  Expect(run(false) == run(true),
         "idle registrations preserve batches, cancellation polls and "
         "speculative preparation");
}

// An arrival parks behind a prefilling leader only when both run the same
// adapter selection: a stock arrival whose provider inputs carry the adapted
// leader's input bytes prefills without waiting.
void TestSharedPrefixWaitKeepsSelectionsApart() {
  auto run = [](bool same_selection) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    control->accepts_prompt_context = true;
    auto runner = std::make_shared<AdapterRunner>(control);
    gufo::ext::TextLoraOptions options;
    options.files.push_back({"a", 1});
    gufo::server::TextLoraRegistry registry(*runner, options);
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 4));
    const auto prompt = SharedPrompt(1200, 7000, 100);
    TextRequestMetadata leader_metadata{};
    leader_metadata.lora = registry.Admit({});
    const auto leader_inputs =
        gufo::server::RequestLora(leader_metadata.lora, nullptr);
    auto leader =
        scheduler.Submit(prompt, 2, 0.f, {}, false, std::move(leader_metadata));
    control->WaitForPrefill(1);
    TextRequestMetadata follower_metadata{};
    if (same_selection) {
      follower_metadata.lora = registry.Admit({});
    } else {
      auto context = std::make_shared<gufo::ext::TextPromptContext>();
      context->cache_identity = leader_inputs.Inputs(nullptr)->cache_identity;
      follower_metadata.prompt_context = std::move(context);
    }
    auto follower = scheduler.Submit(prompt, 2, 0.f, {}, false,
                                     std::move(follower_metadata));
    control->ReleasePrefill();
    Expect(leader.Wait().prefill_tokens == 1300, "the leader prefills");
    return follower.Wait();
  };
  const auto same = run(true);
  Expect(same.cached_prompt_tokens == 1299 && same.prefill_tokens == 1 &&
             same.shared_prefix_wait_ms > 0.0,
         "a same-selection arrival restores the leader's checkpoint");
  const auto stock = run(false);
  Expect(stock.cached_prompt_tokens == 0 && stock.prefill_tokens == 1300 &&
             stock.shared_prefix_wait_ms == 0.0,
         "a stock arrival does not wait for an adapted leader");
}

void TestIncompatibleFormationDoesNotDelayDecoder() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 3));
  auto submit = [&](TextRunnerToken label, std::size_t id) {
    const ext::TextLoraScale scale{id, 1};
    TextRequestMetadata metadata{};
    metadata.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit({label}, 5, 0.f, {}, false, std::move(metadata));
  };
  auto b = submit(1, 1);
  control->WaitForPrefill(1);
  auto a1 = submit(2, 0);
  auto a2 = submit(3, 0);
  control->ReleasePrefill();
  for (auto* r : {&b, &a1, &a2})
    Expect(r->Wait().completion_tokens == 5, "competing requests complete");
  const auto events = control->Events();
  Expect(control->batch_preparations.load() &&
             EventIndex(events, EventKind::kAdvance, 1) <
                 EventIndex(events, EventKind::kPrefill, 2),
         "compatible prefills can prepare without delaying an incompatible due "
         "row");
}

void TestIncompatibleSingletonsKeepSpeculation() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  auto pool = std::make_shared<TextRunnerPool>(runner, 2);
  TextGenerationScheduler scheduler(pool, {});
  TextRequestMetadata a{}, b{};
  a.lora = registry.Admit({});
  const ext::TextLoraScale scale{1, 1};
  b.lora = registry.Admit(std::span(&scale, 1));
  auto first = scheduler.Submit({1}, 12, 0.f, {}, false, std::move(a));
  control->WaitForAdvance(1);
  auto second = scheduler.Submit({2}, 12, 0.f, {}, false, std::move(b));
  control->ReleaseAdvance();
  Expect(first.Wait().draft_rounds > 0 && second.Wait().draft_rounds > 0 &&
             control->batch_preparations.load() == 0,
         "incompatible singletons retain their serial speculative plan");
}

void TestAdapterYieldRound() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->unit_tokens = 2;
  control->scheduling = ext::TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 3, .max_yield_decode_width = 2};
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  const ext::TextLoraScale shuffled[] = {{1, -0.5f}, {0, 2.f}};
  auto selected = registry.Admit(shuffled);
  Expect(selected->scales.front().id == 0 &&
             selected->terms->front().multipliers ==
                 std::vector<float>{4, 2, 0.5f} &&
             selected->terms->back().multipliers ==
                 std::vector<float>{-1, -0.5f, -0.125f},
         "ordered per-rank multipliers");
  auto pool = std::make_shared<TextRunnerPool>(runner, 6);
  TextGenerationScheduler scheduler(pool, {.prefill_unit_tokens = 2});
  auto submit = [&](TextRunnerToken label, bool b) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{b ? 1u : 0u, 1};
    meta.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit({label}, 30, 0.f, {}, false, std::move(meta));
  };
  auto first = submit(1, false);
  control->WaitForAdvance(1);
  auto second = submit(2, true);
  auto third = submit(3, false);
  auto fourth = submit(4, true);
  auto fifth = submit(5, false);
  TextRequestMetadata meta{};
  meta.lora = registry.Admit({});
  control->before_yield = [&] { fourth.Cancel(); };
  auto prompt = scheduler.Submit({6, 10, 11, 12, 13, 14, 15}, 2, 0.f, {}, false,
                                 std::move(meta));
  control->ReleaseAdvance();
  Expect(prompt.Wait().tokens.front() == 620,
         "prefill selection survives yielded decode");
  for (auto* request : {&first, &second, &third, &fifth})
    Expect(!request->Wait().cancelled, "eligible decoder completes");
  Expect(fourth.Wait().cancelled, "cancelled unserved row retires");
  auto rounds = AdvancesPerYield(control->Events(), 6);
  Expect(rounds.size() == 2, "two yield rounds");
  for (auto turn : rounds) {
    Expect(turn.size() == 4, "four surviving turns per round");
    std::ranges::sort(turn);
    Expect(turn == std::vector<TextRunnerToken>{1, 2, 3, 5},
           "each surviving decoder advances exactly once");
  }
}

// Grouped batch formation tests the prompt the policy prefills next, not the
// queue front: on a multi-token runner, a short prompt of the due decoder's
// selection prefills before that decoder's first step, ahead of an older long
// prompt of another one, and joins its first batch.
void TestGroupedBatchFormsAroundNextPrefill() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->unit_tokens = 2;
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->max_batch_width = 2;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(std::make_shared<TextRunnerPool>(runner, 3),
                                    {.prefill_unit_tokens = 2});
  auto submit = [&](std::vector<TextRunnerToken> prompt, bool b) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{b ? 1u : 0u, 1};
    meta.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit(std::move(prompt), 2, 0.f, {}, false,
                            std::move(meta));
  };
  auto decoder = submit({1}, false);
  control->WaitForPrefill(1);
  auto other = submit({2, 10, 11, 12, 13, 14, 15}, true);
  auto joiner = submit({3}, false);
  control->ReleasePrefill();
  for (auto* request : {&decoder, &other, &joiner})
    Expect(request->Wait().completion_tokens == 2, "every request completes");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 3) <
             EventIndex(events, EventKind::kAdvance, 1),
         "the next prefill of the decoder's selection runs before its step");
  auto batches = control->AdvanceBatches();
  Expect(!batches.empty(), "the two rows of one selection decode together");
  std::ranges::sort(batches.front());
  Expect(batches.front() == std::vector<TextRunnerToken>{1, 3},
         "the short prompt joins the decoder's first batch");
}

void TestAdapterCapacityFinalization() {
  using namespace gufo;
  auto runner =
      std::make_shared<AdapterRunner>(std::make_shared<FakeControl>());
  server::InferenceBackend backend;
  ext::TextLoraOptions options{
      {{"a", 1}, {"b", std::numeric_limits<float>::max()}}, false};
  std::string error;
  Expect(!backend.load(runner, &error, 3, {}, {}, {}, options) &&
             error.find("multiplier") != std::string::npos &&
             runner->finalized.empty(),
         "overflowing last default must leave capacity untouched");
  options.files.back().scale = 1;
  Expect(backend.load(runner, &error, 3, {}, {}, {}, options) &&
             runner->finalized == std::vector<std::size_t>{3},
         "fit once with the actual pool size after validating all defaults");
}

void TestSharedBenchWithAndWithoutAdapters() {
  using namespace gufo;
  for (bool adapted : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 8;
    auto runner = std::make_shared<AdapterRunner>(control);
    server::InferenceBackend backend;
    ext::TextLoraOptions lora;
    if (adapted)
      lora.files.push_back({"a", 1});
    std::string error;
    Expect(backend.load(runner, &error, 1, {}, {}, {}, lora),
           "load benchmark backend");
    ext::TextBenchOptions options;
    options.repetitions = 1;
    options.n_prompts.clear();
    options.n_gens = {4};
    options.lora = lora;
    if (!adapted) {
      std::ostringstream stock;
      cli::RunBenchSession(backend, options, stock);
      Expect(stock.str().find("| tg4 |") != std::string::npos,
             "stock decode-only benchmark reports its measurement");
      options.n_prompts = {1};
      options.n_gens = {1};
      cli::RunBenchSession(backend, options, stock);
      Expect(stock.str().find("| tg1 | 0 |") != std::string::npos,
             "stock empty timing sample reports zero");
      continue;
    }
    std::ostringstream decode;
    cli::RunBenchSession(backend, options, decode);
    Expect(decode.str().find("| tg4 |") != std::string::npos,
           "decode-only shared benchmark reports its measurement");
    const auto events = control->Events();
    Expect(std::ranges::count(events, EventKind::kAdvance, &Event::kind) == 4,
           "the shared decode benchmark generated four tokens");
    options.n_gens = {1};
    std::ostringstream single;
    cli::RunBenchSession(backend, options, single);
    Expect(single.str().find("| tg1 | n/a |") != std::string::npos,
           "one token has no decode interval");
    options.n_gens = {16};
    std::ostringstream capped;
    try {
      cli::RunBenchSession(backend, options, capped);
      Expect(false, "capped benchmark must fail");
    } catch (const std::runtime_error& error) {
      Expect(std::string_view(error.what()).find("ran 1 and 7") !=
                     std::string_view::npos &&
                 capped.str().find("tg16") == std::string::npos,
             "capped run reports actual workload");
    }
    options.n_prompts = {1};
    options.n_gens.clear();
    const auto before_prefill = control->Events().size();
    std::ostringstream prefill;
    cli::RunBenchSession(backend, options, prefill);
    const auto after_prefill = control->Events();
    const auto ran = std::span(after_prefill).subspan(before_prefill);
    Expect(
        std::ranges::count(ran, EventKind::kPrefill, &Event::kind) == 1 &&
            std::ranges::find(ran, EventKind::kPrefill, &Event::kind)->count ==
                1 &&
            prefill.str().find("| pp1 |") != std::string::npos,
        "prefill-only shared benchmark reports its measurement");
  }
}

std::string GeneratedContent(const std::string& response, std::string_view path,
                             bool streaming = false) {
  using gufo::json::parse;
  if (!streaming) {
    auto body = parse(response.substr(response.find("\r\n\r\n") + 4));
    if (path == "/v1/messages")
      return body["content"].items().at(0).member_str("text");
    if (path == "/v1/responses") {
      std::string text;
      for (auto item : body["output"].items()) {
        if (item.member_str("type") == "message")
          for (const auto& part : item["content"].items())
            if (part.member_str("type") == "output_text")
              text += part.member_str("text");
      }
      return text;
    }
    auto choice = body["choices"].items().at(0);
    return path == "/v1/completions" ? choice.member_str("text")
                                     : choice["message"].member_str("content");
  }
  std::istringstream events(ChunkedBody(response));
  std::string line, text;
  while (std::getline(events, line)) {
    if (!line.starts_with("data: ") || line.starts_with("data: [DONE]"))
      continue;
    auto chunk = parse(line.substr(6));
    if (path == "/v1/responses") {
      if (chunk.member_str("type") == "response.output_text.delta")
        text += chunk.member_str("delta");
    } else {
      for (auto choice : chunk["choices"].items())
        text += path == "/v1/completions"
                    ? choice.member_str("text")
                    : choice["delta"].member_str("content");
    }
  }
  return text;
}

void TestLoraHttp() {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  auto backend = std::make_shared<server::InferenceBackend>();
  auto runner = std::make_shared<AdapterRunner>(control);
  std::string error;
  const ext::TextLoraOptions options{{{"a", 1}, {"b", 2}}, true};
  Expect(!backend->load(std::make_shared<FakeRunner>(control), &error, 1, {},
                        {}, {}, options),
         "unsupported runner refused at scale zero");
  const ext::TextLoraOptions broken{{{"a", 1}, {"missing", 1}}, false};
  Expect(!backend->load(runner, &error, 1, {}, {}, {}, broken) &&
             !backend->ready(),
         "failed final registration publishes nothing");
  Expect(backend->load(runner, &error, 1, {}, {}, {}, options), error);
  RunningServer http({}, false, "127.0.0.1", backend);
  auto list = [&] {
    auto response = http.Send("GET /lora-adapters HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return json::parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  auto post = [&](std::string_view body, int status) {
    auto response = http.Post("/lora-adapters", body);
    ExpectStatus(response, status);
  };
  auto raw = [&](std::string_view extra, int expected) {
    auto result =
        http.Post("/v1/completions",
                  R"({"prompt":"x","max_tokens":1)" + std::string(extra) + "}");
    ExpectStatus(result, 200);
    Expect(
        GeneratedContent(result, "/v1/completions") == std::to_string(expected),
        "raw request used expected adapter");
  };
  auto initial = list();
  Expect(initial.size() == 2 &&
             initial.items()[0].find("scale")->as_double() == 0 &&
             initial.items()[1].find("scale")->as_double() == 0,
         "GET has zero initial defaults");
  raw("", 100);
  post(R"([{"id":0,"scale":1}])", 200);
  for (const auto extra : {"", R"(,"lora":null)", R"(,"lora":[])"})
    raw(extra, 120);
  raw(R"(,"lora":[{"id":1,"scale":-0.5}])", 80);
  raw(R"(,"lora":[{"id":0,"scale":-0}])", 100);
  // Scale times alpha overflows float32, but every final multiplier fits.
  post(R"([{"id":0,"scale":1e38}])", 200);
  post(R"([{"id":0,"scale":1}])", 200);
  for (auto bad : {"{}", "null", R"([{}])", R"([{"id":2,"scale":1}])",
                   R"([{"id":0,"scale":1},{"id":0,"scale":0}])",
                   R"([{"id":-1,"scale":1}])", R"([{"id":0.0,"scale":1}])",
                   R"([{"id":0,"scale":"1"}])", R"([{"id":0,"scale":1e-99}])",
                   R"([{"id":0,"scale":1e-45}])", R"([{"id":0,"scale":1e39}])",
                   R"([{"id":0,"scale":2e38}])",
                   R"([{"id":0,"scale":1},{"id":2,"scale":1}])"})
    post(bad, 400);
  raw("", 120);
  for (const auto& [path, fields] :
       std::vector<std::pair<std::string, std::string>>{
           {"/v1/completions", R"("prompt":"x","max_tokens":1)"},
           {"/v1/chat/completions",
            R"("messages":[{"role":"user","content":"x"}],"max_tokens":1)"},
           {"/v1/responses", R"("input":"x","max_output_tokens":1)"}}) {
    for (auto stream : {"false", "true"}) {
      const auto prefix =
          R"({"model":"scheduler-fake",)" + fields + ",\"stream\":" + stream;
      const auto response =
          http.Post(path, prefix + R"(,"lora":[{"id":1,"scale":1}]})");
      ExpectStatus(response, 200);
      Expect(GeneratedContent(response, path,
                              std::string_view(stream) == "true") == "140",
             "wire override reaches leased state");
      ExpectStatus(http.Post(path, prefix + R"(,"lora":[{"id":2,"scale":1}]})"),
                   400);
      // Counting validates the selection as generation does.
      if (path == "/v1/chat/completions")
        ExpectStatus(http.Post("/apply-template",
                               prefix + R"(,"lora":[{"id":2,"scale":1}]})"),
                     400);
      if (path != "/v1/completions") {
        const auto count = path + "/input_tokens";
        ExpectStatus(
            http.Post(count, prefix + R"(,"lora":[{"id":1,"scale":1}]})"), 200);
        ExpectStatus(
            http.Post(count, prefix + R"(,"lora":[{"id":2,"scale":1}]})"), 400);
      }
    }
  }
  const auto anth = http.Post(
      "/v1/messages",
      R"({"model":"scheduler-fake","max_tokens":1,"messages":[{"role":"user","content":"x"}]})");
  ExpectStatus(anth, 200);
  Expect(GeneratedContent(anth, "/v1/messages") == "120",
         "Messages inherits defaults");

  // Hold the sole slot while admitting another request and replacing defaults.
  {
    const std::lock_guard lock(control->mutex);
    control->block_advance_label = 2;
  }
  auto streaming = backend->start_complete("xx", 2, {}, {}, true);
  control->WaitForAdvance(2);
  auto queued = backend->start_complete("x", 1, {});
  post("[]", 200);
  control->ReleaseAdvance();
  Expect(streaming->Wait().tokens == std::vector<TextRunnerToken>{220, 221} &&
             queued->Wait().tokens.front() == 120,
         "streaming and queued requests retain admission snapshot");
  raw("", 100);
  post(R"([{"id":1,"scale":1}])", 200);
  {
    const std::lock_guard lock(control->mutex);
    control->block_prefill_label = 3;
  }
  auto cancelled = backend->start_complete("xxx", 20, {}, {}, true);
  control->WaitForPrefill(3);
  cancelled->Cancel();
  post("[]", 200);
  auto stock = backend->start_complete("xxxx", 1, {});
  control->ReleasePrefill();
  Expect(cancelled->Wait().cancelled && stock->Wait().tokens.front() == 400,
         "immediate stock acquisition clears the cancelled selection");
}

void TestLayeredPrefillBatchesDecodersPerRound(std::size_t width) {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = gufo::ext::TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 3, .max_yield_decode_width = width};
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 4, 2);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 30, 0.0F);
  auto request_d = scheduler->Submit({4}, 30, 0.0F);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 30) &&
             request_b.Wait().tokens == ExpectedTokens(2, 30) &&
             request_d.Wait().tokens == ExpectedTokens(4, 30) &&
             request_c.Wait().tokens == ExpectedTokens(3, 2),
         "batched yield rounds preserve every trajectory");
  const auto rounds = AdvancesPerYield(control->Events(), 3);
  Expect(rounds.size() == 2, "the prompt's pass yields twice");
  // Three decoders, at most `width` per step: every round still steps each
  // of them once, as between ordinary prefill chunks.
  for (auto round : rounds) {
    std::ranges::sort(round);
    Expect(round == std::vector<TextRunnerToken>{1, 2, 4},
           "a yield round decodes every decoder once");
  }
}

void TestPromptCancelledInsideYield() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto prompt = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  std::atomic<bool> cancelled{false};
  control->before_yield = [&] {
    if (!cancelled.exchange(true))
      prompt.Cancel();
  };
  control->ReleaseAdvance();

  const auto result = prompt.Wait();
  Expect(result.cancelled, "a prompt cancelled between its layer groups ends");
  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30),
         "the decoder keeps its trajectory after the cancellation");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 2, 1) == events.size() &&
             EventIndex(events, EventKind::kAdvance, 2) == events.size(),
         "the cancelled prompt takes no further pass and never decodes");
}

void TestFinishedCaptureRejoinsYields() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 8, .max_layer_groups = 3};
  control->block_advance_label = 1;
  control->block_prefill_label = 3;
  // The second capture (B's prompt) is held until the test releases it.
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 1) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 3, 2);

  auto a = scheduler->Submit({1, 10}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto b = scheduler->Submit({2, 20}, 30, 0.0F);
  auto c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();
  // B is capturing; C's pass starts and holds before its first yield.
  Expect(entered.try_acquire_for(kTestTimeout), "B's capture starts");
  control->WaitForPrefill(3);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "B's capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();

  Expect(a.Wait().tokens == ExpectedTokens(1, 30) &&
             b.Wait().tokens == ExpectedTokens(2, 30) &&
             c.Wait().tokens == ExpectedTokens(3, 2),
         "a capture finishing mid-pass keeps every trajectory");
  // B left capture before the first yield, so every round steps A and B.
  const auto rounds = AdvancesPerYield(control->Events(), 3);
  Expect(rounds.size() == 2, "C's pass yields twice");
  for (auto round : rounds) {
    std::ranges::sort(round);
    Expect(round == std::vector<TextRunnerToken>{1, 2},
           "a decoder whose capture finished mid-pass rejoins the yields");
  }
}

void TestWholePromptRunnerIgnoresLayerGroups() {
  // A runner that cannot resume a prompt mid-way prefills it whole beside a
  // decoder, unsplit, whatever its profile allows.
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 30) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "whole-prompt prefill preserves both trajectories");
  Expect(AdvancesPerYield(control->Events(), 2).empty() &&
             result_b.prefill_chunks == 1 &&
             result_b.max_prefill_chunk_tokens == 7 &&
             result_b.max_prefill_layer_groups == 1,
         "a whole-prompt runner prefills in one unsplit pass");
}

void TestPendingLimitsRejectBeforeStateAdmission() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 1,
                                     .max_pending_requests_per_client = 1,
                                 });

  auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                  ClientMetadata("queued-client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "full pending queue rejects before admission");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "rejected request cannot allocate another runner state");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             queued.Wait().tokens == ExpectedTokens(2, 1),
         "accepted work survives a queue rejection");
}

void TestZeroPendingLimitsAdmitOnlyFreeSessions() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {},
                                 {
                                     .max_pending_requests = 0,
                                     .max_pending_requests_per_client = 0,
                                 });

  auto active =
      scheduler->Submit({1}, 4, 0.0F, {}, false, ClientMetadata("client"));
  control->WaitForAdvance(1);
  // The second session is free, so the client's next request runs there even
  // though neither limit allows anything to wait.
  auto second =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "a zero pending limit rejects once every session is taken");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             second.Wait().tokens == ExpectedTokens(2, 1),
         "a zero pending limit still admits work for free sessions");
  Expect(
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("third-client"))
              .Wait()
              .tokens == ExpectedTokens(4, 1),
      "freed sessions admit new work again");
}

void TestMaximumPendingLimitsAdmitWithAFreeSession() {
  const auto max = std::numeric_limits<std::size_t>::max();
  for (const auto limit : {max - 2, max - 1, max}) {
    auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 2, {},
                                   {
                                       .max_pending_requests = limit,
                                       .max_pending_requests_per_client = limit,
                                   });
    auto result =
        scheduler->Submit({1}, 1, 0.0F, {}, false, ClientMetadata("client"))
            .Wait();
    Expect(result.tokens == ExpectedTokens(1, 1),
           "maximum pending limits admit work while a session is free");
  }
}

void TestPendingClientsAreRoundRobinAndIndividuallyBounded() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 4,
                                     .max_pending_requests_per_client = 2,
                                 });

  auto active = scheduler->Submit({1}, 3, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto client_a_first =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_a_second =
      scheduler->Submit({3}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_b =
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("client-b"));

  bool client_rejected = false;
  try {
    (void)scheduler->Submit({5}, 1, 0.0F, {}, false,
                            ClientMetadata("client-a"));
  } catch (const TextGenerationError& error) {
    client_rejected = error.code() == TextGenerationErrorCode::kClientQueueFull;
  }
  Expect(client_rejected, "one client cannot monopolize the pending queue");

  control->ReleaseAdvance();
  (void)active.Wait();
  (void)client_a_first.Wait();
  (void)client_a_second.Wait();
  (void)client_b.Wait();

  const auto events = control->Events();
  const std::size_t a_first = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_second = EventIndex(events, EventKind::kPrefill, 3);
  const std::size_t b_first = EventIndex(events, EventKind::kPrefill, 4);
  Expect(a_first < b_first && b_first < a_second,
         "pending clients rotate before one client receives another admission");
}

void TestExpiredQueuedRequestNeverConsumesState() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto active = scheduler->Submit({1}, 3, 0.0F);
  control->WaitForAdvance(1);
  auto expired = scheduler->Submit(
      {2}, 1, 0.0F, {}, false,
      TextRequestMetadata{
          .client_id = "expired-client",
          .deadline = TextGenerationScheduler::Clock::now() -
                      std::chrono::milliseconds{1},
          .request_start = TextGenerationScheduler::Clock::now(),
      });
  control->ReleaseAdvance();

  bool deadline_reported = false;
  try {
    (void)expired.Wait();
  } catch (const TextGenerationError& error) {
    deadline_reported =
        error.code() == TextGenerationErrorCode::kDeadlineExceeded;
  }
  Expect(deadline_reported, "expired queued work reports a stable deadline");
  Expect(active.Wait().tokens == ExpectedTokens(1, 3),
         "expired queued work does not disturb active generation");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "expired queued work never creates or acquires another state");
}

void TestSlowConsumerOutputIsBoundedAndReclaimed() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_buffered_output_bytes_per_request = 4,
                                     .max_buffered_output_bytes_total = 4,
                                 });

  auto request = scheduler->Submit({5}, 5, 0.0F, {}, true);
  std::mutex callback_mutex;
  std::condition_variable callback_condition;
  bool callback_entered = false;
  bool release_callback = false;
  bool backpressure_reported = false;
  std::jthread consumer([&] {
    try {
      (void)request.Wait([&](std::string_view) {
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        control->ReleaseAdvance();
        callback_condition.notify_all();
        callback_condition.wait(lock, [&] { return release_callback; });
        return true;
      });
    } catch (const TextGenerationError& error) {
      backpressure_reported =
          error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
  });

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    const bool entered = callback_condition.wait_for(
        lock, kTestTimeout, [&] { return callback_entered; });
    Expect(entered, "slow consumer receives its first output piece");
  }
  control->WaitForInvalidations(1);
  {
    const std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_condition.notify_all();
  consumer.join();

  Expect(backpressure_reported,
         "bounded output queue fails a persistently slow consumer");
  Expect(scheduler->buffered_output_bytes() == 0,
         "failed slow-consumer output is fully reclaimed");
  Expect(scheduler->max_buffered_output_bytes() <= 4,
         "server-wide buffered output never exceeds its declared limit");

  const auto replacement = scheduler->Submit({6}, 2, 0.0F).Wait();
  Expect(replacement.tokens == ExpectedTokens(6, 2),
         "state is reusable after output backpressure cancellation");
}

void TestGeneratedOutputLimitAppliesWithoutStreaming() {
  auto control = std::make_shared<FakeControl>();
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_output_bytes_per_request = 4,
                                 });

  bool output_limit_reported = false;
  try {
    (void)scheduler->Submit({7}, 3, 0.0F).Wait();
  } catch (const TextGenerationError& error) {
    output_limit_reported =
        error.code() == TextGenerationErrorCode::kOutputLimit;
  }
  Expect(output_limit_reported,
         "non-streaming generation obeys its output byte limit");
  Expect(control->device_probes == 0 && !scheduler->device_lost(),
         "a scheduler-classified failure never probes the device");
}

void TestCompletedAbandonedStreamReleasesOutputBudget() {
  for (const bool replace_handle : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 2;
    auto scheduler =
        MakeScheduler(control, 1, {},
                      {
                          .max_buffered_output_bytes_per_request = 3,
                          .max_buffered_output_bytes_total = 3,
                      });

    TextGenerationScheduler::Request barrier;
    {
      auto abandoned = scheduler->Submit({1}, 1, 0.0F, {}, true);
      barrier = scheduler->Submit({2}, 1, 0.0F);
      // The next request cannot enter this single runner until the first has
      // completed. Leave its streamed token unread, as when HTTP headers fail.
      control->WaitForPrefill(2);
      Expect(abandoned.phase() == TextRequestPhase::kTerminal &&
                 scheduler->buffered_output_bytes() == 3,
             "completed stream retains its unread output before abandonment");
      if (replace_handle)
        abandoned = {};
    }
    control->ReleasePrefill();
    Expect(barrier.Wait().tokens == ExpectedTokens(2, 1),
           "abandoning completed output leaves the active request usable");

    std::string output;
    TextGenerationScheduler::Result replacement;
    try {
      replacement = scheduler->Submit({3}, 1, 0.0F, {}, true)
                        .Wait([&](std::string_view piece) {
                          output += piece;
                          return true;
                        });
    } catch (const TextGenerationError& error) {
      Expect(false,
             std::string("replacement stream failed after abandonment: ") +
                 error.what());
    }
    Expect(replacement.tokens == ExpectedTokens(3, 1) && output == "300" &&
               !replacement.cancelled,
           "replacement stream can reuse abandoned output capacity");
    Expect(scheduler->buffered_output_bytes() == 0,
           "abandoned and consumed output leave no reserved capacity");
  }
}

void TestCompletedStreamOutlivesScheduler() {
  for (const bool consume : {false, true}) {
    TextGenerationScheduler::Request request;
    {
      auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
      request = scheduler->Submit({1}, 1, 0.0F, {}, true);
      // Completion of later work proves this unread stream is already done.
      (void)scheduler->Submit({2}, 1, 0.0F).Wait();
      Expect(request.phase() == TextRequestPhase::kTerminal,
             "stream completes before its scheduler is destroyed");
    }
    if (consume) {
      std::string output;
      const auto result = request.Wait([&](std::string_view piece) {
        output += piece;
        return true;
      });
      Expect(result.tokens == ExpectedTokens(1, 1) && output == "100" &&
                 !result.cancelled,
             "completed output remains readable after scheduler destruction");
    }
    // Both unread and consumed requests release their final owner here.
  }
}

void TestMidGenerationAdmissionAndIsolatedTrajectories() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F, {}, true);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 2, 0.0F, {}, true);
  control->ReleaseAdvance();

  std::vector<std::string> pieces_a;
  const auto result_a = request_a.Wait([&](std::string_view piece) {
    pieces_a.emplace_back(piece);
    return true;
  });
  std::vector<std::string> pieces_b;
  const auto result_b = request_b.Wait([&](std::string_view piece) {
    pieces_b.emplace_back(piece);
    return true;
  });

  Expect(result_a.tokens == ExpectedTokens(1, 4),
         "request A follows its isolated greedy trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "request B follows its isolated greedy trajectory");
  Expect(pieces_a.size() == 4 && pieces_b.size() == 2,
         "each client receives only its own token pieces");

  const auto events = control->Events();
  const std::size_t b_prefill = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_last_advance =
      EventIndex(events, EventKind::kAdvance, 1, 3);
  Expect(b_prefill < a_last_advance,
         "request B begins prefill before request A completes");
}

void TestMidGenerationRequestJoinsNextDecodeBatch() {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 4, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 8) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "dynamic batching preserves both isolated trajectories");

  bool joined = false;
  for (const auto& labels : control->AdvanceBatches()) {
    joined = joined || labels == std::vector<TextRunnerToken>({1, 2}) ||
             labels == std::vector<TextRunnerToken>({2, 1});
  }
  Expect(joined,
         "request B joins request A at a decode boundary after prefill");
  Expect(result_a.physical_execution_width == 2 &&
             result_b.physical_execution_width == 2 &&
             result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "joined requests report the real W=2 execution plan");
}

void TestFifoReplacementAdmissionWithOneSlot() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto request_a = scheduler->Submit({1, 10}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 1, 0.0F);
  auto request_c = scheduler->Submit({3, 30}, 1, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(!result_a.cancelled && !result_b.cancelled && !result_c.cancelled,
         "all FIFO requests complete");

  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kPrefill) {
      prefill_order.push_back(event.label);
    }
  }
  Expect(prefill_order == std::vector<TextRunnerToken>({1, 2, 3}),
         "replacement admission preserves FIFO order");
}

void TestServerMetricsAreLive() {
  namespace metrics = gufo::server::testing;
  const auto prompt_before = metrics::TotalPromptTokens();
  const auto generated_before = metrics::TotalGenTokens();
  const auto processing_before = metrics::RequestsProcessing();
  const auto deferred_before = metrics::RequestsDeferred();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 3, 0.0F);
    control->WaitForAdvance(1);
    Expect(metrics::TotalPromptTokens() - prompt_before == 2,
           "prompt tokens are counted when prefill executes");
    Expect(metrics::TotalGenTokens() - generated_before == 1,
           "generated tokens are counted before the request completes");
    Expect(metrics::RequestsProcessing() - processing_before == 1,
           "the running request is reported");

    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(metrics::RequestsDeferred() - deferred_before == 1,
           "the waiting request is reported");
    control->ReleaseAdvance();
    const auto active_result = active.Wait();
    const auto queued_result = queued.Wait();
    Expect(active_result.tokens.size() == 3, "active request completes");
    Expect(queued_result.tokens.size() == 1, "queued request completes");
    Expect(active_result.token_metrics_recorded &&
               queued_result.token_metrics_recorded,
           "scheduler results identify live token accounting");
    gufo::server::RecordServerMetrics(active_result);
    gufo::server::RecordServerMetrics(queued_result);
    Expect(metrics::TotalPromptTokens() - prompt_before == 4,
           "HTTP completion does not count the prompt again");
    Expect(metrics::TotalGenTokens() - generated_before == 4,
           "every generated token is counted once");
  }
  Expect(metrics::RequestsProcessing() == processing_before &&
             metrics::RequestsDeferred() == deferred_before,
         "a stopped scheduler withdraws its load");
}

void TestMetricsDuringCacheAdmission() {
  namespace metrics = gufo::server::testing;
  for (const bool cancel : {false, true}) {
    const auto processing_before = metrics::RequestsProcessing();
    const auto deferred_before = metrics::RequestsDeferred();
    auto control = std::make_shared<FakeControl>();
    std::binary_semaphore entered(0), release(0);
    std::atomic<bool> arm{false};
    control->snapshot_callback = [&] {
      if (arm.exchange(false)) {
        entered.release();
        release.acquire();
      }
    };
    // Capture does not hold admission: only the full slot keeps the peer
    // queued.
    auto scheduler = MakeScheduler(control, 1);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "first request completes");
    Expect(metrics::RequestsProcessing() == processing_before,
           "completed requests retire before Wait returns");

    arm.store(true);
    auto next = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "continuation admission captures its live checkpoint");
    // The capture may be the first request's idle frontier task, entered
    // before the scheduler pops this request; admission then waits for it.
    const auto admitted_deadline =
        std::chrono::steady_clock::now() + kTestTimeout;
    while (metrics::RequestsProcessing() != processing_before + 1 &&
           std::chrono::steady_clock::now() < admitted_deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Expect(metrics::RequestsProcessing() == processing_before + 1 &&
               metrics::RequestsDeferred() == deferred_before,
           "cache preparation remains visible as processing");
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(metrics::RequestsDeferred() == deferred_before + 1,
           "requests waiting behind cache preparation remain deferred");
    if (cancel) {
      next.Cancel();
      queued.Cancel();
    }
    release.release();
    const auto result = next.Wait();
    const auto queued_result = queued.Wait();
    Expect(result.cancelled == cancel && queued_result.cancelled == cancel,
           "admission and queued cancellation preserve request outcomes");
    if (!cancel)
      Expect(result.cache_hit && result.cached_prompt_tokens == 3,
             "continuation still reuses the live frontier");
    Expect(metrics::RequestsProcessing() == processing_before &&
               metrics::RequestsDeferred() == deferred_before,
           "completion and cancellation retire their gauges exactly once");
  }
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
  TextRequestMetadata metadata;
  metadata.prompt_context = std::make_shared<gufo::server::TextPromptContext>();
  bool failed = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false, metadata).Wait();
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  Expect(failed, "unsupported prompt context fails during admission");
  Expect(metrics::RequestsProcessing() == 0 && metrics::RequestsDeferred() == 0,
         "failed admission retires its processing count");
  Expect(scheduler->Submit({4}, 1, 0.0F).Wait().tokens == ExpectedTokens(4, 1),
         "failed admission releases the session for replacement work");
}

void TestSessionStatesFollowAdmittedRequests() {
  namespace metrics = gufo::server::testing;
  const auto processing_before = metrics::RequestsProcessing();
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 2);
  const auto all_idle = [&] {
    const auto states = scheduler->SessionStates();
    return states.size() == 2 &&
           std::none_of(states.begin(), states.end(), [](const auto& state) {
             return state.processing || state.request_id != 0 ||
                    state.prompt_tokens != 0 || state.generated_tokens != 0;
           });
  };
  Expect(all_idle(), "every session starts idle");

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[0].prompt_tokens == 2 &&
             states[0].cached_prompt_tokens == 0 &&
             states[0].processed_prompt_tokens == 2 &&
             states[0].generated_tokens == 1 &&
             states[0].remaining_tokens == 7 && !states[1].processing,
         "a decoding request reports its session progress");
  auto second = scheduler->Submit({2, 20, 21}, 1, 0.0F);
  Expect(!scheduler->SessionStates()[1].processing,
         "a queued request does not hold a session");
  control->ReleaseAdvance();
  control->WaitForPrefill(2);
  states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[1].processing && states[1].request_id == second.id() &&
             states[1].prompt_tokens == 3 &&
             states[1].processed_prompt_tokens == 0 &&
             states[1].generated_tokens == 0 && states[1].remaining_tokens == 1,
         "concurrent requests hold distinct sessions");
  Expect(metrics::RequestsProcessing() - processing_before == 2,
         "processing sessions match the processing gauge");
  control->ReleasePrefill();
  Expect(first.Wait().tokens.size() == 8 && second.Wait().tokens.size() == 1,
         "both requests complete");
  Expect(all_idle(), "completed requests release their sessions");

  auto cache_control = std::make_shared<FakeControl>();
  cache_control->snapshot_callback = [] {};
  auto cache_scheduler = MakeScheduler(cache_control, 2);
  (void)cache_scheduler->Submit({1, 10}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(cache_control->mutex);
    cache_control->block_prefill_label = 1;
  }
  auto continuation = cache_scheduler->Submit({1, 10, 100, 11}, 2, 0.0F);
  cache_control->WaitForPrefill(1);
  const auto resumed = cache_scheduler->SessionStates().front();
  Expect(resumed.processing && resumed.request_id == continuation.id() &&
             resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3 &&
             resumed.processed_prompt_tokens == 0,
         "a continuation reports its cached prompt tokens");
  continuation.Cancel();
  cache_control->ReleasePrefill();
  Expect(continuation.Wait().cancelled, "continuation is cancelled");
  Expect(!cache_scheduler->SessionStates().front().processing,
         "cancelled requests release their sessions");

  auto speculative = std::make_shared<FakeControl>();
  speculative->multi_token_decode = true;
  Expect(MakeScheduler(speculative, 1)->SessionStates().front().speculative,
         "multi-token decoding is reported as speculative");
}

void TestQueuedAndPrefillCancellation() {
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 2, 0.0F);
    control->WaitForAdvance(1);
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    queued.Cancel();
    control->ReleaseAdvance();

    Expect(!active.Wait().cancelled, "active request completes normally");
    Expect(queued.Wait().cancelled, "queued request cancellation is reported");
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kPrefill, 2) == events.size(),
           "cancelled queued request never acquires a model state");
  }

  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_prefill_label = 4;
    auto scheduler = MakeScheduler(control, 2, 2);

    auto active = scheduler->Submit({1}, 4, 0.0F);
    control->WaitForAdvance(1);
    auto request = scheduler->Submit({4, 40, 41, 42}, 2, 0.0F);
    control->ReleaseAdvance();
    control->WaitForPrefill(4);
    request.Cancel();
    control->ReleasePrefill();

    const auto result = request.Wait();
    Expect(!active.Wait().cancelled,
           "active decoder survives another request cancellation");
    Expect(result.cancelled, "active-decode prefill cancellation is reported");
    Expect(EventIndex(control->Events(), EventKind::kAdvance, 4) ==
               control->Events().size(),
           "cancelled prefill never advances decode");
  }
}

void TestDecodeCancellationAndStateReclamation() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1);

  auto cancelled = scheduler->Submit({5, 50}, 5, 0.0F, {}, true);
  std::size_t delivered_pieces = 0;
  const auto cancelled_result = cancelled.Wait([&](std::string_view) {
    ++delivered_pieces;
    control->ReleaseAdvance();
    return false;
  });
  Expect(cancelled_result.cancelled,
         "callback cancellation reaches the scheduler");
  Expect(delivered_pieces == 1,
         "no token is published after callback cancellation");

  auto replacement = scheduler->Submit({6, 60}, 2, 0.0F);
  const auto replacement_result = replacement.Wait();
  Expect(replacement_result.tokens == ExpectedTokens(6, 2),
         "cancelled state slot is immediately reusable");
  Expect(control->invalidations.load(std::memory_order_relaxed) >= 1,
         "decode cancellation invalidates partial model state");
}

void TestFourResidentRequestsMakeProgress() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 4);

  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 4; ++label) {
    requests.push_back(scheduler->Submit({label, label + 10}, 3, 0.0F));
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto result = requests[index].Wait();
    Expect(result.tokens ==
               ExpectedTokens(static_cast<TextRunnerToken>(index + 1), 3),
           "C=4 serial fallback preserves isolated output");
    Expect(result.requested_logical_concurrency == 4 &&
               result.physical_execution_width == 1 &&
               result.execution_plan == "serial-fallback",
           "C=4 telemetry exposes the physical serial fallback");
  }
}

void TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  auto scheduler = MakeScheduler(control, 1);

  bool failed = false;
  try {
    auto request = scheduler->Submit({9, 90}, 2, 0.0F);
    (void)request.Wait();
  } catch (const std::runtime_error& exception) {
    failed = std::string_view(exception.what()) ==
             "injected scheduler runner failure";
  }
  Expect(failed, "runner failure reaches the submitting client");
  Expect(!scheduler->SessionStates().front().processing,
         "a failed request releases its visible session");
  // A probe still pending at its bound also reports a usable device.
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "a failure on a usable device is probed once and stays recoverable");

  control->throw_advance_label.reset();
  auto replacement = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(replacement.Wait().tokens == ExpectedTokens(8, 2),
         "replacement request succeeds after runner failure");
  Expect(control->device_probes == 1, "successful work never probes");
}

/// An idle scheduler tells the runner on going idle and keeps telling it
/// while idle, so it can return memory only running work holds (Flash-Next's
/// wide pass scratch, the RAM cache under host pressure); running work does
/// not, and device probes keep their own interval.
void TestIdleNotifiesRunnerWhileIdle() {
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(5)};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  const auto wait_for = [&](auto predicate, const char* message) {
    std::unique_lock lock(control->mutex);
    Expect(control->condition.wait_for(lock, kTestTimeout, predicate), message);
  };
  wait_for([&] { return control->idle_calls >= 3; },
           "a scheduler that starts idle keeps telling the runner");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1, 10, 11}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto during = control->idle_calls.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_calls == during, "running work is not idle");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "the request completes normally");
  wait_for([&] { return control->idle_calls >= during + 2; },
           "the scheduler tells the runner again once the work is done");
  scheduler.reset();

  // A long probe interval does not slow the idle calls, which keep their own
  // interval, nor do they probe the device.
  auto slow = std::make_shared<FakeControl>();
  auto quiet = MakeScheduler(
      slow, 1, {},
      TextSchedulerPolicy{.device_probe_interval = std::chrono::hours(1),
                          .idle_interval = std::chrono::milliseconds(5)});
  {
    std::unique_lock lock(slow->mutex);
    Expect(slow->condition.wait_for(lock, kTestTimeout,
                                    [&] { return slow->idle_calls >= 3; }),
           "idle calls repeat at their own interval");
  }
  Expect(slow->idle_probes == 0, "idle calls do not probe the device");
}

/// A host short of its reserve after promises (#932) refuses new work with
/// a retryable insufficient_memory until the shortfall is small again; work
/// already queued is not affected.
void TestHostShortfallRefusesAdmission() {
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<FakeRunner>(control);
  auto pool = std::make_shared<TextRunnerPool>(std::move(runner), 1);
  std::atomic<std::uint64_t> available{64 * gib};
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = available.load()};
  });
  auto scheduler = std::make_unique<TextGenerationScheduler>(pool);
  Expect(
      scheduler->Submit({1, 10}, 2, 0.0F).Wait().tokens == ExpectedTokens(1, 2),
      "a host with room admits work");
  // 3 GiB available: 1 GiB short of the 4 GiB reserve, within the margin.
  available = 3 * gib;
  Expect(
      scheduler->Submit({2, 20}, 2, 0.0F).Wait().tokens == ExpectedTokens(2, 2),
      "a shortfall within the admission margin still admits");
  // 1 GiB available: 3 GiB short.
  available = 1 * gib;
  bool refused = false;
  try {
    (void)scheduler->Submit({3, 30}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
              error.http_status() == 503 && error.retryable() &&
              error.required_bytes() == 3 * gib;
  }
  Expect(refused, "a host deep below its reserve refuses with 503");
  // State promised to sessions is not memory in use: it never refuses.
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = 20 * gib,
                                       .outstanding = 30 * gib};
  });
  Expect(
      scheduler->Submit({5, 50}, 2, 0.0F).Wait().tokens == ExpectedTokens(5, 2),
      "promised state alone does not refuse admission");
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = available.load()};
  });
  available = 64 * gib;
  Expect(
      scheduler->Submit({4, 40}, 2, 0.0F).Wait().tokens == ExpectedTokens(4, 2),
      "admission resumes once memory is back");
}

void TestIdleDeviceProbe() {
  using Status = TextModelRunner::DeviceProbeStatus;
  auto control = std::make_shared<FakeControl>();
  control->idle_probe_status = Status::kPending;
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(10)};
  const auto before = gufo::server::testing::DeviceLostTotal();
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  {
    std::unique_lock lock(control->mutex);
    Expect(
        control->condition.wait_for(lock, kTestTimeout,
                                    [&] { return control->idle_probes >= 2; }),
        "an idle scheduler submits/polls without generation or HTTP traffic");
  }
  Expect(!scheduler->device_lost(), "pending probe is inconclusive");
  Expect(gufo::server::testing::DeviceLostTotal() == before,
         "pending probes do not count as losses");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto probes = control->idle_probes.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_probes == probes,
         "a pending idle probe never polls during active inference");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "arriving inference succeeds with an outstanding probe");
  control->idle_probe_status = Status::kLost;
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(), "idle probe loss is fatal and sticky");
  scheduler.reset();
  Expect(gufo::server::testing::DeviceLostTotal() == before + 1,
         "confirmed idle loss increments the counter once");
}

void TestStallMonitor() {
  const auto stall_timeout = std::chrono::milliseconds(500);
  const auto before = gufo::server::testing::DeviceLostTotal();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1}, 2, 0.0F);
    control->WaitForPrefill(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Expect(!scheduler->device_lost(),
           "a blocked work unit is not reported without a stall timeout");
    control->ReleasePrefill();
    Expect(request.Wait().tokens == ExpectedTokens(1, 2),
           "the blocked request completes once released");
  }
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.stall_timeout = stall_timeout};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  std::this_thread::sleep_for(stall_timeout + stall_timeout / 2);
  Expect(!scheduler->device_lost(), "an idle scheduler is never stalled");
  auto healthy = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(healthy.Wait().tokens == ExpectedTokens(8, 2) &&
             !scheduler->device_lost(),
         "a progressing request is not reported");

  control->block_prefill_label = 1;
  auto stalled = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(),
         "a work unit that never returns is reported as a lost device");
  Expect(gufo::server::testing::DeviceLostTotal() == before + 1,
         "a stall increments the loss counter once");
  bool rejected = false;
  try {
    (void)scheduler->Submit({8, 80}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(rejected, "submissions after a stall fail before admission");
  // Let the fake work unit return so the scheduler thread can be joined.
  control->ReleasePrefill();
  bool failed = false;
  try {
    (void)stalled.Wait();
  } catch (const TextGenerationError& error) {
    failed = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(failed, "the stalled request reports device_lost");

  // A shared checkpoint capture that never completes. It runs on its own
  // thread, so the scheduler loop keeps turning and serves a peer, but the
  // requests parked on the capture make no progress.
  auto capture_control = SharedPrefixControl(true);
  capture_control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  capture_control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      (void)release.try_acquire_for(2 * kTestTimeout);
    }
  };
  auto capturing = MakeScheduler(capture_control, 3, {}, policy);
  const auto shared_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->WaitForPrefill(1);
  auto follower = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "the shared checkpoint capture starts");
  Expect(capturing->Submit({2, 20}, 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(2, 2) &&
             !capturing->device_lost(),
         "the scheduler serves a peer while the capture is pending");
  const auto capture_deadline =
      TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!capturing->device_lost() &&
         TextGenerationScheduler::Clock::now() < capture_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(capturing->device_lost(),
         "a capture that never completes is reported as a lost device");
  release.release();
  for (auto* parked : {&leader, &follower}) {
    try {
      (void)parked->Wait();
    } catch (const TextGenerationError&) {
      // Either outcome is fine; the request must not hang.
    }
  }
}

void TestDeviceLossIsStickyAndReported() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  control->block_advance_label = 9;
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 2);

  const auto expect_device_lost = [](const auto& action,
                                     std::string_view message) {
    bool lost = false;
    try {
      action();
    } catch (const TextGenerationError& error) {
      lost = error.code() == TextGenerationErrorCode::kDeviceLost &&
             error.http_status() == 503 &&
             std::string_view(error.stable_code()) == "device_lost" &&
             std::string_view(error.what()) == gufo::server::kDeviceLostMessage;
    }
    Expect(lost, message);
  };
  auto failing = scheduler->Submit({9, 90}, 2, 0.0F);
  control->WaitForAdvance(9);
  const auto invalidations_before_loss = control->invalidations.load();
  auto queued = scheduler->Submit({8, 80}, 2, 0.0F);
  auto cancelled = scheduler->Submit({7, 70}, 2, 0.0F);
  cancelled.Cancel();
  control->ReleaseAdvance();
  expect_device_lost([&] { (void)failing.Wait(); },
                     "a failure on a lost device reports device_lost");
  Expect(scheduler->device_lost() && control->device_probes == 1,
         "the failing work unit probes the device once");
  expect_device_lost([&] { (void)queued.Wait(); },
                     "queued work fails without touching the lost device");
  expect_device_lost([&] { (void)cancelled.Wait(); },
                     "shutdown never resets a cancelled lost-device request");
  Expect(control->invalidations == invalidations_before_loss,
         "lost-device failure skips state invalidation and its HIP cleanup");
  const auto states = scheduler->SessionStates();
  Expect(std::none_of(states.begin(), states.end(),
                      [](const auto& state) { return state.processing; }),
         "device loss retires visible sessions without HIP cleanup");
  const auto events = control->Events();
  Expect(std::none_of(events.begin(), events.end(),
                      [](const auto& event) { return event.label != 9; }),
         "no peer performs model work after loss");

  control->throw_advance_label.reset();
  control->device_usable = true;
  expect_device_lost([&] { (void)scheduler->Submit({8, 80}, 2, 0.0F); },
                     "submissions after device loss fail before admission");
  Expect(control->device_probes == 1, "device loss is never probed again");
}

void TestStopSequenceChunkBoundaries() {
  using gufo::server::StopSequenceFilter;
  const auto check = [](std::vector<std::string> stops, std::string text,
                        std::string expected, std::string matched) {
    // Include single-byte token pieces and every two-piece boundary.
    for (std::size_t split = 0; split <= text.size() + 1; ++split) {
      StopSequenceFilter filter(stops);
      std::string output;
      if (split > text.size()) {
        for (const char byte : text)
          output += filter.Push(std::string_view(&byte, 1));
      } else {
        output += filter.Push(std::string_view(text).substr(0, split));
        output += filter.Push(std::string_view(text).substr(split));
      }
      output += filter.Finish();
      Expect(output == expected,
             "stop matching is independent of token boundaries");
      Expect(filter.stopped() == !matched.empty(), "correct stop detection");
      if (filter.stopped())
        Expect(filter.matched_sequence() == matched,
               "correct matched sequence");
    }
  };
  check({"<STOP>"}, "before<STOP>after", "before", "<STOP>");
  check({"END", "STOP"}, "stENDlaterSTOP", "st", "END");
  check({"abc", "b"}, "abc", "a", "b");
  check({"aba", "ba"}, "aba", "", "aba");
  check({"abab"}, "aaababtail", "aa", "abab");
  check({"┌終"}, "hi┌終later", "hi", "┌終");
  check({"STOP"}, "SSTOSTxST", "SSTOSTxST", "");
  check({"STOP"}, "STOP", "", "STOP");
}

void TestStopSequencesPreserveExecutedState() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      for (const bool first : {false, true}) {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->preview_first_token = preview;
        control->snapshot_callback = [] {};
        control->output_pieces =
            first ? std::vector<std::string>{"<STOP>tail", "later", "last"}
                  : std::vector<std::string>{"ab<ST", "OP>tail", "later"};
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = {"<STOP>"};
        std::string streamed;
        gufo::sampling::SamplingConfig config;
        config.logprobs = 2;
        std::size_t logprob_tokens = 0;
        auto request =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata);
        const auto result =
            request.Wait([&](const gufo::server::TokenPiece& piece) {
              streamed += piece.text;
              logprob_tokens += piece.logprobs != nullptr;
              return true;
            });
        Expect(
            result.finish_reason == Finish::kStopSequence && !result.cancelled,
            "stop sequence is a successful completion");
        Expect(result.stop_sequence == "<STOP>" &&
                   result.text == (first ? "" : "ab") &&
                   streamed == result.text,
               "neither the stop marker nor speculative tail leaks");
        Expect(result.tokens.size() == (first ? 1U : 2U) &&
                   result.completion_tokens == result.tokens.size(),
               "usage includes the token that completed the stop");
        Expect(logprob_tokens == result.tokens.size() &&
                   result.logprobs.size() == result.tokens.size(),
               "stop filtering retains selected metadata and discards the "
               "speculative tail");
        // Repeating the prompt must not resume from an incorrectly labelled
        // generated frontier, including when preview or a speculative tail ran.
        const auto replay =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata).Wait();
        Expect(replay.tokens == result.tokens && replay.text == result.text,
               "a stopped request leaves a safe reusable prompt cache");
      }
    }
  }
}

void TestStopPrefixFlushAndBatchIsolation() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->output_pieces = {"hello", "<ST", "OP>tail", "ST"};
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto first = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 4, 0.0F);
    control->ReleasePrefill();
    const auto stopped = first.Wait();
    const auto full = peer.Wait();
    Expect(stopped.text == "hello" &&
               stopped.finish_reason == Finish::kStopSequence,
           "batched request stops on its own marker");
    Expect(full.text == "hello<STOP>tailST" &&
               full.finish_reason == Finish::kLength,
           "peer without stop sequences keeps every accepted token");
    metadata.stop_sequences = {"STXYZ"};
    for (const std::size_t limit : {4U, 8U}) {
      std::string streamed;
      const auto result =
          scheduler->Submit({4}, limit, 0.0F, {}, true, metadata)
              .Wait([&](std::string_view piece) {
                streamed += piece;
                return true;
              });
      Expect(result.text == "hello<STOP>tailST" && streamed == result.text &&
                 result.stop_sequence.empty() &&
                 result.finish_reason ==
                     (limit == 4 ? Finish::kLength : Finish::kStop),
             "unmatched stop prefix is flushed on both EOS and length");
    }
  }
}

// Text a runner holds back until a later token shows what it is (Inkling's
// call headers) ends the reply when generation stops first: on a stop token
// or the token limit, counting a final token that was never advanced, and
// through the stop-sequence filter.
void TestHeldTextEndsTheReply() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool final_advance : {true, false}) {
      const auto make = [&] {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->final_token_advance_required = final_advance;
        control->output_pieces = {"a", "", ""};
        control->held_text = "HELD";
        return control;
      };
      const auto run = [](const std::shared_ptr<FakeControl>& control,
                          std::size_t limit,
                          std::vector<std::string> stops = {}) {
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = std::move(stops);
        std::string streamed;
        auto result = scheduler->Submit({1}, limit, 0.0F, {}, true, metadata)
                          .Wait([&](std::string_view piece) {
                            streamed += piece;
                            return true;
                          });
        Expect(streamed == result.text, "held text streams as it ends");
        return result;
      };

      const auto stopped = run(make(), 8);
      Expect(stopped.finish_reason == Finish::kStop &&
                 stopped.text == "aHELD" && stopped.tokens.size() == 3 &&
                 !stopped.piece_ends.empty() &&
                 stopped.piece_ends.back() == stopped.text.size(),
             "a stop token publishes the held text after the last piece");

      const auto capped = run(make(), 2);
      const bool unadvanced = !multi && !final_advance;
      Expect(capped.finish_reason == Finish::kLength &&
                 capped.text == (unadvanced ? "aHELD*" : "aHELD"),
             "the token limit publishes the held text, counting a final "
             "token that was not advanced");

      const auto matched = run(make(), 8, {"EL"});
      Expect(matched.finish_reason == Finish::kStopSequence &&
                 matched.stop_sequence == "EL" && matched.text == "aH",
             "held text passes the stop-sequence filter");

      auto control = make();
      control->held_text.clear();
      const auto plain = run(control, 8);
      Expect(plain.finish_reason == Finish::kStop && plain.text == "a",
             "nothing held adds nothing");
    }
  }
}

void TestCancellationWithBufferedStopPrefix() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->block_advance_label = 1;
    control->output_pieces = {"safe<ST", "OP>tail", "end"};
    auto scheduler = MakeScheduler(control, 1);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto request = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForAdvance(1);
    request.Cancel();
    control->ReleaseAdvance();
    std::string streamed;
    const auto result = request.Wait([&](std::string_view piece) {
      streamed += piece;
      return true;
    });
    Expect(
        result.cancelled &&
            result.finish_reason ==
                gufo::server::TextGenerationBackend::FinishReason::kCancelled &&
            streamed.find("<ST") == std::string::npos,
        "cancellation does not flush a buffered stop prefix");
    const auto replacement = scheduler->Submit({2}, 3, 0.0F).Wait();
    Expect(!replacement.cancelled && replacement.text == "safe<STOP>tailend",
           "cancellation with a partial stop releases the runner");
  }
}

}  // namespace

void TestFirstTokenPrecedesSnapshotAndPreservesBudget() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    std::binary_semaphore captured(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        captured.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1, 10}, 7, 0.0F, {}, true);
    std::counting_semaphore<16> first_token(0);
    auto result = std::async(std::launch::async, [&] {
      return request.Wait([&](std::string_view) {
        first_token.release();
        return true;
      });
    });
    Expect(captured.try_acquire_for(kTestTimeout), "snapshot capture reached");
    const bool published = first_token.try_acquire_for(std::chrono::seconds(1));
    release.release();
    Expect(published, "first token is delivered while snapshot capture blocks");
    Expect(result.get().tokens == ExpectedTokens(1, 7),
           "preview is emitted once and counts toward the original budget");
  }
  for (const std::size_t limit : {1U, 7U}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->preview_first_token = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    auto scheduler = MakeScheduler(control, 4);
    std::vector<TextGenerationScheduler::Request> requests;
    for (TextRunnerToken label = 1; label <= 4; ++label)
      requests.push_back(scheduler->Submit({label, 10}, limit, 0.0F));
    for (std::size_t index = 0; index < requests.size(); ++index)
      Expect(requests[index].Wait().tokens ==
                 ExpectedTokens(static_cast<TextRunnerToken>(index + 1), limit),
             "batched previews retain independent token limits");
  }
}

void TestSnapshotDoesNotBlockOtherRequests() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    control->supports_batched_advance = true;
    control->batched_multi_token_decode = multi;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2, 2);
    const std::vector<TextRunnerToken> prompt =
        history ? std::vector<TextRunnerToken>(2200, 1)
                : std::vector<TextRunnerToken>{1, 10};
    auto first = scheduler->Submit(prompt, 7, 0.0F);
    const bool started = entered.try_acquire_for(kTestTimeout);
    auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 7, 0.0F);
    auto result = std::async(std::launch::async, [&] { return second.Wait(); });
    const bool independent =
        result.wait_for(kTestTimeout) == std::future_status::ready;
    release.release();
    Expect(started && independent,
           "neither an intermediate nor a final capture blocks other requests");
    const auto second_result = result.get();
    Expect(second_result.tokens == ExpectedTokens(2, 7),
           "other request stays independent");
    Expect(second_result.max_prefill_chunk_tokens == 2 &&
               second_result.prefill_chunks == 4,
           "prefill stays bounded while an already-published request captures");
    const auto first_result = first.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 7),
           "captured request resumes exactly");
    const double advance_ms =
        control->first_request_advance_ns.load(std::memory_order_relaxed) / 1e6;
    Expect(advance_ms > 0 && first_result.decode_ms >= advance_ms,
           "async snapshot time must not be subtracted from timed model work");
    auto cached = scheduler->Submit(prompt, 7, 0.0F).Wait();
    Expect(cached.cache_hit && cached.tokens == ExpectedTokens(1, 7),
           "asynchronous capture retains the immutable prompt frontier");
  }
}

// A speculative runner that batches only plain advances defers a published
// token while its snapshot captures. When that request later decodes alone,
// the multi-token step must advance the deferred token first instead of
// failing with a pending token.
void TestDeferredAdvanceResumesMultiTokenDecode() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->multi_token_decode = true;
  control->batched_multi_token_decode = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  // Both prompts capture concurrently, so gate the first request's capture by
  // its label: gating the peer's would keep the peer from finishing.
  control->labeled_snapshot_callback = [&](TextRunnerToken label) {
    if (label == 1 && captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit({1, 10}, 7, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20}, 2, 0.0F);
  control->ReleasePrefill();
  const bool started = entered.try_acquire_for(kTestTimeout);
  // The peer finishes while the first request still captures, so the first
  // returns to decoding alone with its published token not yet advanced.
  auto peer = std::async(std::launch::async, [&] { return second.Wait(); });
  const bool peer_done =
      peer.wait_for(kTestTimeout) == std::future_status::ready;
  release.release();
  Expect(started && peer_done, "the peer finishes during the first capture");
  const auto second_result = peer.get();
  Expect(second_result.tokens == ExpectedTokens(2, 2),
         "peer finishes during the capture");
  const auto first_result = first.Wait();
  Expect(first_result.tokens == ExpectedTokens(1, 7),
         "deferred advance resumes multi-token decode exactly");
}

// A restore's copies run beside a running decoder instead of stopping it, but
// only where they run on a copy engine: without one they would wait behind
// decode work, so the restore stops the decoder as before. A restore shorter
// than a decode round also stops it: beside, it would wait for the round.
void CheckRestoreBesideDecoders(bool engine, bool longer_than_round = true) {
  const bool beside = engine && longer_than_round;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->snapshots = true;
  control->restore_beside_decode = engine;
  const auto advances = [&] {
    std::size_t count = 0;
    for (const auto& event : control->Events())
      count += event.kind == EventKind::kAdvance && event.label == 2;
    return count;
  };
  std::atomic<bool> armed{false}, restoring{false}, decoded{false};
  control->restore_callback = [&] {
    if (!armed || restoring.exchange(true))
      return;
    const auto before = advances();
    // Inline, no decoder may step: wait long enough to see one.
    const auto deadline =
        std::chrono::steady_clock::now() +
        (beside ? kTestTimeout : std::chrono::milliseconds(100));
    while (std::chrono::steady_clock::now() < deadline &&
           advances() < before + 3)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    decoded = advances() != before;
  };
  // The fake checkpoint is small: copy it beside decoders all the same,
  // unless its estimate counts against their rounds (500 us each here).
  TextSchedulerPolicy policy;
  policy.restore_beside_decoders_after = {};
  if (longer_than_round)
    policy.restore_beside_rounds = 0;
  auto scheduler = MakeScheduler(control, 2, 2, policy);
  const std::vector<TextRunnerToken> history(2200, 1);
  Expect(!scheduler->Submit(history, 2, 0.0F).Wait().cancelled,
         "history request completes");
  control->advance_delay_us = 500;
  auto decoder = scheduler->Submit({2, 20}, 2000, 0.0F);
  while (advances() == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  // Diverges after the history's 2,048-token checkpoint: no live frontier
  // continues it, so admission restores that checkpoint from RAM.
  std::vector<TextRunnerToken> branch(history.begin(), history.begin() + 2100);
  branch.push_back(9);
  armed = true;
  const auto restored = scheduler->Submit(branch, 2, 0.0F).Wait();
  control->advance_delay_us = 0;
  Expect(restoring && restored.cache_hit && restored.cache_restore_bytes > 0,
         "the branch restores a RAM checkpoint");
  Expect(decoded == beside,
         beside   ? "the decoder advances while the restore copies"
         : engine ? "a restore shorter than a decode round stops the decoder"
                  : "without an engine the restore stops the decoder");
  Expect(!decoder.Wait().cancelled, "the decoder completes");
  scheduler.reset();
}

void TestRestoreCopiesRunBesideDecoders() {
  CheckRestoreBesideDecoders(true);
  CheckRestoreBesideDecoders(false);
  CheckRestoreBesideDecoders(true, false);
}

void TestCapturedDecoderResumesBeforeMorePrefill() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->block_prefill_label = 2;
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit({1, 10}, 3, 0.0F);
  Expect(entered.try_acquire_for(kTestTimeout), "first capture starts");
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 0.0F);
  // Finish the capture while the peer's bounded chunk is still running.
  control->WaitForPrefill(2);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "first capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 3),
         "captured request resumes exactly");
  Expect(second.Wait().tokens == ExpectedTokens(2, 1),
         "peer prefill completes");
  const auto events = control->Events();
  const auto position = [&](EventKind kind, TextRunnerToken label,
                            std::size_t occurrence) {
    for (std::size_t index = 0; index < events.size(); ++index)
      if (events[index].kind == kind && events[index].label == label &&
          occurrence-- == 0)
        return index;
    return events.size();
  };
  Expect(
      position(EventKind::kAdvance, 1, 0) < position(EventKind::kPrefill, 2, 1),
      "a request leaving capture decodes before another peer chunk");
}

void TestCapturedPrefillResumesBeforeRepeatedPeerPrefill() {
  const auto started = std::chrono::steady_clock::now();
  for (const bool older_waiter : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->preview_first_token = true;
    control->block_prefill_label = 2;
    std::binary_semaphore entered(0), release(0), older_entered(0),
        release_older(0);
    unsigned older_calls = 0;
    if (older_waiter) {
      control->before_prefill = [&](TextRunnerToken label) {
        if (label == 3 && older_calls++ == 0) {
          older_entered.release();
          release_older.acquire();
        }
      };
    }
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    // Keep the production prompt unit and a model pass wider than it, which
    // a lone prompt keeps while a session is free. The peer is longer than
    // that unit, so it has another turn after the held prefill.
    control->scheduling = gufo::ext::TextSchedulingProfile{.pass_tokens = 4096};
    auto scheduler = MakeScheduler(control, older_waiter ? 3 : 2);
    auto first =
        scheduler->Submit(std::vector<TextRunnerToken>(2200, 1), 3, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "partial prompt capture starts");
    std::optional<TextGenerationScheduler::Request> older;
    if (older_waiter) {
      older.emplace(
          scheduler->Submit(std::vector<TextRunnerToken>(3000, 3), 1, 0.0F));
      Expect(older_entered.try_acquire_for(kTestTimeout),
             "older prefill is resident before the peer is admitted");
    }
    auto second =
        scheduler->Submit(std::vector<TextRunnerToken>(3000, 2), 1, 0.0F);
    if (older_waiter)
      release_older.release();
    control->WaitForPrefill(2);
    release.release();
    // The scheduler stays inside the peer's held call while the actual
    // snapshot future becomes ready; observing readiness cannot race its get().
    const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
    while (SnapshotPendingForTesting(first) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    const bool ready = !SnapshotPendingForTesting(first);
    control->ReleasePrefill();
    Expect(ready, "partial prompt capture is ready before the peer returns");
    const auto first_result = first.Wait();
    const auto second_result = second.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 3) &&
               first_result.prefill_tokens == 2200,
           "captured prefill preserves output and exact prompt work");
    Expect(second_result.tokens == ExpectedTokens(2, 1) &&
               second_result.prefill_tokens == 3000,
           "peer prefill preserves output and exact prompt work");
    if (older) {
      const auto result = older->Wait();
      Expect(result.tokens == ExpectedTokens(3, 1) &&
                 result.prefill_tokens == 3000,
             "older waiting prefill preserves output and exact prompt work");
    }
    const auto events = control->Events();
    const auto first_resume = EventIndex(events, EventKind::kPrefill, 1, 1);
    const auto peer_repeat = EventIndex(events, EventKind::kPrefill, 2, 1);
    Expect(first_resume != events.size() && peer_repeat != events.size(),
           "both requests have a partial prefill continuation");
    Expect(first_resume < peer_repeat,
           "ready partial prefill resumes before its peer repeats");
    if (older_waiter) {
      Expect(EventIndex(events, EventKind::kPrefill, 3, 1) < first_resume,
             "resumed capture preserves an older queued prefill's turn");
    }
  }
  std::cout << "Captured prefill resume cases: "
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - started)
                   .count()
            << " ms\n";
}

void TestCapturesAtCapacityAllowQueuedProgress() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    for (const std::size_t capacity : {1U, 2U, 4U, 8U}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 4096;
      control->multi_token_decode = multi;
      control->preview_first_token = true;
      control->supports_batched_advance = true;
      control->batched_multi_token_decode = multi;
      std::counting_semaphore<16> entered(0), release(0);
      std::atomic<std::size_t> captures{0};
      control->snapshot_callback = [&] {
        if (captures.fetch_add(1) < capacity) {
          entered.release();
          release.acquire();
        }
      };
      auto scheduler = MakeScheduler(control, capacity);
      std::vector<TextGenerationScheduler::Request> requests;
      for (std::size_t i = 0; i < capacity; ++i) {
        TextGenerationScheduler::RequestMetadata metadata;
        // Exercise captures during prefill as well as after first-token
        // publication, including the single-slot admission deadlock.
        metadata.cache_prefix_tokens = multi && !history ? 1 : 0;
        auto prompt = std::vector<TextRunnerToken>(history ? 2200 : 2, 10);
        prompt.front() = static_cast<TextRunnerToken>(i + 1);
        requests.push_back(
            scheduler->Submit(prompt, 7, 0.0F, {}, false, metadata));
        Expect(entered.try_acquire_for(kTestTimeout),
               "every resident reaches snapshot capture");
      }
      for (std::size_t i = capacity; i < capacity * 2; ++i)
        requests.push_back(scheduler->Submit(
            {static_cast<TextRunnerToken>(i + 1), 10}, 7, 0.0F, {}, false,
            ClientMetadata(std::to_string(i))));
      // Cancellation while a history copy is in flight must release the
      // slot after joining, without publishing an unexecuted prompt suffix.
      if (history)
        requests.front().Cancel();
      release.release(static_cast<std::ptrdiff_t>(capacity));
      auto results = std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto result = requests[i].Wait();
          if (history && i == 0)
            Expect(result.cancelled && result.tokens.empty(),
                   "cancellation joins only completed history work");
          else
            Expect(result.tokens ==
                       ExpectedTokens(static_cast<TextRunnerToken>(i + 1), 7),
                   "capture and queued requests retain independent output");
        }
      });
      Expect(results.wait_for(kTestTimeout) == std::future_status::ready,
             "all slots capturing must not deadlock queued admission");
      results.get();
      if (history) {
        auto prompt = std::vector<TextRunnerToken>(2200, 10);
        prompt.front() = 1;
        const auto resumed = scheduler->Submit(prompt, 7, 0.0F).Wait();
        Expect(resumed.cache_hit && resumed.cached_prompt_tokens == 2048 &&
                   resumed.tokens == ExpectedTokens(1, 7),
               "cancelled intermediate capture restores its exact frontier");
      }
    }
  }
}

void TestShutdownCancelsRunnerAcquisition() {
  auto control = std::make_shared<FakeControl>();
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 1);
  auto lease = pool->Acquire({1, 10});
  auto scheduler = std::make_unique<TextGenerationScheduler>(pool);
  std::binary_semaphore acquiring(0);
  std::atomic<bool> notified{false};
  auto request = scheduler->Submit({2, 10}, 7, 0.0F, [&] {
    if (!notified.exchange(true))
      acquiring.release();
    return false;
  });
  Expect(acquiring.try_acquire_for(kTestTimeout),
         "request reaches admission with external runner lease");
  auto stopped = std::async(std::launch::async, [&] { scheduler.reset(); });
  const bool completed =
      stopped.wait_for(kTestTimeout) == std::future_status::ready;
  lease = {};
  Expect(completed, "shutdown cancels acquisition of a leased runner");
  stopped.get();
}

void TestStructuredOutputIsPreparedBeforeServing() {
  // The scheduler is created during model loading, before load_completed and
  // before the server listens. The vocabulary is ready when
  // construction returns, and constrained requests reuse it.
  const auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  auto scheduler = MakeScheduler(control, 1);
  std::clog.rdbuf(previous);
  Expect(control->vocabulary_builds == 1,
         "the vocabulary is built before the scheduler admits a request");
  const auto log = output.str();
  Expect(log.find("event=structured_output_prepared vocabulary_tokens=256 "
                  "prepare_ms=") != std::string::npos &&
             log.find(" rss_delta_kib=") != std::string::npos,
         "preparation reports its time and memory");
  const auto grammar = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = scheduler->runner().BindConstraint(grammar);
  Expect(binding->vocabulary && control->vocabulary_builds == 1,
         "a constrained request reuses the prepared vocabulary");
  Expect(scheduler->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "a prepared scheduler serves requests");

  // Runners without structured output can still serve ordinary text, but
  // reject an explicit constrained request as before.
  const auto plain = MakeScheduler(std::make_shared<FakeControl>(), 1);
  Expect(plain->runner().PrepareConstraintVocabulary() == 0 &&
             plain->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "unsupported runners retain ordinary text serving");
  std::string error;
  try {
    (void)plain->runner().BindConstraint(grammar);
  } catch (const std::invalid_argument& exception) {
    error = exception.what();
  }
  Expect(error.find("does not support structured output") != std::string::npos,
         "unsupported runners still reject structured output");

  // A supported runner with a broken vocabulary must fail startup.
  const auto broken = std::make_shared<FakeControl>();
  broken->structured_output = true;
  broken->vocabulary_failure = true;
  error.clear();
  try {
    (void)MakeScheduler(broken, 1);
  } catch (const std::runtime_error& exception) {
    error = exception.what();
  }
  Expect(error == "vocabulary build failed",
         "vocabulary build failures stop startup");
}

void TestProgressLoggingIsOptInAndBounded() {
  auto run = [](bool enabled) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    {
      auto scheduler = MakeScheduler(
          control, 1, {}, TextSchedulerPolicy{.log_progress = enabled});
      const auto result =
          scheduler->Submit({7, 70, 71, 72, 73}, 55, 0.0F).Wait();
      Expect(result.tokens.size() == 55,
             "progress logging preserves generated tokens");
    }
    std::clog.rdbuf(previous);
    return output.str();
  };

  Expect(run(false).find("[progress]") == std::string::npos,
         "progress logging is disabled by default");
  const auto output = run(true);
  Expect(output.find("phase=prefill tokens=2/5") != std::string::npos &&
             output.find("phase=prefill tokens=5/5") != std::string::npos,
         "progress logging reports model-owned prefill chunks");
  Expect(output.find("phase=decode tokens=50/55") != std::string::npos &&
             output.find("phase=decode tokens=55/55") != std::string::npos,
         "progress logging reports decode intervals and the final remainder");
}

void TestAdmissionLoggingIsDebugTierOnly() {
  const auto run = [](gufo::server::LogLevel level) {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    const auto previous_level = gufo::server::Logger::Level();
    gufo::server::Logger::SetLevel(level);
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    bool rejected = false;
    {
      auto scheduler = MakeScheduler(control, 1, {},
                                     TextSchedulerPolicy{
                                         .max_pending_requests = 1,
                                         .max_pending_requests_per_client = 1,
                                     });
      auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                      ClientMetadata("active-client"));
      control->WaitForAdvance(1);
      auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                      ClientMetadata("queued-client"));
      try {
        (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                                ClientMetadata("third-client"));
      } catch (const TextGenerationError& error) {
        rejected = error.code() == TextGenerationErrorCode::kQueueFull;
      }
      control->ReleaseAdvance();
      (void)active.Wait();
      (void)queued.Wait();
    }
    std::clog.rdbuf(previous);
    gufo::server::Logger::SetLevel(previous_level);
    Expect(rejected, "admission logging still rejects a full pending queue");
    return output.str();
  };

  Expect(run(gufo::server::LogLevel::kInfo).find("event=admission") ==
             std::string::npos,
         "admission detail is silent at the default level");

  const auto output = run(gufo::server::LogLevel::kDebug);
  Expect(output.find("[DEBUG] [scheduler] event=admitted") != std::string::npos,
         "debug tier records the admission decision");
  Expect(output.find(" client_id=queued-client queued=1") != std::string::npos,
         "admission detail reports the queue depth the request joined");
  Expect(output.find("event=admission_refused reason=queue_full queued=1 "
                     "limit=1 client_id=third-client") != std::string::npos,
         "a refusal names the limit and the rejected client");
}

void TestPromptProgressPrecedesStreamedTokens() {
  using gufo::server::TextGenerationBackend;
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 2;
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 1);
  auto run = [&](std::vector<TextRunnerToken> prompt, bool stream,
                 bool report_progress = true) {
    std::vector<TextGenerationBackend::PromptProgress> progress;
    std::size_t tokens = 0;
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = report_progress;
    auto request =
        scheduler->Submit(std::move(prompt), 2, 0.0F, {}, stream, metadata);
    (void)request.Wait(
        [&](std::string_view) {
          ++tokens;
          return true;
        },
        [&](const TextGenerationBackend::PromptProgress& value) {
          Expect(tokens == 0, "prompt progress precedes generated tokens");
          Expect(
              progress.empty() || value.processed >= progress.back().processed,
              "prompt progress never moves backwards");
          progress.push_back(value);
          return true;
        });
    return progress;
  };

  const auto cold = run({7, 70, 71, 72, 73}, true);
  Expect(!cold.empty() && cold.back().total == 5 && cold.back().cache == 0 &&
             cold.back().processed == 5 && cold.back().time_ms >= 0,
         "cold prompt progress ends with the complete prompt");

  const auto cached = run({7, 70, 71, 72, 73, 700, 701, 80}, true);
  Expect(!cached.empty() && cached.back().total == 8 &&
             cached.back().cache == 7 && cached.back().processed == 8,
         "cached prompt progress counts reused tokens as processed");

  Expect(run({9, 90, 91}, false).empty(),
         "buffered requests do not publish prompt progress");
  Expect(run({9, 90, 91}, true, false).empty(),
         "streaming alone does not enable progress publication");
}

void TestStreamStartPrecedesPrefill() {
  using namespace std::chrono_literals;
  const auto submit = [](TextGenerationScheduler& scheduler,
                         std::vector<TextRunnerToken> prompt, bool stream) {
    return scheduler.Submit(std::move(prompt), 2, 0.0F, {}, stream,
                            TextGenerationScheduler::RequestMetadata{});
  };
  {
    // Admission starts a stream while its prompt is still being processed.
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto request = submit(*scheduler, {1, 10, 11}, true);
    std::binary_semaphore started(0);
    std::atomic<int> starts{0};
    std::atomic<int> tokens{0};
    auto consume = std::async(std::launch::async, [&] {
      return request.Wait(
          [&](std::string_view) {
            ++tokens;
            return true;
          },
          {},
          [&] {
            Expect(tokens == 0, "stream start precedes generated tokens");
            ++starts;
            started.release();
            return true;
          });
    });
    control->WaitForPrefill(1);
    Expect(started.try_acquire_for(kTestTimeout),
           "admission starts a stream before prefill completes");
    control->ReleasePrefill();
    Expect(!consume.get().cancelled && tokens > 0 && starts == 1,
           "an admitted stream starts exactly once");
  }
  {
    // A stream waiting behind another request starts after the bound.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler =
        MakeScheduler(control, 1, {}, {.stream_start_delay = 20ms});
    auto active = submit(*scheduler, {1, 10}, true);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    std::atomic<int> starts{0};
    std::binary_semaphore started(0);
    auto consume = std::async(std::launch::async, [&] {
      return queued.Wait({}, {}, [&] {
        Expect(queued.phase() == gufo::server::TextRequestPhase::kQueued,
               "a queued stream starts before admission");
        ++starts;
        started.release();
        return true;
      });
    });
    Expect(started.try_acquire_for(kTestTimeout),
           "a queued stream starts after its bound");
    control->ReleaseAdvance();
    Expect(!active.Wait().cancelled && !consume.get().cancelled && starts == 1,
           "admission after a queued start does not start again");
  }
  {
    // Buffered requests and failures before admission never start.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto active = submit(*scheduler, {1, 10}, false);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    queued.Cancel();
    control->ReleaseAdvance();
    bool started = false;
    Expect(queued.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "a request cancelled while queued never starts");
    Expect(!active.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "buffered requests never start");
  }
}

void TestPromptProgressCancellation() {
  for (const bool callback_throws : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = true;
    auto request =
        scheduler->Submit({1, 10, 11, 12}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    std::binary_semaphore received(0);
    auto consume = std::async(std::launch::async, [&] {
      try {
        const auto result = request.Wait({}, [&](const auto&) {
          received.release();
          if (callback_throws)
            throw std::runtime_error("progress callback failed");
          return false;
        });
        Expect(!callback_throws && result.cancelled,
               "progress callback can cancel before the first token");
      } catch (const std::runtime_error& error) {
        Expect(callback_throws &&
                   std::string_view(error.what()) == "progress callback failed",
               "progress callback exceptions propagate");
      }
    });
    Expect(received.try_acquire_for(kTestTimeout), "initial progress is live");
    request.Cancel();
    control->ReleasePrefill();
    consume.get();
    const auto peer = scheduler->Submit({2, 20}, 2, 0.0F).Wait();
    Expect(!peer.cancelled && peer.completion_tokens == 2,
           "progress cancellation leaves peer state usable");
  }
}

// A client cancels a stream, then replays its answer as text in the next
// prompt (#1154, #1213). The replay must continue the cancelled frontier even
// when it arrives while that stream is still decoding: otherwise the same
// request samples from a different tokenization once the frontier is free.
void TestRetryDuringCancelledStreamAlignsToItsFrontier() {
  for (const std::size_t capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, capacity);
    std::atomic<bool> disconnected{false};
    auto stream = scheduler->Submit(
        {1, 10}, 8, 0.0F, [&] { return disconnected.load(); }, true);
    // The stream is decoding its first token, 100, when its client
    // disconnects and sends the retry.
    control->WaitForAdvance(1);
    disconnected = true;
    // Pieces "10" and "0" replay the text of the sampled token 100.
    auto retry = scheduler->Submit({1, 10, 10, 0, 7}, 1, 0.0F);
    control->ReleaseAdvance();
    const auto cancelled = stream.Wait();
    const auto resumed = retry.Wait();
    Expect(cancelled.cancelled && cancelled.tokens == ExpectedTokens(1, 1),
           "the stream is cancelled after its first token");
    Expect(resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3,
           "a retry submitted during the cancelled stream continues its "
           "frontier at capacity " +
               std::to_string(capacity) + " (prompt " +
               std::to_string(resumed.prompt_tokens) + ", cached " +
               std::to_string(resumed.cached_prompt_tokens) + ")");
  }
}

// A runner may attach a prompt context to every request (Inkling 2 passes its
// tool names). A context that declares itself independent of the
// tokenization, and carries no cache inputs, keeps the replayed answer
// aligned to its frontier (#1154), as does one that moves its image after the
// replayed answer (#1539); any other context keeps the rendered tokens.
void TestPromptContextAllowsFrontierAlignment() {
  struct Context final : gufo::server::TextPromptContext {
    bool independent{false};
    // A movable image at this position, or none.
    std::size_t image{0};
    [[nodiscard]] bool TokenizationIndependent() const override {
      return independent;
    }
    [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
        std::span<const gufo::server::TextRunnerToken>, std::size_t,
        std::size_t seam, std::size_t aligned_seam) const override {
      if (image == 0 || image < seam)
        return nullptr;
      auto moved = std::make_shared<Context>(*this);
      moved->image = image - seam + aligned_seam;
      moved->cache_prefixes = {{moved->image, {}}};
      return moved;
    }
  };
  for (const int kind : {0, 1, 2, 3}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    control->accepts_prompt_context = true;
    auto scheduler = MakeScheduler(control, 1);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "the answer samples 100");
    auto context = std::make_shared<Context>();
    context->independent = kind != 0;
    if (kind >= 2)
      context->cache_identity = {1};
    if (kind == 3) {
      context->independent = false;
      context->image = 4;
      context->cache_prefixes = {{4, {}}};
    }
    TextRequestMetadata metadata;
    metadata.prompt_context = context;
    // Pieces "10" and "0" replay the text of the sampled token 100.
    const auto replay =
        scheduler->Submit({1, 10, 10, 0, 7}, 1, 0.0F, {}, false, metadata)
            .Wait();
    const bool aligned = kind == 1 || kind == 3;
    Expect(replay.prompt_tokens == (aligned ? 4U : 5U) &&
               (!aligned || replay.cached_prompt_tokens == 3),
           "context kind " + std::to_string(kind) +
               (aligned ? " continues" : " keeps") + " the frontier (prompt " +
               std::to_string(replay.prompt_tokens) + ", cached " +
               std::to_string(replay.cached_prompt_tokens) + ")");
  }
}

// An adapter selection does not move prompt tokens: the replayed answer
// continues the frontier sampled with the same selection. Stock and another
// scale computed other states and keep the rendered tokens.
void TestAdapterSelectionKeepsFrontierAlignment() {
  using namespace gufo;
  for (const float scale : {1.0F, 0.5F, 0.0F}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    auto runner = std::make_shared<AdapterRunner>(control);
    server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 1));
    TextRequestMetadata metadata{};
    metadata.lora = registry.Admit({});
    const auto first =
        scheduler.Submit({1, 10}, 1, 0.0F, {}, false, metadata).Wait();
    // Scale 1 multiplies the fake adapter's 10 by alpha 4 over rank 2.
    Expect(first.tokens == std::vector<TextRunnerToken>{120},
           "the adapted answer samples 120");
    const ext::TextLoraScale replay_scale{0, scale};
    metadata.lora = registry.Admit(std::span(&replay_scale, 1));
    // Pieces "12" and "0" replay the text of the sampled token 120.
    const auto replay =
        scheduler.Submit({1, 10, 12, 0, 7}, 1, 0.0F, {}, false, metadata)
            .Wait();
    const bool aligned = scale == 1.0F;
    Expect(replay.prompt_tokens == (aligned ? 4U : 5U) &&
               (!aligned || replay.cached_prompt_tokens == 3),
           "scale " + std::to_string(scale) +
               (aligned ? " continues" : " keeps") + " the frontier (prompt " +
               std::to_string(replay.prompt_tokens) + ", cached " +
               std::to_string(replay.cached_prompt_tokens) + ")");
  }
}

void TestIgnoreEosIsRequestScoped() {
  auto control = std::make_shared<FakeControl>();
  control->eos_after = 0;
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig sampling;
  const auto normal = scheduler->Submit({1}, 4, sampling).Wait();
  Expect(normal.tokens.empty() &&
             normal.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop,
         "normal request stops at EOS");
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_at_eos = false;
  const auto ignored =
      scheduler->Submit({2}, 4, sampling, {}, false, metadata).Wait();
  Expect(ignored.tokens.size() == 4 &&
             ignored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kLength,
         "ignore-EOS request reaches its exact token limit");
  const auto restored = scheduler->Submit({3}, 4, sampling).Wait();
  Expect(restored.tokens.empty() &&
             restored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop,
         "reused runner restores EOS stopping for the next request");
}

void TestEmptyTokenIsPublished() {
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {""};
  auto scheduler = MakeScheduler(control, 1);
  std::size_t events = 0;
  auto request = scheduler->Submit({1}, 1, 0.0F, {}, true);
  const auto result = request.Wait([&](std::string_view piece) {
    Expect(piece.empty(), "empty token has no text bytes");
    ++events;
    return true;
  });
  Expect(result.tokens.size() == 1 && events == 1,
         "one empty decoded token still has one streaming event");
  Expect(result.max_buffered_output_bytes >= 1,
         "an empty streamed piece still charges the output budget");
}

void TestTokenLogprobs() {
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->multi_token_decode = multi;
      control->preview_first_token = preview;
      control->stop_after = 3;
      auto scheduler = MakeScheduler(control, 2);
      gufo::sampling::SamplingConfig config;
      config.logprobs = 2;
      auto request = scheduler->Submit({1, 10, 11}, 8, config, {}, true);
      auto peer =
          scheduler->Submit({2, 20, 21}, 2, gufo::sampling::SamplingConfig{});
      std::vector<gufo::sampling::TokenId> observed;
      const auto result =
          request.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "every selected token carries metadata");
            observed.push_back(piece.logprobs->entries.front().id);
            return true;
          });
      Expect(result.tokens == ExpectedTokens(1, 3) &&
                 observed == ExpectedTokens(1, 4),
             "preview and speculative blocks publish each token and EOS "
             "exactly once");
      Expect(result.logprobs.size() == observed.size(),
             "stream and buffered records agree");
      Expect(peer.Wait().logprobs.empty(),
             "concurrent disabled requests retain no metadata");
      const auto resumed = scheduler->Submit({1, 10, 11}, 2, config).Wait();
      Expect(resumed.logprobs.size() == 2,
             "a reused session owns fresh logprob state");
      auto cancelled = scheduler->Submit({3, 30, 31}, 8, config, {}, true);
      std::size_t delivered = 0;
      const auto cancelled_result =
          cancelled.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "cancelled stream retains delivered metadata");
            ++delivered;
            return false;
          });
      Expect(cancelled_result.cancelled && delivered == 1,
             "cancellation stops metadata delivery with text");
      const auto after_cancel =
          scheduler->Submit({4, 40, 41}, 2, config).Wait();
      Expect(after_cancel.logprobs.size() == 2 &&
                 after_cancel.logprobs.front().entries.front().id ==
                     ExpectedTokens(4, 1).front(),
             "reclaimed sessions do not leak cancelled metadata");
    }
  }
  for (const bool stream : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    TextSchedulerPolicy policy;
    if (stream) {
      policy.max_buffered_output_bytes_per_request = 32;
      policy.max_buffered_output_bytes_total = 32;
    } else {
      policy.max_output_bytes_per_request = 32;
    }
    auto scheduler = MakeScheduler(control, 1, {}, policy);
    gufo::sampling::SamplingConfig config;
    config.logprobs = 0;
    bool failed = false;
    std::size_t scored = 0;
    try {
      scored = scheduler->Submit({1, 10}, 2, config, {}, stream)
                   .Wait()
                   .logprobs.size();
    } catch (const TextGenerationError& error) {
      failed = error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
    Expect(stream ? failed : scored == 2,
           stream ? "metadata counts toward backpressure limits"
                  : "metadata does not count toward the text byte limit");
  }
}

#if defined(ENGINE_ENABLE_HIP)
void TestBackendPreservesModelSamplingPreset() {
  using gufo::sampling::TextModelPreset;
  for (const auto preset : {TextModelPreset::kQwen38}) {
    auto control = std::make_shared<FakeControl>();
    control->sampling_preset = preset;
    gufo::server::InferenceBackend backend;
    std::string error;
    Expect(backend.load(std::make_shared<FakeRunner>(control), &error), error);
    Expect(backend.sampling_defaults().provider ==
               gufo::sampling::PresetDefaults(preset),
           "loading an extension preserves its sampling preset");
    for (const bool thinking : {false, true}) {
      const auto defaults = backend.sampling_defaults().Resolve(thinking);
      const bool qwen_off = preset == TextModelPreset::kQwen38 && !thinking;
      Expect(
          defaults.temperature == (qwen_off ? 0.7F : 1.0F) &&
              defaults.top_p == (qwen_off ? 0.8F : 0.95F) &&
              defaults.top_k == (preset == TextModelPreset::kQwen38 ? 20 : 0) &&
              defaults.presence_penalty == (qwen_off ? 1.5F : 0.0F),
          "omitted sampling settings use the model's thinking preset");
    }
    gufo::sampling::SamplingConfig configured;
    configured.temperature = 0.25F;
    backend.set_sampling_defaults(32, configured, {.temperature = true});
    const auto defaults = backend.sampling_defaults();
    Expect(defaults.provider == gufo::sampling::PresetDefaults(preset) &&
               defaults.max_tokens == 32 &&
               defaults.Resolve(true).temperature == 0.25F &&
               defaults.Resolve(true).top_p == 0.95F,
           "server overrides retain the model preset for omitted fields");
  }
}

void TestBackendRejectsInvalidSamplingDefaults() {
  auto control = std::make_shared<FakeControl>();
  control->sampling_defaults.emplace();
  control->sampling_defaults->thinking_disabled.temperature = -1.0F;
  gufo::server::InferenceBackend backend;
  std::string error;
  Expect(!backend.load(std::make_shared<FakeRunner>(control), &error) &&
             !error.empty(),
         "invalid provider sampling defaults fail model load");
}
#endif

void TestReasoningTokenCount() {
  using State = gufo::server::TextGenerationBackend::InitialOutputState;
  using Pieces = std::vector<std::string>;
  const gufo::ext::ReasoningMarkup markup{"<a>\n", "</a>"};
  const auto count = [&markup](const Pieces& pieces, State initial) {
    std::vector<gufo::tokenization::TokenId> tokens(pieces.size());
    std::iota(tokens.begin(), tokens.end(), 0);
    return gufo::server::CountReasoningTokens(
        tokens, initial, markup,
        [&pieces](gufo::tokenization::TokenId token) { return pieces[token]; });
  };
  Expect(count({"x", "y", "</a>", "z"}, State::kThought) == 2,
         "output inside reasoning counts to the close");
  Expect(count({"x", "y", "z"}, State::kThought) == 3,
         "unclosed reasoning counts to the end");
  Expect(count({"<a>", "\n", "x", "</a>"}, State::kThought) == 1,
         "a repeated opener is not reasoning");
  Expect(count({"<a>", "\n", "x", "y", "</a>", "z"}, State::kAuto) == 2,
         "a model-opened block counts without its delimiters");
  Expect(count({"<a>", "\n\n", "x", "</a>"}, State::kAuto) == 2,
         "a delimiter token merged with its neighbour still opens the block");
  Expect(count({"<a>\n", "x", "y</", "a>"}, State::kAuto) == 2,
         "a token holding text before the close counts");
  Expect(count({"x", "<a>\n", "y", "</a>"}, State::kAuto) == 0,
         "an automatic phase counts only a leading block");
  Expect(count({" \n", "<a>\n", "y", "</a>"}, State::kAuto) == 1,
         "blank text may precede the opener");
  Expect(count({"<a>"}, State::kAuto) == 0,
         "a partial opener is not reasoning");
  Expect(count({"<a>\n", "x"}, State::kAuto) == 1,
         "an unclosed model-opened block counts to the end");
  Expect(count({"<a>\n", "x", "</a>"}, State::kText) == 0,
         "text output has no reasoning");
  Expect(count({"\n", "<a>\n", "x", "</a>"}, State::kTextAfterThought) == 0,
         "text after reasoning the prompt closed has no reasoning");
  Expect(count({}, State::kThought) == 0, "no output counts nothing");

  // Pieces may carry markup the raw tokens do not spell; framing tokens may
  // have empty pieces.
  const auto in_text = [&markup](const Pieces& pieces, State initial) {
    std::string text;
    std::vector<std::size_t> ends;
    for (const auto& piece : pieces) {
      text += piece;
      ends.push_back(text.size());
    }
    return gufo::server::CountReasoningTokens(text, ends, initial, markup);
  };
  Expect(in_text({"<a>\nx", "y", "", "</a>z"}, State::kAuto) == 2,
         "emitted reasoning counts the tokens that carry it");
  Expect(in_text({"", "", "z"}, State::kAuto) == 0,
         "emitted text with no reasoning counts nothing");
  Expect(in_text({"x", "</a>", "z"}, State::kThought) == 1,
         "emitted reasoning the prompt opened counts to the close");
}

std::vector<TextRunnerToken> LabeledPrompt(TextRunnerToken label,
                                           std::size_t tokens) {
  std::vector<TextRunnerToken> prompt(tokens, 7);
  prompt.front() = label;
  return prompt;
}

// Shared session state (#715): four sessions share what two hold at full
// context. Requests past it wait in arrival order, and run as earlier ones
// end and their state is reclaimed.
void TestSharedStateWaitsInOrder() {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->shared_bytes == 32 * kPage &&
             shared->max_prompt_tokens == 16383,
         "four sessions share two full contexts of state");

  // Hold the scheduler in a small prefill while the others queue.
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  // 13 pages each: two fit beside the held request, the third waits, and a
  // small request behind it waits too: none passes the oldest waiter.
  auto a = scheduler->Submit(LabeledPrompt(10, 13000), 1, 0.0F);
  auto b = scheduler->Submit(LabeledPrompt(11, 13000), 1, 0.0F);
  auto c = scheduler->Submit(LabeledPrompt(12, 13000), 1, 0.0F);
  auto d = scheduler->Submit(LabeledPrompt(13, 100), 1, 0.0F);
  control->ReleasePrefill();
  for (auto* request : {&hold, &a, &b, &c, &d}) {
    const auto result = request->Wait();
    Expect(!result.cancelled && result.tokens.size() == 1,
           "every request runs once state frees");
  }
  const auto events = control->Events();
  const auto prefill = [&](TextRunnerToken label) {
    return EventIndex(events, EventKind::kPrefill, label);
  };
  const auto advance = [&](TextRunnerToken label) {
    return EventIndex(events, EventKind::kAdvance, label);
  };
  Expect(prefill(12) > std::min(advance(10), advance(11)),
         "the third long prompt waits until an earlier one ends");
  // Admitted together, the short one then prefills first.
  Expect(prefill(13) > std::min(advance(10), advance(11)),
         "a short prompt does not pass the waiting long one");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->waits >= 2 && after->preemptions == 0,
         "waits are counted");
  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "sessions return their charges and the cap ends with the pool");
}

// Reproduces #1673: with sessions_share_state active and RAM cache off, a
// conversation whose live frontier already exceeds half of the shared cap
// admits its next turn without deadlocking in state_wait, and an uncached
// request on the same prefix reclaims the unused frontier.
void TestSharedStateContinuesOverHalfCapFrontier() {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 1;
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 3, /*ram_cache_bytes=*/0);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->shared_bytes == 16 * kPage,
         "three sessions share one 16-page full context");

  auto prompt1 = LabeledPrompt(40, 10000);
  const auto r1 = scheduler->Submit(prompt1, 1, 0.0F).Wait();
  Expect(!r1.cancelled && r1.tokens.size() == 1,
         "turn 1 completes at 10,001 tokens (>50% of 16-page cap)");

  auto prompt2 = prompt1;
  prompt2.push_back(r1.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt2.push_back(500 + i);
  const auto r2 = scheduler->Submit(prompt2, 1, 0.0F).Wait();
  Expect(!r2.cancelled && r2.tokens.size() == 1 &&
             r2.cached_prompt_tokens == prompt1.size() + 1,
         "turn 2 continues turn 1's live frontier without deadlocking");
  const auto mid = scheduler->SharedStateSnapshot();
  Expect(mid && mid->waits == 0,
         "continuing an over-half-cap idle frontier needs zero state_waits");

  // Two concurrent continuations behind a held request: the first takes the
  // frontier once the holder finishes, and the second waits then runs cleanly.
  control->block_prefill_label = 41;
  auto hold = scheduler->Submit(LabeledPrompt(41, 6000), 1, 0.0F);
  control->WaitForPrefill(41);
  auto prompt3 = prompt2;
  prompt3.push_back(r2.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt3.push_back(800 + i);
  auto w1 = scheduler->Submit(prompt3, 1, 0.0F);
  auto w2 = scheduler->Submit(prompt3, 1, 0.0F);
  control->ReleasePrefill();
  const auto rh = hold.Wait();
  const auto rw1 = w1.Wait();
  const auto rw2 = w2.Wait();
  Expect(!rh.cancelled && !rw1.cancelled && !rw2.cancelled &&
             rw1.tokens.size() == 1 && rw2.tokens.size() == 1,
         "queued over-half-cap continuations drain without deadlock");

  // With cache_prompt=false on the same long prompt, ReclaimState drops the
  // unused live frontier instead of protecting it forever.
  TextGenerationScheduler::RequestMetadata uncached{};
  uncached.cache_prompt = false;
  const auto r3 =
      scheduler->Submit(prompt3, 1, 0.0F, {}, false, uncached).Wait();
  Expect(!r3.cancelled && r3.tokens.size() == 1 && r3.cached_prompt_tokens == 0,
         "cache_prompt=false reclaims an over-half-cap frontier");

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "ledger returns to zero after over-half-cap continuation test");
}

// An adapted conversation reserves its next turn against its own selection's
// frontier. Over half of the shared cap, the second turn continues that live
// frontier in place, without reclaiming it and restoring its snapshot.
void TestAdaptedTurnContinuesItsLiveFrontier() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 1;
  control->snapshots = true;
  auto runner = std::make_shared<AdapterRunner>(control);
  gufo::server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  auto scheduler = std::make_unique<TextGenerationScheduler>(
      std::make_shared<TextRunnerPool>(runner, 3));
  TextRequestMetadata metadata{};
  metadata.lora = registry.Admit({});

  auto prompt = LabeledPrompt(40, 10000);
  const auto first =
      scheduler->Submit(prompt, 1, 0.0F, {}, false, metadata).Wait();
  Expect(!first.cancelled && first.tokens.size() == 1,
         "adapted turn 1 completes at 10,001 tokens (>50% of 16-page cap)");
  const auto frontier = prompt.size() + 1;
  prompt.push_back(first.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt.push_back(500 + i);
  const auto second =
      scheduler->Submit(prompt, 1, 0.0F, {}, false, metadata).Wait();
  Expect(!second.cancelled && second.tokens.size() == 1 &&
             second.cached_prompt_tokens == frontier &&
             second.cache_restore_bytes == 0,
         "adapted turn 2 continues its live frontier (cached " +
             std::to_string(second.cached_prompt_tokens) + ", restored " +
             std::to_string(second.cache_restore_bytes) + " bytes)");

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "ledger returns to zero after the adapted continuation test");
}

// 1,000-step randomized property check across 4 sessions sharing 1.5x full
// context (24 pages over 16,384-token sessions): mixes over-half-cap multi-turn
// continuations, branches, cold prompts, cache_prompt=false requests, and
// cancellations, asserting ledger conservation and zero deadlocks.
void TestSharedStateRandomizedProperty() {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;
  control->shared_fixed_bytes = 8 * kPage;
  control->shared_full_sessions = 2;  // 2 * (16 + 8) - 4 * 8 = 16 pages cap
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 4, /*ram_cache_bytes=*/0);
  const auto shared = scheduler->SharedStateSnapshot();
  const std::size_t cap = gufo::mem::StateLedger::Process().PromiseCap();
  Expect(shared && cap == 16 * kPage, "property test cap is 16 pages");

  std::mt19937 rng(1673U);
  std::vector<std::vector<TextRunnerToken>> histories;
  struct InFlight {
    TextGenerationScheduler::Request handle;
    std::vector<TextRunnerToken> prompt;
    bool cancelled{false};
  };
  std::vector<InFlight> inflight;

  const auto drain_some = [&](std::size_t keep_max) {
    while (inflight.size() > keep_max) {
      Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
             "charged bytes never exceed PromiseCap during drain");
      auto item = std::move(inflight.front());
      inflight.erase(inflight.begin());
      const auto res = item.handle.Wait();
      Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
             "charged bytes never exceed PromiseCap after Wait");
      if (!res.cancelled && !res.tokens.empty()) {
        auto next = std::move(item.prompt);
        next.insert(next.end(), res.tokens.begin(), res.tokens.end());
        if (next.size() + 512 < 15500) {
          if (histories.size() < 6)
            histories.push_back(std::move(next));
          else
            histories[rng() % histories.size()] = std::move(next);
        }
      }
    }
  };

  for (int step = 0; step < 1000; ++step) {
    Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
           "charged bytes stay within PromiseCap before step");
    const std::uint32_t mode = rng() % 10;
    std::vector<TextRunnerToken> prompt;
    TextGenerationScheduler::RequestMetadata meta{};
    if (!histories.empty() && mode < 6) {
      // Continue or branch an existing history (often >50% of the 16-page cap).
      prompt = histories[rng() % histories.size()];
      if (mode == 5 && prompt.size() > 2048)
        prompt.resize(prompt.size() - 500);
      const std::size_t extra = 64 + (rng() % 400);
      for (std::size_t i = 0; i < extra && prompt.size() < 15800; ++i)
        prompt.push_back(static_cast<TextRunnerToken>(2000 + step * 3 + i));
      if (mode == 4)
        meta.cache_prompt = false;
    } else {
      // Fresh cold prompt, half of them >50% of the 16-page cap (9..12 pages).
      const std::size_t len =
          (mode >= 8) ? (9200 + (rng() % 3000)) : (512 + (rng() % 4000));
      prompt =
          LabeledPrompt(static_cast<TextRunnerToken>(100 + (step % 500)), len);
      if (mode == 7)
        meta.cache_prompt = false;
    }
    const std::size_t max_new = 1 + (rng() % 4);
    auto handle = scheduler->Submit(prompt, max_new, 0.0F, {}, false, meta);
    bool cancel_now = (rng() % 7 == 0);
    if (cancel_now)
      handle.Cancel();
    inflight.push_back({std::move(handle), std::move(prompt), cancel_now});
    if ((rng() % 5 == 0) && !inflight.empty())
      inflight[rng() % inflight.size()].handle.Cancel();
    drain_some(3 + (rng() % 4));
  }
  drain_some(0);

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "1,000-step property test leaves zero charged bytes");
}

// Two nine-page claims fit in 28 pages, but only one can grow to 16.
// A one-page arrival fits the spare memory while the other decoder is
// paused. It still needs to wait for a free session.
void TestPausedDecoderRetainsSession() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 28 * 1024;
  control->shared_full_sessions = 1;
  control->block_prefill_label = 40;
  auto scheduler = MakeScheduler(control, 2);
  auto first = scheduler->Submit(LabeledPrompt(40, 1000), 15000, 0.0F);
  control->WaitForPrefill(40);
  auto second = scheduler->Submit(LabeledPrompt(41, 1000), 15000, 0.0F);
  auto small = scheduler->Submit(LabeledPrompt(42, 8), 8, 0.0F);
  control->ReleasePrefill();

  Expect(small.Wait().tokens.size() == 8,
         "the queued request runs once a session is free");
  for (auto* request : {&first, &second})
    Expect(request->Wait().tokens.size() == 15000,
           "both decoders finish despite pressure");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses > 0 && after->preemptions == 0,
         "the paused decoder resumes without preemption");
}

// Two requests that each decode to the end of the context need more than
// the shared state: one pauses until the other cannot grow either, then the
// most recently admitted is stopped with memory_pressure and the older one
// finishes.
void TestSharedStatePausesThenPreempts() {
  constexpr auto kPreemptions = "gufo_request_preemptions_total";
  const auto before = gufo::server::testing::Unsigned(kPreemptions);
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 32768;  // 32 pages at full context
  control->shared_fixed_bytes = 8 * kPage;
  control->shared_full_sessions = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto shared = scheduler->SharedStateSnapshot();
  // Two sessions of 40 pages, less four sessions' fixed 8.
  Expect(shared && shared->shared_bytes == 48 * kPage,
         "fixed state of every session comes out of the shared state");
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  auto older = scheduler->Submit(LabeledPrompt(20, 1000), 0, 0.0F);
  auto younger = scheduler->Submit(LabeledPrompt(21, 1000), 0, 0.0F);
  control->ReleasePrefill();
  (void)hold.Wait();
  const auto first = older.Wait();
  Expect(!first.cancelled && first.tokens.size() == 32768 - 1000,
         "the older request decodes to the end of the context");
  bool preempted = false;
  try {
    (void)younger.Wait();
  } catch (const TextGenerationError& error) {
    preempted = error.code() == TextGenerationErrorCode::kMemoryPressure &&
                error.http_status() == 503 && error.retryable();
  }
  Expect(preempted, "the younger request stops retryably with memory_pressure");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses >= 2 && after->preemptions == 1,
         "both requests paused before one was stopped");
  Expect(gufo::server::testing::Unsigned(kPreemptions) - before == 1,
         "only the stopped request increments the process preemption counter");
  scheduler.reset();
  Expect(gufo::server::testing::Unsigned(kPreemptions) - before == 1,
         "stopping the scheduler preserves the process preemption counter");
}

void TestPromptStateAdmissionBudget() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 64;
  auto scheduler = MakeScheduler(control, 1);

  auto initial = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(initial && initial->budget_bytes == 64 && initial->used_bytes == 0 &&
             initial->available_bytes == 64,
         "the prompt-state budget is published before any request");

  // Hold one prefill so the admitted request keeps its charge visible.
  control->block_prefill_label = 5;
  auto first = scheduler->Submit({5, 6, 7}, 1, 0.0F);
  control->WaitForPrefill(5);
  auto in_flight = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(in_flight && in_flight->used_bytes == 3 * 16 &&
             in_flight->available_bytes == 64 - 3 * 16,
         "admitted prompt state is charged while prefill runs");

  // Two more tokens need 32 bytes but only 16 remain.
  bool refused = false;
  try {
    (void)scheduler->Submit({8, 9}, 1, 0.0F);
  } catch (const TextGenerationError& error) {
    refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
              error.http_status() == 503 && error.required_bytes() == 32 &&
              error.remaining_bytes() == 16;
  }
  Expect(refused, "an unaffordable prompt is refused with stable byte details");

  control->ReleasePrefill();
  (void)first.Wait();
  auto released = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(
      released && released->used_bytes == 0 && released->available_bytes == 64,
      "a terminal request returns its prompt-state charge");

  // The same prompt is admitted once the earlier charge is back.
  const auto second = scheduler->Submit({8, 9}, 1, 0.0F).Wait();
  Expect(!second.cancelled, "a prompt that fits after release completes");
}

void TestPromptAdmissionTracksLiveHeadroom() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 128;
  std::size_t headroom = 128;
  std::function<void()> during_sample;
  control->prompt_admission_available_bytes = [&] {
    const auto sampled = headroom;
    if (during_sample)
      during_sample();
    return sampled;
  };
  auto scheduler = MakeScheduler(control, 1);
  const auto expect_refusal = [&](std::size_t remaining) {
    bool refused = false;
    try {
      (void)scheduler->Submit({8, 9}, 1, 0.0F);
    } catch (const TextGenerationError& error) {
      refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
                error.required_bytes() == 32 &&
                error.remaining_bytes() == remaining;
    }
    Expect(refused, "live headroom bounds admission with stable byte details");
  };

  // Cache/session allocations after the initial claim must reduce headroom.
  headroom = 16;
  expect_refusal(16);
  Expect(scheduler->PromptAdmissionBudgetSnapshot()->used_bytes == 0,
         "a live-memory refusal does not reserve bytes");
  headroom = 128;
  control->block_advance_label = 5;
  auto first = scheduler->Submit({5, 6, 7}, 1, 0.0F);
  control->WaitForAdvance(5);
  headroom = 64;
  expect_refusal(16);  // 64 live bytes minus 48 outstanding bytes.

  // Terminal release during a sample must not make already committed pages
  // available again. The host sample can precede those final writes.
  during_sample = [&] {
    control->ReleaseAdvance();
    (void)first.Wait();
    headroom = 16;
  };
  expect_refusal(16);
  during_sample = {};
  Expect(scheduler->PromptAdmissionBudgetSnapshot()->available_bytes == 16,
         "retained session pages remain reflected after terminal release");
  expect_refusal(16);

  headroom = 128;
  Expect(!scheduler->Submit({8, 9}, 1, 0.0F).Wait().cancelled,
         "new headroom permits readmission");
}

void TestPromptAdmissionRollsBackFailedEnqueue() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 32;
  bool fail_enqueue = true;
  control->prompt_admission_available_bytes = [&] {
    fail_prompt_enqueue_allocation = std::exchange(fail_enqueue, false);
    return 32;
  };
  auto scheduler = MakeScheduler(control, 1);
  bool failed = false;
  try {
    (void)scheduler->Submit({8, 9}, 1, 0.0F);
  } catch (const std::bad_alloc&) {
    failed = true;
  }
  Expect(failed && !fail_prompt_enqueue_allocation,
         "the allocation after reservation fails deterministically");
  const auto budget = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(budget && budget->used_bytes == 0 && budget->available_bytes == 32,
         "failed new-client creation rolls back its prompt reservation");
  Expect(!scheduler->Submit({8, 9}, 1, 0.0F).Wait().cancelled,
         "a failed enqueue does not poison the remaining prompt budget");
}

int main() {
  TestLoraHttp();
  TestAdapterCapacityFinalization();
  TestSharedBenchWithAndWithoutAdapters();
  TestOrdinaryAdapterRound();
  TestOrdinaryAdapterTurnsOnRunner();
  TestSteeringSharesLoraSelection();
  TestRequestWithoutSnapshotClearsSelection();
  TestDeferredChatKeepsItsSelection();
  TestLoraRankBound();
  TestStockSchedulerWithIdleRegistration();
  TestSharedPrefixWaitKeepsSelectionsApart();
  TestIncompatibleFormationDoesNotDelayDecoder();
  TestAdapterYieldRound();
  TestGroupedBatchFormsAroundNextPrefill();
  TestIncompatibleSingletonsKeepSpeculation();
#if defined(ENGINE_ENABLE_HIP)
  TestBackendPreservesModelSamplingPreset();
  TestBackendRejectsInvalidSamplingDefaults();
#endif
  TestRetryDuringCancelledStreamAlignsToItsFrontier();
  TestPromptContextAllowsFrontierAlignment();
  TestAdapterSelectionKeepsFrontierAlignment();
  TestTokenLogprobs();
  TestReasoningTokenCount();
  TestPublicationWaitUsesRecentSubstantialPrefill();
  // Log assertions in this binary match the plain "[LEVEL] [component]" text
  // captured from a redirected sink; a TTY stderr would tint the level tag.
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestProgressLoggingIsOptInAndBounded();
  TestStructuredOutputIsPreparedBeforeServing();
  TestAdmissionLoggingIsDebugTierOnly();
  TestPromptProgressPrecedesStreamedTokens();
  TestStreamStartPrecedesPrefill();
  TestPromptProgressCancellation();
  TestIgnoreEosIsRequestScoped();
  TestEmptyTokenIsPublished();
  TestStopSequenceChunkBoundaries();
  TestStopSequencesPreserveExecutedState();
  TestStopPrefixFlushAndBatchIsolation();
  TestCancellationWithBufferedStopPrefix();
  for (const bool speculative : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 256;
      control->multi_token_decode = speculative;
      control->preview_first_token = preview;
      auto scheduler = MakeScheduler(control, 2);
      const auto run = [&](std::size_t limit, std::size_t expected) {
        auto first = scheduler->Submit({1, 10}, limit, 0.0F);
        auto second = scheduler->Submit({2, 20, 30}, limit, 0.0F);
        const auto a = first.Wait();
        const auto b = second.Wait();
        Expect(a.tokens.size() == expected,
               "default/explicit limit respects remaining context");
        Expect(b.tokens.size() == (limit == 0 || limit > 253 ? 253 : limit),
               "concurrent requests have independent context budgets");
        Expect(a.finish_reason ==
                   gufo::server::TextGenerationBackend::FinishReason::kLength,
               "exhausted context is reported as length");
      };
      run(0, 254);
      run(1000, 254);
      for (std::size_t limit = 1; limit <= 8; ++limit)
        run(limit, limit);
      control->stop_after = 150;
      const auto stopped = scheduler->Submit({3}, 0, 0.0F).Wait();
      Expect(stopped.tokens.size() == 150 &&
                 stopped.finish_reason ==
                     gufo::server::TextGenerationBackend::FinishReason::kStop,
             "unlimited default passes 128 tokens and still respects EOS");
      for (const std::size_t size : {256, 257}) {
        bool rejected = false;
        try {
          (void)scheduler->Submit(std::vector<TextRunnerToken>(size, 1), 0,
                                  0.0F);
        } catch (const gufo::core::PromptTooLong& error) {
          rejected = true;
          Expect(error.tokens() == size && error.maximum() == 255,
                 "the rejection reports the prompt and accepted sizes");
        }
        Expect(rejected, "full context is rejected before generation");
      }
    }
  }
  TestCapturedDecoderResumesBeforeMorePrefill();
  TestCapturedPrefillResumesBeforeRepeatedPeerPrefill();
  TestCapturesAtCapacityAllowQueuedProgress();
  TestShutdownCancelsRunnerAcquisition();
  TestSnapshotDoesNotBlockOtherRequests();
  TestDeferredAdvanceResumesMultiTokenDecode();
  TestFirstTokenPrecedesSnapshotAndPreservesBudget();
  TestIdlePrefillUsesBulkWorkUnit();
  TestConcurrentSharedPrefixesPrefillOnce();
  TestQueuedPromptsShareOnePrefillPass();
  TestNarrowShareKeepsItsOwnPass();
  TestRefusedSharedPrefillFallsBackToSerial();
  TestCancelledShareDoesNotFailItsPeers();
  TestSharedPrefillKeepsCompletePromptSnapshot();
  TestSharedPrefillCapturesStableBoundary();
  TestLeaderCancelledBeforeFollowerIsAdmitted();
  TestParkedFollowerSurvivesLeaderCancellation();
  TestSharedPrefixWaitRequiresPrefixReuse();
  TestSharedPrefixWaitSkipsReadOnlyLeader();
  TestReadOnlyRequestRetainsNothing();
  TestParkedFollowersReserveVisibleSessions();
  TestRetainedHistoryBeatsSharedPrefixWait();
  TestAwaitedCheckpointSurvivesCachePressure();
  TestRunnerCanSkipUnusedFinalAdvance();
  TestRetainedCappedReplyExecutesFinalToken();
  TestRunnerCanReuseExactIncrementalText();
  TestHeldTextEndsTheReply();
  TestGenerationTraceRecordsPromptAndOutput();
  TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse();
  TestConstrainedMultiTokenDecodeRoutesGreedyConstrainedRequests();
  TestPreviewedTokensJoinPlainBatch();
  TestPreviewedStopsJoinPlainBatch();
  TestRequestTotalsDoNotNeedAConsumer();
  TestMultiTokenRunnerCanSwitchToBatchedExecution();
  TestModelOwnedBatchMetrics();
  TestSessionMetrics();
  TestSessionSecondsLiveAndOnFailure();
  TestRequestLatencyMetrics();
  TestRequestDistributionMetrics();
  TestBatchFailureIsolation();
  TestBatchCompletionFailureIsolation();
  TestBatchDeviceLossFailsSuccessfulPeers();
  TestMultiResidentPrefillUsesBoundedWorkUnits();
  TestArrivalDoesNotWaitForAnotherLongChunk();
  TestEqualLongPrefillsGoInArrivalOrder();
  TestLongPrefillAgesPastShorterArrivals();
  TestShortArrivalBehindWaitingPrefill();
  for (const bool multi_token : {false, true}) {
    for (const bool batched : {false, true}) {
      if (batched && !multi_token)
        continue;
      TestDecodeActivePrefillIsBounded(multi_token, batched);
      TestPrefillYieldsToEveryDueDecoder(multi_token, batched);
    }
  }
  TestNonIncrementalRunnerFallsBackSafely();
  TestRunnerWithoutProfileIsRejected();
  TestLayeredPrefillDecodesBetweenGroups();
  TestOnePassPromptPrefillsBeforeLongerPeer();
  TestLayeredPrefillTimeExcludesYieldRounds();
  TestLayeredPrefillAloneRunsUnsplit();
  TestDecoderFinishesInsideYield();
  TestLayeredPrefillBatchesDecodersPerRound(1);
  TestLayeredPrefillBatchesDecodersPerRound(2);
  TestWholePromptRunnerIgnoresLayerGroups();
  TestPromptCancelledInsideYield();
  TestFinishedCaptureRejoinsYields();
  TestPendingLimitsRejectBeforeStateAdmission();
  TestZeroPendingLimitsAdmitOnlyFreeSessions();
  TestMaximumPendingLimitsAdmitWithAFreeSession();
  TestSharedStateWaitsInOrder();
  TestSharedStateContinuesOverHalfCapFrontier();
  TestAdaptedTurnContinuesItsLiveFrontier();
  TestSharedStateRandomizedProperty();
  TestPausedDecoderRetainsSession();
  TestSharedStatePausesThenPreempts();
  TestRestoreCopiesRunBesideDecoders();
  TestPromptStateAdmissionBudget();
  TestPromptAdmissionTracksLiveHeadroom();
  TestPromptAdmissionRollsBackFailedEnqueue();
  TestPendingClientsAreRoundRobinAndIndividuallyBounded();
  {
    TextSchedulerPolicy policy;
    policy.request_timeout = std::chrono::milliseconds::max();
    auto scheduler =
        MakeScheduler(std::make_shared<FakeControl>(), 1, 0, policy);
    (void)scheduler->Submit({1}, 1, 0.0F).Wait();
  }
  TestExpiredQueuedRequestNeverConsumesState();
  TestSlowConsumerOutputIsBoundedAndReclaimed();
  TestCompletedAbandonedStreamReleasesOutputBudget();
  TestCompletedStreamOutlivesScheduler();
  TestGeneratedOutputLimitAppliesWithoutStreaming();
  TestMidGenerationAdmissionAndIsolatedTrajectories();
  TestMidGenerationRequestJoinsNextDecodeBatch();
  TestFifoReplacementAdmissionWithOneSlot();
  TestQueuedAndPrefillCancellation();
  TestServerMetricsAreLive();
  TestMetricsDuringCacheAdmission();
  TestSessionStatesFollowAdmittedRequests();
  TestDecodeCancellationAndStateReclamation();
  TestFourResidentRequestsMakeProgress();
  TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement();
  TestDeviceLossIsStickyAndReported();
  TestIdleDeviceProbe();
  TestIdleNotifiesRunnerWhileIdle();
  TestHostShortfallRefusesAdmission();
  TestStallMonitor();
  Expect(
      gufo::server::testing::RequestsProcessing() == 0 &&
          gufo::server::testing::RequestsDeferred() == 0,
      "all success, failure, cancellation and shutdown paths balance gauges");
  std::cout << "All text generation scheduler tests passed\n";
  return 0;
}
