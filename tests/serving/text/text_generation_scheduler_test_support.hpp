#pragma once

// Fakes and helpers shared by the text_generation_scheduler_test sources.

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
#include "src/serving/text/decode_round.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/stop_sequences.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"
#include "tests/support/http_server.hpp"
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
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;
using gufo::server::TextSchedulerPolicy;

constexpr auto kTestTimeout = std::chrono::seconds{5};

inline void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

enum class EventKind : std::uint8_t {
  kPrefill,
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
  /// UnsupportedReason refuses a response_format, a reasoning budget, min_p
  /// and penalties.
  bool refuses_controls{false};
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
  std::function<void(const TextRunnerState::CancellationCheck&)>
      poll_during_prefill;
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
  /// When set alongside `shared_full_sessions`, overrides the fake runner's
  /// `state_capacity_bytes` instead of `*shared_full_sessions * session`.
  std::optional<std::size_t> shared_capacity_bytes;
  std::size_t shared_fixed_bytes{0};
  /// Lets sessions park: each keeps `parked_rows`, which Save() copies out
  /// and overwrites, and Load() must bring back.
  bool shared_state_parks{false};
  std::size_t parked_rows{1};
  /// Checkpoint backing of the fake cache, and the size of its blocks.
  std::size_t cache_backing_bytes{std::size_t{1} << 24};
  std::size_t cache_block_bytes{1024};
  std::atomic<std::size_t> rows_saved{0};
  std::atomic<std::size_t> rows_restored{0};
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

inline std::shared_ptr<gufo::mem::StateAccount> FakeControl::AccountFor(
    const void* slot) {
  if (!shared_full_sessions)
    return nullptr;
  const std::lock_guard lock(accounts_mutex);
  auto& account = accounts[slot];
  if (!account) {
    account = std::make_shared<gufo::mem::StateAccount>();
    const gufo::mem::RegionShape shape{.row_bytes = kFakeStateRowBytes,
                                       .rows = max_context};
    gufo::mem::RegionCopy copy;
    if (shared_state_parks) {
      auto row = std::make_shared<std::vector<std::byte>>(
          parked_rows * kFakeStateRowBytes,
          static_cast<std::byte>(accounts.size()));
      copy = {
          .backed_rows = [backed = parked_rows] { return backed; },
          .back = [backed = parked_rows](
                      std::size_t rows) { return rows == backed; },
          .start =
              [this, row, kept = *row](std::size_t offset,
                                       std::span<std::byte> host, bool save) {
                const auto bytes = std::span(*row).subspan(offset);
                if (save) {
                  std::ranges::copy(bytes.first(host.size()), host.begin());
                  std::ranges::fill(bytes.first(host.size()), std::byte{0});
                } else {
                  std::ranges::copy(host, bytes.begin());
                }
                if (offset + host.size() == row->size())
                  ++(save ? rows_saved : rows_restored);
                return save || offset + host.size() < row->size() ||
                       *row == kept;
              },
          .wait = [] { return true; }};
    }
    // Trimming unmaps what the rows no longer need, as a region does.
    account->AddRegion(
        shape, 1,
        [raw = account.get(), shape](std::size_t rows) {
          const auto keep = gufo::mem::RegionPageBytes(shape, rows);
          const auto mapped = raw->mapped_bytes();
          if (mapped > keep)
            raw->OnUnmap(mapped - keep);
        },
        std::move(copy));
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
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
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

  gufo::cache::testing::FakeAdapter& adapter;
  gufo::cache::Slot& slot;
  std::shared_ptr<gufo::mem::StateAccount> account;
  CancellationCheck cancelled;
  // Executor selection survives lease facade destruction.
  const int* installed_delta{};
  int AdapterDelta() const { return installed_delta ? *installed_delta : 0; }
};

inline FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

inline const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

class FakeRunner : public TextModelRunner {
public:
  explicit FakeRunner(std::shared_ptr<FakeControl> control)
      : control_(std::move(control)) {}

  [[nodiscard]] std::string UnsupportedReason(
      const gufo::ext::ChatRequest& request,
      const gufo::sampling::SamplingConfig& sampling) const override {
    return control_->refuses_controls &&
                   (request.response_format != nullptr ||
                    request.reasoning.budget_tokens || sampling.min_p > 0.0F ||
                    sampling.penalties_enabled())
               ? "no such control"
               : "";
  }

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
          .state_capacity_bytes = control_->shared_capacity_bytes.value_or(
              *control_->shared_full_sessions * session),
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
         .row_backing_bytes = control_->cache_block_bytes,
         .total_row_bytes = control_->cache_backing_bytes,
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
    if (control_->poll_during_prefill)
      control_->poll_during_prefill(fake.cancelled);

    // Layer groups: the host runs other sessions between them.
    for (std::size_t group = 1; group < fake.prefill_yield_groups(); ++group) {
      if (!fake.WantsPrefillYield())
        continue;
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
      return {.stop = true, .token = 77, .logprobs = probabilities};
    if (control_->eos_after && fake.decode_count >= *control_->eos_after &&
        fake.stop_at_eos())
      return {.stop = true, .token = 77};
    if (!control_->output_pieces.empty()) {
      const auto index =
          static_cast<std::size_t>(*fake.frontier - fake.label * 100);
      if (index >= control_->output_pieces.size())
        return {.stop = true, .token = 77};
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
    if (!control_->multi_token_decode && !sampler.HasConstraint())
      throw std::logic_error(
          "host sent an unconstrained request to DecodeStep");
    const std::size_t count = std::min<std::size_t>(max_tokens, 3);
    TextDecodeStep step;
    step.selections.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      auto selection = SelectNext(state, sampler);
      if (selection.stop) {
        step.stop = true;
        step.stop_token = selection.token;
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

class AdapterRunner : public FakeRunner, public gufo::ext::TextLoraCapability {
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

inline std::unique_ptr<TextGenerationScheduler> MakeScheduler(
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

inline std::size_t EventIndex(std::span<const Event> events, EventKind kind,
                              TextRunnerToken label,
                              std::size_t occurrence = 0) {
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

inline std::vector<TextRunnerToken> ExpectedTokens(TextRunnerToken label,
                                                   std::size_t count) {
  std::vector<TextRunnerToken> tokens;
  tokens.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens.push_back(label * 100 + static_cast<TextRunnerToken>(index));
  }
  return tokens;
}

inline TextRequestMetadata ClientMetadata(std::string client_id) {
  return {
      .client_id = std::move(client_id),
      .deadline = std::nullopt,
      .request_start = TextGenerationScheduler::Clock::now(),
  };
}

inline std::vector<TextRunnerToken> SharedPrompt(std::size_t shared,
                                                 TextRunnerToken tail_start,
                                                 std::size_t tail) {
  std::vector<TextRunnerToken> prompt{1};
  for (std::size_t index = 1; index < shared; ++index)
    prompt.push_back(1000 + static_cast<TextRunnerToken>(index));
  for (std::size_t index = 0; index < tail; ++index)
    prompt.push_back(tail_start + static_cast<TextRunnerToken>(index));
  return prompt;
}

inline std::shared_ptr<FakeControl> SharedPrefixControl(bool snapshots) {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 256;
  if (snapshots)
    control->snapshot_callback = [] {};
  return control;
}

// Decoder advances inside each of a request's yields.
inline std::vector<std::vector<TextRunnerToken>> AdvancesPerYield(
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

}  // namespace
