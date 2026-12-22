#include "src/serving/text/component_text_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <semaphore>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/prefix_index.hpp"
#include "src/runtime/cache/retention.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {
// Heap allocations while set (another selection's entries add none), refused
// past `allocation_limit`.
thread_local std::size_t* counted_allocations = nullptr;
thread_local std::size_t allocation_limit = SIZE_MAX;
}  // namespace
void* operator new(std::size_t bytes) {
  if (counted_allocations && ++*counted_allocations > allocation_limit)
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

using namespace gufo;
using namespace gufo::server;
using namespace gufo::cache::testing;
namespace {

// Bounds a wait for a disk write to finish. It guards a hang only: a write
// publishes after one syncfs, which waits for every dirty page on the
// filesystem, other processes' included, and can take seconds under load.
constexpr std::chrono::seconds kDiskWriteHang{120};
struct State final : TextRunnerState {
  FakeAdapter& adapter;
  cache::Slot& slot;
  // Shared session state (#715), when a test gives sessions accounts.
  std::shared_ptr<mem::StateAccount> account;
  State(FakeAdapter& adapter, cache::Slot& slot)
      : adapter(adapter), slot(slot) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
  std::shared_ptr<mem::StateAccount> state_account() const override {
    return account;
  }
};
class Runner : public TextModelRunner {
public:
  mutable FakeAdapter* adapter{};
  mutable cache::ResourceLedger* ledger{};
  mutable std::size_t captures{};
  std::function<void()> on_bind;
  // Installed as the resources' release_host when set (#932).
  std::function<std::size_t(std::size_t)> release_host;
  bool defer_idle{};
  bool check_capacity{};
  bool in_pass{};
  bool partial{};
  std::size_t alignment{1};
  /// Every prefill step's end and in-pass checkpoint, in order.
  mutable std::vector<std::size_t> pass_ends;
  mutable std::vector<std::size_t> in_pass_points;
  std::size_t private_blocks{128};
  // Nonzero: the adapter adds a ring-backed window component, and the next
  // token also depends on the window rows, so a wrong restore changes it.
  cache::Rows window_rows{}, ring_rows{};
  bool private_state{true};
  cache::Rows rows_per_chunk{4};
  std::size_t row_backing_bytes{16};
  // Wide rows (see FakeAdapter) and the fake backing's row pool.
  std::size_t row_bytes{sizeof(cache::Token)};
  cache::Rows max_rows{8192};
  std::size_t total_row_bytes{2048 * 16};
  mutable std::size_t through_calls{};
  // The adapter's prefill and restore costs (FakeAdapter::cost).
  std::optional<cache::CostEstimate> cost;
  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "component-fake",
            .state_abi = "component-fake-v1",
            .max_context = 4096,
            .capabilities = {.incremental_prefill = true,
                             .final_token_advance_required = false,
                             .prefix_reuse = true,
                             .in_pass_checkpoint = in_pass,
                             .partial_prefill_retention = partial,
                             .prefill_alignment = alignment,
                             .max_in_pass_checkpoints = 64U}};
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    // A 4 MiB budget; the ceiling also holds disk staging beyond its first
    // MiB, so a disk cache keeps 3 MiB of RAM as with one staging piece.
    return {.state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .retained_snapshot_capacity_bytes = 1ULL << 22,
            .retained_snapshot_ceiling_bytes =
                (1ULL << 22) + cache::kDefaultDiskStagingBytes - (1ULL << 20)};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{TextExecutionPlanKind::kSerial, 1},
            {TextExecutionPlanKind::kBatched, 2}};
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view) const override {
    return {1};
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  // Image prompts carry their cache identity in the context.
  void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext>) const override {}
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    auto owned =
        window_rows ? std::make_unique<FakeAdapter>(window_rows, ring_rows,
                                                    private_state)
        : row_bytes != sizeof(cache::Token)
            ? std::make_unique<FakeAdapter>(rows_per_chunk, row_bytes, max_rows)
            : std::make_unique<FakeAdapter>(rows_per_chunk);
    owned->cost = cost;
    adapter = owned.get();
    this->ledger = &ledger;
    auto resources = server::testing::MakeFakeCacheResources(
        ledger, std::move(owned),
        {.private_blocks = private_blocks,
         .row_backing_bytes = row_backing_bytes,
         .total_row_bytes = total_row_bytes,
         .defer_idle = &defer_idle,
         .captures = &captures,
         .check_capacity = check_capacity});
    if (release_host)
      resources->release_host = release_host;
    return resources;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    if (on_bind)
      on_bind();
    return std::make_unique<State>(dynamic_cast<FakeAdapter&>(adapter), slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    const auto& s = dynamic_cast<State&>(state);
    assert(s.adapter.Positions(s.slot).front().valid_rows == position);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    s.adapter.Append(s.slot, prompt.subspan(offset, count),
                     prompt.subspan(offset, count));
    pass_ends.push_back(offset + count);
    return {count, offset + count == prompt.size()};
  }
  /// Longest prefill tail an in-pass checkpoint may leave after it.
  std::size_t max_in_pass_tail{8};
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary > offset && boundary < end &&
                   end - boundary <= max_in_pass_tail
               ? std::optional<std::size_t>(1)
               : std::nullopt;
  }
  TextPrefillStep PrefillThrough(TextRunnerState& state,
                                 std::span<const TextRunnerToken> prompt,
                                 std::size_t offset, std::size_t budget,
                                 std::span<const std::size_t> boundaries,
                                 const InPassConsumer& consume) const override {
    ++through_calls;
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    auto at = offset;
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      const auto head = prompt.subspan(at, boundaries[i] - at);
      s.adapter.Append(s.slot, head, head);
      at = boundaries[i];
      consume(i);
      in_pass_points.push_back(boundaries[i]);
    }
    const auto tail = prompt.subspan(at, offset + count - at);
    s.adapter.Append(s.slot, tail, tail);
    pass_ends.push_back(offset + count);
    return {count, offset + count == prompt.size()};
  }
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    auto hash = s.adapter.RecurrentHash(s.slot);
    if (window_rows)
      for (const auto token : s.adapter.WindowTokens(s.slot))
        hash = (hash ^ token) * 0x100000001b3ULL;
    return {.token = static_cast<TextRunnerToken>(hash % 100000), .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    const auto& s = dynamic_cast<const State&>(state);
    return s.adapter.Positions(s.slot).front().valid_rows;
  }
};
thread_local bool transfer_foreground_caller{};

// Counts real serving acquisitions, without pretending that FakeStream models
// native HIP memory. The physical pool and its fences have separate fake-HIP
// regressions; this fixture exercises the production consumer bound.
struct BoundedTransfers : std::enable_shared_from_this<BoundedTransfers> {
  explicit BoundedTransfers(std::size_t capacity) : capacity(capacity) {}
  struct Owner {
    std::shared_ptr<BoundedTransfers> pool;
    ~Owner() {
      const std::lock_guard lock(pool->mutex);
      assert(pool->live);
      --pool->live;
    }
  };
  const std::size_t capacity;
  const std::thread::id main{std::this_thread::get_id()};
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t live{}, peak{}, refused{};
  std::size_t rendezvous_width{}, participants{}, entered{};
  std::map<std::thread::id, std::size_t> thread_acquisitions;
  bool hold_background{}, background_submitted{};

  struct Usage {
    std::size_t live, peak, refused;
  };
  Usage Snapshot() {
    const std::lock_guard lock(mutex);
    return {live, peak, refused};
  }

  std::unique_ptr<cache::Stream> Acquire() {
    const bool foreground =
        std::this_thread::get_id() == main || transfer_foreground_caller;
    std::shared_ptr<Owner> owner;
    {
      std::unique_lock lock(mutex);
      if (live == capacity) {
        ++refused;
        return {};
      }
      owner = std::make_shared<Owner>(shared_from_this());
      peak = std::max(peak, ++live);
      if (transfer_foreground_caller && rendezvous_width &&
          ++thread_acquisitions[std::this_thread::get_id()] ==
              rendezvous_width) {
        ++entered;
        changed.notify_all();
        assert(changed.wait_for(lock, std::chrono::seconds(5),
                                [&] { return entered == participants; }));
      }
    }
    return std::make_unique<FakeStream>(
        true, std::move(owner),
        foreground ? std::function<void()>{} : [self = shared_from_this()] {
          std::unique_lock lock(self->mutex);
          if (!self->hold_background)
            return;
          self->background_submitted = true;
          self->changed.notify_all();
          self->changed.wait(lock, [&] { return !self->hold_background; });
        });
  }
  void Rendezvous(std::size_t count, std::size_t width) {
    const std::lock_guard lock(mutex);
    participants = count;
    rendezvous_width = width;
    entered = 0;
    thread_acquisitions.clear();
  }
  void BlockBackground() {
    const std::lock_guard lock(mutex);
    hold_background = true;
    background_submitted = false;
  }
  void WaitForBackground() {
    std::unique_lock lock(mutex);
    assert(changed.wait_for(lock, kDiskWriteHang,
                            [&] { return background_submitted; }));
  }
  void ReleaseBackground() {
    const std::lock_guard lock(mutex);
    hold_background = false;
    changed.notify_all();
  }
};

class TransferRunner final : public Runner {
public:
  mutable std::size_t sessions{};
  mutable std::shared_ptr<BoundedTransfers> transfers;
  bool copy_chunks{true};
  std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram,
                                           std::size_t count) const override {
    sessions = count;
    const auto plan = hip::PlanComponentTransfers(count);
    transfers = std::make_shared<BoundedTransfers>(plan.leases);
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->stream = [pool = transfers] { return pool->Acquire(); };
    resources->transfer_batch_size = 16;
    const auto allocations = std::make_shared<std::mutex>();
    resources->allocate =
        [allocate = resources->allocate, allocations,
         copy = copy_chunks](const cache::PayloadRequest& request) {
          const std::lock_guard lock(*allocations);
          auto buffer = allocate(request);
          if (copy) {
            buffer.borrow = {};
            buffer.allocation = nullptr;
          }
          return buffer;
        };
    return resources;
  }
};

void TransferProviderCompatibility() {
  class Legacy final : public Runner {
  public:
    mutable std::size_t called{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      ++called;
      return Runner::CreateComponentCacheResources(ledger, ram);
    }
  };
  auto legacy = std::make_shared<Legacy>();
  {
    ComponentTextCache cache(legacy, 4, 1 << 22, {});
  }
  assert(legacy->called == 1);
  for (const std::size_t count : {1U, 2U, 4U, 7U}) {
    auto runner = std::make_shared<TransferRunner>();
    {
      ComponentTextCache cache(runner, count, 1 << 22, {});
      assert(runner->sessions == count);
      assert(runner->transfers->capacity ==
             hip::PlanComponentTransfers(count).leases);
      assert(runner->transfers->Snapshot().live == count);
    }
    assert(!runner->transfers->Snapshot().live &&
           !runner->transfers->Snapshot().refused);
  }
}

void ConcurrentBoundedTransfers() {
  constexpr std::size_t count = 4;
  auto runner = std::make_shared<TransferRunner>();
  {
    ComponentTextCache cache(runner, count, 1 << 22, {});
    std::array<std::vector<TextRunnerToken>, count> prompts;
    std::array<std::unique_ptr<ComponentTextCache::Lease>, count> leases;
    std::array<std::unique_ptr<ContinuationSnapshot>, count> snapshots;
    std::array<std::uint64_t, count> hashes{};
    for (std::size_t i = 0; i < count; ++i) {
      prompts[i].resize(80);
      std::iota(prompts[i].begin(), prompts[i].end(), 1000 * (i + 1));
      leases[i] = cache.Acquire(prompts[i], {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(leases[i]->state());
      runner->adapter->Append(state.slot, prompts[i], prompts[i]);
      hashes[i] = runner->adapter->RecurrentHash(state.slot);
      assert(leases[i]->TryReserveSnapshot(leases[i]->CaptureBytes(),
                                           prompts[i].size(), false,
                                           SnapshotPurpose::kContinuation, {}));
    }
    // All four typed callers hold a complete 16-transfer batch simultaneously.
    // The batch exceeds the five physical lanes but fits the derived logical
    // event capacity. A mere native-pool reduction would refuse here.
    runner->transfers->Rendezvous(count, 16);
    std::array<std::future<void>, count> calls;
    for (std::size_t i = 0; i < count; ++i)
      calls[i] = std::async(std::launch::async, [&, i] {
        transfer_foreground_caller = true;
        snapshots[i] = leases[i]->Capture();
        transfer_foreground_caller = false;
      });
    for (auto& call : calls)
      call.get();
    runner->transfers->Rendezvous(0, 0);
    assert(runner->transfers->Snapshot().peak >= count + count * 16);
    assert(!runner->transfers->Snapshot().refused);
    for (std::size_t i = 0; i < count; ++i) {
      assert(leases[i]->PublishSnapshot(prompts[i], std::move(snapshots[i]),
                                        false));
      leases[i]->Invalidate();
    }
    for (std::size_t i = 0; i < count; ++i)
      calls[i] = std::async(std::launch::async, [&, i] {
        transfer_foreground_caller = true;
        auto restored = cache.Acquire(prompts[i], {}, {}, true, 0, true);
        assert(restored->cached_tokens() == prompts[i].size());
        assert(restored->restored_snapshot_bytes() &&
               !restored->restored_from_disk());
        assert(runner->adapter->RecurrentHash(
                   dynamic_cast<State&>(restored->state()).slot) == hashes[i]);
        restored->Invalidate();
        transfer_foreground_caller = false;
      });
    for (auto& call : calls)
      call.get();
    assert(runner->transfers->Snapshot().peak <= runner->transfers->capacity);
    assert(!runner->transfers->Snapshot().refused);
  }
  assert(!runner->transfers->Snapshot().live);
}

void BoundedTransferDiskProgress() {
  const TemporaryDirectory temp("gufo-bounded-transfers-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path(),
                                        .capacity_bytes = 1 << 20};
  std::vector<TextRunnerToken> prompt(80);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t expected{};
  auto runner = std::make_shared<TransferRunner>();
  runner->copy_chunks = false;
  {
    ComponentTextCache cache(runner, 4, 1 << 22, disk);
    auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(source->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    expected = runner->adapter->RecurrentHash(state.slot);
    assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                      false, SnapshotPurpose::kContinuation,
                                      {}));
    auto snapshot = source->Capture();
    runner->transfers->BlockBackground();
    struct ReleaseBackground {
      std::shared_ptr<BoundedTransfers> transfers;
      ~ReleaseBackground() { transfers->ReleaseBackground(); }
    } release{runner->transfers};
    assert(source->PublishSnapshot(prompt, std::move(snapshot), false));
    assert(source->Metrics().disk_queued_bytes);
    (void)source->Commit({}, {}, prompt);
    // Either the idle worker or the durable writer has submitted a real fake
    // copy and is waiting for its controlled completion before foreground
    // activity starts. It keeps its source and lease throughout the overlap.
    runner->transfers->WaitForBackground();
    const std::vector<TextRunnerToken> other(80, 999);
    auto foreground = cache.Acquire(other, {}, {}, true, 0, true);
    auto& target = dynamic_cast<State&>(foreground->state());
    runner->adapter->Append(target.slot, other, other);
    assert(foreground->TryReserveSnapshot(foreground->CaptureBytes(),
                                          other.size(), false,
                                          SnapshotPurpose::kContinuation, {}));
    assert(foreground->PublishSnapshot(other, foreground->Capture(), false));
    assert(runner->transfers->Snapshot().live >= 5 &&
           !runner->transfers->Snapshot().refused);
    runner->transfers->ReleaseBackground();
    foreground->Invalidate();
  }  // Drains idle preservation and durable publication before restart.
  assert(!runner->transfers->Snapshot().live &&
         !runner->transfers->Snapshot().refused);
  {
    auto restored_runner = std::make_shared<TransferRunner>();
    restored_runner->copy_chunks = false;
    ComponentTextCache cache(restored_runner, 1, 1 << 22, disk);
    auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(restored->restored_from_disk() &&
           restored->cached_tokens() == prompt.size());
    assert(restored_runner->adapter->RecurrentHash(
               dynamic_cast<State&>(restored->state()).slot) == expected);
    (void)restored->Commit({}, {}, prompt);
    // A one-slot cache must reassign the restored slot for unrelated work.
    // Its subsequent restore validates retained data rather than metadata only.
    const std::vector<TextRunnerToken> cold(20, 333);
    auto replacement = cache.Acquire(cold, {}, {}, false, 0, true);
    assert(!replacement->cache_hit());
    restored_runner->adapter->Append(
        dynamic_cast<State&>(replacement->state()).slot, cold, cold);
    replacement->Invalidate();
    auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(retry->cached_tokens() == prompt.size());
    assert(restored_runner->adapter->RecurrentHash(
               dynamic_cast<State&>(retry->state()).slot) == expected);
    retry->Invalidate();
    assert(!restored_runner->transfers->Snapshot().refused);
  }
}
void BudgetUsesAllocatedSlotsInsteadOfLazyStateClaim() {
  class BudgetRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.state_capacity_bytes = 4ULL << 30;
      // Capacity includes image storage allocated only when requested. It is
      // much larger than remaining memory, but these text slots fit.
      claim.per_request_state_bytes = 1ULL << 30;
      claim.temporary_scratch_bytes = 0;
      claim.retained_snapshot_capacity_bytes = adapter ? 1 << 20 : 2 << 20;
      claim.retained_snapshot_ceiling_bytes = adapter ? 2 << 20 : 4 << 20;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this, &ledger](std::size_t budget) {
        assert(ledger.Limits().ram_bytes == budget);
        committed = budget;
      };
      return resources;
    }
  };
  for (const auto requested : {0ULL, 3ULL << 20}) {
    auto runner = std::make_shared<BudgetRunner>();
    TextRunnerPool pool(runner, 2, {}, {.capacity_bytes = requested});
    assert(runner->committed == (requested ? 2ULL << 20 : 1ULL << 20));
    std::vector<TextRunnerToken> prompt{10, 11, 12, 13};
    auto request = pool.Acquire(prompt);
    while (!request.prefill_complete())
      (void)request.Prefill(8);
    assert(request.SelectNext().token != 0);
  }
}
void Prefill(TextRunnerPool::Request& request) {
  while (!request.prefill_complete())
    (void)request.Prefill(8);
}
TextRunnerToken Generate(TextRunnerPool::Request& request) {
  const auto token = request.SelectNext().token;
  request.Advance();
  return token;
}
void InPassCapturePreservesBoundaryAndLiveTail() {
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto cold_runner = std::make_shared<Runner>();
  TextRunnerPool cold_pool(cold_runner, 1);
  auto cold =
      cold_pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
  Prefill(cold);
  const auto expected = Generate(cold);
  cold.Invalidate();
  for (const bool fail : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->in_pass = true;
    TextRunnerPool pool(runner, 2);
    auto seed =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
    if (fail)
      runner->adapter->FailNextTransfer();
    const auto step = seed.Prefill(64);
    assert(step.consumed_tokens == 40 && step.decode_ready);
    assert(runner->through_calls == 1);
    assert(Generate(seed) == expected);
    if (fail) {
      seed.Invalidate();
      continue;
    }
    (void)seed.Commit();
    auto branch = prompt;
    branch.back() = 999;
    auto restored =
        pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 35);
    assert(restored.cached_prompt_tokens() == 35);
    Prefill(restored);
    const auto resumed = Generate(restored);
    restored.Invalidate();
    auto independent =
        cold_pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(independent);
    assert(Generate(independent) == resumed);
    independent.Invalidate();
  }
}
// A runner whose prefill continues a prompt exactly only from multiples of
// four (Flash-Next's sparse tiles) ends every step but the last there and
// rounds its stable and intermediate checkpoints down. A restore then starts
// on that boundary and re-prefills the rest. The complete prompt is kept
// exact for an unchanged retry, but a longer prompt never continues it.
void AlignedPrefillKeepsAlignedBoundaries() {
  std::vector<TextRunnerToken> prompt(41);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto aligned = [](const std::vector<std::size_t>& positions,
                          std::size_t last) {
    return std::ranges::all_of(positions, [&](std::size_t position) {
      return position % 4 == 0 || position == last;
    });
  };
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 2);
  // The stable boundary 35 starts the final user turn.
  auto seed =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
  while (!seed.prefill_complete())
    (void)seed.Prefill(10);
  assert((runner->pass_ends == std::vector<std::size_t>{8, 16, 24, 32, 41}));
  assert(runner->in_pass_points.empty());
  const auto expected = Generate(seed);
  (void)seed.Commit();
  for (const auto [edit, cached] :
       {std::pair{40U, 32U}, std::pair{36U, 32U}, std::pair{33U, 32U}}) {
    auto branch = prompt;
    branch[edit] = 999;
    runner->pass_ends.clear();
    runner->in_pass_points.clear();
    auto restored =
        pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 35);
    assert(restored.cached_prompt_tokens() == cached);
    while (!restored.prefill_complete())
      (void)restored.Prefill(3);
    assert(aligned(runner->pass_ends, branch.size()));
    assert(aligned(runner->in_pass_points, branch.size()));
    (void)Generate(restored);
    restored.Invalidate();
  }
  // A longer prompt restores the aligned boundary, not the complete prompt.
  auto longer = prompt;
  longer.insert(longer.end(), {7, 8, 9});
  runner->pass_ends.clear();
  auto extended =
      pool.Acquire(longer, sampling::SamplingConfig{}, {}, {}, true, 35);
  assert(extended.cached_prompt_tokens() == 32);
  while (!extended.prefill_complete())
    (void)extended.Prefill(3);
  assert(aligned(runner->pass_ends, longer.size()));
  (void)Generate(extended);
  extended.Invalidate();
  // An unchanged retry restores the complete prompt without prefill.
  auto retry =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.prefill_complete());
  assert(Generate(retry) == expected);
  retry.Invalidate();
}
// A request that stops at an unaligned prompt end before advancing a token
// (one-token completions) drops its live frontier there, but still publishes
// the complete prompt, which an unchanged retry restores without prefill.
void UnalignedPromptEndPublishesBeforeDroppingTheFrontier() {
  std::vector<TextRunnerToken> prompt(41);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 2);
  auto seed =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
  Prefill(seed);
  (void)seed.Commit();
  auto retry =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.prefill_complete());
  (void)Generate(retry);
  retry.Invalidate();
}
// Raw completions have no separate stable chat boundary. Keep an aligned
// near-end fallback as well as the exact prompt retry across slot reuse.
void UnalignedRawPromptKeepsAnAlignedContinuation() {
  std::vector<TextRunnerToken> prompt(41);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 1);
  auto seed = pool.Acquire(prompt, sampling::SamplingConfig{});
  (void)seed.Prefill(64);
  assert((runner->pass_ends == std::vector<std::size_t>{41}));
  assert((runner->in_pass_points == std::vector<std::size_t>{40}));
  const auto expected = Generate(seed);
  (void)seed.Commit();
  auto unrelated =
      pool.Acquire({999, 998, 997, 996}, sampling::SamplingConfig{});
  Prefill(unrelated);
  (void)Generate(unrelated);
  (void)unrelated.Commit();
  auto retry = pool.Acquire(prompt, sampling::SamplingConfig{});
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.prefill_complete());
  assert(Generate(retry) == expected);
  retry.Invalidate();
  auto longer = prompt;
  longer.insert(longer.end(), {7, 8, 9});
  auto extended = pool.Acquire(longer, sampling::SamplingConfig{});
  assert(extended.cached_prompt_tokens() == 40);
  Prefill(extended);
  (void)Generate(extended);
  extended.Invalidate();
}
void DisabledCacheDoesNotPrepareARawPromptCheckpoint() {
  class NoCheckpointRunner final : public Runner {
  public:
    std::optional<std::size_t> PrefillCheckpointBytes(
        const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
        std::size_t, std::size_t) const override {
      throw std::logic_error("disabled cache must not prepare a checkpoint");
    }
  };
  auto runner = std::make_shared<NoCheckpointRunner>();
  runner->alignment = 4;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 1, std::nullopt, {.enabled = false});
  std::vector<TextRunnerToken> prompt(41);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto request = pool.Acquire(prompt, sampling::SamplingConfig{});
  (void)request.Prefill(64);
  assert(request.prefill_complete());
  assert((runner->pass_ends == std::vector<std::size_t>{41}));
  (void)Generate(request);
  (void)request.Commit();
}
// A runner that captures in place anywhere in a pass takes the grid
// checkpoint a long pass covers inside it, without splitting the pass, and
// a branch past it restores that checkpoint like a pass-end capture.
void GridCheckpointsCaptureInPass() {
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto branch = prompt;
  branch[3000] = 999;
  auto cold_runner = std::make_shared<Runner>();
  TextRunnerPool cold_pool(cold_runner, 1);
  auto cold =
      cold_pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
  Prefill(cold);
  const auto expected = Generate(cold);
  cold.Invalidate();
  auto runner = std::make_shared<Runner>();
  runner->in_pass = true;
  runner->max_in_pass_tail = std::numeric_limits<std::size_t>::max();
  TextRunnerPool pool(runner, 2);
  auto seed =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 3990);
  const auto step = seed.Prefill(8192);
  assert(step.consumed_tokens == prompt.size() && step.decode_ready);
  assert((runner->pass_ends == std::vector<std::size_t>{4000}));
  assert(std::ranges::find(runner->in_pass_points, 2048) !=
         runner->in_pass_points.end());
  assert(std::ranges::find(runner->in_pass_points, 3990) !=
         runner->in_pass_points.end());
  (void)Generate(seed);
  (void)seed.Commit();
  runner->pass_ends.clear();
  auto restored =
      pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 3990);
  assert(restored.cached_prompt_tokens() == 2048);
  Prefill(restored);
  assert(Generate(restored) == expected);
  restored.Invalidate();
}
// Host pressure from other processes (#932): the idle pool gives RAM-cache
// memory back only when the host is short of its reserve; it evicts
// checkpoints only while what it can release does not cover the shortfall,
// and stops when nothing is left to evict.
void HostPressureReleasesRamCache() {
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto branch = prompt;
  branch[3000] = 999;
  auto runner = std::make_shared<Runner>();
  runner->in_pass = true;
  runner->max_in_pass_tail = std::numeric_limits<std::size_t>::max();
  std::size_t calls = 0, asked = 0;
  std::size_t releasable = 0;
  runner->release_host = [&](std::size_t bytes) {
    ++calls;
    asked = bytes;
    return std::exchange(releasable, 0);
  };
  TextRunnerPool pool(runner, 2);
  std::uint64_t available = 64 * gib;
  pool.SetHostSampler(
      [&] { return ext::HostMemorySample{.available = available}; });
  auto seed =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 3990);
  Prefill(seed);
  (void)Generate(seed);
  (void)seed.Commit();
  const auto cached = [&] {
    auto lease =
        pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 3990);
    const auto tokens = lease.cached_prompt_tokens();
    lease.Invalidate();
    return tokens;
  };
  assert(cached() == 2048);

  // Above the reserve: nothing is asked.
  pool.Idle();
  assert(calls == 0);
  // 1 GiB short, and the provider can release that plus the relief at once:
  // no checkpoint goes.
  available = 3 * gib;
  releasable = 3 * gib;
  pool.Idle();
  assert(calls == 1 &&
         asked == gib + ComponentTextCache::kHostPressureReliefBytes);
  assert(cached() == 2048);
  // Nothing releasable: checkpoints are evicted one at a time, asking again
  // after each, until none is left.
  calls = 0;
  pool.Idle();
  assert(calls >= 2);
  assert(cached() == 0);
  // Pressure persists with nothing left: one more ask per idle tick, no
  // eviction to make.
  calls = 0;
  pool.Idle();
  assert(calls == 1);
}
// A second question about a long document diverges inside the first
// question, below its persisted prompt checkpoint. The deepest grid far enough
// below that checkpoint is persisted too, so the document prefix survives a
// restart; a grid within the question's reach stays in RAM only.
void PersistedGridServesAnotherQuestionAfterRestart() {
  // RAM room for every checkpoint of the pass. The writer runs beside the
  // prefill, and a write's index metadata is admitted when the write reaches
  // it: with Runner's 4 MiB, the pass's later checkpoints fill RAM first
  // whenever the writer is slower than the prefill (Windows file system
  // calls), and the grid's write fails for want of RAM, not by policy.
  class RoomyRunner final : public Runner {
  public:
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = 1ULL << 24;
      claim.retained_snapshot_ceiling_bytes =
          (1ULL << 24) + cache::kDefaultDiskStagingBytes - (1ULL << 20);
      return claim;
    }
  };
  const auto run = [](std::size_t length, std::size_t diverge) {
    const TemporaryDirectory temp("gufo-component-grid-disk-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 30,
                                          .min_checkpoint_step_tokens = 1};
    std::vector<TextRunnerToken> prompt(length);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto question = prompt;
    question[diverge] = 999;
    auto runner = std::make_shared<RoomyRunner>();
    runner->in_pass = true;
    runner->max_in_pass_tail = std::numeric_limits<std::size_t>::max();
    TextRunnerToken expected{};
    {
      TextRunnerPool cold(runner, 1);
      auto reference =
          cold.Acquire(question, sampling::SamplingConfig{}, {}, {}, false);
      Prefill(reference);
      expected = Generate(reference);
      reference.Invalidate();
    }
    runner->in_pass_points.clear();
    {
      TextRunnerPool pool(runner, 1, disk);
      auto first = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                true, length - 10);
      (void)first.Prefill(8192);
      assert(first.prefill_complete());
      assert(std::ranges::find(runner->in_pass_points, 2048) !=
             runner->in_pass_points.end());
      (void)Generate(first);
      (void)first.Commit();
    }
    TextRunnerPool restarted(runner, 1, disk);
    auto second = restarted.Acquire(question, sampling::SamplingConfig{}, {},
                                    {}, true, length - 10);
    const auto cached = second.cached_prompt_tokens();
    const bool disk_hit = second.cache_disk_hit();
    Prefill(second);
    assert(Generate(second) == expected);
    second.Invalidate();
    return std::pair{cached, disk_hit};
  };
  // Prompt checkpoint 3990: the 2048 grid is 1942 tokens below it.
  const auto far = run(4000, 3000);
  // A persisted grid restores the shared document after a restart.
  assert(far.first == 2048 && far.second);
  // Prompt checkpoint 2190: the 2048 grid is within an eighth of it.
  const auto near = run(2200, 2100);
  // A grid near the prompt checkpoint stays in RAM only.
  assert(near.first == 0 && !near.second);
}
// A prompt target captured in a pass before a grid checkpoint of the same
// pass is admitted as a continuation boundary, not as the grid checkpoint
// whose reservation the lease held last.
void PromptTargetBeforeGridKeepsItsPurpose() {
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto runner = std::make_shared<Runner>();
  runner->in_pass = true;
  runner->max_in_pass_tail = std::numeric_limits<std::size_t>::max();
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    TextRunnerPool pool(runner, 1);
    auto seed =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 2000);
    (void)seed.Prefill(16384);
    assert(seed.prefill_complete());
    assert((runner->pass_ends == std::vector<std::size_t>{4000}));
    assert(std::ranges::find(runner->in_pass_points, 2000) !=
               runner->in_pass_points.end() &&
           std::ranges::find(runner->in_pass_points, 2048) !=
               runner->in_pass_points.end());
    (void)Generate(seed);
    (void)seed.Commit();
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto purpose = [&](std::size_t tokens) {
    std::istringstream lines(output.str());
    const std::string admitted =
        "event=retention action=" + std::to_string(static_cast<unsigned>(
                                        cache::RetentionAction::kAdmitted));
    const std::string at = " tokens=" + std::to_string(tokens) + " purpose=";
    for (std::string line; std::getline(lines, line);)
      if (line.find(admitted) != std::string::npos)
        if (const auto i = line.find(at); i != std::string::npos)
          return std::stoi(line.substr(i + at.size()));
    return -1;
  };
  assert(purpose(2000) ==
         static_cast<int>(cache::RetentionPurpose::kContinuation));
  assert(purpose(2048) == static_cast<int>(cache::RetentionPurpose::kHistory));
}
void ColdAcquireResetsOnce() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(runner->adapter->Invalidations() == 1);
  auto& state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  (void)first->Commit(prompt, {}, prompt);
  auto second = cache.Acquire(prompt, {}, {}, false, 0, true);
  assert(!second->cache_hit());
  assert(runner->adapter->Invalidations() == 2);
}
void ColdAssignmentAvoidsDrainingCancelledSlot(bool deep = false) {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(deep ? 4096 : 3);
  std::iota(prompt.begin(), prompt.end(), 1);
  auto completed = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(completed->state());
  auto* ready_slot = &state.slot;
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  if (deep) {
    assert(completed->TryReserveSnapshot(
        completed->CaptureBytes(), prompt.size(), false,
        SnapshotPurpose::kContinuation, prompt));
    assert(completed->PublishSnapshot(prompt, completed->Capture(), false));
    runner->adapter->GuardRows(state.slot, cache::testing::kTarget, 0,
                               prompt.size());
    runner->adapter->GuardRows(state.slot, cache::testing::kDraft, 0,
                               prompt.size());
  }
  (void)completed->Commit({}, {}, prompt);

  const std::vector<TextRunnerToken> long_prompt{11, 12, 13};
  auto cancelled = cache.Acquire(long_prompt, {}, {}, true, 0, true);
  auto* draining = &dynamic_cast<State&>(cancelled->state()).slot;
  assert(draining != ready_slot);
  runner->adapter->SetExecutionComplete(*draining, false);
  cancelled->Invalidate();

  const std::vector<TextRunnerToken> unrelated{21, 22, 23};
  auto peer = cache.Acquire(unrelated, {}, {}, true, 0, true);
  assert(&dynamic_cast<State&>(peer->state()).slot == ready_slot &&
         "an unrelated peer waited for a draining cancelled slot");
  // Readiness is a preference, not an admission condition. If the ready slot
  // is occupied, the remaining slot is still available for ordered reuse.
  auto fallback = cache.Acquire(unrelated, {}, {}, false, 0, true);
  assert(&dynamic_cast<State&>(fallback->state()).slot == draining);
  runner->adapter->SetExecutionComplete(*draining, true);
  peer->Invalidate();
  fallback->Invalidate();
  if (deep) {
    auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(restored->cached_tokens() == prompt.size());
    auto& restored_state = dynamic_cast<State&>(restored->state());
    assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
  }
}
void ColdAssignmentKeepsOneDuplicateDeepFrontier() {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 3, 1 << 22, {});
  std::vector<TextRunnerToken> conversation(4096);
  std::iota(conversation.begin(), conversation.end(), 10);
  const auto prefix = std::span(conversation).first(4088);
  const auto reply = std::span(conversation).last(8);
  auto first = cache.Acquire(conversation, {}, {}, true, 0, true);
  auto& first_state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(first_state.slot, prefix, prefix);
  assert(first->TryReserveSnapshot(first->CaptureBytes(), prefix.size(), false,
                                   SnapshotPurpose::kContinuation, prefix));
  assert(first->PublishSnapshot({prefix.begin(), prefix.end()},
                                first->Capture(), false));
  runner->adapter->GuardRows(first_state.slot, cache::testing::kTarget, 0,
                             prefix.size());
  runner->adapter->GuardRows(first_state.slot, cache::testing::kDraft, 0,
                             prefix.size());
  // A sibling restores the same ancestor while the leader remains leased.
  auto second = cache.Acquire(conversation, {}, {}, true, 0, true);
  assert(second->cached_tokens() == prefix.size());
  auto& second_state = dynamic_cast<State&>(second->state());
  runner->adapter->Append(first_state.slot, reply, reply);
  runner->adapter->Append(second_state.slot, reply, reply);
  const auto hash = runner->adapter->RecurrentHash(first_state.slot);
  assert(runner->adapter->RecurrentHash(second_state.slot) == hash);
  (void)first->Commit({}, {}, conversation);
  (void)second->Commit({}, {}, conversation);

  const std::vector<TextRunnerToken> short_prompt{2, 3, 4};
  auto cancelled = cache.Acquire(short_prompt, {}, {}, true, 0, true);
  auto* draining = &dynamic_cast<State&>(cancelled->state()).slot;
  runner->adapter->SetExecutionComplete(*draining, false);
  cancelled->Invalidate();
  auto peer = cache.Acquire(short_prompt, {}, {}, false, 0, true);
  assert(&dynamic_cast<State&>(peer->state()).slot != draining);
  // Once one copy is reassigned, the other is unique and must stay live.
  auto fallback = cache.Acquire(short_prompt, {}, {}, false, 0, true);
  assert(&dynamic_cast<State&>(fallback->state()).slot == draining);
  auto retained = cache.Acquire(conversation, {}, {}, true, 0, true);
  assert(retained->cached_tokens() == conversation.size() &&
         !retained->restored_snapshot_bytes());
  assert(runner->adapter->RecurrentHash(
             dynamic_cast<State&>(retained->state()).slot) == hash);
  runner->adapter->SetExecutionComplete(*draining, true);
}
void FailedRestoreResetsOnce() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  assert(source->PublishSnapshot(prompt, source->Capture(), false));
  const auto before = runner->adapter->Invalidations();
  runner->adapter->FailNextTransfer();
  auto failed = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(!failed->cache_hit());
  assert(runner->adapter->Invalidations() == before + 2);
  auto& cold = dynamic_cast<State&>(failed->state());
  runner->adapter->Append(cold.slot, prompt, prompt);
  assert(runner->adapter->RecurrentHash(cold.slot) ==
         runner->adapter->RecurrentHash(state.slot));
}
void RestoreFromBusyBorrowedSource() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const ContinuationSnapshot> snapshot = source->Capture();
  assert(source->PublishSnapshot(prompt, snapshot, false));
  auto gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
  auto peer = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(peer->cached_tokens() == prompt.size());
  auto& restored = dynamic_cast<State&>(peer->state());
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
  // Reading the prefix neither takes the source execution lease nor forces
  // it to materialize. Subsequent overwrite is still guarded.
  gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
  const std::array<cache::Token, 1> next{999};
  runner->adapter->Append(state.slot, next, next);
  gauges = source->Metrics().ledger;
  assert(gauges.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 0);
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
}
// A restore makes session pages; at the host's free floor the state pool
// sheds checkpoints for them. The shed must not evict the checkpoint being
// restored, which frees nothing while the restore pins it, nor may the
// restore be thrown away afterwards (#1432).
void SessionShedKeepsTheRestoringCheckpoint() {
  struct ShedAdapter final : FakeAdapter {
    using FakeAdapter::FakeAdapter;
    std::function<bool()> shed;
    bool armed{};
    std::optional<bool> shed_result;
    cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id,
                                 cache::Rows first, cache::Rows end,
                                 std::span<const std::byte> bytes,
                                 cache::Stream& stream) override {
      if (armed && shed) {
        armed = false;
        shed_result = shed();
      }
      return FakeAdapter::CopyRowsIn(slot, id, first, end, bytes, stream);
    }
  };
  struct ShedRunner final : Runner {
    mutable ShedAdapter* shedding{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t) const override {
      auto owned = std::make_unique<ShedAdapter>(rows_per_chunk);
      adapter = shedding = owned.get();
      auto resources = server::testing::MakeFakeCacheResources(
          ledger, std::move(owned), {.captures = &captures});
      resources->set_shed = [this](std::function<bool()> shed) {
        shedding->shed = std::move(shed);
      };
      return resources;
    }
  };
  auto runner = std::make_shared<ShedRunner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  assert(source->PublishSnapshot(prompt, source->Capture(), false));
  assert(runner->shedding->shed);
  runner->shedding->armed = true;
  auto peer = cache.Acquire(prompt, {}, {}, true, 0, true);
  // The only checkpoint was being restored: nothing to shed.
  assert(runner->shedding->shed_result == false);
  assert(peer->cached_tokens() == prompt.size());
  auto& restored = dynamic_cast<State&>(peer->state());
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
  peer->Invalidate();
  // The restore is over, so the checkpoint is evictable again, and kept
  // until then.
  assert(runner->shedding->shed());
}
// A provider that shares row storage instead of copying it: a checkpoint's
// rows take no pool backing and no borrow, stay valid when their slot moves
// on, and a restore takes them in place without a load.
void SharedRowsNeedNoBackingAndRestoreInPlace() {
  struct SharingAdapter final : FakeAdapter {
    using FakeAdapter::FakeAdapter;
    std::size_t taken_rows{}, loaded_rows{};
    cache::Capabilities GetCapabilities() const override {
      auto capabilities = FakeAdapter::GetCapabilities();
      capabilities.shared_restore = true;
      return capabilities;
    }
    std::vector<cache::RestoredRows> BeginSharedRestore(
        cache::Slot& slot, std::span<const cache::ComponentPosition> positions,
        std::span<const cache::RestoreSource> sources) override {
      BeginRestore(slot, positions);
      std::vector<cache::RestoredRows> taken;
      cache::testing::FakeStream stream;
      for (const auto& source : sources) {
        // "Mapping" the storage: the rows are in place when this returns.
        auto load =
            FakeAdapter::CopyRowsIn(slot, source.component, source.first,
                                    source.end, source.bytes, stream);
        assert(load.Wait() == cache::TransferResult::kSucceeded);
        if (!taken.empty() && taken.back().component == source.component &&
            taken.back().end == source.first)
          taken.back().end = source.end;
        else
          taken.push_back({source.component, source.first, source.end});
        taken_rows += source.end - source.first;
      }
      return taken;
    }
    cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id,
                                 cache::Rows first, cache::Rows end,
                                 std::span<const std::byte> bytes,
                                 cache::Stream& stream) override {
      loaded_rows += end - first;
      return FakeAdapter::CopyRowsIn(slot, id, first, end, bytes, stream);
    }
  };
  struct SharingRunner final : Runner {
    mutable SharingAdapter* sharing{};
    // Shared storage, by address, as the park is for device pages.
    std::shared_ptr<std::vector<std::shared_ptr<std::vector<std::byte>>>>
        storage{std::make_shared<
            std::vector<std::shared_ptr<std::vector<std::byte>>>>()};
    mutable std::size_t observed_copies{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t) const override {
      auto owned = std::make_unique<SharingAdapter>(rows_per_chunk);
      adapter = sharing = owned.get();
      auto resources = server::testing::MakeFakeCacheResources(
          ledger, std::move(owned), {.captures = &captures});
      resources->share = [&ledger, storage = storage](
                             const cache::PayloadRequest& request,
                             std::span<const std::byte> view)
          -> std::optional<cache::Payload> {
        auto rows =
            std::make_shared<std::vector<std::byte>>(view.begin(), view.end());
        storage->push_back(rows);
        return cache::Payload::Committed(
            ledger.ReserveShared(request.bytes).Convert(),
            std::shared_ptr<const void>(rows, rows->data()));
      };
      resources->device_only = [storage = storage](const void* address) {
        return std::ranges::any_of(*storage, [&](const auto& rows) {
          return address == rows->data();
        });
      };
      const auto copy = resources->copy_observed_rows;
      resources->copy_observed_rows =
          [this, copy](auto source, auto destination, cache::Stream& stream) {
            ++observed_copies;
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  auto runner = std::make_shared<SharingRunner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const ContinuationSnapshot> snapshot = source->Capture();
  assert(source->PublishSnapshot(prompt, snapshot, false));
  // Two row components of 40 four-byte rows: all shared, none borrowed, and
  // charged to the budget like copies.
  auto metrics = source->Metrics();
  assert(metrics.shared_payload_bytes == 320);
  assert(metrics.borrowed_capacity_bytes == 320);
  const auto assigned =
      static_cast<unsigned>(cache::ResourceCategory::kBackingAssigned);
  const auto chunks =
      static_cast<unsigned>(cache::ResourceCategory::kBackingMaterialized);
  assert(metrics.ledger.bytes[assigned] == 0);
  assert(metrics.ledger.bytes[chunks] == 320);
  // The slot moves on at once: nothing to preserve, the checkpoint intact.
  const std::array<cache::Token, 1> next{999};
  runner->adapter->Append(state.slot, next, next);
  assert(source->Metrics().spill.foreground_bytes == 0);
  // A second session restores it: every chunk is taken in place.
  auto peer = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(peer->cached_tokens() == prompt.size());
  auto& restored = dynamic_cast<State&>(peer->state());
  assert(runner->adapter->RecurrentHash(restored.slot) == hash);
  assert(runner->sharing->taken_rows == 80 &&
         runner->sharing->loaded_rows == 0);
  metrics = peer->Metrics();
  assert(metrics.restored_bytes == 320 + 32 && metrics.remapped_bytes == 320);
  // A checkpoint shorter than one chunk has no rows to take in place: its
  // restore loads everything from the tails, and is still a restore.
  {
    auto short_runner = std::make_shared<SharingRunner>();
    ComponentTextCache small(short_runner, 2, 1 << 22, {});
    std::vector<TextRunnerToken> few(3);
    std::iota(few.begin(), few.end(), 10);
    auto first = small.Acquire(few, {}, {}, true, 0, true);
    auto& first_state = dynamic_cast<State&>(first->state());
    short_runner->adapter->Append(first_state.slot, few, few);
    assert(first->TryReserveSnapshot(first->CaptureBytes(), few.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    std::shared_ptr<const ContinuationSnapshot> kept = first->Capture();
    assert(first->PublishSnapshot(few, kept, false));
    assert(first->Metrics().shared_payload_bytes == 0);
    auto second = small.Acquire(few, {}, {}, true, 0, true);
    assert(second->cached_tokens() == few.size());
    assert(short_runner->sharing->taken_rows == 0);
  }
  // The disk writer reads shared rows through a stream, never the address:
  // a device page has no host view. A restart restores what it wrote.
  const TemporaryDirectory temp("gufo-component-shared-disk-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 30,
                                        .min_checkpoint_step_tokens = 1};
  auto disk_runner = std::make_shared<SharingRunner>();
  TextRunnerToken expected{};
  {
    TextRunnerPool pool(disk_runner, 1, disk);
    auto first = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true,
                              prompt.size() - 4);
    Prefill(first);
    expected = Generate(first);
    (void)first.Commit();
  }
  assert(disk_runner->observed_copies > 0);
  TextRunnerPool restarted(disk_runner, 1, disk);
  auto again = restarted.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                 true, prompt.size() - 4);
  assert(again.cache_disk_hit() && again.cached_prompt_tokens() != 0);
  Prefill(again);
  assert(Generate(again) == expected);
  again.Invalidate();
}

// An adapter that cannot take an in-pass checkpoint at a boundary says so by
// throwing; that sizes nothing and fails no request (#1240).
void UnsupportedInPassBoundaryIsNotAnError() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  // The session is already at 40 tokens: no checkpoint inside a pass there.
  assert(!lease->CaptureBytes(std::size_t{40}));
  assert(!lease->CaptureBytes(std::size_t{12}));
  assert(lease->CaptureBytes(std::size_t{44}));
  assert(dynamic_cast<State&>(lease->state()).slot.IsValid());
}

void ColdAssignmentPrefersPreservedSlot() {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(source->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                    false, SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const ContinuationSnapshot> snapshot = source->Capture();
  assert(source->PublishSnapshot(prompt, snapshot, false));
  (void)source->Commit(prompt, {}, prompt);
  // Idle streams are unavailable. Replacing the first slot would require
  // foreground preservation; the untouched second slot needs no copy.
  auto unrelated = prompt;
  unrelated.front() = 999;
  auto replacement = cache.Acquire(unrelated, {}, {}, true, 0, false);
  assert(!replacement->cache_hit());
  const auto metrics = replacement->Metrics();
  assert(metrics.spill.foreground_bytes == 0);
  assert(metrics.ledger.reserved_bytes[static_cast<unsigned>(
             cache::ResourceCategory::kBackingAssigned)] == 320);
}
void ImageAfterCachedTextPrefixCaptures() {
  // #584: a request that appends the first image after a cached text-only
  // prefix restores that prefix, whose input identity is empty, and must
  // still capture past the image.
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> text(40);
  std::iota(text.begin(), text.end(), 10);
  {
    auto root = cache.Acquire(text, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(root->state());
    runner->adapter->Append(state.slot, text, text);
    assert(root->TryReserveSnapshot(root->CaptureBytes(), text.size(), false,
                                    SnapshotPurpose::kContinuation, {}));
    std::shared_ptr<const ContinuationSnapshot> snapshot = root->Capture();
    assert(root->PublishSnapshot(text, snapshot, false));
  }
  auto image = text;
  image.insert(image.end(), {50, 51, 52, 53});
  image.insert(image.end(), 16, 7);
  image.insert(image.end(), {60, 61});
  auto context = std::make_shared<TextPromptContext>();
  context->cache_identity = {1, 2, 3};
  context->cache_prefixes.push_back({44, {}});
  auto cold_runner = std::make_shared<Runner>();
  ComponentTextCache cold_cache(cold_runner, 1, 1 << 22, {});
  std::size_t inherited = text.size();
  for (const bool second_image : {false, true}) {
    if (second_image) {
      // A second image must preserve the first image's prefix identity too.
      image.insert(image.end(), {62, 63, 64, 65});
      context = std::make_shared<TextPromptContext>(*context);
      context->cache_prefixes.push_back({image.size(), {1, 2, 3}});
      context->cache_identity = {4, 5, 6};
      image.insert(image.end(), 16, 8);
      image.insert(image.end(), {70, 71});
    }
    auto lease = cache.Acquire(image, {}, context, true, 0, true);
    assert(lease->cached_tokens() == inherited);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto suffix = std::span(image).subspan(inherited);
    runner->adapter->Append(state.slot, suffix, suffix);
    const auto hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), image.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    std::shared_ptr<const ContinuationSnapshot> snapshot = lease->Capture();
    assert(lease->PublishSnapshot(image, snapshot, false));

    // Model the retry after discarding a cancelled assistant: the image prompt
    // is unchanged and only a short text suffix is appended. Keep the source
    // lease active so the retry must restore a checkpoint in the other slot.
    auto retry_prompt = image;
    retry_prompt.push_back(99);
    auto retry = cache.Acquire(retry_prompt, {}, context, true, 0, true);
    assert(retry->cached_tokens() == image.size());
    assert(retry->restored_snapshot_bytes() > 0);
    auto& restored = dynamic_cast<State&>(retry->state());
    assert(runner->adapter->RecurrentHash(restored.slot) == hash);
    // Executing the suffix reads target/draft rows too; private state alone
    // cannot establish that those payloads were restored correctly.
    const auto tail = std::span(retry_prompt).last(1);
    runner->adapter->Append(state.slot, tail, tail);
    runner->adapter->Append(restored.slot, tail, tail);
    auto cold = cold_cache.Acquire(retry_prompt, {}, context, true, 0, true);
    assert(cold->cached_tokens() == 0);
    auto& cold_state = dynamic_cast<State&>(cold->state());
    cold_runner->adapter->Append(cold_state.slot, retry_prompt, retry_prompt);
    const auto expected = cold_runner->adapter->RecurrentHash(cold_state.slot);
    assert(runner->adapter->RecurrentHash(state.slot) == expected);
    assert(runner->adapter->RecurrentHash(restored.slot) == expected);
    inherited = image.size();
  }

  // Image placeholders alone cannot establish a reusable multimodal prefix.
  // Changing the first image permits only the original text checkpoint.
  auto changed = std::make_shared<TextPromptContext>();
  changed->cache_identity = {9, 9, 9};
  changed->cache_prefixes.push_back({44, {}});
  auto replacement = cache.Acquire(image, {}, changed, true, 0, true);
  assert(replacement->cached_tokens() == text.size());
}
void CancelledPrefillKeepsCompletedSteps() {
  // A prefill cancelled between steps keeps the frontier it reached as a live
  // prefix (#486, #491), including on the component path Flash-Next uses.
  for (const bool partial : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->partial = partial;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    prompt.push_back(99);
    auto resend = pool.Acquire(prompt, {}, {}, {}, true, 0);
    assert(resend.cached_prompt_tokens() == (partial ? 16 : 0));
    resend.Invalidate();
  }
}
// A short system prompt shared by many short requests is learned at its
// divergence point on the component path too, from 192 common tokens on.
void ShortSharedSystemPromptIsLearned() {
  const auto conversation = [](std::size_t shared, TextRunnerToken salt) {
    std::vector<TextRunnerToken> prompt(shared + 300);
    std::iota(prompt.begin(), prompt.begin() + shared, 10);
    std::iota(prompt.begin() + shared, prompt.end(), salt);
    return prompt;
  };
  for (const std::size_t shared : {300, 150}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto first = pool.Acquire(conversation(shared, 40000));
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
    auto second = pool.Acquire(conversation(shared, 50000));
    assert(second.cached_prompt_tokens() == 0);
    const auto step = second.Prefill(4096);
    if (shared == 300)
      assert(step.consumed_tokens == shared && !step.decode_ready &&
             "a 300-token shared prefix stops at its divergence point");
    else
      assert(step.decode_ready &&
             "a shared prefix under 192 tokens is not worth a checkpoint");
    Prefill(second);
    (void)Generate(second);
    (void)second.Commit();
    auto third = pool.Acquire(conversation(shared, 60000));
    assert(third.cached_prompt_tokens() == (shared == 300 ? shared : 0));
    third.Invalidate();
  }
}
void SharedPeerReusesTheCurrentStableCapture() {
  for (const bool settled : {false, true}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 2);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto leader = pool.Acquire(prompt, {}, {}, {}, true, 33);
    const auto first = leader.Prefill(64);
    assert(first.consumed_tokens == 33 && !first.decode_ready);
    if (settled)
      leader.CapturePromptSnapshot();
    assert(leader.ShareCheckpoint(prompt.size()) == 33 &&
           "sharing inserted an extra prefill after the stable boundary");
    const auto last = leader.Prefill(64);
    assert(last.consumed_tokens == 7 && last.decode_ready);
    auto peer = pool.Acquire(prompt, {}, {}, {}, true, 33);
    assert(peer.cached_prompt_tokens() == 33);
    assert(peer.Prefill(64).consumed_tokens == 7);
    assert(Generate(peer) == Generate(leader));
    peer.Invalidate();
    leader.Invalidate();
  }
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 1);
  const std::vector<TextRunnerToken> prompt(40, 9);
  auto leader = pool.Acquire(prompt);
  assert(leader.Prefill(16).consumed_tokens == 16);
  assert(leader.ShareCheckpoint(prompt.size()) > 16 &&
         "an uncaptured partial pass cannot be offered to a peer");
  leader.Invalidate();
}
void PrefillLookaheadReachesTheNextFrontier() {
  class LookaheadRunner final : public Runner {
  public:
    struct Step {
      std::size_t frontier, end;
    };
    mutable std::vector<Step> steps;
    mutable const TextRunnerState* state{};
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      const auto ahead = state.prefill_lookahead();
      assert(ahead.empty() || ahead.data() == prompt.data() + prompt.size());
      steps.push_back({prompt.size(), prompt.size() + ahead.size()});
      this->state = &state;
      return Runner::Prefill(state, prompt, offset, budget);
    }
  };
  auto runner = std::make_shared<LookaheadRunner>();
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto request = pool.Acquire(prompt);
  while (!request.Prefill(1024).decode_ready) {
  }
  assert(runner->state && runner->state->prefill_lookahead().empty());
  // A grid checkpoint splits the prompt; every step looks ahead exactly to
  // the frontier after its own.
  assert(runner->steps.front().frontier < prompt.size());
  for (std::size_t i = 0; i < runner->steps.size(); ++i) {
    const auto [frontier, end] = runner->steps[i];
    auto next = prompt.size();
    for (std::size_t j = i + 1; j < runner->steps.size(); ++j)
      if (runner->steps[j].frontier > frontier) {
        next = runner->steps[j].frontier;
        break;
      }
    assert(end == (frontier == prompt.size() ? frontier : next));
  }
}
void PrefillStepsSeeTheWholePromptEnd() {
  class PromptEndRunner final : public Runner {
  public:
    mutable std::vector<std::size_t> ends, frontiers;
    mutable const TextRunnerState* state{};
    void Record(const TextRunnerState& state,
                std::span<const TextRunnerToken> prompt) const {
      ends.push_back(state.prefill_prompt_end());
      frontiers.push_back(prompt.size());
      this->state = &state;
    }
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      Record(state, prompt);
      return Runner::Prefill(state, prompt, offset, budget);
    }
    TextPrefillStep PrefillThrough(
        TextRunnerState& state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t budget,
        std::span<const std::size_t> boundaries,
        const InPassConsumer& consume) const override {
      Record(state, prompt);
      return Runner::PrefillThrough(state, prompt, offset, budget, boundaries,
                                    consume);
    }
  };
  auto runner = std::make_shared<PromptEndRunner>();
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(4000);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto request = pool.Acquire(prompt);
  while (!request.Prefill(1024).decode_ready) {
  }
  assert(runner->state && runner->state->prefill_prompt_end() == 0);
  // A step ending at a cache boundary still sees the whole prompt's end.
  assert(runner->frontiers.front() < prompt.size());
  for (const auto end : runner->ends)
    assert(end == prompt.size());

  auto through_runner = std::make_shared<PromptEndRunner>();
  through_runner->in_pass = true;
  TextRunnerPool through_pool(through_runner, 1);
  std::vector<TextRunnerToken> short_prompt(40);
  std::iota(short_prompt.begin(), short_prompt.end(), 10);
  auto through = through_pool.Acquire(short_prompt, sampling::SamplingConfig{},
                                      {}, {}, true, 35);
  assert(through.Prefill(64).decode_ready);
  assert(through_runner->through_calls == 1);
  assert(through_runner->ends == std::vector<std::size_t>{short_prompt.size()});
  assert(through_runner->state->prefill_prompt_end() == 0);
}
void BackingPreparationFollowsCaptures() {
  class PrepareRunner final : public Runner {
  public:
    mutable std::size_t unfinished{}, preparations{}, next_tokens{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      const auto allocate = resources->allocate;
      resources->allocate = [this, allocate](const auto& request) {
        auto buffer = allocate(request);
        ++unfinished;
        buffer.finish = [this, finish = buffer.finish] {
          auto payload = finish();
          --unfinished;
          return payload;
        };
        buffer.borrow = [this, borrow = buffer.borrow](auto& lease, auto rows) {
          auto payload = borrow(lease, rows);
          --unfinished;
          return payload;
        };
        return buffer;
      };
      resources->prepare_prefill = [this](std::size_t tokens) {
        assert(unfinished == 0 && tokens != 0);
        next_tokens = tokens;
        ++preparations;
      };
      return resources;
    }
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      assert(next_tokens == std::min(prompt.size() - offset, budget));
      next_tokens = 0;
      return Runner::Prefill(state, prompt, offset, budget);
    }
  };
  auto runner = std::make_shared<PrepareRunner>();
  TextRunnerPool pool(runner, 1);
  for (const std::size_t size : {256, 600, 601}) {
    const std::vector<TextRunnerToken> prompt(size, 8);
    auto request = pool.Acquire(prompt);
    const auto before = runner->preparations;
    while (!request.Prefill(512).decode_ready) {
    }
    assert(runner->preparations > before);
    (void)request.Commit();
    const auto prepared = runner->preparations;
    auto cached = pool.Acquire(prompt);
    assert(cached.cached_prompt_tokens() == prompt.size());
    assert(cached.Prefill(512).consumed_tokens == 0);
    assert(runner->preparations == prepared);
    cached.Invalidate();
  }
}

void DiskRestorePreparesCaptureBacking() {
  // A disk-restored history shares no RAM chunks, so the capture after the
  // restore needs backing for the whole checkpoint. The cache asks for it
  // before the restore starts, so the provider can commit it off the
  // serving thread.
  class CaptureRunner final : public Runner {
  public:
    mutable std::vector<std::size_t> prepared;
    mutable std::size_t awaited{0};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->prepare_capture = [this](std::size_t bytes) {
        prepared.push_back(bytes);
      };
      resources->await_capture = [this] { ++awaited; };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-prepare-capture-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 1 << 12,
                                        .min_checkpoint_step_tokens = 0};
  auto runner = std::make_shared<CaptureRunner>();
  std::vector<TextRunnerToken> prompt(96), other(96);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::iota(other.begin(), other.end(), 200);
  {
    TextRunnerPool pool(runner, 1, disk);
    for (const auto& tokens : {prompt, other}) {
      auto request = pool.Acquire(tokens);
      while (!request.Prefill(64).decode_ready) {
      }
      (void)request.Commit();
      auto cached = pool.Acquire(tokens);
      assert(!cached.cache_disk_hit());
      cached.Invalidate();
    }
    assert(runner->prepared.empty());
  }
  TextRunnerPool restarted(runner, 2, disk);
  auto restored = restarted.Acquire(prompt);
  assert(restored.cache_disk_hit() && restored.cached_prompt_tokens() > 0);
  const auto first = restored.cache_restore_bytes();
  assert(runner->prepared.size() == 1 && first != 0 &&
         runner->prepared.front() == first);
  // A second restore before the first one's capture asks for both: the
  // provider's free backing must hold the two captures together.
  auto second = restarted.Acquire(other);
  assert(second.cache_disk_hit());
  assert(runner->prepared.size() == 2 &&
         runner->prepared.back() == first + second.cache_restore_bytes());
  // A restore that ends uncaptured no longer counts.
  restored.Invalidate();
  second.Invalidate();
  auto again = restarted.Acquire(other);
  assert(again.cache_disk_hit());
  assert(runner->prepared.size() == 3 &&
         runner->prepared.back() == again.cache_restore_bytes());
  again.Invalidate();
  // Those restores stopped the serving thread, where the capture can wait
  // for its backing as well. One whose copies run beside decoders can outrun
  // the backing: it waits there, after its copies, before the serving thread
  // captures it.
  assert(runner->awaited == 0);
  bool copied = false;
  auto beside = restarted.Acquire(
      other, {}, {}, {}, true, 0, true, true, nullptr,
      [&](std::chrono::microseconds, const std::function<void()>& copies) {
        const cache::BesideDecodeScope scope;
        copies();
        assert(runner->awaited == 1);
        copied = true;
      });
  assert(beside.cache_disk_hit() && copied && runner->awaited == 1);
  // A runner that keeps the copies on the serving thread does not wait.
  beside.Invalidate();
  auto inline_copies =
      restarted.Acquire(other, {}, {}, {}, true, 0, true, true, nullptr,
                        [&](std::chrono::microseconds,
                            const std::function<void()>& copies) { copies(); });
  assert(inline_copies.cache_disk_hit() && runner->awaited == 1);
  inline_copies.Invalidate();
}

void PartialFrontierDoesNotServeAnEqualPrompt() {
  // A prefill cancelled between steps keeps a frontier with no next token. A
  // prompt ending exactly there must recompute its tail instead of decoding
  // from a placeholder, whether the frontier is live or restored.
  class FrontierRunner final : public Runner {
  public:
    mutable std::vector<std::size_t> ready;
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      const auto step = Runner::Prefill(state, prompt, offset, budget);
      if (step.decode_ready)
        ready.push_back(CheckpointPosition(state));
      return step;
    }
    bool HasDecodeFrontier(const TextRunnerState& state) const override {
      return std::ranges::find(ready, CheckpointPosition(state)) != ready.end();
    }
  };
  for (const bool replace_slot : {false, true}) {
    auto runner = std::make_shared<FrontierRunner>();
    runner->partial = true;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    if (replace_slot) {
      auto unrelated = prompt;
      unrelated.front() = 999;
      auto other = pool.Acquire(unrelated, {}, {}, {}, true, 0);
      Prefill(other);
      (void)other.Commit();
    }
    const std::vector<TextRunnerToken> equal(prompt.begin(),
                                             prompt.begin() + 16);
    auto resend = pool.Acquire(equal, {}, {}, {}, true, 0);
    assert(resend.cached_prompt_tokens() < equal.size());
    Prefill(resend);
    (void)Generate(resend);
    resend.Invalidate();
  }
}
void RefusedFrontierServesFromShallowerBoundary() {
  // A runner may keep only the state that longer prompts need. A prompt it
  // refuses recomputes from a shallower boundary, live or restored; a longer
  // one continues the frontier.
  class RefusingRunner final : public Runner {
  public:
    bool CanContinue(const TextRunnerState& state,
                     std::size_t prompt_tokens) const override {
      return prompt_tokens >= CheckpointPosition(state) + 8;
    }
  };
  // A live frontier left by a cancelled prefill.
  for (const std::size_t next_size : {20U, 40U}) {
    auto runner = std::make_shared<RefusingRunner>();
    runner->partial = true;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    const std::vector<TextRunnerToken> next_prompt(prompt.begin(),
                                                   prompt.begin() + next_size);
    auto next = pool.Acquire(next_prompt, {}, {}, {}, true, 0);
    assert((next.cached_prompt_tokens() == 16) == (next_size == 40));
    assert(next.cached_prompt_tokens() <= 16);
    Prefill(next);
    (void)Generate(next);
    next.Invalidate();
  }
  // A checkpoint restored after another prompt replaced the slot.
  for (const std::size_t next_size : {37U, 60U}) {
    auto runner = std::make_shared<RefusingRunner>();
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(60);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto seed = pool.Acquire(prompt, {}, {}, {}, true, 35);
    Prefill(seed);
    (void)seed.Commit();
    auto unrelated = prompt;
    unrelated.front() = 999;
    auto other = pool.Acquire(unrelated, {}, {}, {}, true, 0);
    Prefill(other);
    (void)other.Commit();
    auto next_prompt = prompt;
    next_prompt.resize(next_size);
    next_prompt.back() = 998;
    auto next = pool.Acquire(next_prompt, {}, {}, {}, true, 0);
    assert((next.cached_prompt_tokens() == 35) == (next_size == 60));
    Prefill(next);
    (void)Generate(next);
    next.Invalidate();
  }
}
void CompletedCancelledPromptGetsARetrySnapshot() {
  auto runner = std::make_shared<Runner>();
  runner->partial = true;
  runner->in_pass = true;
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  {
    auto cancelled = pool.Acquire(prompt, {}, {}, {}, true, 35);
    assert(cancelled.Prefill(64).decode_ready);
    // Cancellation keeps the live prompt at 40 and an immutable fallback at
    // 35, without starting a complete-prompt capture.
    (void)cancelled.Cancel();
  }
  auto resumed = pool.Acquire(prompt, {}, {}, {}, true, 35);
  assert(resumed.cached_prompt_tokens() == prompt.size());
  const auto expected = Generate(resumed);
  assert(resumed.Commit().snapshot_bytes > 0);
  // Replace the execution slot so only immutable checkpoints can serve retry.
  auto unrelated = prompt;
  unrelated.front() = 999;
  auto replacement = pool.Acquire(unrelated, {}, {}, {}, true, 35);
  Prefill(replacement);
  (void)replacement.Commit();
  auto replay = pool.Acquire(prompt, {}, {}, {}, true, 35);
  assert(replay.cached_prompt_tokens() == prompt.size());
  assert(Generate(replay) == expected);
  replay.Invalidate();
}

void ColdAssignmentKeepsLiveFrontiers() {
  // No checkpoints are borrowed, so every slot has completed preservation.
  // Requests that cannot continue a frontier take the empty slot, then the
  // least recently used one, so the generated reply stays live (#562).
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto live = lease->cache_hit() && !lease->restored_snapshot_bytes();
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return live ? cached : 0;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  (void)turn(conversation);
  for (const TextRunnerToken other : {100, 101}) {
    (void)turn(std::vector<TextRunnerToken>(12, other));
    const auto frontier = conversation.size();
    conversation.push_back(8);
    assert(turn(conversation) == frontier);
  }
}
void ColdSideRequestsKeepPreservedDeepFrontier() {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  std::vector<TextRunnerToken> conversation(4096);
  std::iota(conversation.begin(), conversation.end(), 10);
  {
    auto source = cache.Acquire(conversation, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(source->state());
    const auto prefix = std::span(conversation).first(4088);
    runner->adapter->Append(state.slot, prefix, prefix);
    assert(source->TryReserveSnapshot(source->CaptureBytes(), prefix.size(),
                                      false, SnapshotPurpose::kContinuation,
                                      prefix));
    auto snapshot = source->Capture();
    assert(snapshot);
    assert(source->PublishSnapshot({prefix.begin(), prefix.end()},
                                   std::move(snapshot), false));
    // Deterministically finish preservation. A faster idle worker must not
    // remove the only protection of this live reply against short traffic.
    runner->adapter->GuardRows(state.slot, cache::testing::kTarget, 0,
                               prefix.size());
    runner->adapter->GuardRows(state.slot, cache::testing::kDraft, 0,
                               prefix.size());
    assert(source->Metrics().ledger.reserved_bytes[static_cast<unsigned>(
               cache::ResourceCategory::kBackingAssigned)] == 0);
    const auto reply = std::span(conversation).last(8);
    runner->adapter->Append(state.slot, reply, reply);
    (void)source->Commit({}, {}, conversation);
  }
  for (const TextRunnerToken code : {100, 101, 102}) {
    const std::vector<TextRunnerToken> short_prompt(12, code);
    auto side = cache.Acquire(short_prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(side->state());
    runner->adapter->Append(state.slot, short_prompt, short_prompt);
    // Readiness must not let short cancelled traffic evict the deep reply,
    // even though its older checkpoint has finished preservation.
    runner->adapter->SetExecutionComplete(state.slot, false);
    (void)side->Commit({}, {}, short_prompt);
  }
  auto resumed = cache.Acquire(conversation, {}, {}, true, 0, true);
  assert(resumed->cached_tokens() == conversation.size() &&
         !resumed->restored_snapshot_bytes() &&
         "short side requests evicted a preserved deep live frontier");
}
void ReuseAndBranches() {
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 2);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto initial = pool.Acquire(prompt);
  Prefill(initial);
  const auto token = Generate(initial);
  assert(initial.Commit().snapshot_bytes > 0);
  auto retry = pool.Acquire(prompt);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.cache_restore_bytes() > 0);
  assert(Generate(retry) == token);
  auto peer = pool.Acquire(prompt);
  assert(peer.cached_prompt_tokens() == prompt.size());
  assert(Generate(peer) == token);
  (void)peer.Commit();
  (void)retry.Commit();
  // Inject at the foreground bind, after optional idle frontier work settles.
  const auto foreground = std::this_thread::get_id();
  runner->on_bind = [&, foreground] {
    if (std::this_thread::get_id() == foreground)
      runner->adapter->FailNextTransfer();
  };
  auto failed_restore = pool.Acquire(prompt);
  runner->on_bind = {};
  assert(!failed_restore.cache_hit());
  Prefill(failed_restore);
  assert(Generate(failed_restore) == token);
  failed_restore.Invalidate();
  auto history = prompt;
  history.push_back(token);
  auto continued = pool.Acquire(history);
  assert(continued.cached_prompt_tokens() == history.size());
  assert(continued.cache_restore_bytes() == 0);
  (void)continued.Cancel();
  history.back() += 1;
  auto edit = pool.Acquire(history);
  assert(edit.cached_prompt_tokens() == prompt.size());
  Prefill(edit);
  const auto edited = Generate(edit);
  (void)edit.Commit();
  auto cold = pool.Acquire(history, sampling::SamplingConfig{}, {}, {}, false);
  assert(!cold.cache_hit());
  Prefill(cold);
  assert(Generate(cold) == edited);
  cold.Invalidate();
}
void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}
void Finish(TextRunnerPool::Request& request, std::size_t budget = 64) {
  while (!request.prefill_complete())
    (void)request.Prefill(budget);
}
void PromptReuseCanBeDisabledPerRequest() {
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 1);
  std::vector<TextRunnerToken> prompt{1, 2};
  {
    auto initial = pool.Acquire(prompt);
    Finish(initial);
    prompt.push_back(Generate(initial));
    (void)initial.Commit();
  }
  prompt.push_back(7);
  auto cold = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
  Expect(!cold.cache_hit() && cold.cached_prompt_tokens() == 0,
         "cache_prompt=false bypasses live and retained frontiers");
  Expect(cold.Prefill(8).consumed_tokens == prompt.size(),
         "disabled reuse processes every prompt token");
  (void)cold.Commit();
  prompt.push_back(8);
  auto retained = pool.Acquire(prompt);
  Expect(retained.cached_prompt_tokens() == prompt.size() - 1,
         "a no-reuse request can populate the cache for later requests");
  retained.Invalidate();
}
void StableChatPrefixSurvivesInterruptedFraming() {
  const TemporaryDirectory temp("gufo-component-stable-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 1 << 12,
                                        .min_checkpoint_step_tokens = 0};
  auto runner = std::make_shared<Runner>();
  const std::vector<TextRunnerToken> resumed_prompt{1, 2, 3, 50, 51, 60};
  {
    TextRunnerPool pool(runner, 1, disk);
    // {1,2,3} is stable history; {40,41} opens assistant reasoning.
    auto initial = pool.Acquire({1, 2, 3, 40, 41}, sampling::SamplingConfig{},
                                {}, {}, true, 3);
    Expect(initial.Prefill(64).consumed_tokens == 3,
           "prefill stops before mutable assistant framing");
    Finish(initial);
    (void)Generate(initial);
    (void)initial.Cancel();
    // The client omits unfinished reasoning and closes the assistant turn.
    auto resumed = pool.Acquire(resumed_prompt, sampling::SamplingConfig{}, {},
                                {}, true, 5);
    Expect(resumed.cached_prompt_tokens() == 3,
           "changed assistant framing retains all stable prompt tokens");
    resumed.Invalidate();
  }
  TextRunnerPool restarted(runner, 1, disk);
  auto restored = restarted.Acquire(resumed_prompt, sampling::SamplingConfig{},
                                    {}, {}, true, 5);
  Expect(restored.cache_disk_hit() && restored.cached_prompt_tokens() == 3,
         "interrupted stable chat prefix survives server restart");
  restored.Invalidate();
}
void WarmTurnsAdvanceTheStableCheckpoint() {
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 1);
  const auto acquire = [&](std::vector<TextRunnerToken> prompt,
                           std::size_t stable) {
    return pool.Acquire(std::move(prompt), sampling::SamplingConfig{}, {}, {},
                        true, stable);
  };
  // Cold turn: the stable boundary is 3; 40,41 is the assistant framing.
  auto first = acquire({1, 2, 3, 40, 41}, 3);
  Expect(first.Prefill(64).consumed_tokens == 3,
         "cold chat stops at its stable boundary");
  Finish(first);
  const auto reply = Generate(first);
  (void)first.Commit();

  // A warm turn replays the assistant, then a new user turn. Its stable
  // boundary is 7, past the frontier of 6 that it reuses.
  auto second = acquire({1, 2, 3, 40, 41, reply, 7, 40, 41}, 7);
  Expect(
      second.cached_prompt_tokens() == 6 && second.cache_restore_bytes() == 0,
      "retained reasoning reuses generated tokens without a restore");
  Expect(second.Prefill(64).consumed_tokens == 1,
         "warm prefill stops at the stable boundary before framing");
  Finish(second);
  const auto again = Generate(second);
  (void)second.Commit();

  auto repeated = acquire({1, 2, 3, 40, 41, reply, 7, 40, 41}, 7);
  Expect(repeated.cached_prompt_tokens() == 9 && repeated.prefill_complete(),
         "an identical prompt reuses the complete prompt checkpoint");
  Expect(Generate(repeated) == again,
         "the complete checkpoint preserves greedy selection");
  (void)repeated.Commit();

  // Dropped reasoning rewrites 40,41 at token 7, the last stable boundary.
  auto third = acquire({1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 40, 41}, 10);
  Expect(third.cached_prompt_tokens() == 7,
         "a warm turn checkpoints its own stable boundary");
  Finish(third);
  (void)Generate(third);
  (void)third.Commit();

  // Dropping reasoning again keeps advancing instead of falling back.
  auto fourth =
      acquire({1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 60, 61, 11, 40, 41}, 13);
  Expect(fourth.cached_prompt_tokens() == 10,
         "successive rewritten turns resume from the latest boundary");
  (void)fourth.Cancel();
}
void GeneratedFrontierKeepsTheCurrentRetryUnderPressure() {
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 1;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3, 4};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto expected = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kRetry));
  assert(lease->PublishSnapshot(prompt, lease->Capture()));
  const std::vector<TextRunnerToken> output{50, 51, 52, 53};
  runner->adapter->Append(state.slot, output, output);
  auto frontier = prompt;
  frontier.insert(frontier.end(), output.begin(), output.end());
  (void)lease->Commit({}, {}, frontier);
  auto peer =
      cache.Acquire(std::vector<TextRunnerToken>{90}, {}, {}, true, 0, true);
  peer->Invalidate();
  auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(retry->cached_tokens() == prompt.size());
  assert(runner->adapter->RecurrentHash(
             dynamic_cast<State&>(retry->state()).slot) == expected);
  // Reusing the exact checkpoint does not publish a new prompt snapshot.
  // It still needs the same protection when this retry finishes generating.
  runner->adapter->Append(dynamic_cast<State&>(retry->state()).slot, output,
                          output);
  (void)retry->Commit({}, {}, frontier);
  peer = cache.Acquire(std::vector<TextRunnerToken>{91}, {}, {}, true, 0, true);
  peer->Invalidate();
  auto repeated = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(repeated->cached_tokens() == prompt.size());
  repeated->Invalidate();
}
void OptionalFrontiersLeaveTheNextPromptACompleteCapture() {
  const TemporaryDirectory temp("gufo-frontier-headroom-test");
  for (bool disk_on : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->private_blocks = 2;
    runner->check_capacity = true;
    const std::optional<TextRunnerDiskCacheOptions> disk =
        disk_on ? std::optional(TextRunnerDiskCacheOptions{
                      .directory = temp.path().string(),
                      .capacity_bytes = 1 << 20,
                      .min_checkpoint_step_tokens = 0})
                : std::nullopt;
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      const std::vector<TextRunnerToken> prompt{1, 2, 3, 4};
      auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(first->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(first->TryReserveSnapshot(first->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kRetry));
      assert(first->PublishSnapshot(prompt, first->Capture()));
      const std::vector<TextRunnerToken> tail{5, 6, 7, 8};
      runner->adapter->Append(state.slot, tail, tail);
      auto frontier = prompt;
      frontier.insert(frontier.end(), tail.begin(), tail.end());
      (void)first->Commit({}, {}, frontier);
      const std::vector<TextRunnerToken> other{90, 91, 92, 93};
      auto peer = cache.Acquire(other, {}, {}, true, 0, true);
      runner->adapter->Append(dynamic_cast<State&>(peer->state()).slot, other,
                              other);
      assert(peer->TryReserveSnapshot(peer->CaptureBytes(), other.size(), false,
                                      SnapshotPurpose::kRetry));
      assert(peer->PublishSnapshot(other, peer->Capture()));
      peer->Invalidate();
      // The optional copy did not consume the last private-state block and
      // force the next unrelated prompt to evict the previous exact retry.
      auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
      assert(retry->cached_tokens() == prompt.size());
      retry->Invalidate();
    }
    if (disk_on) {
      cache::ResourceLedger ledger({1 << 24, 1 << 24, 1 << 20, 1 << 20});
      cache::DiskStore store(ledger, temp.path(), 1 << 20);
      for (const auto& entry : store.Entries())
        assert(entry.Manifest().purpose !=
               cache::CheckpointPurpose::kGenerated);
    }
  }
}
void PromptCaptureReclaimsUnusedGeneratedStateFirst() {
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 2;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3, 4};
  auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(first->TryReserveSnapshot(first->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kRetry));
  assert(first->PublishSnapshot(prompt, first->Capture()));
  const std::vector<TextRunnerToken> output{50, 51, 52, 53};
  runner->adapter->Append(state.slot, output, output);
  auto frontier = prompt;
  frontier.insert(frontier.end(), output.begin(), output.end());
  (void)first->Commit({}, {}, frontier);
  const std::vector<TextRunnerToken> other{90, 91, 92, 93};
  auto peer = cache.Acquire(other, {}, {}, true, 0, true);
  runner->adapter->Append(dynamic_cast<State&>(peer->state()).slot, other,
                          other);
  assert(peer->TryReserveSnapshot(peer->CaptureBytes(), other.size(), false,
                                  SnapshotPurpose::kRetry));
  assert(peer->PublishSnapshot(other, peer->Capture()));
  peer->Invalidate();
  auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(retry->cached_tokens() == prompt.size());
  retry->Invalidate();
}
void IdleFrontierCaptureReturnsBeforeCopyAndAdmissionWaits() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  const std::vector<TextRunnerToken> frontier{1, 2, 3, 4, 5};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  (void)runner->Prefill(dynamic_cast<TextRunnerState&>(lease->state()), prompt,
                        0, prompt.size());
  runner->Advance(dynamic_cast<TextRunnerState&>(lease->state()), 4);
  runner->Advance(dynamic_cast<TextRunnerState&>(lease->state()), 5);
  std::binary_semaphore entered(0), finish(0);
  std::atomic<unsigned> binds{};
  runner->on_bind = [&] {
    if (binds.fetch_add(1) == 0) {
      entered.release();
      finish.acquire();
    }
  };
  (void)lease->Commit({}, {}, frontier);
  // Commit returned even though its idle task cannot yet bind/copy the slot.
  entered.acquire();
  auto next = std::async(std::launch::async, [&] {
    return cache.Acquire(std::vector<TextRunnerToken>{9}, {}, {}, true, 0,
                         true);
  });
  const auto waiting = next.wait_for(std::chrono::milliseconds(20));
  finish.release();
  assert(waiting == std::future_status::timeout);
  auto peer = next.get();
  peer->Invalidate();
  auto replay = cache.Acquire(frontier, {}, {}, true, 0, true);
  assert(replay->cached_tokens() == frontier.size());
  replay->Invalidate();
}
void IdleFrontierSetupRefusalKeepsTheCompletedLiveExecution() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  const std::vector<TextRunnerToken> frontier{1, 2, 3, 4};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, frontier, frontier);
  const auto expected = runner->adapter->RecurrentHash(state.slot);
  std::atomic<unsigned> binds{};
  runner->on_bind = [&] {
    if (binds.fetch_add(1) == 0)
      throw cache::ResourceExhausted();
  };
  (void)lease->Commit({}, {}, frontier);
  auto next = cache.Acquire(frontier, {}, {}, true, 0, true);
  assert(next->cached_tokens() == frontier.size());
  assert(next->restored_snapshot_bytes() == 0);
  assert(runner->adapter->RecurrentHash(
             dynamic_cast<State&>(next->state()).slot) == expected);
  next->Invalidate();
}
// A full ledger at the end of a turn costs the session its live record, not
// the reply: Commit returns, and the next turn restores from a checkpoint.
void FullLedgerLeavesTheFrontierUnindexed() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  const std::vector<TextRunnerToken> frontier{1, 2, 3, 4};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, frontier, frontier);
  // Nothing is retained, so the reclaim finds nothing to free.
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  runner->ledger->FailAfter(cache::LedgerStep::kReserve, 0);
  (void)lease->Commit({}, {}, frontier);
  runner->ledger->ClearFaults();
  // Acquire waits for the idle frontier worker, which may log too.
  auto next = cache.Acquire(frontier, {}, {}, true, 0, true);
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  assert(output.str().find("event=live_frontier_refused reason=allocation "
                           "tokens=4") != std::string::npos);
  assert(next->cached_tokens() == frontier.size());
  assert(next->restored_snapshot_bytes() != 0);
  next->Invalidate();
}
// When the reclaim frees a record, the insert is retried and the frontier
// stays live. The injected fault is one-shot, so this checks the retry, not
// how many bytes the reclaim freed.
void FullLedgerReclaimsForTheLiveFrontier() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  const std::vector<TextRunnerToken> frontier{1, 2, 3, 4};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
  const auto tail = std::span(frontier).subspan(prompt.size());
  runner->adapter->Append(state.slot, tail, tail);
  const auto expected = runner->adapter->RecurrentHash(state.slot);
  runner->ledger->FailAfter(cache::LedgerStep::kReserve, 0);
  (void)lease->Commit({}, {}, frontier);
  runner->ledger->ClearFaults();
  auto next = cache.Acquire(frontier, {}, {}, true, 0, true);
  assert(next->cached_tokens() == frontier.size());
  assert(next->restored_snapshot_bytes() == 0);
  assert(runner->adapter->RecurrentHash(
             dynamic_cast<State&>(next->state()).slot) == expected);
  next->Invalidate();
}
// A capture larger than the RAM budget goes to disk only. A full ledger when
// it is published refuses the disk write, not the reply. In this fake the
// frontier's tokens cost as many bytes as its rows, so the live record and the
// idle worker's frontier write are refused too, and the next turn prefills.
void FullLedgerRefusesTheDiskWriteNotTheReply() {
  const TemporaryDirectory temp("gufo-full-ledger-persist");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 2;
  runner->rows_per_chunk = 4096;
  constexpr std::size_t kRam = 448 << 10;
  ComponentTextCache cache(runner, 1, kRam, disk);
  std::vector<TextRunnerToken> prompt(65536);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto frontier = prompt;
  frontier.push_back(7);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto bytes = lease->CaptureBytes();
  assert(bytes > kRam);
  assert(lease->TryReserveSnapshot(bytes, prompt.size(), false,
                                   SnapshotPurpose::kContinuation, prompt));
  auto snapshot = lease->Capture();
  assert(snapshot);
  const auto tail = std::span(frontier).subspan(prompt.size());
  runner->adapter->Append(state.slot, tail, tail);
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  runner->ledger->FailAfter(cache::LedgerStep::kReserve, 0);
  (void)lease->Commit(prompt, std::move(snapshot), frontier);
  runner->ledger->ClearFaults();
  auto next = cache.Acquire(frontier, {}, {}, true, 0, true);
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=persistence_refused reason=allocation "
                  "tokens=65536") != std::string::npos);
  assert(log.find("event=live_frontier_refused reason=allocation "
                  "tokens=65537") != std::string::npos);
  assert(next->cached_tokens() == 0);
  next->Invalidate();
}
void GeneratedFrontierSurvivesReassignmentAndRestart() {
  for (const bool disk_on : {false, true}) {
    const TemporaryDirectory temp("gufo-generated-frontier");
    const auto disk = disk_on ? std::optional<TextRunnerDiskCacheOptions>(
                                    {.directory = temp.path().string(),
                                     .capacity_bytes = 1 << 20,
                                     .min_checkpoint_step_tokens = 2048})
                              : std::nullopt;
    auto runner = std::make_shared<Runner>();
    runner->alignment = 4;
    const std::vector<TextRunnerToken> prompt{1, 2, 3, 4};
    const std::vector<TextRunnerToken> frontier{1, 2, 3, 4, 50, 51, 52};
    auto continuation = frontier;
    continuation.push_back(60);
    std::uint64_t expected{};
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size()));
      assert(lease->PublishSnapshot(prompt, lease->Capture()));
      const auto generated = std::span(frontier).subspan(prompt.size());
      runner->adapter->Append(state.slot, generated, generated);
      expected = runner->adapter->RecurrentHash(state.slot);
      (void)lease->Commit({}, {}, frontier);
      lease.reset();
      // With one slot this destroys the live frontier. Its retained copy must
      // still include the output, even though it is below the disk step.
      auto peer = cache.Acquire(std::vector<TextRunnerToken>{90, 91}, {}, {},
                                true, 0, true);
      peer->Invalidate();
      auto resumed = cache.Acquire(continuation, {}, {}, true, 0, true);
      assert(resumed->cached_tokens() == frontier.size());
      auto& restored = dynamic_cast<State&>(resumed->state());
      assert(runner->adapter->RecurrentHash(restored.slot) == expected);
      resumed->Invalidate();
    }
    if (disk_on) {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      auto resumed = cache.Acquire(continuation, {}, {}, true, 0, true);
      assert(resumed->restored_from_disk());
      assert(resumed->cached_tokens() == frontier.size());
      auto& restored = dynamic_cast<State&>(resumed->state());
      assert(runner->adapter->RecurrentHash(restored.slot) == expected);
      resumed->Invalidate();
    }
  }
}
void FullChatCheckpointRestoresWithoutSuffixPrefill() {
  const TemporaryDirectory temp("gufo-component-full-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 1 << 12,
                                        .min_checkpoint_step_tokens = 0};
  const std::vector<TextRunnerToken> prompt{1, 2, 3, 40, 41};
  auto runner = std::make_shared<Runner>();
  TextRunnerToken token{};
  {
    TextRunnerPool writer(runner, 1, disk);
    auto first =
        writer.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 3);
    Finish(first);
    token = Generate(first);
    (void)first.Commit();
  }
  TextRunnerPool reader(runner, 1, disk);
  auto exact =
      reader.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 3);
  Expect(exact.cache_disk_hit() &&
             exact.cached_prompt_tokens() == prompt.size() &&
             exact.prefill_complete(),
         "disk restores the exact prompt instead of recomputing its suffix");
  Expect(Generate(exact) == token, "a disk restore selects the same token");
  (void)exact.Commit();
  auto repeated =
      reader.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 3);
  Expect(!repeated.cache_disk_hit() && repeated.prefill_complete(),
         "a disk-restored prompt is retained for cheap RAM retries");
  (void)repeated.Commit();
  auto changed = reader.Acquire({1, 2, 3, 50, 51, 60},
                                sampling::SamplingConfig{}, {}, {}, true, 5);
  Expect(changed.cached_prompt_tokens() == 3,
         "the earlier fallback survives exact full-prompt restoration");
  changed.Invalidate();
}
void GeneratedFrontierForksBeforeMutation() {
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 2);
  std::vector<TextRunnerToken> root{1, 2, 3, 4};
  {
    auto first = pool.Acquire(root);
    Finish(first);
    root.push_back(Generate(first));
    (void)first.Commit();
  }
  auto left = root, right = root;
  left.push_back(5);
  right.push_back(6);
  auto first = pool.Acquire(left);
  auto second = pool.Acquire(right);
  // One fork continues live; its peer restores the exact generated frontier.
  Expect(first.cached_prompt_tokens() == root.size() &&
             first.cache_restore_bytes() == 0,
         "the first fork continues the live generated frontier");
  Expect(second.cached_prompt_tokens() == root.size() &&
             second.cache_restore_bytes() > 0,
         "the peer restores the retained generated frontier");
  Expect(first.Prefill(64).consumed_tokens == 1 &&
             second.Prefill(64).consumed_tokens == 1,
         "each fork prefills only what its frontier lacks");
  first.Invalidate();
  second.Invalidate();
  auto branch = pool.Acquire({1, 2, 3, 4, 7});
  Expect(branch.cached_prompt_tokens() == 4,
         "freezing a generated frontier preserves the prompt branch");
  branch.Invalidate();
}
void InterruptedPrefillRetainsOnlyItsEntryFrontier() {
  class InterruptedRunner final : public Runner {
  public:
    explicit InterruptedRunner(bool& cancelled) : cancelled_(cancelled) {}
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.capabilities.partial_prefill_retention = true;
      descriptor.capabilities.prefill_rollback = rollback;
      return descriptor;
    }
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      if (!offset)
        return Runner::Prefill(state, prompt, offset, budget);
      cancelled_ = cancel;
      return {.consumed_tokens = consumed, .interrupted = true};
    }
    bool rollback{true}, cancel{true};
    std::size_t consumed{};

  private:
    bool& cancelled_;
  };
  for (int scenario = 0; scenario < 4; ++scenario) {
    bool cancelled = false;
    auto runner = std::make_shared<InterruptedRunner>(cancelled);
    runner->rollback = scenario != 1;
    runner->cancel = scenario != 2;
    runner->consumed = scenario == 3 ? 1 : 0;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(
        {1, 2, 3, 4, 5, 6}, sampling::SamplingConfig{},
        [&] { return cancelled; }, {}, true, 5);
    Expect(request.Prefill(4).consumed_tokens == 4,
           "a completed chunk precedes the interrupted pass");
    std::string error;
    try {
      (void)request.Prefill(2);
    } catch (const std::runtime_error& failure) {
      error = failure.what();
    }
    Expect(error == (scenario == 0 ? "generation cancelled"
                                   : "invalid interrupted prefill frontier"),
           "only a cancelled, rolled-back pass may retain its entry frontier");
    (void)request.Cancel();
    cancelled = false;
    auto resumed = pool.Acquire({1, 2, 3, 4, 5, 6, 7});
    Expect(resumed.cached_prompt_tokens() == (scenario == 0 ? 4 : 0),
           "invalid interrupted state must never become a cache hit");
    resumed.Invalidate();
  }
}
// A runner whose later pass is cancelled returns the passes before it, as
// their separate steps would have (Qwen27). A step that then stops at an
// in-pass prompt target keeps that capture, as a step ending there does.
void InPassPromptTargetSurvivesACancelledLaterPass() {
  class CancelAfterTarget final : public Runner {
  public:
    explicit CancelAfterTarget(bool& cancelled) : cancelled_(cancelled) {}
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.capabilities.partial_prefill_retention = true;
      descriptor.capabilities.prefill_rollback = true;
      return descriptor;
    }
    TextPrefillStep Prefill(TextRunnerState& state,
                            std::span<const TextRunnerToken> prompt,
                            std::size_t offset,
                            std::size_t budget) const override {
      if (offset == 0 || !armed)
        return Runner::Prefill(state, prompt, offset, budget);
      armed = false;
      cancelled_ = true;
      return {.interrupted = true};
    }
    TextPrefillStep PrefillThrough(
        TextRunnerState& state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t budget,
        std::span<const std::size_t> boundaries,
        const InPassConsumer& consume) const override {
      if (!armed)
        return Runner::PrefillThrough(state, prompt, offset, budget, boundaries,
                                      consume);
      auto& s = dynamic_cast<State&>(state);
      const auto head = prompt.subspan(offset, boundaries.front() - offset);
      s.adapter.Append(s.slot, head, head);
      consume(0);
      armed = false;
      cancelled_ = true;
      return {.consumed_tokens = boundaries.front() - offset};
    }
    mutable bool armed{true};

  private:
    bool& cancelled_;
  };
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto branch = prompt;
  branch.back() = 999;
  auto unrelated = prompt;
  unrelated.front() = 777;
  // Without in-pass checkpoints the step ends at the target instead.
  for (const bool in_pass : {false, true}) {
    bool cancelled = false;
    auto runner = std::make_shared<CancelAfterTarget>(cancelled);
    runner->in_pass = in_pass;
    TextRunnerPool pool(runner, 1);
    {
      auto request =
          pool.Acquire(prompt, {}, [&] { return cancelled; }, {}, true, 35);
      std::string error;
      try {
        Expect(request.Prefill(64).consumed_tokens == 35,
               "the step keeps the passes before the cancelled one");
        (void)request.Prefill(64);
      } catch (const std::runtime_error& failure) {
        error = failure.what();
      }
      Expect(error == "generation cancelled", "the request is cancelled");
      (void)request.Cancel();
    }
    cancelled = false;
    // Replace the execution slot so only immutable checkpoints can serve.
    auto replacement = pool.Acquire(unrelated, {}, {}, {}, true, 0);
    Prefill(replacement);
    (void)replacement.Commit();
    auto resend = pool.Acquire(branch, {}, {}, {}, true, 35);
    Expect(resend.cached_prompt_tokens() == 35,
           "a cancelled step keeps the prompt target it stopped at");
    resend.Invalidate();
  }
}
void EditBoundariesSurviveActualBackingPressure() {
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 4;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const auto capture = [](auto& lease, const auto& tokens,
                          SnapshotPurpose purpose) {
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, purpose, {}));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
  };
  for (TextRunnerToken family = 100; family < 104; ++family) {
    std::vector<TextRunnerToken> tokens(12, family);
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, tokens, tokens);
    capture(lease, tokens, SnapshotPurpose::kContinuation);
    (void)lease->Commit({}, {}, tokens);
  }
  std::vector<TextRunnerToken> prompt(12);
  std::iota(prompt.begin(), prompt.end(), 1);
  {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    for (std::size_t end : {4U, 8U, 12U}) {
      const auto piece = std::span(prompt).subspan(end - 4, 4);
      runner->adapter->Append(state.slot, piece, piece);
      std::vector<TextRunnerToken> prefix(prompt.begin(), prompt.begin() + end);
      capture(lease, prefix,
              end == prompt.size() ? SnapshotPurpose::kContinuation
                                   : SnapshotPurpose::kHistory);
    }
    (void)lease->Commit({}, {}, prompt);
  }
  for (std::size_t edit : {5U, 9U}) {
    auto branch = prompt;
    branch[edit] += 1000;
    auto lease = cache.Acquire(branch, {}, {}, true, 0, true);
    const auto cached = edit < 8 ? 4U : 8U;
    assert(lease->cached_tokens() == cached);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(branch).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    const auto restored_hash = runner->adapter->RecurrentHash(state.slot);
    auto cold_runner = std::make_shared<Runner>();
    ComponentTextCache cold(cold_runner, 1, 1 << 22, {});
    auto control = cold.Acquire(branch, {}, {}, false, 0, true);
    auto& control_state = dynamic_cast<State&>(control->state());
    cold_runner->adapter->Append(control_state.slot, branch, branch);
    assert(restored_hash ==
           cold_runner->adapter->RecurrentHash(control_state.slot));
  }
}
void ReusedConversationOutlivesOneUseRequests() {
  // Backing holds three private states. A continued conversation keeps its
  // latest boundary while newer one-use requests replace each other.
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 3;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     {}));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
    (void)lease->Commit({}, {}, tokens);
    return cached;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  assert(turn(conversation) == 0);
  conversation.resize(16, 8);
  assert(turn(conversation) == 12);
  for (TextRunnerToken other = 100; other < 103; ++other)
    assert(turn(std::vector<TextRunnerToken>(12, other)) == 0);
  conversation.push_back(9);
  assert(turn(conversation) == 16);
}
void RestartAndCorruption() {
  const TemporaryDirectory temp("gufo-component-serving-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  TextRunnerToken token;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(prompt);
    Prefill(first);
    token = Generate(first);
    (void)first.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retry = pool.Acquire(prompt);
    assert(retry.cache_disk_hit());
    assert(retry.cached_prompt_tokens() == prompt.size());
    assert(Generate(retry) == token);
    (void)retry.Commit();
  }
  for (const auto& kind : {"chunks", "private"}) {
    for (const auto& file :
         std::filesystem::directory_iterator(directory / "v2" / kind)) {
      std::fstream bytes(file.path(),
                         std::ios::in | std::ios::out | std::ios::binary);
      char byte;
      bytes.read(&byte, 1);
      byte ^= 0x5a;
      bytes.seekp(0);
      bytes.write(&byte, 1);
    }
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto corrupted = pool.Acquire(prompt);
    assert(!corrupted.cache_hit());
    Prefill(corrupted);
    assert(Generate(corrupted) == token);
    corrupted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
// --cache-events: a write-through checkpoint has one content id in RAM and
// on disk, the disk tier's ids survive a restart (the key lives in the
// directory), and a restore recaptured into RAM gets the disk copy's id
// again although its CheckpointId is new.
void CacheEventsFollowBothTiersAcrossRestart() {
  const TemporaryDirectory temp("gufo-cache-events-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  using IdSet = std::set<cache::ContentId>;
  const auto stored = [](const cache::CheckpointEventLog& log,
                         cache::CheckpointTier tier) {
    IdSet ids;
    for (const auto& event : log.Since(0, SIZE_MAX).events)
      if (event.kind == cache::CheckpointEventKind::kStored &&
          event.tier == tier)
        ids.insert(event.id);
    return ids;
  };
  const auto overlap = [](const IdSet& a, const IdSet& b) {
    return std::ranges::any_of(a,
                               [&](const auto& id) { return b.contains(id); });
  };
  IdSet first_disk;
  {
    auto log = std::make_shared<cache::CheckpointEventLog>();
    cache::CheckpointEventLog::SetActive(log);
    {
      auto runner = std::make_shared<Runner>();
      TextRunnerPool pool(runner, 1, disk);
      auto first = pool.Acquire(prompt);
      Prefill(first);
      (void)Generate(first);
      (void)first.Commit();
    }
    cache::CheckpointEventLog::SetActive(nullptr);
    first_disk = stored(*log, cache::CheckpointTier::kDisk);
    assert(!first_disk.empty());
    assert(overlap(stored(*log, cache::CheckpointTier::kRam), first_disk));
    // The cache went away: one CacheCleared, nothing listed.
    const auto events = log->Since(0, SIZE_MAX).events;
    assert(events.back().kind == cache::CheckpointEventKind::kCleared);
    assert(log->List().entries.empty());
  }
  assert(std::filesystem::file_size(directory / "cache-events.key") == 32);
  auto log = std::make_shared<cache::CheckpointEventLog>();
  cache::CheckpointEventLog::SetActive(log);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    // Recovery lists the disk tier under the same ids.
    IdSet recovered;
    for (const auto& entry : log->List().entries) {
      assert(entry.tier == cache::CheckpointTier::kDisk);
      recovered.insert(entry.id);
    }
    assert(recovered == first_disk);
    auto retry = pool.Acquire(prompt);
    assert(retry.cache_disk_hit());
    (void)Generate(retry);
    (void)retry.Commit();
    assert(overlap(stored(*log, cache::CheckpointTier::kRam), first_disk));
  }
  cache::CheckpointEventLog::SetActive(nullptr);
  std::filesystem::remove_all(directory);
}
void FailedCaptureKeepsPublishedBoundary() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(42);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, std::span(prompt).first(40),
                          std::span(prompt).first(40));
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 40, false,
                                   SnapshotPurpose::kContinuation, {}));
  std::shared_ptr<const ContinuationSnapshot> snapshot = lease->Capture();
  assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 40}, snapshot,
                                false));
  snapshot.reset();
  runner->adapter->Append(state.slot, std::span(prompt).last(2),
                          std::span(prompt).last(2));
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 42, false,
                                   SnapshotPurpose::kContinuation, {}));
  runner->adapter->FailNextTransfer();
  bool failed = false;
  try {
    (void)lease->Capture();
  } catch (const std::runtime_error&) {
    failed = true;
  }
  assert(failed);
  lease->Invalidate();
  auto restored =
      cache.Acquire(std::span(prompt).first(40), {}, {}, true, 0, true);
  assert(restored->cached_tokens() == 40);
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
}
void BackingPressureKeepsSharedPrefix(bool capacity_check = false) {
  struct PressureRunner final : Runner {
    bool capacity_check{};
    mutable std::size_t inherited_boundary{}, recopied_prefixes{},
        rejected_plans{}, failed_allocations{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->allocate = [this, allocate = std::move(resources->allocate)](
                                const cache::PayloadRequest& request) {
        if (request.category == cache::ResourceCategory::kBackingAssigned &&
            request.first < inherited_boundary)
          ++recopied_prefixes;
        try {
          return allocate(request);
        } catch (const cache::ResourceExhausted&) {
          ++failed_allocations;
          throw;
        }
      };
      if (capacity_check)
        resources->can_capture = [this, &ledger](auto payloads) {
          const bool needs_private =
              std::ranges::any_of(payloads, [](const auto& payload) {
                return payload.category ==
                       cache::ResourceCategory::kPrivateState;
              });
          const bool fits = !needs_private ||
                            !ledger.Snapshot().bytes[static_cast<std::size_t>(
                                cache::ResourceCategory::kPrivateState)];
          rejected_plans += !fits;
          return fits;
        };
      return resources;
    }
  };
  auto runner = std::make_shared<PressureRunner>();
  runner->capacity_check = capacity_check;
  // The next private frontier cannot fit until the old checkpoint is evicted.
  runner->private_blocks = 1;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(80);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, std::span(prompt).first(64),
                          std::span(prompt).first(64));
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 64, false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 64},
                                lease->Capture(), false));
  runner->inherited_boundary = 64;
  runner->adapter->Append(state.slot, std::span(prompt).subspan(64),
                          std::span(prompt).subspan(64));
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
  assert(!runner->recopied_prefixes);
  if (capacity_check)
    assert(runner->rejected_plans && !runner->failed_allocations);
  else
    assert(runner->failed_allocations);
  assert(!lease->HasSnapshotFor(std::span(prompt).first(64)));
  lease->Invalidate();
  auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(restored->cached_tokens() == prompt.size());
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
}
void FragmentedBackingKeepsCompletePrompt() {
  struct FragmentedRunner final : Runner {
    mutable std::size_t failed_allocations{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      struct Pool {
        std::array<cache::ResourceCharge, 6> pages;
        std::array<cache::ResourceCharge, 2> occupied;
        std::shared_ptr<std::array<std::byte, 96>> data =
            std::make_shared<std::array<std::byte, 96>>();
      };
      auto pool = std::make_shared<Pool>();
      for (auto& page : pool->pages)
        page =
            ledger.Reserve(cache::ResourceCategory::kBackingFree, 16).Convert();
      for (std::size_t i = 0; i < pool->occupied.size(); ++i)
        pool->occupied[i] =
            pool->pages[2 + 2 * i]
                .ReserveBacking(cache::ResourceCategory::kPrivateState)
                .Convert();
      // Free runs have sizes 32, 16, 16. Two 16-byte row captures followed
      // by the 32-byte state cannot fit with first-fit allocation, despite
      // sufficient total space. The existing occupied pages cannot be evicted.
      resources->owner = pool;
      resources->allocate = [this, pool](const cache::PayloadRequest& request) {
        const auto count = (request.bytes + 15) / 16;
        const auto first =
            cache::ResourceCharge::FindFreeBacking(pool->pages, count);
        if (first == pool->pages.size()) {
          ++failed_allocations;
          throw cache::ResourceExhausted();
        }
        auto reservation = std::make_shared<cache::ResourceReservation>(
            cache::ResourceCharge::ReserveBacking(
                std::span(pool->pages).subspan(first, count),
                request.category));
        auto bytes = std::span(*pool->data).subspan(first * 16, count * 16);
        auto owner = std::shared_ptr<const void>(pool->data, bytes.data());
        return ComponentCaptureBuffer{bytes,
                                      [reservation, owner] {
                                        return cache::Payload::Committed(
                                            reservation->Convert(), owner);
                                      },
                                      pool->data.get(),
                                      {}};
      };
      return resources;
    }
  };
  auto runner = std::make_shared<FragmentedRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13};
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  std::unique_ptr<ContinuationSnapshot> snapshot;
  try {
    snapshot = lease->Capture();
  } catch (const cache::ResourceExhausted&) {
  }
  assert(snapshot && "fragmented backing rejected a complete prompt");
  assert(lease->PublishSnapshot(prompt, std::move(snapshot), false));
  assert(!runner->failed_allocations);
  lease->Invalidate();
  auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(restored->cached_tokens() == prompt.size());
  auto& restored_state = dynamic_cast<State&>(restored->state());
  assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
  const TextRunnerToken next = 99;
  runner->adapter->Append(restored_state.slot, {&next, 1}, {&next, 1});
}
void DiskBudgetEvictsAnUnpinnedConversation() {
  const TemporaryDirectory temp("gufo-component-budget-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1024,
                                        .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  auto second_frontier = second;
  for (const auto& prompt : {first, second}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    const auto generated = Generate(request);
    if (prompt == second)
      second_frontier.push_back(generated);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retained = pool.Acquire(second_frontier);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
// A log sink that hands each write, a whole line (Logger::Log), to `watch`.
// `watch` runs under the logger's lock, so it must not log.
class WatchedLog final : public std::stringbuf {
public:
  explicit WatchedLog(std::function<void(std::string_view)> watch)
      : watch_(std::move(watch)) {}

protected:
  std::streamsize xsputn(const char* text, std::streamsize count) override {
    if (watch_)
      watch_(std::string_view(text, static_cast<std::size_t>(count)));
    return std::stringbuf::xsputn(text, count);
  }

private:
  std::function<void(std::string_view)> watch_;
};
// Runs `run` with the cache log captured at info level and returns the log.
// `watch` sees each line as it is logged.
template<typename Run>
std::string CaptureCacheLog(const Run& run,
                            std::function<void(std::string_view)> watch = {}) {
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  WatchedLog output(std::move(watch));
  auto* previous_sink = std::clog.rdbuf(&output);
  try {
    run();
  } catch (...) {
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    throw;
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  return output.str();
}
// The log lines that contain `needle`.
std::vector<std::string> LogLines(const std::string& log,
                                  std::string_view needle) {
  std::vector<std::string> lines;
  std::istringstream input(log);
  for (std::string line; std::getline(input, line);)
    if (line.find(needle) != std::string::npos)
      lines.push_back(line);
  return lines;
}
std::uintmax_t ManagedBytes(const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::recursive_directory_iterator(directory / "v2"))
    if (file.is_regular_file())
      bytes += file.file_size();
  return bytes;
}
void UnpersistedRequestStaysOffDisk() {
  const TemporaryDirectory temp("gufo-component-unpersisted-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto acquire = [&](TextRunnerPool& pool, bool persist) {
    return pool.Acquire(prompt, {}, {}, {}, true, 0, true, persist);
  };
  TextRunnerToken token;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = acquire(pool, false);
    Prefill(first);
    token = Generate(first);
    assert(first.Commit().disk_queued_bytes == 0);
    // The RAM cache still serves the prompt within this process.
    auto again = acquire(pool, false);
    assert(again.cache_hit() && !again.cache_disk_hit());
    assert(again.cached_prompt_tokens() == prompt.size());
    again.Invalidate();
  }
  assert(ManagedBytes(directory) == 0);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto cold = acquire(pool, true);
    assert(!cold.cache_hit());
    Prefill(cold);
    assert(Generate(cold) == token);
    assert(cold.Commit().disk_queued_bytes > 0);
  }
  assert(ManagedBytes(directory) > 0);
  {
    // Reading what other requests stored is allowed.
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto reader = acquire(pool, false);
    assert(reader.cache_disk_hit());
    assert(reader.cached_prompt_tokens() == prompt.size());
    reader.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void UnpersistedOverRamCaptureIsRefused() {
  // A checkpoint larger than the RAM budget would be staged for disk only.
  // A request that stays off disk refuses it instead.
  const TemporaryDirectory temp("gufo-component-unpersisted-over-ram-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 2;
  runner->rows_per_chunk = 4096;
  constexpr std::size_t kRam = 448 << 10;
  {
    ComponentTextCache cache(runner, 1, kRam, disk);
    std::vector<TextRunnerToken> prompt(65536);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, false);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    const auto bytes = lease->CaptureBytes();
    assert(bytes > kRam);
    assert(lease->TryReserveSnapshot(bytes, prompt.size(), false,
                                     SnapshotPurpose::kContinuation, prompt));
    bool refused = false;
    try {
      (void)lease->Capture();
    } catch (const cache::ResourceExhausted&) {
      refused = true;
    }
    assert(refused);
    lease->Invalidate();
  }
  assert(ManagedBytes(directory) == 0);
  std::filesystem::remove_all(directory);
}
void UncapturedRequestReusesWithoutCapturing() {
  const TemporaryDirectory temp("gufo-component-uncaptured-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  const std::vector<TextRunnerToken> prefix{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<TextRunnerToken> turn_a{10, 11, 12, 13, 14, 15,
                                            16, 17, 18, 19, 20, 21};
  const std::vector<TextRunnerToken> turn_b{10, 11, 12, 13, 14, 15,
                                            16, 17, 18, 30, 31, 32};
  const std::vector<TextRunnerToken> unseen{40, 41, 42, 43, 44, 45, 46, 47, 48};
  const auto acquire = [](TextRunnerPool& pool,
                          const std::vector<TextRunnerToken>& prompt,
                          bool capture) {
    return pool.Acquire(prompt, {}, {}, {}, true, 0, true, true, nullptr, {}, 0,
                        capture);
  };
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto cold = acquire(pool, prefix, false);
    assert(!cold.cache_hit());
    Prefill(cold);
    (void)Generate(cold);
    const auto cold_commit = cold.Commit();
    assert(cold_commit.snapshot_bytes == 0 &&
           cold_commit.disk_queued_bytes == 0);
    assert(pool.CachedPrefixTokens(prefix, nullptr) == 0);
    // Nothing was retained in RAM or as an idle live frontier.
    auto again = acquire(pool, prefix, false);
    assert(!again.cache_hit() && again.cached_prompt_tokens() == 0);
    again.Invalidate();
  }
  assert(ManagedBytes(directory) == 0);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    // Seed a shared prefix normally (RAM + disk).
    auto seed = acquire(pool, prefix, true);
    Prefill(seed);
    (void)Generate(seed);
    assert(seed.Commit().disk_queued_bytes > 0);
    assert(pool.CachedPrefixTokens(prefix, nullptr) == prefix.size());

    // Read-only turns reuse the prefix without capturing their own tails.
    auto ro_a = acquire(pool, turn_a, false);
    assert(ro_a.cache_hit() && !ro_a.cache_disk_hit());
    assert(ro_a.cached_prompt_tokens() == prefix.size());
    assert(ro_a.ShareCheckpoint(turn_a.size() - 1) == 0);
    Prefill(ro_a);
    (void)Generate(ro_a);
    const auto ro_commit = ro_a.Commit();
    assert(ro_commit.snapshot_bytes == 0 && ro_commit.disk_queued_bytes == 0);
    assert(pool.CachedPrefixTokens(turn_a, nullptr) == prefix.size());

    // Subsequent read-only turn still hits the untouched shared prefix.
    auto ro_b = acquire(pool, turn_b, false);
    assert(ro_b.cache_hit() && ro_b.cached_prompt_tokens() == prefix.size());
    ro_b.Invalidate();

    // Cancelling a read-only request also retains nothing.
    auto cancelled = acquire(pool, unseen, false);
    Prefill(cancelled);
    const auto cancel_commit = cancelled.Cancel();
    assert(cancel_commit.snapshot_bytes == 0 &&
           cancel_commit.disk_queued_bytes == 0 &&
           cancel_commit.component_cache);
    assert(pool.CachedPrefixTokens(unseen, nullptr) == 0);
  }
  const auto persisted_bytes = ManagedBytes(directory);
  assert(persisted_bytes > 0);
  {
    // After restart, read-only requests can still restore from disk without
    // capturing into RAM or queueing new disk writes.
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto disk_reader = acquire(pool, turn_a, false);
    assert(disk_reader.cache_disk_hit());
    assert(disk_reader.cached_prompt_tokens() == prefix.size());
    Prefill(disk_reader);
    (void)Generate(disk_reader);
    const auto commit = disk_reader.Commit();
    assert(commit.snapshot_bytes == 0 && commit.disk_queued_bytes == 0);
    // The response still reports what the read-only request reused.
    assert(commit.component_cache &&
           commit.component_cache->selected == prefix.size() &&
           commit.component_cache->restored_bytes > 0 &&
           commit.component_cache->captures == 0);
    assert(pool.CachedPrefixTokens(turn_a, nullptr) == prefix.size());
    // Neither the restored prefix nor the new suffix was captured into RAM.
    auto disk_reader_again = acquire(pool, turn_a, false);
    assert(disk_reader_again.cache_disk_hit());
    assert(disk_reader_again.cached_prompt_tokens() == prefix.size());
    disk_reader_again.Invalidate();
  }
  assert(ManagedBytes(directory) == persisted_bytes);
  std::filesystem::remove_all(directory);
}
void UncapturedRequestSkipsPromptCheckpoints() {
  // The stable boundary plans a prompt checkpoint: a capturing request ends a
  // prefill pass there and keeps it in RAM and on disk; a read-only one
  // prefills in one pass and keeps neither.
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto branch = prompt;
  branch.back() = 999;
  for (const bool capture : {true, false}) {
    const TemporaryDirectory temp("gufo-component-uncaptured-prompt-test");
    const std::filesystem::path directory = temp.path();
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 20,
                                          .min_checkpoint_step_tokens = 1};
    {
      auto runner = std::make_shared<Runner>();
      TextRunnerPool pool(runner, 2, disk);
      auto request = pool.Acquire(prompt, {}, {}, {}, true, 35, true, true,
                                  nullptr, {}, 0, capture);
      while (!request.prefill_complete())
        (void)request.Prefill(64);
      assert(runner->pass_ends == (capture ? std::vector<std::size_t>{35, 40}
                                           : std::vector<std::size_t>{40}));
      (void)Generate(request);
      const auto commit = request.Commit();
      assert(capture ||
             (commit.snapshot_bytes == 0 && commit.disk_queued_bytes == 0));
      assert(pool.CachedPrefixTokens(branch, nullptr) == (capture ? 35 : 0));
    }
    assert(capture == (ManagedBytes(directory) > 0));
    std::filesystem::remove_all(directory);
  }
}
void UncapturedRequestKeepsAnotherConversationsLiveFrontier() {
  // A read-only side request that replays a conversation must not consume
  // that conversation's idle live frontier: it would end with no frontier,
  // and the conversation's next turn would lose its live continuation.
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens,
                        bool capture, ComponentTextCache* in = nullptr) {
    auto lease = (in ? *in : cache)
                     .Acquire(tokens, {}, {}, true, 0, true, true, 0, nullptr,
                              {}, 0, nullptr, capture);
    const auto live = lease->cache_hit() && !lease->restored_snapshot_bytes();
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return live ? cached : 0;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  (void)turn(conversation, true);
  auto side = conversation;
  side.push_back(9);
  (void)turn(side, false);
  const auto frontier = conversation.size();
  conversation.push_back(8);
  assert(turn(conversation, true) == frontier);
  // With one slot the read-only request takes that frontier cold anyway, so
  // it continues it in place instead of recomputing it.
  ComponentTextCache single(runner, 1, 1 << 22, {});
  (void)turn(conversation, true, &single);
  side = conversation;
  side.push_back(9);
  assert(turn(side, false, &single) == conversation.size());
}
void DiskMetadataAllowanceRetiresOlderConversations() {
  // Over the allowance, each publication retires older disk checkpoints
  // instead of filling the ledger, and never itself (#1329).
  const TemporaryDirectory temp("gufo-component-metadata-allowance-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  const auto logged = [](const auto& run) {
    const auto previous_level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    std::ostringstream output;
    auto* previous_sink = std::clog.rdbuf(output.rdbuf());
    run();
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    return output.str();
  };
  // Each conversation's checkpoint publishes before the next one's acquire,
  // so the order of acquires and publications does not depend on timing.
  std::mutex published_mutex;
  std::condition_variable published_changed;
  std::size_t publications{};
  const auto published = CaptureCacheLog(
      [&] {
        // Startup orphan reclamation holds the store lock on a worker, and a
        // publication's retirement only tries that lock: join it first.
        cache::DiskStore* store{};
        const ComponentTextCache::DiskMetadataTesting allowance(
            1, [&](cache::DiskStore& recovered) { store = &recovered; });
        auto runner = std::make_shared<Runner>();
        ComponentTextCache cache(runner, 1, 1 << 22, disk);
        assert(store);
        store->WaitForReclamation();
        std::size_t expected{};
        for (const auto& prompt : {first, second}) {
          auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
          auto& state = dynamic_cast<State&>(lease->state());
          runner->adapter->Append(state.slot, prompt, prompt);
          assert(lease->TryReserveSnapshot(
              lease->CaptureBytes(), prompt.size(), false,
              SnapshotPurpose::kContinuation, prompt));
          auto snapshot = lease->Capture();
          assert(snapshot);
          (void)lease->Commit(prompt, std::move(snapshot), prompt);
          lease.reset();
          std::unique_lock lock(published_mutex);
          const bool done = published_changed.wait_for(
              lock, kDiskWriteHang, [&] { return publications > expected; });
          assert(done);
          expected = publications;
        }
      },
      [&](std::string_view line) {
        if (line.find("event=published tokens=9 ") == std::string_view::npos)
          return;
        const std::lock_guard lock(published_mutex);
        ++publications;
        published_changed.notify_all();
      });
  assert(published.find("disk_metadata_allowance_bytes=1 ") !=
         std::string::npos);
  assert(published.find("event=disk_entry_evicted reason=metadata tokens=9") !=
         std::string::npos);
  assert(published.find("event=capture_refused") == std::string::npos);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  // Recovered checkpoints that are pinned stay over the allowance and warn.
  const auto pinned = logged([&] {
    std::vector<cache::DiskReadPin> pins;
    const ComponentTextCache::DiskMetadataTesting allowance(
        1, [&](cache::DiskStore& store) {
          for (const auto& entry : store.Entries())
            pins.push_back(store.Pin(entry.Manifest().checkpoint));
        });
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    assert(pins.size() == 1 && pins.front());
    pins.clear();
  });
  assert(pinned.find("event=disk_evicted reason=metadata") ==
         std::string::npos);
  assert(pinned.find("event=disk_over_metadata_allowance metadata_bytes=") !=
         std::string::npos);
  assert(pinned.find(" allowance_bytes=1") != std::string::npos);
  // Unpinned, recovered checkpoints over the allowance retire at startup.
  const auto recovered = logged([&] {
    const ComponentTextCache::DiskMetadataTesting allowance(1);
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
  });
  assert(recovered.find("event=disk_evicted reason=metadata entries=1 "
                        "metadata_bytes=0 allowance_bytes=1") !=
         std::string::npos);
  assert(ManagedBytes(directory) == 0);
}
void LoweredDiskBudgetEvictsOldestAtStartup() {
  const TemporaryDirectory temp("gufo-component-lowered-budget-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    // Startup orphan reclamation holds the store lock on a worker, and the
    // catalog writes each checkpoint's use history at teardown only
    // when it gets that lock. A pool torn down during reclamation would
    // leave a smaller directory and a recency that depend on timing, so
    // join reclamation before any write. The allowance is the default one,
    // far above these checkpoints.
    cache::DiskStore* store{};
    const ComponentTextCache::DiskMetadataTesting allowance(
        std::size_t{1} << 24,
        [&](cache::DiskStore& recovered) { store = &recovered; });
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    assert(store);
    store->WaitForReclamation();
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // Restarting below the retained bytes keeps the budget's meaning: the
  // oldest conversation leaves at startup instead of failing to start.
  disk.capacity_bytes = ManagedBytes(directory) / 2;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void DiskMaxAgeRetiresAtStartupAndWhileIdle() {
  using std::chrono::hours;
  using std::chrono::seconds;
  const TemporaryDirectory temp("gufo-component-max-age-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  // Near the real time, so a stamp lost to a busy flush falls back to a
  // manifest time close to the injected one.
  const auto start =
      std::chrono::time_point_cast<seconds>(std::chrono::system_clock::now());
  auto now = start;
  const ComponentTextCache::DiskClockTesting clock([&now] { return now; });
  const auto open = [&](auto&& use) {
    // Teardown writes each checkpoint's use history only when it gets the
    // store lock, which startup orphan reclamation holds on a worker.
    cache::DiskStore* store{};
    const ComponentTextCache::DiskMetadataTesting allowance(
        std::size_t{1} << 24,
        [&](cache::DiskStore& recovered) { store = &recovered; });
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(store);
    store->WaitForReclamation();
    use(pool);
  };
  const auto publish = [&](TextRunnerPool& pool, const auto& prompt) {
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  };
  open([&](TextRunnerPool& pool) { publish(pool, first); });
  now = start + hours{20};
  open([&](TextRunnerPool& pool) { publish(pool, second); });
  const auto stored = ManagedBytes(directory);
  now = start + hours{30};
  // Without the limit nothing changes.
  const auto unlimited = CaptureCacheLog([&] { open([](TextRunnerPool&) {}); });
  assert(unlimited.find("reason=max_age") == std::string::npos);
  assert(ManagedBytes(directory) == stored);
  disk.max_age = hours{24};
  // Each conversation stored its prompt (9 tokens) and its generated
  // frontier (10). At startup both of the conversation stored 30 h ago
  // leave; the one stored 10 h ago stays, and its restore counts as a use.
  const auto startup = CaptureCacheLog([&] {
    open([&](TextRunnerPool& pool) {
      auto evicted = pool.Acquire(first);
      assert(!evicted.cache_hit());
      evicted.Invalidate();
      auto retained = pool.Acquire(second);
      assert(retained.cache_disk_hit());
      retained.Invalidate();
    });
  });
  assert(LogLines(startup, "event=disk_entry_evicted reason=max_age").size() ==
         2);
  assert(startup.find("event=disk_evicted reason=max_age entries=2 "
                      "max_age_s=86400") != std::string::npos);
  // While idle, 30 h after the store: the restored prompt stays, 20 h after
  // its restore, and the unrestored frontier leaves. Past 24 h after the
  // restore, the prompt leaves too.
  const auto idle = [&](hours since_start, seconds extra = {}) {
    return CaptureCacheLog([&] {
      open([&](TextRunnerPool& pool) {
        now = start + since_start + extra;
        pool.Idle();
      });
    });
  };
  const auto frontier = idle(hours{50});
  assert(frontier.find("reason=max_age tokens=10 ") != std::string::npos);
  assert(frontier.find("reason=max_age tokens=9 ") == std::string::npos);
  assert(ManagedBytes(directory) > 0);
  const auto prompt = idle(hours{54}, seconds{1});
  assert(prompt.find("reason=max_age tokens=9 ") != std::string::npos);
  assert(ManagedBytes(directory) == 0);
  std::filesystem::remove_all(directory);
}
void DiskMaxAgeRetiresBeforeTheMetadataTrim() {
  // At startup, checkpoints past the age limit leave before the metadata
  // allowance ranks what is left, so the trim never spends a younger
  // checkpoint on room that age retirement frees anyway.
  using std::chrono::hours;
  const TemporaryDirectory temp("gufo-component-max-age-metadata-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  const auto start = std::chrono::time_point_cast<std::chrono::seconds>(
      std::chrono::system_clock::now());
  auto now = start;
  const ComponentTextCache::DiskClockTesting clock([&now] { return now; });
  const auto open = [&](std::size_t allowance, auto&& use) {
    cache::DiskStore* store{};
    const ComponentTextCache::DiskMetadataTesting metadata(
        allowance, [&](cache::DiskStore& recovered) { store = &recovered; });
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(store);
    store->WaitForReclamation();
    use(pool);
  };
  const auto publish = [&](const auto& prompt) {
    open(std::size_t{1} << 24, [&](TextRunnerPool& pool) {
      auto request = pool.Acquire(prompt);
      Prefill(request);
      (void)Generate(request);
      assert(request.Commit().disk_queued_bytes > 0);
    });
  };
  publish(first);
  now = start + hours{20};
  publish(second);
  now = start + hours{30};
  disk.max_age = hours{24};
  // An allowance of one byte fits nothing: the conversation stored 30 h ago
  // leaves for its age, and only the recent one for the allowance.
  const auto log = CaptureCacheLog([&] { open(1, [](TextRunnerPool&) {}); });
  assert(log.find("event=disk_evicted reason=max_age entries=2 ") !=
         std::string::npos);
  assert(log.find("event=disk_evicted reason=metadata entries=2 ") !=
         std::string::npos);
  std::filesystem::remove_all(directory);
}
void OrphansLeaveBeforeCheckpoints() {
  const TemporaryDirectory temp("gufo-component-orphan-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 7};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // A crash left an unreferenced chunk that pushes the directory over a budget
  // the referenced checkpoints still fit; reclaiming it must suffice.
  disk.capacity_bytes = ManagedBytes(directory);
  const auto orphan = directory / "v2/chunks" / (std::string(32, 'f') + ".bin");
  std::ofstream(orphan, std::ios::binary) << std::string(4096, 'x');
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(!std::filesystem::exists(orphan));
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    for (const auto& prompt : {first, second}) {
      auto restored = pool.Acquire(prompt);
      assert(restored.cache_disk_hit());
      restored.Invalidate();
    }
  }
  std::filesystem::remove_all(directory);
}
void LoraRestoreUsesEveryImageBoundary() {
  struct ImageTools final : TextPromptContext {
    std::string required_tool;
  };
  struct Adaptable final : Runner, ext::TextLoraCapability {
    std::optional<ext::TextPreparedPrompt> PreparePrompt(
        const ChatRequest& request) const override {
      assert(request.tool_choice == ChatRequest::ToolChoice::kRequired);
      auto context = std::make_shared<ImageTools>();
      const auto& message = request.messages.at(0);
      const auto& image = message.images.at(0);
      context->cache_prefixes.push_back({image.offset, {}});
      context->cache_identity = *image.bytes;
      context->required_tool = request.forced_tool_name;
      std::vector<TextRunnerToken> tokens(image.offset);
      std::iota(tokens.begin(), tokens.end(), 10);
      tokens.insert(tokens.end(), 8, 100);
      return ext::TextPreparedPrompt{std::move(tokens), std::move(context)};
    }
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string& path) override {
      return {std::make_shared<ext::TextLoraHandle>(),
              std::string(64, path.front()),
              {},
              {},
              0,
              {1}};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    void SetPromptContext(
        TextRunnerState&,
        std::shared_ptr<const TextPromptContext> original) const override {
      if (original)
        assert(dynamic_cast<const ImageTools&>(*original).required_tool ==
               "lookup");
    }
  };
  const TemporaryDirectory temp("gufo-text-lora-restore");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20};
  ChatRequest request;
  request.tool_choice = ChatRequest::ToolChoice::kRequired;
  request.forced_tool_name = "lookup";
  request.messages.emplace_back(ext::ChatRole::kUser, std::string(32, 'x'));
  auto& message = request.messages.back();
  message.images.push_back({message.content.size(),
                            std::make_shared<const std::vector<std::uint8_t>>(
                                std::initializer_list<std::uint8_t>{7, 11})});
  auto prepared = Adaptable{}.PreparePrompt(request).value();
  auto& image = prepared.tokens;
  auto context = std::dynamic_pointer_cast<const ImageTools>(prepared.context);
  std::vector<TextRunnerToken> text(image.begin(),
                                    image.begin() + message.content.size());
  auto acquire = [](TextRunnerPool& pool, const auto& prompt,
                    std::shared_ptr<const TextPromptContext> original,
                    const LoraSnapshot& selection) {
    return pool.Acquire(prompt, {}, {}, original, true, 0, true, true, nullptr,
                        {}, 0, true, RequestLora(selection, original.get()));
  };
  {
    auto runner = std::make_shared<Adaptable>();
    const ext::TextLoraOptions files{{{"a", 1}, {"b", 0}}, false};
    TextLoraRegistry registry(*runner, files);
    auto active = registry.Admit({});
    TextRunnerPool pool(runner, 1, disk);
    auto first = acquire(pool, text, nullptr, active);
    assert(!first.cache_hit());
    Prefill(first);
    assert(first.Commit().disk_queued_bytes > 0);
    auto next = acquire(pool, image, context, active);
    assert(next.cached_prompt_tokens() == text.size());
    Prefill(next);
    assert(next.Commit().disk_queued_bytes > 0);
  }
  auto runner = std::make_shared<Adaptable>();
  const ext::TextLoraOptions reordered{{{"b", 0}, {"a", 1}}, false};
  TextLoraRegistry registry(*runner, reordered);
  TextRunnerPool pool(runner, 1, disk);
  for (const ext::TextLoraScale override :
       {ext::TextLoraScale{0, 1}, {1, -1}, {1, 0}}) {
    auto miss =
        acquire(pool, image, context, registry.Admit(std::span(&override, 1)));
    assert(!miss.cache_hit() && miss.cached_prompt_tokens() == 0);
    miss.Invalidate();
  }
  auto restored = acquire(pool, image, context, registry.Admit({}));
  assert(restored.cache_disk_hit() &&
         restored.cached_prompt_tokens() == image.size());
  restored.Invalidate();
  auto different = std::make_shared<ImageTools>(*context);
  different->cache_identity.front()++;
  auto prefix = acquire(pool, image, different, registry.Admit({}));
  assert(prefix.cache_hit() && prefix.cached_prompt_tokens() == text.size());
  prefix.Invalidate();
  RequestLora stock;
  assert(stock.Inputs(context.get()) == context.get() &&
         !stock.Inputs(nullptr));
}
void WarmDiskReadsOnlyDiskCheckpoints() {
  const TemporaryDirectory temp("gufo-component-warm-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const std::vector<TextRunnerToken> other{40, 41, 42, 43, 44, 45, 46, 47};
  TextRunnerToken token;
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(!pool.WarmDisk(prompt, nullptr, 0));
    auto first = pool.Acquire(prompt);
    Prefill(first);
    token = Generate(first);
    (void)first.Commit();
    // Live or in RAM: a restore reads nothing from disk.
    assert(!pool.WarmDisk(prompt, nullptr, 0));
  }
  TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
  assert(!pool.WarmDisk(other, nullptr, 0));
  // Null too when the host lacks the free pages it keeps.
  if (const auto warm = pool.WarmDisk(prompt, nullptr, 0)) {
    // One read per checkpoint.
    const auto again = pool.WarmDisk(prompt, nullptr, 0);
    assert(!again || again == warm || again->load());
    const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
    while (!warm->load() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(warm->load());
  }
  auto restored = pool.Acquire(prompt);
  assert(restored.cache_disk_hit() &&
         restored.cached_prompt_tokens() == prompt.size());
  assert(Generate(restored) == token);
  (void)restored.Commit();
}
void StagingIsInternal() {
  const TemporaryDirectory temp("gufo-component-staging-test");
  const std::filesystem::path directory = temp.path();
  // The legacy option is ignored: even a value below one four-byte row
  // still writes and restores through the internal staging buffer.
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20,
                                  .staging_capacity_bytes = 3};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto restored = pool.Acquire(prompt);
    assert(restored.cache_disk_hit());
    restored.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void StagingCountsAgainstRamCeiling() {
  class CeilingRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = 2 << 20;
      claim.retained_snapshot_ceiling_bytes =
          cache::kDefaultDiskStagingBytes + (3 << 20);
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t budget) {
        committed = budget;
      };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-ceiling-test");
  const std::filesystem::path directory = temp.path();
  // Pinned staging and RAM share the ceiling: an explicit 4 MiB beside the
  // internal staging commits the 3 MiB the ceiling leaves, whatever the
  // ignored option says.
  for (const std::size_t option : {std::size_t{0}, std::size_t{4} << 20}) {
    TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                    .capacity_bytes = 1 << 20,
                                    .staging_capacity_bytes = option};
    auto runner = std::make_shared<CeilingRunner>();
    TextRunnerPool pool(runner, 1, disk, {.capacity_bytes = 4 << 20});
    assert(runner->committed == 3 << 20);
  }
  std::filesystem::remove_all(directory);
}
// Slots that pin host memory lower both measured budgets and are charged in
// the ledger. They count once, on top of the cache's budget: backing gets the
// whole budget unless the host ceiling binds.
void PinnedSlotBytesCountOnce() {
  constexpr std::size_t kPin = 512 << 10;
  class PinningRunner final : public Runner {
  public:
    mutable std::size_t committed{}, limit{};
    // Host ceiling beyond the 4 MiB the budgets below assume.
    std::size_t extra_ceiling{};
    mutable std::vector<cache::ResourceCharge> pins;
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      // Automatic is half the available RAM; the ceiling is all of it.
      claim.retained_snapshot_capacity_bytes =
          (2 << 20) - pins.size() * kPin / 2;
      claim.retained_snapshot_ceiling_bytes =
          (4 << 20) + extra_ceiling - pins.size() * kPin;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      // Each slot takes a stream as it allocates; pin one buffer per slot.
      resources->stream = [this, &ledger,
                           stream = std::move(resources->stream)] {
        if (!committed)
          pins.push_back(
              ledger.Reserve(cache::ResourceCategory::kMetadata, kPin)
                  .Convert());
        return stream();
      };
      resources->pinned_bytes = [this] { return pins.size() * kPin; };
      resources->commit_backing = [this, &ledger](std::size_t budget) {
        committed = budget;
        limit = ledger.Limits().ram_bytes;
      };
      return resources;
    }
  };
  // Automatic, an explicit budget smaller than the pins, and one the 4 MiB
  // host ceiling cuts to make room for them.
  for (const auto& [requested, backing] :
       {std::pair{0ULL, 2ULL << 20}, std::pair{1ULL << 20, 1ULL << 20},
        std::pair{8ULL << 20, 3ULL << 20}}) {
    auto runner = std::make_shared<PinningRunner>();
    TextRunnerPool pool(runner, 2, {}, {.capacity_bytes = requested});
    assert(runner->pins.size() == 2);
    assert(runner->committed == backing);
    assert(runner->limit == backing + 2 * kPin);
  }
  // Pins never raise the limit past a budget the other charges exceed: the
  // fake backing alone holds 40 KiB.
  bool refused = false;
  try {
    TextRunnerPool pool(std::make_shared<PinningRunner>(), 2, {},
                        {.capacity_bytes = 16 << 10});
  } catch (const std::exception&) {
    refused = true;
  }
  assert(refused);
  // Staging shares the ceiling: with 1 MiB more than staging above the
  // 4 MiB, the limit is 3 MiB.
  const TemporaryDirectory temp("gufo-component-pinned-test");
  const std::filesystem::path directory = temp.path();
  {
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 20};
    auto runner = std::make_shared<PinningRunner>();
    runner->extra_ceiling = cache::kDefaultDiskStagingBytes - (1 << 20);
    TextRunnerPool pool(runner, 2, disk, {.capacity_bytes = 8 << 20});
    assert(runner->limit == 3 << 20);
    assert(runner->committed == 2 << 20);
  }
  std::filesystem::remove_all(directory);
}
// Recovered manifest vectors are already owned before the host recheck and
// belong inside the total RAM budget. Only their initialized bytes reduce
// its remaining obligation; ledger reservations and converted estimates do
// not establish physical storage. Exercise the actual disk and serving paths.
void RecoveredManifestStorageCountsOnce() {
  constexpr std::size_t kBudget = 4 << 20, kPin = 4096, kExtra = 256 << 10;
  constexpr auto kStaging = cache::kDefaultDiskStagingBytes;
  struct GrantRunner final : Runner {
    struct Pin {
      cache::ResourceCharge charge;
      std::vector<std::byte> bytes;
    };
    struct Owner {
      std::shared_ptr<void> backing;
      cache::ResourceLedger* ledger;
      cache::ResourceReservation pending;
      cache::ResourceCharge estimate;
      std::vector<Pin> pins;
      bool building{true};
    };
    enum class Extra { kNone, kPending, kEstimate };
    std::size_t ceiling{}, automatic{};
    bool pin{}, fail_commit{};
    Extra extra{Extra::kNone};
    mutable std::size_t committed{}, limit{}, observations{};
    mutable cache::ResourceSnapshot at_recheck;
    mutable std::weak_ptr<Owner> owner;
    TextRunnerResourceClaim ResourceClaim() const override {
      const auto held = owner.lock();
      assert(held);
      at_recheck = held->ledger->Snapshot();
      ++observations;
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = automatic;
      claim.retained_snapshot_ceiling_bytes = ceiling;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      auto held = std::make_shared<Owner>();
      held->backing = std::move(resources->owner);
      held->ledger = &ledger;
      if (extra != Extra::kNone) {
        auto reservation =
            ledger.Reserve(cache::ResourceCategory::kMetadata, kExtra);
        if (extra == Extra::kPending)
          held->pending = std::move(reservation);
        else
          held->estimate = reservation.Convert();
      }
      owner = held;
      resources->owner = held;
      resources->stream = [held, pin = pin,
                           stream = std::move(resources->stream)] {
        if (pin && held->building) {
          auto reserved =
              held->ledger->Reserve(cache::ResourceCategory::kMetadata, kPin);
          std::vector<std::byte> bytes(kPin);
          held->pins.push_back({reserved.Convert(), std::move(bytes)});
        }
        return stream();
      };
      resources->pinned_bytes = [held] { return held->pins.size() * kPin; };
      resources->commit_backing = [this, held](std::size_t budget) {
        held->building = false;
        committed = budget;
        limit = held->ledger->Limits().ram_bytes;
        if (fail_commit)
          throw std::bad_alloc();
      };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-recovered-grant-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 100);
  std::uint64_t expected{};
  std::size_t recovered{};
  const auto stored = [&] {
    cache::ResourceLedger ledger({8 << 20, 8 << 20, 0, 8 << 20});
    cache::DiskStore store(ledger, temp.path(), disk.capacity_bytes);
    // Recovery has read manifests and dependency metadata, not payload bytes.
    assert(store.Stats().manifest_bytes_read || store.Entries().empty());
    return store.OwnedManifestBytes();
  };
  const auto run = [&](bool pin, std::size_t shortfall,
                       GrantRunner::Extra extra = GrantRunner::Extra::kNone,
                       bool automatic = false) {
    auto runner = std::make_shared<GrantRunner>();
    runner->pin = pin;
    runner->extra = extra;
    const std::size_t pins = pin ? 2 * kPin : 0;
    // The post-slot observation already excludes the manifest bytes and pins.
    // Future staging remains a separate obligation. The cache budget itself
    // includes recovered metadata; pinned execution slots are outside it.
    runner->ceiling = kBudget + kStaging - recovered - shortfall;
    runner->automatic = kBudget - recovered / 2 - pins / 2;
    const auto previous_level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    std::ostringstream output;
    auto* previous_sink = std::clog.rdbuf(output.rdbuf());
    {
      ComponentTextCache cache(runner, 2, automatic ? 2 * kBudget : kBudget,
                               disk, automatic, 2 * kBudget);
      const auto granted = kBudget - shortfall;
      assert(cache.ram_budget() == granted && runner->committed == granted);
      assert(runner->limit == granted + pins && runner->observations == 1);
      assert(runner->at_recheck.ram_bytes > recovered + pins);
      const auto metadata =
          static_cast<std::size_t>(cache::ResourceCategory::kMetadata);
      assert(runner->at_recheck.reserved_bytes[metadata] ==
             (extra == GrantRunner::Extra::kPending ? kExtra : 0));
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      assert(lease->restored_from_disk() == (recovered != 0));
      if (recovered) {
        assert(lease->cached_tokens() == prompt.size());
        assert(runner->adapter->RecurrentHash(
                   dynamic_cast<State&>(lease->state()).slot) == expected);
      }
      // Catalog/index and staging allocations still happen under the final
      // limits; they were not included in the pre-grant storage credit.
      assert(lease->Metrics().ledger.ram_bytes > runner->at_recheck.ram_bytes);
      lease->Invalidate();
    }
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    assert(runner->owner.expired());
    assert(output.str().find(" capacity_bytes=" +
                             std::to_string(kBudget - shortfall)) !=
           std::string::npos);
    assert(output.str().find(" staging_capacity_bytes=" +
                             std::to_string(kStaging)) != std::string::npos);
    assert(output.str().find(" slot_pinned_bytes=" + std::to_string(pins)) !=
           std::string::npos);
    assert(output.str().find(" owned_manifest_bytes=" +
                             std::to_string(recovered)) != std::string::npos);
    assert(output.str().find(" additional_bytes=" +
                             std::to_string(kBudget - shortfall - recovered +
                                            kStaging)) != std::string::npos);
    assert(output.str().find(" automatic_bytes=" + std::to_string(kBudget)) !=
           std::string::npos);
  };
  for (const bool populated : {false, true}) {
    if (populated) {
      auto runner = std::make_shared<Runner>();
      ComponentTextCache cache(runner, 1, kBudget, disk);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      expected = runner->adapter->RecurrentHash(state.slot);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
      assert(lease->Metrics().disk_queued_bytes);
      (void)lease->Commit({}, {}, prompt);
    }  // Publication drains before reopening the populated directory.
    recovered = stored();
    assert((recovered != 0) == populated);
    for (const bool pin : {false, true}) {
      run(pin, 0);  // Exact fit of remaining allocations, including staging.
      run(pin, 1);  // One missing byte still trims the grant by one byte.
    }
  }
  for (const auto extra :
       {GrantRunner::Extra::kPending, GrantRunner::Extra::kEstimate})
    run(true, 1, extra);
  run(true, 0, GrantRunner::Extra::kNone, true);
  for (const bool allocation_failure : {false, true}) {
    auto runner = std::make_shared<GrantRunner>();
    runner->ceiling = allocation_failure ? kBudget + kStaging - recovered : 0;
    runner->fail_commit = allocation_failure;
    bool refused = false;
    try {
      ComponentTextCache cache(runner, 2, kBudget, disk, false, 2 * kBudget);
    } catch (const std::bad_alloc&) {
      assert(allocation_failure);
      refused = true;
    } catch (const std::runtime_error& error) {
      assert(!allocation_failure &&
             std::string_view(error.what()).find("host reserve") !=
                 std::string_view::npos);
      refused = true;
    }
    assert(refused && runner->owner.expired());
    assert((runner->committed != 0) == allocation_failure);
    // Both insufficient headroom and injected backing failure release all
    // directory ownership, and neither discards the valid persisted entry.
    assert(stored() == recovered);
  }
  run(false, 0);
}
// Without pins the limit ends at the requested budget, whether or not the
// runner commits backing, and a budget below what is already charged still
// fails at startup.
void UnpinnedRunnersKeepTheirLimit() {
  class LimitRunner final : public Runner {
  public:
    bool commit{};
    mutable cache::ResourceLedger* ledger{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& l, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(l, ram);
      ledger = &l;
      if (commit)
        resources->commit_backing = [](std::size_t) {};
      return resources;
    }
  };
  for (const bool commit : {false, true}) {
    auto runner = std::make_shared<LimitRunner>();
    runner->commit = commit;
    {
      TextRunnerPool pool(runner, 2, {}, {.capacity_bytes = 1 << 20});
      assert(runner->ledger->Limits().ram_bytes == 1 << 20);
    }
    // The fake backing alone holds 40 KiB.
    bool refused = false;
    try {
      TextRunnerPool pool(runner, 2, {}, {.capacity_bytes = 16 << 10});
    } catch (const std::exception&) {
      refused = true;
    }
    assert(refused);
  }
}
void DiskDirectoryHasOneOwner() {
  class CommitRunner final : public Runner {
  public:
    mutable bool committed{};
    mutable std::size_t streams{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t) { committed = true; };
      // Every execution slot takes a preservation stream when it allocates.
      resources->stream = [this, stream = std::move(resources->stream)] {
        ++streams;
        return stream();
      };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-owner-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  {
    TextRunnerPool owner(std::make_shared<CommitRunner>(), 1, disk);
    auto second_runner = std::make_shared<CommitRunner>();
    std::string error;
    try {
      TextRunnerPool second(second_runner, 1, disk);
    } catch (const std::exception& e) {
      error = e.what();
    }
    assert(error.find("ownership") != std::string::npos &&
           error.find(directory.string()) != std::string::npos);
    // The losing server fails before allocating slots or committing its RAM.
    assert(!second_runner->streams && !second_runner->committed);
  }
  // Ownership ends with the owning server.
  {
    auto runner = std::make_shared<CommitRunner>();
    TextRunnerPool reopened(runner, 1, disk);
    assert(runner->committed);
  }
  std::filesystem::remove_all(directory);
}
void GridDoesNotSuppressFirstDiskPrompt() {
  const TemporaryDirectory temp("gufo-component-spacing-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  std::vector<TextRunnerToken> prompt(42);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, std::span(prompt).first(40),
                            std::span(prompt).first(40));
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 40, true,
                                     SnapshotPurpose::kHistory, {}));
    assert(lease->PublishSnapshot({prompt.begin(), prompt.begin() + 40},
                                  lease->Capture(), false));
    assert(lease->HasSnapshotFor(std::span(prompt).first(40)));
    assert(!lease->Metrics().disk_queued_bytes);
    runner->adapter->Append(state.slot, std::span(prompt).last(2),
                            std::span(prompt).last(2));
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 42, false,
                                     SnapshotPurpose::kContinuation, {}));
    assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
    assert(lease->Metrics().disk_queued_bytes > 0);
    lease->Invalidate();
  }
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == 42);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
  std::filesystem::remove_all(directory);
}
void PublishedResidentCheckpointKeepsDiskStep() {
  // A published checkpoint that is still resident restores from RAM, so its
  // lookup candidate carries no disk description. The next capture within
  // the step must still be refused.
  const TemporaryDirectory temp("gufo-component-step-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7,
                                        .min_checkpoint_step_tokens = 16};
  std::vector<TextRunnerToken> prompt(48);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> first(prompt.begin(), prompt.begin() + 40);
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, 1 << 22, disk);
  {
    auto lease = cache.Acquire(first, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, first, first);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), first.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    assert(lease->PublishSnapshot(first, lease->Capture(), false));
    assert(lease->Metrics().disk_queued_bytes > 0);
    lease->Invalidate();
    // Invalidation releases the execution slot so the idle queue can publish.
    // Wait for completion rather than guessing when a created file is attached.
    const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
    while (lease->Metrics().persistence->completed == 0 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(lease->Metrics().persistence->completed == 1);
  }
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == first.size() &&
         !lease->restored_from_disk());
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(prompt).subspan(first.size());
  runner->adapter->Append(state.slot, tail, tail);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  assert(lease->PublishSnapshot(prompt, lease->Capture(), false));
  assert(lease->Metrics().disk_queued_bytes == 0);
  lease->Invalidate();
  std::filesystem::remove_all(directory);
}
void NearTailDiskBranchSurvivesRestart() {
  const TemporaryDirectory temp("gufo-component-branch-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 7};
  std::vector<TextRunnerToken> seed(1100);
  std::iota(seed.begin(), seed.end(), 10);
  auto branch = seed;
  branch.resize(800);
  branch.back() = 9999;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(seed);
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
    auto fork = pool.Acquire(branch);
    Prefill(fork);
    (void)Generate(fork);
    (void)fork.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    branch.back() = 8888;
    auto restored = pool.Acquire(branch);
    assert(restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() == 799);
    Prefill(restored);
    const auto token = Generate(restored);
    restored.Invalidate();
    auto cold = pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold);
    assert(Generate(cold) == token);
  }
  std::filesystem::remove_all(directory);
}
// A branch diverging at its own stable boundary shares the prompt target
// itself. Within the disk step of an earlier checkpoint, that learned branch
// point is still written, so a later branch restores it after a restart.
void SharedStableTargetIsWrittenDespiteDiskStep() {
  for (const bool in_pass : {false, true}) {
    const TemporaryDirectory temp("gufo-component-shared-target-test");
    const std::filesystem::path directory = temp.path();
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 24,
                                          .staging_capacity_bytes = 7,
                                          .min_checkpoint_step_tokens = 2048};
    std::vector<TextRunnerToken> seed(3200);
    std::iota(seed.begin(), seed.end(), 10);
    constexpr std::size_t kStable = 1600;
    const auto branch = [&](TextRunnerToken tail) {
      auto prompt =
          std::vector<TextRunnerToken>(seed.begin(), seed.begin() + kStable);
      prompt.resize(kStable + 100, tail);
      return prompt;
    };
    {
      auto runner = std::make_shared<Runner>();
      runner->in_pass = in_pass;
      runner->max_in_pass_tail = std::numeric_limits<std::size_t>::max();
      TextRunnerPool pool(runner, 1, disk);
      auto first = pool.Acquire({seed.begin(), seed.begin() + 1000});
      Prefill(first);
      (void)Generate(first);
      (void)first.Commit();
      auto whole = pool.Acquire(seed);
      Prefill(whole);
      (void)Generate(whole);
      (void)whole.Commit();
      auto fork = pool.Acquire(branch(9999), sampling::SamplingConfig{}, {}, {},
                               true, kStable);
      assert(fork.cached_prompt_tokens() == 1000);
      Prefill(fork);
      (void)Generate(fork);
      (void)fork.Commit();
    }
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto restored = pool.Acquire(branch(8888));
    assert(restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() == kStable &&
           "the shared stable boundary was refused by the disk step");
    restored.Invalidate();
  }
}
void UnbackedDeepRowsSurviveDiskRestart() {
  struct Gate {
    std::atomic<bool> entered{false};
    std::binary_semaphore reading{0}, release{0};
  };
  struct HeldRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-deep-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 8,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<HeldRunner>();
    // Keep the same over-RAM row bytes and a partial tail while avoiding
    // thousands of tiny durable chunk files in this restart contract.
    runner->rows_per_chunk = 64;
    runner->row_backing_bytes = 64 * sizeof(cache::Token);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    // Over 40,000 logical row bytes exceed the 32,768-byte row pool.
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    assert(runner->gate->reading.try_acquire_for(kDiskWriteHang));
    const auto pending = cache.PendingPublication(prompt, {});
    assert(pending && pending->checkpoint_id &&
           pending->pending_tokens == prompt.size() &&
           pending->available_tokens == 0 && pending->Gain() == prompt.size());
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id + 1));
    assert(!cache.PendingPublication(std::span(prompt).first(4096), {}));
    auto different = prompt;
    ++different.front();
    assert(!cache.PendingPublication(different, {}));
    TextPromptContext image;
    image.cache_identity = {99};
    assert(!cache.PendingPublication(prompt, &image));
    (void)lease->Commit(prompt, {}, prompt);
    // A newly usable live frontier makes the pending write unhelpful. The
    // tracked job remains identifiable so its existing deadline can shrink;
    // a fresh admission must not begin waiting for it.
    const auto tracked =
        cache.PendingPublication(prompt, {}, pending->checkpoint_id);
    assert(tracked && tracked->Gain() == 0);
    assert(!cache.PendingPublication(prompt, {}));
    runner->gate->release.release();
    const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
    while (cache.PendingPublication(prompt, {}, pending->checkpoint_id) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id));
  }
  {
    const auto seed_size = prompt.size();
    std::vector<TextRunnerToken> appended(63);
    std::iota(appended.begin(), appended.end(), 8000);
    prompt.insert(prompt.end(), appended.begin(), appended.end());
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 64;
    runner->row_backing_bytes = 64 * sizeof(cache::Token);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == seed_size);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
    runner->adapter->Append(state.slot, appended, appended);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    (void)lease->Commit(prompt, {}, prompt);
  }
  {
    cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
    cache::DiskStore store(ledger, directory, disk.capacity_bytes);
    assert(store.Entries().size() == 2);
    const cache::DiskManifest* parent = nullptr;
    const cache::DiskManifest* child = nullptr;
    for (const auto& entry : store.Entries()) {
      if (entry.Manifest().tokens.size() == 5001)
        parent = &entry.Manifest();
      else if (entry.Manifest().tokens.size() == prompt.size())
        child = &entry.Manifest();
    }
    assert(parent && child);
    bool checked_tail = false;
    for (std::size_t i = 0; i < parent->components.size(); ++i) {
      const auto& before = parent->components[i];
      const auto& after = child->components[i];
      for (std::size_t j = 0; j < before.chunks.size(); ++j)
        assert(before.chunks[j].file == after.chunks[j].file);
      if (before.private_state)
        assert(before.private_state->file != after.private_state->file);
      if (before.tail) {
        checked_tail = true;
        assert(after.chunks.size() > before.chunks.size());
        assert(before.tail->file != after.chunks[before.chunks.size()].file);
      }
    }
    assert(checked_tail);
  }
  {
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 64;
    runner->row_backing_bytes = 64 * sizeof(cache::Token);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() &&
           lease->cached_tokens() == prompt.size());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
  std::filesystem::remove_all(directory);
}
// Window components through serving: RAM retries, continuations and edits
// match an uncached control. Window 6 rows, ring 16, chunks of 4.
std::shared_ptr<Runner> WindowRunner(bool private_state) {
  auto runner = std::make_shared<Runner>();
  runner->window_rows = 6;
  runner->ring_rows = 16;
  runner->private_state = private_state;
  return runner;
}
void WindowRowsReuseAndBranches(bool private_state) {
  auto runner = WindowRunner(private_state);
  TextRunnerPool pool(runner, 2);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto initial = pool.Acquire(prompt);
  Prefill(initial);
  const auto token = Generate(initial);
  assert(initial.Commit().snapshot_bytes > 0);
  auto retry = pool.Acquire(prompt);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(retry.cache_restore_bytes() > 0);
  assert(Generate(retry) == token);
  (void)retry.Commit();
  auto history = prompt;
  history.push_back(token);
  for (TextRunnerToken t = 500; t < 530; ++t)
    history.push_back(t);
  auto continued = pool.Acquire(history);
  assert(continued.cached_prompt_tokens() == prompt.size() + 1);
  Prefill(continued);
  const auto next = Generate(continued);
  (void)continued.Commit();
  auto edited_history = history;
  edited_history[45] += 1;
  auto edit = pool.Acquire(edited_history);
  assert(edit.cache_hit() && edit.cached_prompt_tokens() <= 45);
  Prefill(edit);
  const auto edited = Generate(edit);
  (void)edit.Commit();
  for (const auto* tokens : {&history, &edited_history}) {
    auto cold =
        pool.Acquire(*tokens, sampling::SamplingConfig{}, {}, {}, false);
    assert(!cold.cache_hit());
    Prefill(cold);
    assert(Generate(cold) == (tokens == &history ? next : edited));
    cold.Invalidate();
  }
}
// Rows beyond the RAM pool go to disk only. A later capture three tokens
// deeper inherits the parent's second window chunk as its first, and both
// restore with the window a continuation reads.
void WindowedDeepRowsSurviveDiskRestart(bool private_state) {
  const TemporaryDirectory temp("gufo-component-window-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 8,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto window = [&](std::size_t n) {
    return std::vector<cache::Token>(prompt.begin() + n - 6,
                                     prompt.begin() + n);
  };
  const auto capture = [&](ComponentTextCache::Lease& lease) {
    assert(lease.TryReserveSnapshot(lease.CaptureBytes(), prompt.size(), false,
                                    SnapshotPurpose::kContinuation, prompt));
    auto snapshot = lease.Capture();
    assert(snapshot);
    assert(lease.PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease.Metrics().disk_queued_bytes > 40000);
    (void)lease.Commit(prompt, {}, prompt);
  };
  std::uint64_t hash;
  {
    auto runner = WindowRunner(private_state);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    capture(*lease);
  }
  {
    const auto seed_size = prompt.size();
    const std::vector<TextRunnerToken> appended{8000, 8001, 8002};
    prompt.insert(prompt.end(), appended.begin(), appended.end());
    auto runner = WindowRunner(private_state);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == seed_size);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
    assert(runner->adapter->WindowTokens(state.slot) == window(seed_size));
    runner->adapter->Append(state.slot, appended, appended);
    hash = runner->adapter->RecurrentHash(state.slot);
    capture(*lease);
  }
  {
    cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
    cache::DiskStore store(ledger, directory, disk.capacity_bytes);
    assert(store.Entries().size() == 2);
    const cache::DiskManifest* parent = nullptr;
    const cache::DiskManifest* child = nullptr;
    for (const auto& entry : store.Entries())
      (entry.Manifest().tokens.size() == 5001 ? parent : child) =
          &entry.Manifest();
    const auto& before = parent->components.back();
    const auto& after = child->components.back();
    assert(before.descriptor.id == kWindow && after.descriptor.id == kWindow);
    // Parent window chunks [4992, 5000) and tail row 5000; child [4996, 5004).
    assert(before.chunks.size() == 2 && before.tail);
    assert(after.chunks.size() == 2 && !after.tail);
    assert(before.chunks[1].file == after.chunks[0].file);
    assert(before.tail->file != after.chunks[1].file);
  }
  {
    auto runner = WindowRunner(private_state);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() &&
           lease->cached_tokens() == prompt.size());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
    assert(runner->adapter->WindowTokens(state.slot) == window(prompt.size()));
  }
}
void OverRamCaptureStagesPrivateStateUnderPressure(bool protect) {
  // An over-RAM checkpoint is captured for disk only. Its rows are borrowed
  // from the live slot, but its private state is staged in RAM backing, and
  // two retained checkpoints fill that backing. Wide chunks keep the capture
  // metadata within RAM.
  const TemporaryDirectory temp("gufo-component-over-ram-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<Runner>();
  runner->private_blocks = 2;
  runner->rows_per_chunk = 4096;
  constexpr std::size_t kRam = 448 << 10;
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    ComponentTextCache cache(runner, 1, kRam, disk);
    const auto history = [](auto& lease, const auto& tokens,
                            std::size_t boundary) {
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), boundary, false,
                                       SnapshotPurpose::kHistory, {}));
      assert(lease->PublishSnapshot({tokens.begin(), tokens.begin() + boundary},
                                    lease->Capture(), false));
    };
    const auto append = [&](auto& lease, std::span<const TextRunnerToken> t) {
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, t, t);
    };
    std::vector<TextRunnerToken> prompt(65536);
    std::iota(prompt.begin(), prompt.end(), 10);
    if (!protect) {
      // The cache may reclaim another conversation's history checkpoints.
      const std::vector<TextRunnerToken> other(4, 7);
      auto lease = cache.Acquire(other, {}, {}, true, 0, true);
      append(lease, std::span(other).first(2));
      history(lease, other, 2);
      append(lease, std::span(other).subspan(2));
      history(lease, other, 4);
      (void)lease->Commit({}, {}, other);
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    if (protect) {
      // The cache keeps this turn's own edit boundaries until it commits.
      append(lease, std::span(prompt).first(2));
      history(lease, prompt, 2);
      append(lease, std::span(prompt).subspan(2, 2));
      history(lease, prompt, 4);
      append(lease, std::span(prompt).subspan(4));
    } else {
      append(lease, prompt);
    }
    const auto bytes = lease->CaptureBytes();
    assert(bytes > kRam);
    assert(lease->TryReserveSnapshot(bytes, prompt.size(), false,
                                     SnapshotPurpose::kContinuation, prompt));
    if (protect) {
      bool refused = false;
      try {
        (void)lease->Capture();
      } catch (const cache::ResourceExhausted&) {
        refused = true;
      }
      assert(refused);
    } else {
      // Persisting would charge the manifest's tokens again, and in this fake
      // they cost as many bytes as the rows. This test covers the capture.
      auto snapshot = lease->Capture();
      assert(snapshot && snapshot->PayloadBytes() == bytes);
    }
    lease->Invalidate();
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  // Larger than the budget, so disk only; staging found no room to reclaim.
  const auto refused =
      log.find("event=capture_refused reason=over_budget tokens=65536 bytes=");
  assert(protect == (refused != std::string::npos));
  assert(protect ==
         (log.find(" budget_bytes=" + std::to_string(kRam) +
                   " site=staging requested_bytes=") != std::string::npos));
  // Staging allocates from the RAM budget with the RAM cache on, and this
  // capture inherits no disk ancestor.
  const auto exhausted_at = log.find("event=staging_exhausted ");
  assert(protect == (exhausted_at != std::string::npos));
  if (protect) {
    const auto exhausted =
        log.substr(exhausted_at, log.find('\n', exhausted_at) - exhausted_at);
    assert(log.find("event=staging_exhausted ", exhausted_at + 1) ==
           std::string::npos);
    assert(exhausted.starts_with(
        "event=staging_exhausted tokens=65536 staged_bytes="));
    assert(exhausted.find(" backing_bytes=" + std::to_string(kRam) +
                          " waited_ms=") != std::string::npos);
    assert(exhausted.ends_with(" frontier=0 ram=1 ancestor_tokens=0"));
  }
  // Only the other conversation's history is reclaimed. Edit boundaries stay.
  const auto reclaimed =
      "event=retention action=" +
      std::to_string(static_cast<unsigned>(cache::RetentionAction::kRemoved)) +
      " reason=" +
      std::to_string(
          static_cast<unsigned>(cache::RetentionReason::kByteCapacity));
  assert(protect == (log.find(reclaimed) == std::string::npos));
  assert(log.find("event=capture_failed") == std::string::npos);
  std::filesystem::remove_all(directory);
}
}  // namespace
// An off RAM cache commits no backing, grows none before prefill and takes no
// capture, yet a session keeps its own live frontier and its metrics stay
// whole.
void RamCacheOffCommitsNoBackingAndKeepsLiveFrontiers() {
  class CountingRunner final : public Runner {
  public:
    mutable std::size_t committed{}, prepared{}, claims{};
    TextRunnerResourceClaim ResourceClaim() const override {
      ++claims;
      return Runner::ResourceClaim();
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t) { ++committed; };
      resources->prepare_prefill = [this](std::size_t) { ++prepared; };
      return resources;
    }
  };
  for (const bool enabled : {true, false}) {
    auto runner = std::make_shared<CountingRunner>();
    ComponentTextCache cache(runner, 2, 1 << 22, {}, false, 0, enabled);
    std::vector<TextRunnerToken> conversation(12, 7);
    for (int turn = 0; turn < 2; ++turn) {
      auto lease = cache.Acquire(conversation, {}, {}, true, 0, true);
      if (!enabled) {
        assert(lease->PlannedCaptures(conversation.size()).empty());
        // Off is a policy, independent of a caller's payload estimate.
        for (const auto purpose :
             {SnapshotPurpose::kContinuation, SnapshotPurpose::kRetry,
              SnapshotPurpose::kBranchPoint, SnapshotPurpose::kHistory})
          assert(!lease->TryReserveSnapshot(0, conversation.size(), false,
                                            purpose, conversation));
      }
      const auto cached = lease->cached_tokens();
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(conversation).subspan(cached);
      lease->PreparePrefill(tail.size());
      runner->adapter->Append(state.slot, tail, tail);
      const auto reserved = lease->TryReserveSnapshot(
          lease->CaptureBytes(), conversation.size(), false,
          SnapshotPurpose::kContinuation, conversation);
      assert(reserved == enabled);
      if (reserved)
        assert(lease->PublishSnapshot(conversation, lease->Capture(), false));
      const auto metrics = lease->Metrics();
      assert(metrics.deepest_live == cached);
      const auto json = ComponentCacheJson(metrics);
      assert(json.member_str("schema") == "component-cache-v1");
      assert(json.contains("captures") && json.contains("global_ram_bytes"));
      // The second turn continues the first turn's live frontier.
      assert(cached == (turn ? 12 : 0));
      (void)lease->Commit({}, {}, conversation);
      conversation.push_back(8);
    }
    assert(runner->committed == (enabled ? 1 : 0));
    assert(runner->prepared == (enabled ? 2 : 0));
    // The budget is measured from the runner's claim, which off never reads.
    assert((runner->claims != 0) == enabled);
    assert((runner->captures != 0) == enabled);
  }
}
// The model sampled "sk" "ý" and "Lie" "v"; the next prompt replays that
// answer as text and tokenizes it as "ský" and "L" "iev" (#1154). Only the
// live frontier holds the work, as with the RAM cache off.
void RetokenizedAnswerContinuesTheLiveFrontier() {
  // 50 stands for <|im_end|>; the template trims whitespace before it.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"},  {21, "\xC3\xBD"},  {22, "sk\xC3\xBD"}, {30, "L"},
      {31, "iev"}, {32, "Lie"},       {33, "v"},          {34, "iex"},
      {40, "."},   {41, ".\n\n"},     {42, "\n\n"},       {43, "\xE3\x80\x80"},
      {44, " "},   {50, "<|im_end|>"}};
  class TextRunner final : public Runner, public ext::TextLoraCapability {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string& path) override {
      return {std::make_shared<ext::TextLoraHandle>(),
              std::string(64, path.front()),
              {},
              {},
              0,
              {1}};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  auto runner = std::make_shared<TextRunner>();
  using Tokens = std::vector<TextRunnerToken>;
  std::shared_ptr<const TextPromptContext> none;
  // Commits `frontier`, whose reply the model generated from `reply` on.
  const auto commit = [&](ComponentTextCache& cache, const Tokens& frontier,
                          std::size_t reply, const RequestLora& lora = {}) {
    const Tokens prompt(frontier.begin(), frontier.begin() + reply);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0, nullptr,
                               {}, 0, nullptr, true, lora);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    runner->adapter->Append(state.slot, frontier, frontier);
    (void)lease->Commit({}, {}, frontier);
  };
  // Registers an adapter selection, as its first Acquire does.
  const auto register_selection = [&](ComponentTextCache& cache,
                                      const RequestLora& lora) {
    if (lora.active())
      cache
          .Acquire(Tokens{90, 91}, {}, {}, true, 0, true, true, 0, nullptr, {},
                   0, nullptr, true, lora)
          ->Invalidate();
  };
  {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens frontier{1, 2, 20, 21, 50};
    commit(cache, frontier, 2);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    Tokens prompt{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
    Tokens edited{1, 2, 22, 34, 50, 6};
    assert(!cache.AlignToLiveFrontier(edited, none, stable, 4096, false));
  }
  for (const bool retained : {false, true}) {
    // An adapter selection keeps the rewrite for frontiers it ran, live or
    // retained. Stock and another scale ran other states, and the selection
    // does not continue a stock frontier.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const ext::TextLoraScale half{0, 0.5F};
    const RequestLora active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    const Tokens frontier{1, 2, 20, 21, 50};
    const Tokens replay{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    {
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      commit(cache, frontier, 2);
      Tokens prompt = replay;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                        identity(active)));
    }
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, frontier, 2, active);
    if (retained) {
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    for (const RequestLora& other :
         {RequestLora{},
          RequestLora(registry.Admit(std::span(&half, 1)), nullptr)}) {
      Tokens prompt = replay;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                        identity(other)));
    }
    Tokens prompt = replay;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                     identity(active)));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, active);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  {
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      // A prompt ignores another selection's frontiers. One beginning with
      // the rendered tokens does not cover it: the replay keeps its own
      // selection's frontier, whose newer one keeps the retry.
      for (const bool foreign : {false, true}) {
        ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
        commit(cache, {1, 2, 20, 21, 50}, 2, own);
        commit(cache, {1, 2, 22, 50, 6, 7}, 5, foreign ? other : own);
        Tokens prompt{1, 2, 22, 50, 6};
        std::size_t stable = 0;
        assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                         identity(own)) == foreign);
        assert(prompt == (foreign ? Tokens{1, 2, 20, 21, 50, 6}
                                  : Tokens{1, 2, 22, 50, 6}));
      }
      // The same with one slot: the covering frontier, as long as the prompt
      // or longer, is retained once the replay's own frontier commits, and
      // that one too once a peer takes the slot. Another selection's
      // checkpoint leaves the replay to its own frontier.
      for (const bool foreign : {false, true}) {
        for (const bool longer : {false, true}) {
          for (const bool retained : {false, true}) {
            ComponentTextCache cache(runner, 1, 1 << 22, {});
            Tokens covering{1, 2, 22, 50, 6};
            if (longer)
              covering.push_back(7);
            commit(cache, covering, covering.size() - 1, foreign ? other : own);
            commit(cache, {1, 2, 20, 21, 50}, 2, own);
            if (retained) {
              auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
              peer->Invalidate();
            }
            Tokens prompt{1, 2, 22, 50, 6};
            std::size_t stable = 0;
            assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                             identity(own)) == foreign);
            if (!foreign) {
              assert((prompt == Tokens{1, 2, 22, 50, 6}));
              continue;
            }
            assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
            auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                         nullptr, {}, 0, nullptr, true, own);
            assert(resumed->cached_tokens() == 5);
            resumed->Invalidate();
          }
        }
      }
      // A retained checkpoint borrows reply edges only from a live frontier
      // of its selection. The whitespace before <|im_end|> was the user's
      // (the reply is <|im_end|> alone), so removing it is an edit; the other
      // selection's frontier on the same tokens replied from its start.
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      const Tokens frontier{1, 40, 42, 50};
      const Tokens edited{1, 40, 50, 6};
      commit(cache, frontier, 3, own);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
      Tokens prompt = edited;
      std::size_t stable = 0;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                        identity(own)));
      commit(cache, frontier, 1, other);
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                        identity(own)));
      assert(prompt == edited);
      assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                       identity(other)));
      assert((prompt == Tokens{1, 40, 42, 50, 6}));
    }
  }
  {
    // After a restart the frontier is durable only, and its tokens live only
    // in the index tree: alignment rebuilds them for one callback and must
    // keep its own copy of the selection (#1329).
    const TemporaryDirectory temp("gufo-durable-frontier");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20,
                                          .min_checkpoint_step_tokens = 2048};
    const Tokens frontier{1, 2, 20, 21, 50};
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      commit(cache, frontier, 2);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    Tokens prompt{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(resumed->restored_from_disk());
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  {
    // Durable frontiers keep their selection across a restart: another
    // selection's checkpoint covering the replay, as long as it or longer,
    // leaves it to its own selection's frontier, and the replay's own
    // covering one keeps it. A selection's recovered checkpoints serve its
    // first request after the restart.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      for (const bool foreign : {false, true}) {
        for (const bool longer : {false, true}) {
          const RequestLora& own = adapted ? active : stock;
          const RequestLora& other = adapted ? stock : active;
          const TemporaryDirectory temp("gufo-durable-selection");
          const TextRunnerDiskCacheOptions disk{
              .directory = temp.path().string(),
              .capacity_bytes = 1 << 20,
              .min_checkpoint_step_tokens = 2048};
          {
            ComponentTextCache cache(runner, 1, 1 << 22, disk);
            Tokens covering{1, 2, 22, 50, 6};
            if (longer)
              covering.push_back(7);
            commit(cache, covering, covering.size() - 1, foreign ? other : own);
            commit(cache, {1, 2, 20, 21, 50}, 2, own);
            auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
            peer->Invalidate();
          }
          ComponentTextCache cache(runner, 1, 1 << 22, disk);
          Tokens prompt{1, 2, 22, 50, 6};
          std::size_t stable = 0;
          assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                           identity(own)) == foreign);
          if (!foreign) {
            assert((prompt == Tokens{1, 2, 22, 50, 6}));
            continue;
          }
          assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
          auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                       nullptr, {}, 0, nullptr, true, own);
          assert(resumed->restored_from_disk());
          assert(resumed->cached_tokens() == 5);
          resumed->Invalidate();
        }
      }
    }
  }
  {
    // Durable frontiers are rebuilt into one buffer charged for the deepest:
    // another selection's, however deep, is not sized. 128 spare bytes are
    // enough for the five-token matching path, too little for the 512-token
    // foreign path, and the replay still aligns to its own frontier.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      const TemporaryDirectory temp("gufo-durable-deep");
      const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                            .capacity_bytes = 1 << 23,
                                            .min_checkpoint_step_tokens = 2048};
      {
        ComponentTextCache cache(runner, 1, 1 << 22, disk);
        Tokens deep{1, 2, 22, 50, 6};
        deep.resize(512, 7);
        commit(cache, deep, deep.size() - 1, other);
        commit(cache, {1, 2, 20, 21, 50}, 2, own);
        auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
        peer->Invalidate();
      }
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > 128);
      auto pressure =
          runner->ledger
              ->Reserve(cache::ResourceCategory::kMetadata, spare - 128)
              .Convert();
      Tokens prompt{1, 2, 22, 50, 6};
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                       identity(own)));
      pressure = {};
      assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
      auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                   nullptr, {}, 0, nullptr, true, own);
      assert(resumed->restored_from_disk());
      assert(resumed->cached_tokens() == 5);
      resumed->Invalidate();
    }
  }
  {
    // Pressure at a selection's first admission after a restart hides none
    // of its recovered checkpoints: once the pressure ends, its 512-token
    // frontier restores from disk.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora own(registry.Admit({}), nullptr);
    const TemporaryDirectory temp("gufo-durable-pressure");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 22,
                                          .min_checkpoint_step_tokens = 2048};
    Tokens deep{1, 2, 20, 21, 50};
    deep.resize(512, 7);
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      commit(cache, deep, 2, own);
    }
    for (const std::size_t room : {1200, 2000, 4000}) {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > room);
      auto pressure =
          runner->ledger
              ->Reserve(cache::ResourceCategory::kMetadata, spare - room)
              .Convert();
      try {
        register_selection(cache, own);
      } catch (const std::bad_alloc&) {
      }
      pressure = {};
      auto resumed = cache.Acquire(deep, {}, {}, true, 0, true, true, 0,
                                   nullptr, {}, 0, nullptr, true, own);
      assert(resumed->restored_from_disk());
      assert(resumed->cached_tokens() == deep.size());
      resumed->Invalidate();
    }
  }
  {
    // An interior retry checks the checkpoint at the aligned prompt's end
    // with a lookup that reserves room per candidate. Another selection's
    // checkpoint on the same tokens is none: with room for the replay's own
    // checkpoint only, the retry still aligns to it.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      const Tokens split{1, 2, 20, 21, 50, 6};
      commit(cache, split, 5, other);
      Tokens extended{1, 2, 20, 21, 50, 6, 7, 8, 9};
      auto lease = cache.Acquire(extended, {}, {}, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, own);
      auto& state = dynamic_cast<State&>(lease->state());
      lease->PreparePrefill(split.size());
      runner->adapter->Append(state.slot, split, split);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), split.size(),
                                       false, SnapshotPurpose::kRetry, split));
      assert(lease->PublishSnapshot(split, lease->Capture(), false));
      lease->PreparePrefill(extended.size());
      extended.push_back(8);
      const auto rest = std::span(extended).subspan(split.size());
      runner->adapter->Append(state.slot, rest, rest);
      (void)lease->Commit({}, {}, extended);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > sizeof(cache::PrefixCandidate));
      auto pressure = runner->ledger
                          ->Reserve(cache::ResourceCategory::kMetadata,
                                    spare - sizeof(cache::PrefixCandidate))
                          .Convert();
      Tokens retry{1, 2, 22, 50, 6};
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true,
                                       identity(own)));
      pressure = {};
      assert(retry == split);
    }
  }
  {
    // Another selection's entries are not traversed: a missed prompt's
    // common-prefix query allocates as much beside its branches as without
    // them.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      std::array<std::size_t, 2> allocations{};
      for (const bool foreign : {false, true}) {
        ComponentTextCache cache(runner, 1, 1 << 22, {});
        if (foreign)
          for (TextRunnerToken token = 100; token < 112; ++token)
            commit(cache, Tokens{1, token, 50}, 2, other);
        commit(cache, Tokens{1, 2, 20, 50}, 3, own);
        register_selection(cache, other);
        auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
        peer->Invalidate();
        const Tokens prompt{1, 2, 22};
        counted_allocations = &allocations.at(foreign);
        const auto common =
            cache.CachedPrefixTokens(prompt, own.Inputs(nullptr), true);
        counted_allocations = nullptr;
        assert(common == 2);
      }
      assert(allocations[0] == allocations[1]);
    }
  }
  {
    // Selections register on demand and leave once nothing holds or retains
    // them: requests with ever new scales do not grow the cache's metadata.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    std::vector<std::size_t> used;
    for (const float scale : {1.0F, 2.0F, 3.0F, 4.0F}) {
      const ext::TextLoraScale override{0, scale};
      register_selection(
          cache, RequestLora(registry.Admit(std::span(&override, 1)), nullptr));
      used.push_back(runner->ledger->Snapshot().total_bytes);
    }
    assert(used[0] < used[1] && used[1] == used[2] && used[2] == used[3]);
  }
  {
    // An unchanged retry after the interrupted turn's continuation: the
    // prompt's own tokens begin the newer frontier. Rewriting it to the
    // interrupted frontier's tokens would change the identical request's
    // sampled output.
    ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
    commit(cache, Tokens{1, 2, 20, 21, 50}, 2);
    commit(cache, Tokens{1, 2, 22, 50, 6, 7}, 5);
    Tokens retry{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(retry, none, stable, 4096, false));
    assert((retry == Tokens{1, 2, 22, 50, 6}) && stable == 0);
  }
  {
    // An unchanged retry of an aligned prompt: the live frontier now ends
    // after the retried reply, and a checkpoint retains the aligned prompt.
    // A fresh tokenization would diverge from it and change sampled output.
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens aligned{1, 2, 20, 21, 50, 6};
    auto lease = cache.Acquire(aligned, {}, {}, true, 5, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(aligned.size());
    runner->adapter->Append(state.slot, aligned, aligned);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), aligned.size(),
                                     false, SnapshotPurpose::kRetry, aligned));
    assert(lease->PublishSnapshot(aligned, lease->Capture(), false));
    const Tokens reply{7};
    runner->adapter->Append(state.slot, reply, reply);
    Tokens frontier = aligned;
    frontier.push_back(7);
    (void)lease->Commit({}, {}, frontier);
    // The stable boundary before the user turn moves with the rewrite.
    Tokens retry{1, 2, 22, 50, 6};
    std::size_t stable = 4;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 5);
    auto again = cache.Acquire(retry, {}, {}, true, stable, true);
    assert(again->cache_hit());
    again->Invalidate();
    // "ský" ends at the same text as the frontier's "sk" "ý".
    retry = {1, 2, 22, 50, 6};
    stable = 3;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 4);
    // Without that checkpoint a prompt ending inside the frontier stays.
    Tokens shorter{1, 2, 22, 50};
    stable = 0;
    assert(!cache.AlignToLiveFrontier(shorter, none, stable, 4096, true));
    assert((shorter == Tokens{1, 2, 22, 50}));
  }
  {
    // The aligned prompt restored whitespace the template trimmed from a
    // reply's end. Its unchanged retry trims it again and must align too.
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, {1, 40, 42, 50}, 1);
    Tokens prompt{1, 40, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
    const Tokens aligned{1, 40, 42, 50, 6};
    assert(prompt == aligned);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    const Tokens user{6};
    runner->adapter->Append(state.slot, user, user);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), aligned.size(),
                                     false, SnapshotPurpose::kRetry, aligned));
    assert(lease->PublishSnapshot(aligned, lease->Capture(), false));
    const Tokens reply{7};
    runner->adapter->Append(state.slot, reply, reply);
    (void)lease->Commit({}, {}, Tokens{1, 40, 42, 50, 6, 7});
    // The stable boundary after the trimmed edge maps across it.
    Tokens retry{1, 40, 50, 6};
    stable = 3;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 4);
    auto again = cache.Acquire(retry, {}, {}, true, 0, true);
    assert(again->cache_hit() && again->cached_tokens() == aligned.size());
    again->Invalidate();
  }
  // The prompt the cache gives `prompt` after `frontier`, or nothing.
  const auto align = [&](const Tokens& frontier, Tokens prompt,
                         std::size_t reply = 1,
                         bool trimmed = true) -> std::optional<Tokens> {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, frontier, reply);
    const auto original = prompt;
    std::size_t stable = 0;
    if (!cache.AlignToLiveFrontier(prompt, none, stable, 4096, trimmed)) {
      assert(prompt == original && stable == 0);
      return std::nullopt;
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == frontier.size());
    lease->Invalidate();
    return prompt;
  };

  // finish=length on whitespace: the prompt trims it before <|im_end|>.
  assert((align({1, 40, 42}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert(
      (align({1, 40, 44, 43}, {1, 40, 50, 6}) == Tokens{1, 40, 44, 43, 50, 6}));
  // finish=stop after whitespace, and whitespace merged into punctuation.
  assert((align({1, 40, 42, 50}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert((align({1, 41}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  assert((align({1, 41, 50}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  // Leading whitespace of a reply.
  assert((align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}) ==
          Tokens{1, 42, 32, 33, 50, 6}));
  // Cut off inside "ský": the rest of that token follows the frontier.
  assert((align({1, 2, 20}, {1, 2, 22, 50, 6}) == Tokens{1, 2, 20, 21, 50, 6}));
  // Whitespace is not dropped before text that differs, nor kept where the
  // prompt continues the frontier differently.
  assert(!align({1, 42, 5}, {1, 6}));
  assert(!align({1, 40, 42, 5}, {1, 40, 50, 6}));
  // Text is never dropped, only whitespace.
  assert(!align({1, 40, 33}, {1, 40, 50, 6}));
  // A fragment that does not tokenize back to itself ("ie" of "Lie").
  assert(!align({1, 30}, {1, 32, 50}));
  // Whitespace a client removed inside a reply, or from a prompt the model
  // did not answer, is an edit, as is any whitespace without a template.
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}));
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}, 4));
  assert(!align({1, 40, 42}, {1, 40, 50, 6}, 1, false));
  assert(!align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}, 1, false));
  assert((align({1, 2, 20, 21, 50}, {1, 2, 22, 50, 6}, 1, false) ==
          Tokens{1, 2, 20, 21, 50, 6}));
  {
    // A later turn: the frontier keeps the whitespace an earlier one
    // restored, so the edges of that reply move with it.
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, {1, 40, 42, 50}, 1);
    Tokens prompt{1, 40, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
    assert((prompt == Tokens{1, 40, 42, 50, 6}));
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == 4);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    const Tokens tail{6, 7};
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, Tokens{1, 40, 42, 50, 6, 7});
    Tokens next{1, 40, 50, 6, 7, 8};
    assert(cache.AlignToLiveFrontier(next, none, stable, 4096, true));
    assert((next == Tokens{1, 40, 42, 50, 6, 7, 8}));
  }

  ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
  const Tokens sampled{1, 2, 3, 20, 21, 4, 32, 33, 5};
  commit(cache, sampled, 3);
  const auto unchanged = [&](Tokens prompt, std::size_t stable = 0,
                             std::size_t limit = 4096) {
    const auto original = prompt;
    const auto original_stable = stable;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, none, stable, limit, true);
    return !aligned && prompt == original && stable == original_stable;
  };
  // Already the frontier's own tokens.
  assert(unchanged({1, 2, 3, 20, 21, 4, 32, 33, 5, 6}));
  // Different text inside the answer.
  assert(unchanged({1, 2, 3, 22, 4, 30, 34, 5, 6}));
  // The prompt edits the frontier's last token.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 9, 6}));
  // The prompt ends before the frontier's text does.
  assert(unchanged({1, 2, 3, 22, 4, 32}));
  // The stable boundary lies inside the replaced tokens.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 4));
  // The aligned prompt would reach the context limit.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 0, 11));

  Tokens prompt{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t stable = 8;
  assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
  assert((prompt == Tokens{1, 2, 3, 20, 21, 4, 32, 33, 5, 6, 7}));
  assert(stable == 9);
  auto lease = cache.Acquire(prompt, {}, {}, true, stable, true);
  assert(lease->cache_hit() && lease->cached_tokens() == sampled.size());
  // A busy frontier is not offered.
  Tokens busy{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t busy_stable = 0;
  assert(!cache.AlignToLiveFrontier(busy, none, busy_stable, 4096, true));
  lease->Invalidate();
}
// Images at token positions: image k is `count` placeholder tokens (60) from
// `first`, with `pixels` standing for its contents. The identity covers each
// image's position, as the models' does.
struct MovableImages final : TextPromptContext {
  struct Image {
    std::size_t first, count;
    std::uint8_t pixels;
  };
  std::vector<Image> images;
  bool movable{true};
  static std::shared_ptr<MovableImages> Make(std::vector<Image> images,
                                             bool movable = true) {
    auto context = std::make_shared<MovableImages>();
    context->movable = movable;
    std::vector<std::uint8_t> identity;
    for (const auto& image : images) {
      context->cache_prefixes.push_back({image.first, identity});
      identity.push_back(static_cast<std::uint8_t>(image.first));
      identity.push_back(image.pixels);
    }
    context->cache_identity = identity;
    context->images = std::move(images);
    return context;
  }
  std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    if (!movable)
      return nullptr;
    auto moved = images;
    std::size_t from = common;
    for (auto& image : moved) {
      if (image.first >= seam) {
        image.first = image.first - seam + aligned_seam;
      } else if (image.first >= common && image.first + image.count <= seam) {
        const auto at = ext::FindPlaceholderRun(tokens.first(aligned_seam),
                                                from, 60, image.count);
        if (!at)
          return nullptr;
        image.first = *at;
        from = *at + image.count;
      } else if (image.first + image.count > common) {
        return nullptr;
      }
    }
    return Make(std::move(moved));
  }
};
// #1539: the replayed answer re-tokenizes as in #1154, and the prompt carries
// images. Images after the replaced tokens move with the rewrite; those the
// frontier ran must be the same ones.
void RetokenizedAnswerMovesLaterImages() {
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"},
      {21, "\xC3\xBD"},
      {22, "sk\xC3\xBD"},
      {42, "\n\n"},
      {50, "<|im_end|>"}};
  class TextRunner final : public Runner, public ext::TextLoraCapability {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string&) override {
      return {};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  using Tokens = std::vector<TextRunnerToken>;
  using Context = std::shared_ptr<const TextPromptContext>;
  using Image = MovableImages::Image;
  auto runner = std::make_shared<TextRunner>();
  // Commits `frontier`, whose reply the model generated from `reply` on.
  const auto commit = [&](ComponentTextCache& cache, const Tokens& frontier,
                          std::size_t reply, Context context) {
    const Tokens prompt(frontier.begin(), frontier.begin() + reply);
    auto lease = cache.Acquire(prompt, {}, std::move(context), true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    runner->adapter->Append(state.slot, frontier, frontier);
    (void)lease->Commit({}, {}, frontier);
  };
  // The live frontier's tokens the aligned prompt resumes, or nothing.
  const auto resume = [&](const Tokens& frontier, std::size_t reply,
                          Context frontier_context, Tokens prompt,
                          Context context, const Tokens& aligned,
                          std::vector<Image> moved) -> std::optional<size_t> {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, frontier, reply, std::move(frontier_context));
    const auto original = prompt;
    const auto original_context = context;
    std::size_t stable = 0;
    if (!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true)) {
      assert(prompt == original && context == original_context);
      return std::nullopt;
    }
    assert(prompt == aligned);
    const auto* images = dynamic_cast<const MovableImages*>(context.get());
    assert(images && images->images.size() == moved.size());
    for (std::size_t i = 0; i < moved.size(); ++i)
      assert(images->images[i].first == moved[i].first &&
             images->images[i].pixels == moved[i].pixels);
    auto lease = cache.Acquire(prompt, {}, context, true, 0, true);
    const auto cached = lease->cached_tokens();
    lease->Invalidate();
    return cached;
  };
  // A text-only frontier, then the session's first image.
  assert(resume({1, 2, 20, 21, 50}, 2, nullptr, {1, 2, 22, 50, 6, 60, 60, 7},
                MovableImages::Make({{5, 2, 9}}),
                {1, 2, 20, 21, 50, 6, 60, 60, 7}, {{6, 2, 9}}) == 5);
  // A frontier with an image, then a second one.
  const Tokens imaged{1, 60, 60, 2, 20, 21, 50};
  assert(resume(imaged, 4, MovableImages::Make({{1, 2, 9}}),
                {1, 60, 60, 2, 22, 50, 6, 60, 60, 7},
                MovableImages::Make({{1, 2, 9}, {6, 2, 8}}),
                {1, 60, 60, 2, 20, 21, 50, 6, 60, 60, 7},
                {{1, 2, 9}, {7, 2, 8}}) == imaged.size());
  // The turn after: the frontier kept the aligned tokens and the image it ran,
  // and the next prompt re-tokenizes the reply before that image again.
  const Tokens after{1, 2, 20, 21, 50, 6, 60, 60, 7, 9};
  assert(resume(after, 9, MovableImages::Make({{6, 2, 9}}),
                {1, 2, 22, 50, 6, 60, 60, 7, 9, 11, 60, 60},
                MovableImages::Make({{5, 2, 9}, {10, 2, 8}}),
                {1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 11, 60, 60},
                {{6, 2, 9}, {11, 2, 8}}) == after.size());
  // Not when that image's pixels differ from the frontier's.
  assert(!resume(after, 9, MovableImages::Make({{6, 2, 9}}),
                 {1, 2, 22, 50, 6, 60, 60, 7, 9, 11},
                 MovableImages::Make({{5, 2, 7}}), {}, {}));
  // The frontier ran other pixels at the same placeholders.
  assert(!resume(imaged, 4, MovableImages::Make({{1, 2, 7}}),
                 {1, 60, 60, 2, 22, 50, 6}, MovableImages::Make({{1, 2, 9}}),
                 {}, {}));
  // A context that cannot move its images keeps the rendered tokens.
  assert(!resume({1, 2, 20, 21, 50}, 2, nullptr, {1, 2, 22, 50, 6, 60, 60, 7},
                 MovableImages::Make({{5, 2, 9}}, false), {}, {}));
  // An adapter selection's identity covers the whole prompt, whose images
  // would move under it, so such a prompt keeps its rendered tokens.
  {
    const cache::Identity selection{1};
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7};
    Context context = MovableImages::Make({{5, 2, 9}});
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true,
                                      selection));
  }
  // The frontier's session went to another request, as a cancelled stream's
  // continuation takes it: the frontier is retained in RAM only, with the
  // identity of the image it ran.
  for (const std::uint8_t pixels : {std::uint8_t{9}, std::uint8_t{7}}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, after, 9, MovableImages::Make({{6, 2, 9}}));
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7, 9, 11, 60, 60};
    Context context = MovableImages::Make({{5, 2, pixels}, {10, 2, 8}});
    std::size_t stable = 0;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, context, stable, 4096, true);
    // Not when the frontier ran other pixels.
    assert(aligned == (pixels == 9));
    if (!aligned)
      continue;
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 11, 60, 60}));
    auto lease = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(lease->cached_tokens() == after.size());
    lease->Invalidate();
  }
  // A turn branched off the frontier, as a stream the client cancelled to
  // send the next turn does: the live frontier now ends in other text, and
  // the retained one ends in whitespace the template trimmed from the reply,
  // which only a live frontier's reply edges allow. The checkpoint of the
  // aligned image prompt still serves a re-tokenization, also when the branch
  // adds a second image after it.
  for (const auto& [second, pixels] :
       {std::pair{false, std::uint8_t{9}}, std::pair{false, std::uint8_t{7}},
        std::pair{true, std::uint8_t{9}}, std::pair{true, std::uint8_t{7}}}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens image_prompt(after.begin(), after.begin() + 9);
    const Tokens trimmed{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 42};
    const Context image_context = MovableImages::Make({{6, 2, 9}});
    auto lease = cache.Acquire(image_prompt, {}, image_context, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(image_prompt.size());
    runner->adapter->Append(state.slot, image_prompt, image_prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), image_prompt.size(),
                                     false, SnapshotPurpose::kRetry,
                                     image_prompt));
    assert(lease->PublishSnapshot(image_prompt, lease->Capture(), false));
    runner->adapter->Append(state.slot, Tokens{9, 42}, Tokens{9, 42});
    (void)lease->Commit({}, {}, trimmed);
    // The branch: another user turn (13, with an image if `second`) and its
    // cancelled reply (14).
    const Tokens turn = second ? Tokens{13, 60, 60} : Tokens{13};
    Tokens branch = trimmed;
    branch.insert(branch.end(), turn.begin(), turn.end());
    const Context branch_context =
        second ? MovableImages::Make({{6, 2, 9}, {12, 2, 8}}) : image_context;
    auto next = cache.Acquire(branch, {}, branch_context, true, 0, true);
    assert(next->cached_tokens() == trimmed.size());
    auto& next_state = dynamic_cast<State&>(next->state());
    next->PreparePrefill(branch.size());
    Tokens appended = turn;
    appended.push_back(14);
    runner->adapter->Append(next_state.slot, appended, appended);
    branch.push_back(14);
    (void)next->Commit({}, {}, branch);
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7, 9, 11};
    Context context = MovableImages::Make({{5, 2, pixels}});
    std::size_t stable = 0;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, context, stable, 4096, true);
    // Not when the checkpoint ran other pixels.
    assert(aligned == (pixels == 9));
    if (!aligned)
      continue;
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 42, 11}));
    auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == trimmed.size());
    resumed->Invalidate();
  }
  // Prefill stopped before the request's first image, as a cancel retaining
  // partial prefill does: the frontier ran no image, so a text-only follow-up
  // resumes it as it would without the image (#1725).
  for (const bool image : {false, true}) {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    const Tokens prefix{1, 2, 20, 21, 50};
    Tokens full = prefix;
    full.insert(full.end(), {6, 60, 60, 7});
    auto lease = cache.Acquire(
        full, {}, image ? MovableImages::Make({{6, 2, 9}}) : nullptr, true, 0,
        true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prefix.size());
    runner->adapter->Append(state.slot, prefix, prefix);
    (void)lease->Commit({}, {}, prefix);
    Tokens follow = prefix;
    follow.push_back(8);
    auto resumed = cache.Acquire(follow, {}, nullptr, true, 0, true);
    assert(resumed->cached_tokens() == prefix.size());
    resumed->Invalidate();
  }
  // A re-tokenized prompt ending inside a live frontier, where the frontier's
  // later image turn began: the retry checkpoint there serves it, whatever
  // image the frontier ran after it (#1725).
  for (const bool image : {false, true}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens split{1, 2, 20, 21, 50, 6}, rest{60, 60, 7};
    Tokens extended = split;
    extended.insert(extended.end(), rest.begin(), rest.end());
    auto lease = cache.Acquire(
        extended, {}, image ? MovableImages::Make({{6, 2, 9}}) : nullptr, true,
        0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(split.size());
    runner->adapter->Append(state.slot, split, split);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), split.size(), false,
                                     SnapshotPurpose::kRetry, split));
    assert(lease->PublishSnapshot(split, lease->Capture(), false));
    lease->PreparePrefill(extended.size());
    runner->adapter->Append(state.slot, rest, rest);
    runner->adapter->Append(state.slot, Tokens{8}, Tokens{8});
    extended.push_back(8);
    (void)lease->Commit({}, {}, extended);
    assert(cache.CachedPrefixTokens(split, nullptr) == split.size());
    Tokens retry{1, 2, 22, 50, 6};
    Context context;
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(retry, context, stable, 4096, true));
    assert(retry == split);
    auto resumed = cache.Acquire(retry, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == split.size());
    resumed->Invalidate();
  }
  // An unchanged retry of a text-only turn whose longer frontier added the
  // session's first image after it: that frontier, live or retained, begins
  // with the prompt's tokens and so covers the retry, and an older
  // frontier's tokens do not replace the prompt's.
  for (const bool retained : {false, true}) {
    ComponentTextCache cache(runner, retained ? 1 : 2, retained ? 1 << 22 : 0,
                             {}, false, 0, retained);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    commit(cache, {1, 2, 22, 50, 6, 60, 60, 7}, 7,
           MovableImages::Make({{5, 2, 9}}));
    if (retained) {
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    Tokens prompt{1, 2, 22, 50, 6};
    Context context;
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true));
    assert((prompt == Tokens{1, 2, 22, 50, 6}));
  }
  // A stock image replay ignores an adapted frontier, live or retained, that
  // ran its image and covers it, and aligns to the stock text frontier. A
  // stock frontier covering it keeps the retry.
  for (const bool retained : {false, true}) {
    for (const bool foreign : {false, true}) {
      ComponentTextCache cache(runner, retained ? 1 : 2, retained ? 1 << 22 : 0,
                               {}, false, 0, retained);
      const Tokens rendered{1, 2, 22, 50, 6, 60, 60, 7};
      const Context image = MovableImages::Make({{5, 2, 9}});
      auto selection = std::make_shared<ResolvedLora>();
      selection->identity = {21};
      selection->terms = std::make_shared<ext::TextLoraSelection>();
      const RequestLora lora(foreign ? selection : nullptr, image.get());
      auto lease = cache.Acquire(rendered, {}, image, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, lora);
      auto& state = dynamic_cast<State&>(lease->state());
      lease->PreparePrefill(rendered.size());
      Tokens frontier = rendered;
      frontier.push_back(8);
      runner->adapter->Append(state.slot, frontier, frontier);
      (void)lease->Commit({}, {}, frontier);
      commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
      Tokens prompt = rendered;
      Context context = image;
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(prompt, context, stable, 4096, true) ==
             foreign);
      if (!foreign) {
        assert(prompt == rendered);
        continue;
      }
      assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7}));
      auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
      assert(resumed->cached_tokens() == 5);
      resumed->Invalidate();
    }
  }
  // Stock alignment keeps upstream's rules. A text-only replay whose tokens
  // begin a stock image frontier is covered by it and keeps its tokens.
  {
    ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    commit(cache, {1, 2, 22, 50, 6, 60, 60, 7, 8}, 8,
           MovableImages::Make({{5, 2, 9}}));
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7};
    Context context;
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 22, 50, 6, 60, 60, 7}));
  }
  // A retained checkpoint borrows the reply edges of a live frontier on its
  // tokens, whatever pixels that frontier ran.
  {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens frontier{1, 60, 60, 2, 20, 42, 50};
    const Context image = MovableImages::Make({{1, 2, 9}});
    commit(cache, frontier, 6, image);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    commit(cache, frontier, 4, MovableImages::Make({{1, 2, 8}}));
    Tokens prompt{1, 60, 60, 2, 20, 50, 6};
    Context context = image;
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, context, stable, 4096, true));
    assert((prompt == Tokens{1, 60, 60, 2, 20, 42, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  // A cold request takes the slot of the older text frontier, not that of a
  // newer image frontier whose only checkpoint predates its image: that
  // frontier's identity at its end applies at the checkpoint too.
  {
    ComponentTextCache cache(runner, 2, 1 << 23, {});
    const Tokens plain(4200, 13);
    Tokens pictured(4200, 14);
    pictured[4160] = pictured[4161] = 60;
    const Context image = MovableImages::Make({{4160, 2, 9}});
    commit(cache, plain, plain.size(), nullptr);
    auto lease = cache.Acquire(pictured, {}, image, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    const Tokens before(pictured.begin(), pictured.begin() + 4000);
    lease->PreparePrefill(before.size());
    runner->adapter->Append(state.slot, before, before);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), before.size(),
                                     false, SnapshotPurpose::kRetry, before));
    assert(lease->PublishSnapshot(before, lease->Capture(), false));
    lease->PreparePrefill(pictured.size());
    const auto after = std::span(pictured).subspan(before.size());
    runner->adapter->Append(state.slot, after, after);
    (void)lease->Commit({}, {}, pictured);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    assert(cache.CachedPrefixTokens(plain, nullptr) == 0);
    assert(cache.CachedPrefixTokens(pictured, image.get()) == pictured.size());
  }
}
// Stock requests meet a fixed budget as before adapter selections existed:
// two sessions charge 69,547 bytes, and with a 4 MiB budget less a fixed
// 4,121,324-byte reservation the five-token frontier is retained (3,433
// spare bytes, the least that keeps it), so the retry aligns to it and
// continues from five cached tokens. The figures are 4d83997a's CPU build
// (its cache identity names no GPU architecture) with the pinned toolchain's
// ABI (64-bit Linux, libstdc++), where one more charged stock byte refuses
// the capture. Other ABIs size the charged objects differently; there the
// retry runs without the reservation.
void StockChargesMeetAFixedBudget() {
  // 50 stands for <|im_end|>; the template trims whitespace before it.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"}, {21, "\xC3\xBD"}, {22, "sk\xC3\xBD"}, {50, "<|im_end|>"}};
  class TextRunner final : public Runner {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  using Tokens = std::vector<TextRunnerToken>;
  auto runner = std::make_shared<TextRunner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  auto guard = cache.Acquire(Tokens{77}, {}, {}, true, 0, true);
  auto lease = cache.Acquire(Tokens{1, 2}, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  const Tokens frontier{1, 2, 20, 21, 50};
  lease->PreparePrefill(2);
  runner->adapter->Append(state.slot, frontier, frontier);
  cache::ResourceCharge pressure;
#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBCXX__) && \
    _GLIBCXX_USE_CXX11_ABI && !defined(_GLIBCXX_DEBUG) &&                \
    __SIZEOF_POINTER__ == 8
  // Fill the ledger to the same edge of the budget whatever the stock
  // charges come to. They depend on the device: on gfx1151 the cache
  // identity carries no device_arch line (cache::WithDeviceArch), which saves
  // 60 bytes against a CPU build or another GPU. Any other figure means the
  // stock charges grew.
  constexpr std::uint64_t kCharged = 4'190'871;
  const auto stock = runner->ledger->Snapshot().ram_bytes;
  assert(stock == 69'563 || stock == 69'503);
  pressure = runner->ledger
                 ->Reserve(cache::ResourceCategory::kMetadata, kCharged - stock)
                 .Convert();
#endif
  (void)lease->Commit({}, {}, frontier);
  pressure = {};
  cache.Acquire(Tokens{321, 322}, {}, {}, true, 0, true)->Invalidate();
  guard->Invalidate();
  Tokens retry{1, 2, 22, 50, 6};
  std::shared_ptr<const TextPromptContext> context;
  std::size_t stable = 0;
  assert(cache.AlignToLiveFrontier(retry, context, stable, 4096, false));
  auto resumed = cache.Acquire(retry, {}, context, true, 0, true);
  assert(resumed->cached_tokens() == frontier.size());
  auto& resumed_state = dynamic_cast<State&>(resumed->state());
  const auto tail = std::span(retry).subspan(resumed->cached_tokens());
  resumed->PreparePrefill(retry.size());
  runner->adapter->Append(resumed_state.slot, tail, tail);
  sampling::SamplerState sampler;
  assert(runner->SelectNext(resumed_state, sampler).token == 67'768);
  resumed->Invalidate();
}
// Disk metadata admission is independent of the RAM and disk budgets.
// Account for a fully committed disk-capture pool without allocating its bytes.
void RamCacheOffAllowsLargeDiskIndexMetadata() {
  class AccountingRunner final : public Runner {
  public:
    mutable cache::ResourceLedger* ledger{};
    mutable cache::ResourceCharge backing;
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& resources, std::size_t ram) const override {
      ledger = &resources;
      auto result = Runner::CreateComponentCacheResources(resources, ram);
      result->commit_backing = [this](std::size_t bytes) {
        backing = ledger->Reserve(cache::ResourceCategory::kBackingFree, bytes)
                      .Convert();
      };
      return result;
    }
  };
  for (const std::size_t ram : {std::size_t{1}, std::size_t{2} << 30}) {
    const TemporaryDirectory temp("gufo-component-off-disk-metadata-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20};
    auto runner = std::make_shared<AccountingRunner>();
    ComponentTextCache cache(runner, 1, ram, disk, false, 0, false);
    assert(runner->backing.Info().bytes == 512ULL << 20);
    assert(runner->ledger->Limits().staging_bytes ==
           cache::kDefaultDiskStagingBytes);
    const auto before = runner->ledger->Snapshot().ram_bytes;
    auto metadata = runner->ledger->Reserve(cache::ResourceCategory::kMetadata,
                                            128ULL << 20);
    assert(runner->ledger->Snapshot().ram_bytes == before + (128ULL << 20));
    auto payload =
        runner->backing.ReserveBacking(cache::ResourceCategory::kPrivateState)
            .Convert();
    auto pin = payload.PinPersistence();
    assert(runner->ledger->Snapshot().persistence_pinned_bytes == 512ULL << 20);
    auto extra =
        runner->ledger->Reserve(cache::ResourceCategory::kPrivateState, 1)
            .Convert();
    bool rejected = false;
    try {
      auto excess_pin = extra.PinPersistence();
    } catch (const std::bad_alloc&) {
      rejected = true;
    }
    assert(rejected);
  }
}
// With a disk cache the off RAM cache keeps no checkpoint in RAM and commits
// only the backing disk captures copy through.
void RamCacheOffWithDiskCommitsOnlyStagingBacking() {
  const TemporaryDirectory temp("gufo-component-off-disk-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  class CountingRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t bytes) {
        committed = bytes;
      };
      return resources;
    }
  };
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  std::uint64_t hash;
  {
    auto runner = std::make_shared<CountingRunner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk, false, 0, false);
    assert(runner->committed != 0 && runner->committed <= 512ULL << 20);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(!lease->TryReserveSnapshot(0, prompt.size(), false,
                                      SnapshotPurpose::kHistory, prompt));
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    // The capture is queued as soon as it is staged, so its backing returns
    // without waiting for the request to publish it (#1260).
    const auto queued = lease->Metrics().disk_queued_bytes;
    assert(queued > 0);
    // Nothing is retained in RAM; the checkpoint goes to disk alone, and
    // publication queues it no second time.
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes == queued);
    (void)lease->Commit(prompt, {}, prompt);
  }
  auto runner = std::make_shared<CountingRunner>();
  ComponentTextCache cache(runner, 1, 1, disk, false, 0, false);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->restored_from_disk() &&
         lease->cached_tokens() == prompt.size());
  auto& state = dynamic_cast<State&>(lease->state());
  assert(runner->adapter->RecurrentHash(state.slot) == hash);
}
// A host that keeps less than its reserve after loading measures a ceiling
// below what the slots already pinned. With the RAM cache on, the load fails
// with the remedies instead of a bare bad_alloc. With it off, the server
// still loads, and the disk cache persists and restores.
void HostBelowReserveRefusesUnlessRamCacheOff() {
  constexpr std::size_t kPin = 512 << 10;
  const TemporaryDirectory temp("gufo-component-host-short-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  class ShortHostRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    mutable std::vector<cache::ResourceCharge> pins;
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      // After the slots pinned their buffers, the host has nothing left
      // above its reserve.
      claim.retained_snapshot_capacity_bytes = 0;
      claim.retained_snapshot_ceiling_bytes = 0;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->stream = [this, &ledger,
                           stream = std::move(resources->stream)] {
        if (!committed)
          pins.push_back(
              ledger.Reserve(cache::ResourceCategory::kMetadata, kPin)
                  .Convert());
        return stream();
      };
      resources->pinned_bytes = [this] { return pins.size() * kPin; };
      resources->commit_backing = [this](std::size_t bytes) {
        committed = bytes;
      };
      return resources;
    }
  };
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto refused = [](const auto& load) {
    try {
      load();
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      return message.find("host reserve") != std::string::npos &&
             message.find("--cache-ram-bytes off") != std::string::npos;
    }
    return false;
  };
  for (const bool enabled : {true, false}) {
    // Through the pool, as serving builds it. A host with nothing above its
    // reserve reports a ceiling of 0, also before the slots allocate; the
    // cache's own metadata must still fit to report it, or to serve off.
    const TemporaryDirectory pool_temp("gufo-component-host-zero-test");
    const TextRunnerDiskCacheOptions pool_disk{
        .directory = pool_temp.path().string(),
        .capacity_bytes = 1 << 20,
        .min_checkpoint_step_tokens = 1};
    const TextRunnerRamCacheOptions ram{.capacity_bytes = 1ULL << 30,
                                        .enabled = enabled};
    if (enabled) {
      assert(refused([&] {
        TextRunnerPool pool(std::make_shared<ShortHostRunner>(), 1, pool_disk,
                            ram);
      }));
      continue;
    }
    TextRunnerPool pool(std::make_shared<ShortHostRunner>(), 1, pool_disk, ram);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    assert(Generate(request) != 0);
  }
  // An explicit RAM budget, as in --cache-ram-bytes 1073741824.
  assert(refused([&] {
    ComponentTextCache cache(std::make_shared<ShortHostRunner>(), 1, 1 << 24,
                             disk, false, 0, true);
  }));
  // The same host serves with --cache-ram-bytes off.
  constexpr auto kOff = ComponentTextCache::kOffMetadataBytes;
  std::uint64_t hash;
  {
    auto runner = std::make_shared<ShortHostRunner>();
    ComponentTextCache cache(runner, 1, 0, disk, false, kOff, false);
    assert(!runner->pins.empty());
    // Only the disk-only backing of the off mode, no RAM cache budget.
    assert(runner->committed != 0 && runner->committed <= 512ULL << 20);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 0);
    (void)lease->Commit(prompt, {}, prompt);
  }
  auto runner = std::make_shared<ShortHostRunner>();
  ComponentTextCache cache(runner, 1, 0, disk, false, kOff, false);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->restored_from_disk() &&
         lease->cached_tokens() == prompt.size());
  auto& state = dynamic_cast<State&>(lease->state());
  assert(runner->adapter->RecurrentHash(state.slot) == hash);
}
// An explicit budget the host cannot hold is trimmed, and the cache reports
// what it actually got, which the pool logs as ram_cache_trimmed.
void TrimmedRamBudgetIsReported() {
  class TrimRunner final : public Runner {
  public:
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = 1 << 20;
      claim.retained_snapshot_ceiling_bytes = 2 << 20;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [](std::size_t) {};
      return resources;
    }
  };
  ComponentTextCache trimmed(std::make_shared<TrimRunner>(), 1, 3 << 20, {},
                             false, 4 << 20, true);
  assert(trimmed.ram_budget() == 2 << 20);
  ComponentTextCache off(std::make_shared<TrimRunner>(), 1, 3 << 20, {}, false,
                         4 << 20, false);
  assert(off.ram_budget() == 0);
}
// With the RAM cache off, a capture within the disk step of a published
// checkpoint has nowhere to go. The cache refuses it at reservation, so no
// caller logs a failed capture. With the RAM cache on it goes to RAM.
void RamCacheOffRefusesCapturesWithinTheDiskStep() {
  for (const bool enabled : {true, false}) {
    const TemporaryDirectory temp("gufo-component-off-step-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20};
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, enabled);
    std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
    for (int turn = 0; turn < 2; ++turn) {
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(prompt).subspan(lease->cached_tokens());
      runner->adapter->Append(state.slot, tail, tail);
      // The first turn has no checkpoint within the step. The second is nine
      // tokens past one, far inside the default 2048-token step.
      const auto reserved =
          lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                    SnapshotPurpose::kContinuation, prompt);
      assert(reserved == (turn == 0 || enabled));
      if (reserved) {
        // Only the RAM cache retains the capture; off sends it to disk alone.
        const auto retained =
            lease->PublishSnapshot(prompt, lease->Capture(), false);
        assert((retained != 0) == enabled);
      }
      (void)lease->Commit(prompt, {}, prompt);
      prompt.push_back(99);
    }
  }
}
// Inputs whose tokens must be evaluated together, such as images. A span is
// [first, end): positions strictly inside it are not legal stops.
struct SpanContext final : TextPromptContext {
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  std::size_t PrefillStop(std::size_t position, bool up) const override {
    for (const auto& [first, end] : spans)
      if (position > first && position < end)
        return up ? end : first;
    return position;
  }
};
std::shared_ptr<SpanContext> Spans(
    std::vector<std::pair<std::size_t, std::size_t>> spans) {
  auto context = std::make_shared<SpanContext>();
  context->spans = std::move(spans);
  return context;
}
std::vector<TextRunnerToken> SpanPrompt(std::size_t tokens) {
  std::vector<TextRunnerToken> prompt(tokens);
  std::iota(prompt.begin(), prompt.end(), 10);
  return prompt;
}
void IndivisibleInputsAreNotSplit() {
  using Stops = std::vector<std::size_t>;
  using Context = std::shared_ptr<const TextPromptContext>;
  // Prefill in steps of `budget` and report where the steps ended.
  const auto steps = [](std::size_t tokens, std::size_t budget, Context context,
                        std::size_t alignment = 1, std::size_t stable = 0) {
    auto runner = std::make_shared<Runner>();
    runner->alignment = alignment;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(SpanPrompt(tokens), sampling::SamplingConfig{},
                                {}, std::move(context), true, stable);
    while (!request.prefill_complete())
      (void)request.Prefill(budget);
    request.Invalidate();
    return runner->pass_ends;
  };
  // A budget stops before an input, and a step starting at one takes it whole.
  assert(steps(20, 3, Spans({{4, 14}})) == Stops({3, 4, 14, 17, 20}));
  assert(steps(20, 3, Spans({{4, 10}, {10, 16}})) ==
         Stops({3, 4, 10, 16, 19, 20}));
  assert(steps(12, 3, Spans({{0, 6}})) == Stops({6, 9, 12}));
  assert(steps(12, 3, Spans({{8, 12}})) == Stops({3, 6, 8, 12}));
  // A budget ending exactly at an input's edges is not moved.
  assert(steps(20, 3, Spans({{5, 8}})) == Stops({3, 5, 8, 11, 14, 17, 20}));
  // No declared spans change no step.
  assert(steps(20, 3, {}) == Stops({3, 6, 9, 12, 15, 18, 20}));
  assert(steps(20, 3, Spans({})) == steps(20, 3, {}));
  // With an alignment a stop is both aligned and outside every input; only
  // the prompt end may be off the alignment.
  assert(steps(42, 6, Spans({{10, 19}}), 4) ==
         Stops({4, 8, 20, 24, 28, 32, 36, 40, 42}));
  assert(steps(42, 64, Spans({{22, 29}}), 4, 30) == Stops({20, 42}));
  assert(steps(42, 64, Spans({}), 4, 30) == Stops({28, 42}));
  // A planned capture inside an input moves before it.
  const auto planned = steps(3000, 4096, {});
  assert(planned.size() > 1);
  const auto capture = planned.front();
  const auto moved = steps(3000, 4096, Spans({{capture - 8, capture + 8}}));
  assert(moved.front() == capture - 8);
  assert(steps(3000, 4096, Spans({{capture, capture + 8}})).front() == capture);
  // The stable boundary lies inside the input: its checkpoint moves before it.
  for (const bool in_pass : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->in_pass = in_pass;
    runner->max_in_pass_tail = 16;
    TextRunnerPool pool(runner, 1);
    const auto prompt = SpanPrompt(20);
    const auto spans = Spans({{4, 14}});
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, spans, true, 10);
    while (!first.prefill_complete())
      (void)first.Prefill(64);
    assert(runner->pass_ends == (in_pass ? Stops({20}) : Stops({4, 20})));
    assert(runner->in_pass_points == (in_pass ? Stops({4}) : Stops{}));
    (void)first.Commit();
    auto edited = prompt;
    edited[12] += 1000;
    auto second =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, spans, true, 10);
    assert(second.cached_prompt_tokens() == 4);
    second.Invalidate();
  }
  // A peer's shared prefix ending inside an input stops before the input.
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto leader = pool.Acquire(SpanPrompt(1600), sampling::SamplingConfig{}, {},
                               Spans({{900, 1100}}));
    assert(leader.ShareCheckpoint(1000) == 900);
    while (!leader.prefill_complete())
      (void)leader.Prefill(4096);
    assert(runner->pass_ends.front() == 900);
    leader.Invalidate();
  }
  // A checkpoint or live frontier from a prompt without the input cannot
  // resume inside it, even with the same tokens.
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    const auto prompt = SpanPrompt(20);
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 10);
    Prefill(first);
    (void)first.Commit();
    auto edited = prompt;
    edited[15] += 1000;
    auto plain =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, {}, true, 0);
    assert(plain.cached_prompt_tokens() == 10);
    plain.Invalidate();
    auto spanned = pool.Acquire(edited, sampling::SamplingConfig{}, {},
                                Spans({{4, 14}}), true, 0);
    assert(spanned.cached_prompt_tokens() == 0);
    spanned.Invalidate();
  }
  for (const bool spanned : {false, true}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto history = SpanPrompt(10);
    auto first = pool.Acquire(history);
    Prefill(first);
    history.push_back(Generate(first));
    (void)first.Commit();
    history.resize(30, 7);
    Context context;
    if (spanned)
      context = Spans({{4, 14}});
    auto next =
        pool.Acquire(history, sampling::SamplingConfig{}, {}, context, true, 0);
    assert(next.cached_prompt_tokens() == (spanned ? 0 : 11));
    next.Invalidate();
  }
  // A runner stopping inside an input fails the request.
  {
    class ShortStepRunner final : public Runner {
    public:
      TextPrefillStep Prefill(TextRunnerState& state,
                              std::span<const TextRunnerToken> prompt,
                              std::size_t offset,
                              std::size_t budget) const override {
        return Runner::Prefill(state, prompt, offset,
                               std::min<std::size_t>(budget, 6));
      }
    };
    TextRunnerPool pool(std::make_shared<ShortStepRunner>(), 1);
    auto request = pool.Acquire(SpanPrompt(20), sampling::SamplingConfig{}, {},
                                Spans({{4, 14}}));
    bool failed = false;
    try {
      (void)request.Prefill(64);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    assert(failed);
    request.Invalidate();
  }
  // A hook moving a stop the wrong way fails instead of hanging.
  {
    struct WrongWayContext final : TextPromptContext {
      std::size_t PrefillStop(std::size_t position, bool) const override {
        return position > 4 && position < 14 ? 4 : position;
      }
    };
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(SpanPrompt(20), sampling::SamplingConfig{}, {},
                                std::make_shared<WrongWayContext>());
    bool failed = false;
    try {
      while (!request.prefill_complete())
        (void)request.Prefill(3);
    } catch (const std::logic_error&) {
      failed = true;
    }
    assert(failed);
    request.Invalidate();
  }
}
// Waits until the disk writer has completed every queued or active write
// and released its job, however long its syncs take (kDiskWriteHang).
bool DiskWritesSettle(const ComponentTextCache& cache) {
  const auto writing = [&] {
    const auto stats = cache.PersistenceStats();
    return stats && stats->pending != 0;
  };
  const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
  while (writing() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  return !writing();
}
// Shared session state (#715): reclaiming state never fails a disk write
// that reads a session's rows in place. Its rows stay mapped below the
// write, and its frontier is dropped only after the write publishes, so
// the conversation comes back from disk.
void SharedStateReclaimWaitsForDiskWrites() {
  constexpr std::size_t kPage = mem::kPageBytes;
  struct Gate {
    std::atomic<bool> entered{false};
    std::binary_semaphore reading{0}, release{0};
  };
  // 1,024 tokens per page, 8 pages at full context.
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1024,
                                           .rows = 8192};
  struct SharedRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    mutable std::mutex mutex;
    mutable std::map<const cache::Slot*, std::shared_ptr<mem::StateAccount>>
        accounts;
    // Rows every trim kept.
    mutable std::vector<std::size_t> trims;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 8192;
      return descriptor;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      const std::lock_guard lock(mutex);
      auto& account = accounts[&slot];
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(
            kShape, 1, [this, raw = account.get()](std::size_t rows) {
              trims.push_back(rows);
              const auto keep = mem::RegionPageBytes(kShape, rows);
              if (raw->mapped_bytes() > keep)
                raw->OnUnmap(raw->mapped_bytes() - keep);
            });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };
  auto& ledger = mem::StateLedger::Process();
  assert(ledger.ChargedBytes() == 0 && ledger.PromiseCap() == 0);
  ledger.SetPromiseCap(7 * kPage);
  const TemporaryDirectory temp("gufo-component-shared-state-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .staging_capacity_bytes = 8,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> other(3000);
  std::iota(other.begin(), other.end(), 20000);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<SharedRunner>();
    runner->rows_per_chunk = 64;
    runner->row_backing_bytes = 64 * sizeof(cache::Token);
    ComponentTextCache cache(runner, 2, 1 << 24, disk);
    assert(cache.shared_state());
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, true,
                               prompt.size(), nullptr);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto account = state.account;
    assert(account && account->charged_bytes() == 5 * kPage);
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    // The region maps its five pages and one ahead.
    assert(account->OnMap(6 * kPage));
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    // The disk write reads the slot's rows in place and is held there.
    assert(runner->gate->reading.try_acquire_for(kDiskWriteHang));
    const auto pending = cache.PendingPublication(prompt, {});
    assert(pending && pending->checkpoint_id);
    (void)lease->Commit(prompt, {}, prompt);
    lease.reset();
    // As if a shorter request had since run on the session: its need is
    // below the rows the write still reads.
    assert(account->SetNeed(1000));
    assert(ledger.ChargeableBytes() == kPage);

    // Four pages for another prompt: the page past the write is trimmed,
    // but not the write's rows, and the frontier the write reads stays.
    assert(!cache.ReclaimState(4 * kPage, other, nullptr,
                               ComponentTextCache::kStateWriteWait));
    {
      const std::lock_guard lock(runner->mutex);
      assert(!runner->trims.empty());
      for (const auto rows : runner->trims)
        assert(rows >= prompt.size());
    }
    assert(account->mapped_bytes() == 5 * kPage);
    assert(ledger.ChargeableBytes() == 2 * kPage);
    assert(cache.PendingPublication(prompt, {}, pending->checkpoint_id));
    // A lossless reclaim (a read-only request fitting beside a frontier)
    // skips that frontier even with no wait at all, instead of dropping it
    // with its write.
    assert(!cache.ReclaimState(7 * kPage, other, nullptr, {}, true,
                               static_cast<std::size_t>(-1),
                               /*lossless=*/true));
    assert(account->mapped_bytes() == 5 * kPage);
    assert(cache.PendingPublication(prompt, {}, pending->checkpoint_id));

    // Once the write has published, the frontier goes too when the whole
    // budget is asked for. Wait for the write itself, not a fixed time.
    runner->gate->release.release();
    assert(DiskWritesSettle(cache));
    assert(cache.ReclaimState(7 * kPage, other, nullptr,
                              ComponentTextCache::kStateWriteWait));
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id));
    assert(account->charged_bytes() == 0 && account->mapped_bytes() == 0);
    assert(ledger.ChargeableBytes() == 7 * kPage);
  }
  assert(ledger.ChargedBytes() == 0);
  ledger.SetPromiseCap(0);
  {
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 64;
    runner->row_backing_bytes = 64 * sizeof(cache::Token);
    ComponentTextCache cache(runner, 1, 1 << 24, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() &&
           lease->cached_tokens() == prompt.size());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
}
// A runner whose capture allocations or streams can be refused on demand, to
// reach each refusal site.
class RefusingRunner final : public Runner {
public:
  mutable bool refuse_allocations{}, refuse_streams{};
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->allocate = [this, allocate = std::move(resources->allocate)](
                              const cache::PayloadRequest& request) {
      if (refuse_allocations)
        throw cache::ResourceExhausted();
      return allocate(request);
    };
    resources->stream = [this, stream = std::move(resources->stream)] {
      if (refuse_streams)
        throw cache::ResourceExhausted();
      return stream();
    };
    // A backing that cannot grow: the refusal names it (#1898).
    resources->committed_backing_bytes = [] { return std::size_t{4096}; };
    // Part of it given back to the host, below a capacity of 8192 bytes.
    resources->surrendered_backing_bytes = [] { return std::size_t{1024}; };
    resources->backing_capacity_bytes = [] { return std::size_t{8192}; };
    resources->backing_limit = [this]() -> const char* {
      return refuse_allocations ? "host_reserve" : nullptr;
    };
    return resources;
  }
};
// A capture larger than the RAM budget, or any capture with the RAM cache
// off, goes to disk only. Without persistence it is refused before any
// staging, and its event says so with the bytes it needed and the budget.
// With persistence, a refusal past staging names no specific site.
void DiskOnlyCaptureRefusalsNameTheirSite() {
  struct Case {
    bool ram_enabled, persist;
    const char *reason, *site;
  };
  for (const auto& c : {Case{true, false, "over_budget", "not_persisted"},
                        Case{false, false, "ram_off", "not_persisted"},
                        Case{true, true, "over_budget", "other"}}) {
    const TemporaryDirectory temp("gufo-component-disk-only-site-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<RefusingRunner>();
    runner->private_blocks = 2;
    runner->rows_per_chunk = 4096;
    constexpr std::size_t kRam = 448 << 10;
    std::vector<TextRunnerToken> prompt(65536);
    std::iota(prompt.begin(), prompt.end(), 10);
    std::size_t bytes{}, budget{};
    const char* reason{};
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kRam, disk, false, 0, c.ram_enabled);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, c.persist);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      bytes = lease->CaptureBytes();
      assert(bytes > kRam);
      assert(lease->TryReserveSnapshot(bytes, prompt.size(), false,
                                       SnapshotPurpose::kContinuation, prompt));
      // With persistence, staging fits and its copy then finds no stream.
      // Without it, the capture is refused before it needs one.
      runner->refuse_streams = true;
      try {
        (void)lease->Capture();
      } catch (const cache::ResourceExhausted& error) {
        reason = error.what();
      }
      runner->refuse_streams = false;
      lease->Invalidate();
    });
    assert(reason && std::string_view(reason) == c.reason);
    const auto refused = LogLines(log, "event=capture_refused");
    assert(refused.size() == 1);
    const auto budget_at = refused[0].find(" budget_bytes=");
    assert(budget_at != std::string::npos);
    budget = std::stoull(refused[0].substr(budget_at + 14));
    if (c.ram_enabled)
      assert(budget == kRam);
    assert(refused[0].find(
               std::string("event=capture_refused reason=") + c.reason +
               " tokens=65536 bytes=" + std::to_string(bytes) +
               " budget_bytes=" + std::to_string(budget) + " site=" + c.site +
               " requested_bytes=0 ledger_ram_bytes=") != std::string::npos);
  }
}
// A capture that fits the RAM budget but finds no room after eviction falls
// back to disk. Without a disk cache RAM was its only place, so the event
// names `ram` and asks for the whole payload. With one, a disk checkpoint
// already sits within the step of this boundary, so the event names
// `disk_step` and asks the disk for nothing.
void RamRefusalNamesRamOrDiskStep() {
  for (const bool disk_on : {false, true}) {
    const TemporaryDirectory temp("gufo-component-ram-site-test");
    const auto disk = disk_on ? std::optional<TextRunnerDiskCacheOptions>(
                                    {.directory = temp.path().string(),
                                     .capacity_bytes = 1 << 20,
                                     .min_checkpoint_step_tokens = 64})
                              : std::nullopt;
    auto runner = std::make_shared<RefusingRunner>();
    std::vector<TextRunnerToken> prompt(72);
    std::iota(prompt.begin(), prompt.end(), 10);
    constexpr std::size_t kRam = 1 << 22;
    std::size_t bytes{};
    const char* reason{};
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kRam, disk);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto head = std::span(prompt).first(64);
      runner->adapter->Append(state.slot, head, head);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      assert(lease->PublishSnapshot({head.begin(), head.end()},
                                    lease->Capture(), false));
      const auto tail = std::span(prompt).subspan(64);
      runner->adapter->Append(state.slot, tail, tail);
      bytes = lease->CaptureBytes();
      assert(bytes && bytes <= kRam);
      assert(lease->TryReserveSnapshot(bytes, prompt.size(), false,
                                       SnapshotPurpose::kContinuation, {}));
      runner->refuse_allocations = true;
      try {
        (void)lease->Capture();
      } catch (const cache::ResourceExhausted& error) {
        reason = error.what();
      }
      runner->refuse_allocations = false;
      lease->Invalidate();
    });
    assert(reason && std::string_view(reason) == "byte_capacity");
    const auto refused = LogLines(log, "event=capture_refused");
    assert(refused.size() == 1);
    assert(
        refused[0].find(
            "event=capture_refused reason=byte_capacity tokens=72 bytes=" +
            std::to_string(bytes) + " budget_bytes=" + std::to_string(kRam) +
            (disk_on ? " site=disk_step requested_bytes=0"
                     : " site=ram requested_bytes=" + std::to_string(bytes)) +
            " ledger_ram_bytes=") != std::string::npos);
    assert(refused[0].find(" backing_committed_bytes=4096 "
                           "backing_surrendered_bytes=1024 "
                           "backing_capacity_bytes=8192 "
                           "backing_limited=host_reserve") !=
           std::string::npos);
  }
}
// With the RAM cache off a capture is queued for disk as it is taken, and
// a busy session holds the writer for up to kPersistenceYieldLimit (500 ms)
// after its first job, which the nine tiny captures below finish well within.
// Branch points are never coalesced, so a
// queue full of them refuses a later prompt capture, and the event says so.
// Invalidation then retires the queued branch points' sources.
void DiskCaptureQueueRefusalIsLogged() {
  const TemporaryDirectory temp("gufo-component-queue-refused-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<Runner>();
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17};
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, 1, 1 << 22, disk, false, 0, false);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    std::vector<std::unique_ptr<ContinuationSnapshot>> snapshots;
    const auto capture = [&](SnapshotPurpose purpose) {
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, purpose, prompt));
      snapshots.push_back(lease->Capture());
      assert(snapshots.back());
    };
    // The queue holds eight jobs.
    for (int i = 0; i < 8; ++i)
      capture(SnapshotPurpose::kBranchPoint);
    const auto queued = lease->Metrics().disk_queued_bytes;
    assert(queued > 0);
    capture(SnapshotPurpose::kContinuation);
    assert(lease->Metrics().disk_queued_bytes == queued);
    lease->Invalidate();
  });
  const auto skipped = LogLines(log, "event=persistence_skipped");
  assert(skipped.size() == 1);
  assert(
      skipped[0].ends_with("event=persistence_skipped reason=queue_refused "
                           "tokens=8 source=capture"));
  const auto incomplete = LogLines(log, "event=persistence_incomplete");
  assert(!incomplete.empty());
  for (const auto& line : incomplete)
    assert(line.find("event=persistence_incomplete checkpoint_id=") !=
               std::string::npos &&
           line.ends_with(" tokens=8"));
}
// A disk-only capture admits its metadata as its staging does: on a full
// ledger it reclaims RAM checkpoints and retries. It takes the RAM
// checkpoint of its own conversation that it supersedes, which is also on
// disk, not another conversation's, and keeps the checkpoint its turn
// restored from.
void OverBudgetCaptureReclaimsForItsMetadata() {
  constexpr std::size_t kRam = 4 << 20;
  const auto make_runner = [] {
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 128;
    runner->row_bytes = 1024;
    runner->row_backing_bytes = 128 * 1024;
    runner->total_row_bytes = 24 * runner->row_backing_bytes;
    return runner;
  };
  const auto append = [](Runner& runner, auto& lease, auto tokens) {
    auto& state = dynamic_cast<State&>(lease->state());
    runner.adapter->Append(state.slot, tokens, tokens);
  };
  const auto publish = [](auto& lease, std::span<const TextRunnerToken> t) {
    const std::vector<TextRunnerToken> tokens(t.begin(), t.end());
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     tokens));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
  };
  // 2176 tokens past the restored 256 cost 4.25 MiB, more than the budget.
  std::vector<TextRunnerToken> prompt(2432);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> other(128);
  std::iota(other.begin(), other.end(), 90000);
  // Holds all but `spare` of what the ledger has left, as a full RAM cache
  // does.
  const auto hold = [](Runner& runner, std::size_t spare = 0) {
    const auto room = runner.ledger->Limits().ram_bytes -
                      runner.ledger->Snapshot().ram_bytes - spare;
    return runner.ledger->Reserve(cache::ResourceCategory::kMetadata, room);
  };
  // A retained prefix makes the disk-step lookup reserve metadata before
  // the job itself does. Pressure at commit must only refuse persistence.
  {
    const TemporaryDirectory temp("gufo-component-prefix-pressure-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 26,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = make_runner();
    ComponentTextCache cache(runner, 2, kRam, disk);
    const auto prefix = std::span(prompt).first(64);
    {
      auto first = cache.Acquire(prefix, {}, {}, true, 0, true, false);
      append(*runner, first, prefix);
      publish(first, prefix);
      (void)first->Commit({}, {}, {prefix.begin(), prefix.end()});
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == prefix.size());
    append(*runner, lease, std::span(prompt).subspan(prefix.size()));
    assert(lease->CaptureBytes() > kRam);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    const auto log = CaptureCacheLog([&] {
      const auto full = hold(*runner);
      assert(lease->Commit(prompt, std::move(snapshot), prompt) == 0);
    });
    assert(lease->Metrics().disk_queued_bytes == 0);
    assert(log.find("event=persistence_refused reason=allocation") !=
           std::string::npos);
  }
  // The bytes the capture's metadata asks for, from a cache that has no RAM
  // checkpoint to reclaim.
  std::size_t requested = 0;
  {
    const TemporaryDirectory temp("gufo-component-metadata-size-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 28,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = make_runner();
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kRam, disk);
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      append(*runner, lease, std::span(prompt));
      assert(lease->CaptureBytes() > kRam);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       prompt));
      const auto full = hold(*runner);
      bool refused = false;
      try {
        (void)lease->Capture();
      } catch (const cache::ResourceExhausted&) {
        refused = true;
      }
      assert(refused);
      lease->Invalidate();
    });
    const auto lines = LogLines(log, "event=capture_refused");
    assert(lines.size() == 1);
    const auto at = lines[0].find(" site=metadata requested_bytes=");
    assert(at != std::string::npos);
    requested = std::stoul(lines[0].substr(at + 31));
    assert(requested);
  }
  const TemporaryDirectory temp("gufo-component-metadata-reclaim-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 28,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = make_runner();
  std::unique_ptr<ContinuationSnapshot> snapshot;
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, 1, kRam, disk);
    // Another conversation's checkpoint, then this one's at 128 and at 256
    // tokens. Only the one at 128 is written to disk, and its write ends
    // before the capture, so no write changes the ledger meanwhile.
    for (const auto& [tokens, end, persist] :
         {std::tuple{std::span<const TextRunnerToken>(other), 0, false},
          std::tuple{std::span<const TextRunnerToken>(prompt).first(128), 0,
                     true},
          std::tuple{std::span<const TextRunnerToken>(prompt).first(256), 128,
                     false}}) {
      auto lease = cache.Acquire(tokens, {}, {}, true, 0, true, persist);
      assert(lease->cached_tokens() == static_cast<std::size_t>(end));
      append(*runner, lease, tokens.subspan(end));
      publish(lease, tokens);
      (void)lease->Commit(
          {}, {}, std::vector<TextRunnerToken>(tokens.begin(), tokens.end()));
      const auto ids = lease->Metrics().captured_checkpoint_ids;
      assert(ids.size() == 1);
      const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
      const auto pending = [&] {
        return (persist && cache.PendingPublication(tokens, nullptr, ids[0])) ||
               runner->ledger->Snapshot().persistence_pinned_bytes != 0;
      };
      while (pending() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      assert(!pending());
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == 256 && !lease->restored_from_disk());
    append(*runner, lease, std::span(prompt).subspan(256));
    assert(lease->CaptureBytes() > kRam);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    {
      // One byte short: one reclaimed checkpoint is enough.
      const auto full = hold(*runner, requested - 1);
      snapshot = lease->Capture();
    }
    assert(snapshot && snapshot->PayloadBytes() > kRam);
    assert(!lease->PublishSnapshot(prompt, std::move(snapshot), false));
    (void)lease->Commit({}, {}, prompt);
    assert(cache.CachedPrefixTokens(other, nullptr) == other.size());
    assert(cache.CachedPrefixTokens(std::span(prompt).first(300), nullptr) ==
           256);
  });
  assert(LogLines(log, "event=capture_refused").empty());
  const auto removed = LogLines(
      log, "event=retention action=" +
               std::to_string(
                   static_cast<unsigned>(cache::RetentionAction::kRemoved)) +
               " reason=" +
               std::to_string(static_cast<unsigned>(
                   cache::RetentionReason::kByteCapacity)));
  assert(removed.size() == 1 &&
         removed[0].find(" tokens=128 ") != std::string::npos);
}
// Waits, as a tool call's gap does, until the turn's disk-only captures have
// published and no write still pins RAM. It waits unconditionally, unlike
// admission, which waits for a pending write only when it would restore
// more than 4096 tokens beyond the usable cache and a prefill estimate
// bounds the wait. A turn of a few hundred tokens, as here, gets no wait
// in production and can still meet the next-turn race: a restore into the
// slot that a pending write reads.
void AwaitTurnWrites(TextRunnerPool& pool, const Runner& runner,
                     std::span<const TextRunnerToken> executed,
                     std::span<const std::uint64_t> captured) {
  const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
  const auto pending = [&] {
    for (const auto id : captured)
      if (pool.PendingPublication(executed, nullptr, id))
        return true;
    return runner.ledger->Snapshot().persistence_pinned_bytes != 0;
  };
  while (pending() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  assert(!pending());
}
// An agent conversation outgrows the RAM budget and re-renders its reply
// every turn. Wide rows make payload outweigh token metadata, as on a real
// model, and the backing takes most of the budget, as a device pool does.
// Once a checkpoint no longer fits, each turn restores the previous turn's
// disk checkpoint, and that restore is captured into RAM again. Byte
// pressure from the next, disk-only capture evicts that copy; demoting it
// would rewrite a checkpoint already on disk, and the write would pin the
// backing the eviction was meant to free, so every later capture would be
// refused and the disk checkpoint would stay at the first over-budget turn.
// With `at_once`, each next turn arrives before the previous turn's disk
// write finished. A disk-only capture reads its rows in place from the slot,
// and the next turn diverges from the live frontier, so restoring into that
// slot would retire the write: the turn waits for it instead.
void OverBudgetAgentAdvancesItsDiskCheckpoint(bool at_once) {
  const TemporaryDirectory temp("gufo-component-over-budget-agent-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 28,
                                        .min_checkpoint_step_tokens = 64};
  class LongRunner final : public Runner {
  public:
    TextRunnerDescriptor Descriptor() const override {
      auto d = Runner::Descriptor();
      d.max_context = 1 << 16;
      return d;
    }
  };
  auto runner = std::make_shared<LongRunner>();
  runner->rows_per_chunk = 128;
  runner->row_bytes = 1024;
  runner->row_backing_bytes = 128 * 1024;
  // 2 KiB per token: 4 MiB covers about 1800 tokens, and the conversation
  // reaches 3058. Its 28 backing blocks leave about a tenth of the budget
  // for metadata; the disk catalog keeps a thirty-second, as at 2 GiB.
  constexpr std::size_t kRam = 4 << 20;
  runner->total_row_bytes = 28 * runner->row_backing_bytes;
  // 100 ms per prefilled token: a turn's 318 tokens are worth waiting
  // 31.8 s for. The caps are lifted from 5 s and 1.5 s so that the saving,
  // not disk speed, bounds each wait: where each file costs a slow flush
  // (Windows), a turn's write takes seconds.
  if (at_once)
    runner->cost = cache::CostEstimate{0.1, 0, 1e12, 1e12};
  std::vector<std::size_t> cached;
  std::vector<bool> from_disk;
  std::set<std::size_t> frontiers;
  const ComponentTextCache::WriteWaitTesting caps(std::chrono::seconds(60),
                                                  std::chrono::seconds(60));
  const auto log = CaptureCacheLog([&] {
    const ComponentTextCache::DiskMetadataTesting allowance(kRam / 32);
    TextRunnerPool pool(runner, 1, disk, {.capacity_bytes = kRam});
    std::vector<TextRunnerToken> history(512);
    std::iota(history.begin(), history.end(), 1000);
    TextRunnerToken next = 50000;
    for (int turn = 0; turn < 9; ++turn) {
      auto prompt = history;
      prompt.push_back(40);
      prompt.push_back(41);
      auto request = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                  true, history.size());
      cached.push_back(request.cached_prompt_tokens());
      from_disk.push_back(request.cache_disk_hit());
      Finish(request, 256);
      auto executed = prompt;
      for (int i = 0; i < 16; ++i)
        executed.push_back(Generate(request));
      frontiers.insert(executed.size());
      const auto metrics = request.Commit();
      assert(metrics.component_cache);
      if (!at_once)
        AwaitTurnWrites(pool, *runner, executed,
                        metrics.component_cache->captured_checkpoint_ids);
      // The client re-renders the reply and appends a tool result.
      history = prompt;
      for (int i = 0; i < 316; ++i)
        history.push_back(next++);
    }
  });
  // Every turn restores at least the previous turn's history boundary, and
  // the turns past the budget restore it from disk.
  for (std::size_t turn = 1; turn < cached.size(); ++turn)
    assert(cached[turn] >= 512 + 318 * (turn - 1));
  for (std::size_t turn = 5; turn < cached.size(); ++turn)
    assert(from_disk[turn]);
  // No capture past the budget was refused. The turn that crosses the budget
  // may still refuse an in-budget copy two tokens past its history
  // checkpoint, while that checkpoint's write pins RAM. Metadata admission
  // never finds the ledger full here; OverBudgetCaptureReclaimsForItsMetadata
  // covers it.
  for (const auto& line : LogLines(log, "event=capture_refused"))
    assert(line.find("reason=over_budget") == std::string::npos);
  // No disk checkpoint was written twice.
  std::set<std::string> published;
  for (const auto& line : LogLines(log, "event=published tokens=")) {
    const auto at = line.find("event=published tokens=");
    assert(
        published.insert(line.substr(at, line.find(' ', at + 23) - at)).second);
  }
  // A write ended incomplete only when a deeper RAM checkpoint made it
  // needless, as for a RAM checkpoint written through that a later turn
  // covered; whether one does depends on timing, so the count varies. Each
  // turn that waited found the write published. With `at_once`, a turn's
  // reply frontier may also end incomplete: the client re-renders the reply,
  // so no later prompt extends it, and its saving (16 tokens, 1.6 s) may be
  // shorter than its write once the history checkpoint beside it publishes.
  // The next acquire then retires it if its row copy has not finished.
  for (const auto& line : LogLines(log, "event=persistence_incomplete")) {
    const auto at = line.find(" tokens=") + 8;
    const auto tokens = std::stoul(line.substr(at, line.find(' ', at) - at));
    bool superseded = false;
    for (std::size_t turn = 0; turn < cached.size(); ++turn)
      superseded = superseded || (!from_disk[turn] && cached[turn] > tokens);
    assert(superseded || (at_once && frontiers.contains(tokens)));
  }
  if (at_once) {
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(!waits.empty());
    for (const auto& line : waits)
      assert(line.find("outcome=published") != std::string::npos);
    // Each turn's history checkpoint is the deepest saving, a prefix of the
    // next prompt, so the frontier beside it is awaited only now or next.
    assert(std::ranges::any_of(waits, [](const std::string& line) {
      return line.find(" own=1 ") != std::string::npos;
    }));
  }
}
// A runner whose disk writes block while reading rows in place, while
// `Hold(true)`: the next turn then finds the write pending. Without
// `engine`, its restores cannot copy beside decode.
class HeldWriteRunner : public Runner {
public:
  struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool hold{};
    std::size_t entered{};
  };
  std::shared_ptr<Gate> gate = std::make_shared<Gate>();
  bool engine{true};
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->restore_beside_decode = engine;
    resources->copy_observed_rows =
        [gate = gate, copy = resources->copy_observed_rows](
            auto source, auto destination, cache::Stream& stream) {
          {
            std::unique_lock lock(gate->mutex);
            ++gate->entered;
            gate->changed.notify_all();
            gate->changed.wait(lock, [&] { return !gate->hold; });
          }
          return copy(source, destination, stream);
        };
    return resources;
  }
  // Holds reads from now on; returns how many have entered so far.
  std::size_t Hold(bool hold) const {
    const std::lock_guard lock(gate->mutex);
    gate->hold = hold;
    gate->changed.notify_all();
    return gate->entered;
  }
  // Waits until a read beyond the first `entered` is held.
  void AwaitReading(std::size_t entered) const {
    std::unique_lock lock(gate->mutex);
    assert(gate->changed.wait_for(lock, kDiskWriteHang,
                                  [&] { return gate->entered > entered; }));
  }
};
// A disk-only capture reads its rows in place from the session's slot, so a
// cold acquire of that slot fails the write. The acquire waits for a write
// worth it (it saves more prefill than restoring it costs, within a cap),
// polling cancellation with only the slot marked busy. Each case releases
// the held write on a signal, not after a delay: a cancellation check during
// the wait (calls past the first two), the last check before the acquire
// decides whether to wait (call 1, under the cache mutex, so the write
// cannot publish first), or the wait's own log line.
void InPlaceWriteWaits() {
  enum class Next {
    kOwn,
    kNoEngine,
    kOther,
    kCancel,
    kSecondSlot,
    kTimeout,
    kTimeoutOther,
    kNotWorth,
    kWaited
  };
  struct Result {
    bool served{};
    std::size_t cached{};
    bool from_disk{};
    // The estimates the acquire passed its copy runner.
    std::vector<std::chrono::microseconds> runs;
    std::vector<std::string> waits;
    std::string log;
    // kOther: what this conversation's next turn restored.
    std::size_t returned{};
    bool returned_from_disk{};
  };
  // A prompt's own write may take seconds where each of its files costs a
  // slow flush (Windows): the cap is lifted from 5 s so that the write, not
  // disk speed, decides each case. Another conversation's keeps 1.5 s.
  static constexpr std::chrono::seconds kOwnCap{60};
  // 200 ms per prefilled token and free restores: worth the whole cap.
  static constexpr cache::CostEstimate kWorth{0.2, 0, 1e12, 1e12};
  const auto run = [](Next next, cache::CostEstimate cost) {
    const ComponentTextCache::WriteWaitTesting caps(
        std::chrono::milliseconds(1500), kOwnCap);
    const TemporaryDirectory temp("gufo-component-write-wait-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldWriteRunner>();
    // Wide rows: decode appends past the rows the write reads in place.
    runner->row_bytes = 64;
    runner->cost = cost;
    runner->engine = next != Next::kNoEngine;
    std::vector<TextRunnerToken> prompt(512);
    std::iota(prompt.begin(), prompt.end(), 10);
    std::vector<TextRunnerToken> other(300);
    std::iota(other.begin(), other.end(), 3000);
    // The next turn re-renders the reply, so it diverges from the frontier.
    // A whole chunk: its write reads every row in place, with no staging.
    const auto diverged = [](std::vector<TextRunnerToken> tokens) {
      for (const TextRunnerToken token : {6, 7, 8, 9})
        tokens.push_back(token);
      return tokens;
    };
    Result result;
    int turn = 0;
    // Prefills `tokens` on the lease, writes them to disk as a disk-only
    // checkpoint held reading, and leaves the reply's frontier live. Sets
    // `written` to the write's checkpoint ID. The previous turn's write may
    // still be queued, since the writer yields to the busy lease, but its
    // rows are retired: it fails without reading, and any read it did make
    // would be released with this one's.
    std::uint64_t written{};
    const auto write = [&](std::unique_ptr<ComponentTextCache::Lease> lease,
                           const std::vector<TextRunnerToken>& tokens) {
      auto& state = dynamic_cast<TextRunnerState&>(lease->state());
      (void)runner->Prefill(state, tokens, lease->cached_tokens(),
                            tokens.size());
      const auto entered = runner->Hold(true);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       tokens));
      auto snapshot = lease->Capture();
      assert(snapshot);
      (void)lease->PublishSnapshot(tokens, std::move(snapshot), false);
      auto frontier = tokens;
      frontier.push_back(4);
      frontier.push_back(5);
      runner->Advance(state, 4);
      runner->Advance(state, 5);
      (void)lease->Commit({}, {}, frontier);
      const auto ids = lease->Metrics().captured_checkpoint_ids;
      assert(!ids.empty());
      lease.reset();
      // Idle now, the writer starts at once and is held reading.
      runner->AwaitReading(entered);
      written = ids.back();
    };
    // A timeout or a skipped wait lets the acquire fail the write: release
    // it then, since reassigning the slot waits for the read in flight.
    const auto watch = [&runner](std::string_view line) {
      if (line.find("event=disk_write_awaited") != std::string_view::npos &&
          (line.find("outcome=timeout") != std::string_view::npos ||
           line.find("outcome=backoff") != std::string_view::npos))
        (void)runner->Hold(false);
    };
    result.log = CaptureCacheLog(
        [&] {
          ComponentTextCache cache(runner, next == Next::kSecondSlot ? 2 : 1,
                                   1 << 22, disk, false, 0, false);
          write(cache.Acquire(prompt, {}, {}, true, 0, true), prompt);
          const auto first = written;
          // Should a case miss its signal, its assertions fail instead of
          // hanging.
          std::jthread release([&](std::stop_token stop) {
            std::mutex mutex;
            std::condition_variable_any wake;
            std::unique_lock lock(mutex);
            if (!wake.wait_for(lock, stop, kDiskWriteHang,
                               [] { return false; }))
              (void)runner->Hold(false);
          });
          // Two slots: another session holds the second one, so the next
          // turn takes the first.
          std::unique_ptr<ComponentTextCache::Lease> side;
          if (next == Next::kSecondSlot)
            side = cache.Acquire(other, {}, {}, true, 0, true);
          std::atomic<int> checks{};
          const auto check = [&] {
            const int call = checks.fetch_add(1);
            if (call == 1 && (next == Next::kNotWorth || next == Next::kWaited))
              (void)runner->Hold(false);
            if (call < 2)
              return false;
            switch (next) {
              case Next::kCancel:
                return true;
              case Next::kSecondSlot: {
                // The cache mutex is free during the wait: the other
                // session ends, and its next request takes its slot
                // without waiting.
                if (side) {
                  side->Invalidate();
                  side.reset();
                  auto again = cache.Acquire(other, {}, {}, true, 0, true);
                  assert(again && again->cached_tokens() == 0);
                  again->Invalidate();
                }
                (void)runner->Hold(false);
                return false;
              }
              case Next::kTimeout:
              case Next::kTimeoutOther:
                // The third turn's wait, after the backoff, publishes.
                if (turn == 2)
                  (void)runner->Hold(false);
                return false;
              default:
                (void)runner->Hold(false);
                return false;
            }
          };
          const ComponentTextCache::RestoreRunner run_copies =
              [&](std::chrono::microseconds estimate,
                  const std::function<void()>& copies) {
                result.runs.push_back(estimate);
                copies();
              };
          const auto acquire = [&](const std::vector<TextRunnerToken>& tokens) {
            checks = 0;
            return cache.Acquire(tokens, check, {}, true, 0, true, true, 0,
                                 nullptr, run_copies,
                                 next == Next::kWaited ? first : 0);
          };
          // kTimeoutOther: the other conversation's acquire times out on
          // this one's write, and this one's next turn backs off from the
          // other's write.
          auto target = next == Next::kOther || next == Next::kTimeoutOther
                            ? other
                            : diverged(prompt);
          auto lease = acquire(target);
          if (next == Next::kTimeout || next == Next::kTimeoutOther)
            for (turn = 1; turn < (next == Next::kTimeout ? 3 : 2); ++turn) {
              // The third turn's write is worth the whole cap again.
              if (turn == 2)
                runner->adapter->cost = kWorth;
              write(std::move(lease), target);
              target =
                  next == Next::kTimeout ? diverged(target) : diverged(prompt);
              lease = acquire(target);
            }
          result.served = lease != nullptr;
          if (lease) {
            result.cached = lease->cached_tokens();
            result.from_disk = lease->restored_from_disk();
            lease->Invalidate();
            lease.reset();
          } else {
            // A cancelled wait left the frontier usable: its continuation
            // reuses the session in place.
            auto again = prompt;
            again.push_back(4);
            again.push_back(5);
            again.push_back(9);
            auto live = cache.Acquire(again, {}, {}, true, 0, true);
            assert(live && live->cached_tokens() == prompt.size() + 2 &&
                   !live->restored_from_disk());
            (void)runner->Hold(false);
            runner->Advance(dynamic_cast<TextRunnerState&>(live->state()), 9);
            (void)live->Commit({}, {}, again);
          }
          release.request_stop();
          release.join();
          if (next == Next::kOther) {
            // This conversation's next turn, after the other's wait.
            auto lease = cache.Acquire(diverged(prompt), {}, {}, true, 0, true);
            result.returned = lease->cached_tokens();
            result.returned_from_disk = lease->restored_from_disk();
            lease->Invalidate();
          }
        },
        watch);
    result.waits = LogLines(result.log, "event=disk_write_awaited");
    return result;
  };
  const auto contains = [](const std::string& line, std::string_view text) {
    return line.find(text) != std::string::npos;
  };
  constexpr std::chrono::microseconds kCap = kOwnCap;
  {
    // The wait and the restore both run through the copy runner.
    const auto r = run(Next::kOwn, kWorth);
    assert(r.served && r.cached == 512 && r.from_disk);
    assert(r.waits.size() == 1 && contains(r.waits[0], "tokens=512 own=1") &&
           contains(r.waits[0], "limit_ms=60000") &&
           contains(r.waits[0], "outcome=published"));
    assert(r.runs.size() == 2 && r.runs[0] == kCap);
    assert(LogLines(r.log, "event=persistence_incomplete").empty());
  }
  {
    // Without a copy engine the restore copies inline, but the wait, which
    // touches no stream, still runs through the runner beside decoders.
    const auto r = run(Next::kNoEngine, kWorth);
    assert(r.served && r.cached == 512 && r.from_disk);
    assert(r.waits.size() == 1 && contains(r.waits[0], "outcome=published"));
    assert(r.runs.size() == 1 && r.runs[0] == kCap);
  }
  {
    // A single slot: another conversation's request waits too, within the
    // 1.5 s cap, and the first conversation's next turn restores its
    // checkpoint. On a loaded host the write may take longer than the cap;
    // InPlaceWriteWaitsForOtherConversations lifts it to test publication.
    const auto r = run(Next::kOther, kWorth);
    assert(r.served && r.cached == 0);
    assert(r.waits.size() == 1 && contains(r.waits[0], "own=0") &&
           contains(r.waits[0], "limit_ms=1500 "));
    // A timeout must have run the whole cap, so a wrong limit cannot pass.
    const auto waited = r.waits[0].find("waited_ms=");
    assert(waited != std::string::npos);
    assert((contains(r.waits[0], "outcome=timeout") &&
            std::stoul(r.waits[0].substr(waited + 10)) >= 1500) ||
           (contains(r.waits[0], "outcome=published") && r.returned == 512 &&
            r.returned_from_disk &&
            LogLines(r.log, "event=persistence_incomplete").empty()));
  }
  {
    const auto r = run(Next::kCancel, kWorth);
    assert(!r.served);
    assert(r.waits.size() == 1 && contains(r.waits[0], "outcome=cancelled"));
    // The write the wait left alone still published.
    assert(LogLines(r.log, "event=persistence_incomplete").empty());
    assert(!LogLines(r.log, "event=published tokens=512").empty());
  }
  {
    // Two slots: the second session's requests proceed during the wait.
    const auto r = run(Next::kSecondSlot, kWorth);
    assert(r.served && r.cached == 512 && r.from_disk);
    assert(r.waits.size() == 1 && contains(r.waits[0], "outcome=published"));
  }
  {
    // 0.04 ms per token: the wait gives up after the 21 ms the prefill would
    // take. The next turn's acquire skips waiting for its write, and the one
    // after waits again and finds the write published.
    const auto r =
        run(Next::kTimeout, cache::CostEstimate{4e-5, 0, 1e12, 1e12});
    assert(r.waits.size() == 3);
    // One checkpoint, written by both append-row components in place.
    assert(contains(r.waits[0],
                    "tokens=512 own=1 writes=2 checkpoints=1 limit_ms=21 ") &&
           contains(r.waits[0], "outcome=timeout"));
    assert(contains(r.waits[1], "tokens=516 own=1") &&
           contains(r.waits[1], "outcome=backoff"));
    assert(contains(r.waits[2], "tokens=520 own=1") &&
           contains(r.waits[2], "limit_ms=60000") &&
           contains(r.waits[2], "outcome=published"));
    assert(r.served && r.cached == 520 && r.from_disk);
  }
  {
    // The backoff counts per slot, not per conversation: after the other
    // conversation's wait for this one's write times out, this one's next
    // turn skips waiting for the other's write.
    const auto r =
        run(Next::kTimeoutOther, cache::CostEstimate{4e-5, 0, 1e12, 1e12});
    assert(r.waits.size() == 2);
    assert(contains(r.waits[0], "tokens=512 own=0") &&
           contains(r.waits[0], "outcome=timeout"));
    assert(contains(r.waits[1], "tokens=300 own=0") &&
           contains(r.waits[1], "outcome=backoff"));
    assert(r.served && r.cached == 0);
  }
  {
    // Restoring costs more than the prefill saves: no wait.
    const auto r =
        run(Next::kNotWorth, cache::CostEstimate{0.01, 0, 1e12, 1e2});
    assert(r.served && r.cached == 0 && r.waits.empty());
  }
  {
    // The scheduler already waited for this write (publication_wait): no
    // second wait.
    const auto r = run(Next::kWaited, kWorth);
    assert(r.served && r.cached == 0 && r.waits.empty());
  }
}
// #1498: a capture taken while a shallower write of its branch is still
// queued inherits that write's chunk files instead of writing them again.
void CaptureInheritsFromQueuedWrite() {
  std::vector<TextRunnerToken> prompt(512);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto deeper = prompt;
  for (const TextRunnerToken token : {4, 5, 20, 21, 22, 23, 24, 25})
    deeper.push_back(token);
  const auto write = [](HeldWriteRunner& runner,
                        std::unique_ptr<ComponentTextCache::Lease> lease,
                        const std::vector<TextRunnerToken>& tokens) {
    auto& state = dynamic_cast<TextRunnerState&>(lease->state());
    (void)runner.Prefill(state, tokens, lease->cached_tokens(), tokens.size());
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     tokens));
    auto snapshot = lease->Capture();
    assert(snapshot);
    (void)lease->PublishSnapshot(tokens, std::move(snapshot), false);
    auto frontier = tokens;
    frontier.push_back(4);
    frontier.push_back(5);
    runner.Advance(state, 4);
    runner.Advance(state, 5);
    (void)lease->Commit({}, {}, frontier);
    assert(lease->Metrics().disk_queued_bytes);
  };
  const TemporaryDirectory temp("gufo-component-pending-inherit-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<HeldWriteRunner>();
  runner->row_bytes = 64;
  {
    ComponentTextCache cache(runner, 1, 1 << 22, disk, false, 0, false);
    // The shallower write starts and holds; the deeper one is captured
    // while it is still being written.
    const auto entered = runner->Hold(true);
    write(*runner, cache.Acquire(prompt, {}, {}, true, 0, true), prompt);
    runner->AwaitReading(entered);
    write(*runner, cache.Acquire(deeper, {}, {}, true, 0, true), deeper);
    (void)runner->Hold(false);
  }
  cache::ResourceLedger ledger({1 << 24, 1 << 24, 1 << 20, 1 << 20});
  cache::DiskStore store(ledger, temp.path(), 1 << 24);
  std::vector<cache::DiskFileId> shallow_files, deeper_files;
  for (const auto& entry : store.Entries()) {
    const auto& manifest = entry.Manifest();
    if (manifest.tokens.size() != prompt.size() &&
        manifest.tokens.size() != deeper.size())
      continue;
    auto& files =
        manifest.tokens.size() == prompt.size() ? shallow_files : deeper_files;
    for (const auto& component : manifest.components)
      for (const auto& chunk : component.chunks)
        files.push_back(chunk.file);
  }
  assert(!shallow_files.empty() && deeper_files.size() >= shallow_files.size());
  for (const auto& file : shallow_files)
    assert(std::ranges::find(deeper_files, file) != deeper_files.end());
}
// A held-write runner that accepts adapter selections.
class HeldLoraWriteRunner final : public HeldWriteRunner,
                                  public ext::TextLoraCapability {
public:
  ext::TextLoraCapability* TextLora() override { return this; }
  ext::TextLoraRegistration Register(const std::string&) override { return {}; }
  void Install(TextRunnerState&,
               std::shared_ptr<const ext::TextLoraSelection>) const override {}
};
RequestLora TestSelection(std::uint8_t identity) {
  auto selection = std::make_shared<ResolvedLora>();
  selection->terms = std::make_shared<ext::TextLoraSelection>();
  selection->identity = {identity};
  return RequestLora(selection, nullptr);
}
// A read-only turn can restore only its own selection, from RAM or disk,
// including after restart. A stock turn whose inputs carry the selection's
// input bytes is another conversation.
void ReadOnlySelectionRestoresItsOwnPrefix() {
  const TemporaryDirectory temp("gufo-read-only-selection");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  const auto own = TestSelection(1);
  auto carried = std::make_shared<TextPromptContext>();
  carried->cache_identity = own.Inputs(nullptr)->cache_identity;
  const std::vector<TextRunnerToken> prefix{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto turn = prefix;
  turn.push_back(30);
  for (const bool restart : {false, true}) {
    auto runner = std::make_shared<HeldLoraWriteRunner>();
    TextRunnerPool pool(runner, 2, disk);
    const auto acquire =
        [&](const auto& prompt, const RequestLora& lora, bool capture,
            std::shared_ptr<const TextPromptContext> context = {}) {
          return pool.Acquire(prompt, {}, {}, std::move(context), true, 0, true,
                              true, nullptr, {}, 0, capture, lora);
        };
    if (!restart) {
      auto seed = acquire(prefix, own, true);
      Prefill(seed);
      auto executed = prefix;
      executed.push_back(Generate(seed));
      const auto committed = seed.Commit();
      assert(committed.disk_queued_bytes > 0);
      // Published, the checkpoint is also on disk.
      AwaitTurnWrites(pool, *runner, executed,
                      committed.component_cache->captured_checkpoint_ids);
    }
    using Foreign = std::pair<RequestLora, std::shared_ptr<TextPromptContext>>;
    for (const auto& [foreign, context] :
         {Foreign{{}, carried}, Foreign{}, Foreign{TestSelection(2), {}}}) {
      auto miss = acquire(turn, foreign, false, context);
      assert(!miss.cache_hit() && miss.cached_prompt_tokens() == 0);
      miss.Invalidate();
    }
    auto hit = acquire(turn, own, false);
    assert(hit.cached_prompt_tokens() == prefix.size() &&
           hit.cache_disk_hit() == restart);
    Prefill(hit);
    (void)Generate(hit);
    const auto committed = hit.Commit();
    assert(committed.snapshot_bytes == 0 && committed.disk_queued_bytes == 0);
    assert(pool.CachedPrefixTokens(turn, own.Inputs(nullptr)) == prefix.size());
  }
}
// A queued disk write keeps no other selection's partition: while another
// conversation's write is held reading, selections that nothing holds or
// retains still leave, so ever new scales do not grow the cache's metadata.
void QueuedWriteKeepsNoOtherPartition() {
  const TemporaryDirectory temp("gufo-component-partition-write");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<HeldLoraWriteRunner>();
  runner->row_bytes = 64;
  std::vector<TextRunnerToken> prompt(512);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> other(300);
  std::iota(other.begin(), other.end(), 3000);
  ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, false);
  {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<TextRunnerState&>(lease->state());
    (void)runner->Prefill(state, prompt, 0, prompt.size());
    const auto entered = runner->Hold(true);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    (void)lease->PublishSnapshot(prompt, std::move(snapshot), false);
    auto frontier = prompt;
    frontier.push_back(4);
    runner->Advance(state, 4);
    (void)lease->Commit({}, {}, frontier);
    lease.reset();
    runner->AwaitReading(entered);
  }
  std::vector<std::size_t> used;
  for (std::uint8_t scale = 1; scale <= 12; ++scale) {
    cache
        .Acquire(other, {}, {}, true, 0, true, true, 0, nullptr, {}, 0, nullptr,
                 true, TestSelection(scale))
        ->Invalidate();
    used.push_back(runner->ledger->Snapshot().total_bytes);
  }
  (void)runner->Hold(false);
  for (std::size_t i = 2; i < used.size(); ++i)
    assert(used[i] == used[1]);
}
// Another selection's queued write is no pending publication of a prompt:
// neither a selection that has never registered (whose lookup allocates no
// more beside it) nor stock inputs carrying its input bytes see it, while its
// own selection does, also by checkpoint ID.
void QueuedWriteServesOnlyItsSelection() {
  const TemporaryDirectory temp("gufo-component-partition-pending");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<HeldLoraWriteRunner>();
  runner->rows_per_chunk = 64;
  runner->row_backing_bytes = 64 * sizeof(cache::Token);
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto own = TestSelection(1), unseen = TestSelection(2);
  ComponentTextCache cache(runner, 1, 1 << 24, disk);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0, nullptr,
                             {}, 0, nullptr, true, own);
  // The unseen selection's lookup, with at most `limit` heap allocations.
  const auto unseen_lookup = [&](std::size_t limit) {
    std::size_t count{};
    bool refused{}, found{};
    allocation_limit = limit;
    counted_allocations = &count;
    try {
      found =
          cache.PendingPublication(prompt, unseen.Inputs(nullptr)).has_value();
    } catch (const std::bad_alloc&) {
      refused = true;
    }
    counted_allocations = nullptr;
    allocation_limit = SIZE_MAX;
    assert(!refused && !found);
    return count;
  };
  const auto alone = unseen_lookup(SIZE_MAX);
  auto& state = dynamic_cast<State&>(lease->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto entered = runner->Hold(true);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, prompt));
  auto snapshot = lease->Capture();
  assert(snapshot);
  assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
  runner->AwaitReading(entered);
  const auto pending = cache.PendingPublication(prompt, own.Inputs(nullptr));
  assert(pending && pending->pending_tokens == prompt.size() &&
         pending->Gain() == prompt.size());
  assert(cache.PendingPublication(prompt, own.Inputs(nullptr),
                                  pending->checkpoint_id));
  (void)unseen_lookup(alone);
  TextPromptContext stock;
  stock.cache_identity = own.Inputs(nullptr)->cache_identity;
  assert(!cache.PendingPublication(prompt, &stock));
  assert(!cache.PendingPublication(prompt, &stock, pending->checkpoint_id));
  (void)runner->Hold(false);
  lease->Invalidate();
}
// A cold acquire values another selection's queued write on its slot as
// another conversation's write sharing no prefix with the prompt: a stock
// arrival with the adapted writer's 512 tokens and input bytes waits exactly
// as it does for a stock writer of other tokens, and restores nothing.
void ForeignWriteWaitsAsAnotherConversation() {
  std::vector<TextRunnerToken> prompt(512);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> other(512);
  std::iota(other.begin(), other.end(), 3000);
  const auto selection = TestSelection(1);
  // The arrival's wait line from `tokens=` up to its duration.
  const auto run = [&](bool adapted) {
    const TemporaryDirectory temp("gufo-component-foreign-write-wait");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldLoraWriteRunner>();
    runner->row_bytes = 64;
    // A wait lasts at most the prefill it saves: 0.2 s a token saves 102 s,
    // so the cap bounds it. A loaded host may write slower than the 1.5 s
    // cap, and a Windows runner's per-file flushes take seconds: lifted to
    // 60 s, the cap, not disk speed, decides the outcome.
    runner->cost = cache::CostEstimate{0.2, 0, 1e12, 1e12};
    std::size_t cached = SIZE_MAX;
    bool from_disk = true;
    const ComponentTextCache::WriteWaitTesting caps(std::chrono::seconds(60));
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, 1 << 22, disk, false, 0, false);
      const auto& tokens = adapted ? prompt : other;
      auto lease =
          cache.Acquire(tokens, {}, {}, true, 0, true, true, 0, nullptr, {}, 0,
                        nullptr, true, adapted ? selection : RequestLora{});
      auto& state = dynamic_cast<TextRunnerState&>(lease->state());
      (void)runner->Prefill(state, tokens, 0, tokens.size());
      const auto entered = runner->Hold(true);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       tokens));
      auto snapshot = lease->Capture();
      assert(snapshot);
      (void)lease->PublishSnapshot(tokens, std::move(snapshot), false);
      auto frontier = tokens;
      frontier.push_back(4);
      runner->Advance(state, 4);
      (void)lease->Commit({}, {}, frontier);
      lease.reset();
      runner->AwaitReading(entered);
      // Without a wait, reassigning the slot waits for the held read.
      std::jthread release([&](std::stop_token stop) {
        std::mutex mutex;
        std::condition_variable_any wake;
        std::unique_lock lock(mutex);
        if (!wake.wait_for(lock, stop, kDiskWriteHang, [] { return false; }))
          (void)runner->Hold(false);
      });
      // The wait's first cancellation check releases the write.
      std::atomic<int> checks{};
      const auto check = [&] {
        if (checks.fetch_add(1) >= 2)
          (void)runner->Hold(false);
        return false;
      };
      auto context = std::make_shared<TextPromptContext>();
      if (adapted)
        context->cache_identity = selection.Inputs(nullptr)->cache_identity;
      auto arrival = cache.Acquire(prompt, check, context, true, 0, true);
      cached = arrival->cached_tokens();
      from_disk = arrival->restored_from_disk();
      arrival->Invalidate();
      release.request_stop();
    });
    assert(cached == 0 && !from_disk);
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(waits.size() == 1 &&
           waits[0].find("outcome=published") != std::string::npos);
    const auto from = waits[0].find("tokens=");
    return waits[0].substr(from, waits[0].find(" waited_ms=") - from);
  };
  const auto control = run(false);
  assert(control.starts_with("tokens=512 own=0 writes=2 checkpoints=1 "));
  assert(run(true) == control);
}
// A write whose selection's partition was pruned while it was queued joins
// it again before the catalog tracks it. With each metadata reservation
// refused in turn, tracking retires checkpoints for the publication only
// once its partition has joined: a record no lookup reaches is not worth
// another conversation's checkpoint. Restart recovers an unjoined one.
void UnjoinedWriteStaysUntracked() {
  const std::vector<TextRunnerToken> stock{10, 11, 12, 13, 14, 15, 16, 17};
  // Shorter than a chunk: its write reads only staged copies, not the slot.
  const std::vector<TextRunnerToken> adapted{20, 21, 22};
  const auto own = TestSelection(1);
  const auto acquire = [](ComponentTextCache& cache, const auto& tokens,
                          const RequestLora& lora, bool capture) {
    return cache.Acquire(tokens, {}, {}, true, 0, true, true, 0, nullptr, {}, 0,
                         nullptr, capture, lora);
  };
  bool unjoined = false;
  for (std::size_t n = 0;; ++n) {
    assert(n < 256);
    const TemporaryDirectory temp("gufo-component-unjoined-write");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldLoraWriteRunner>();
    const auto publish = [&](ComponentTextCache& cache, const auto& tokens,
                             const RequestLora& lora) {
      auto lease = acquire(cache, tokens, lora, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, tokens, tokens);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       tokens));
      (void)lease->PublishSnapshot(tokens, lease->Capture(), false);
      (void)lease->Commit({}, {}, tokens);
    };
    bool registered = false, reached = false;
    const auto log = CaptureCacheLog([&] {
      // Every publication is over this allowance: tracking one first
      // retires the other tracked checkpoints.
      const ComponentTextCache::DiskMetadataTesting allowance(1);
      ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, false);
      // The stock write holds the writer, reading its slot in place; the
      // adapted one queues behind it. Stock then takes the adapted slot, so
      // the next selection prunes the adapted one's partition.
      const auto entered = runner->Hold(true);
      publish(cache, stock, {});
      runner->AwaitReading(entered);
      publish(cache, adapted, own);
      acquire(cache, std::vector<TextRunnerToken>{90}, {}, true)->Invalidate();
      acquire(cache, std::vector<TextRunnerToken>{91}, TestSelection(2), true)
          ->Invalidate();
      Logger::Info("cache", "unjoined-write-released");
      runner->ledger->FailAfter(cache::LedgerStep::kReserve, n);
      (void)runner->Hold(false);
      // Both writes complete under the refusal. The adapted one pins nothing,
      // so no pinned bytes does not mean it is done: its completion joins the
      // partition and retires the stock checkpoint, and its job releases
      // metadata after that. Measured before then, the ledger races it.
      const bool settled = DiskWritesSettle(cache);
      runner->ledger->ClearFaults();
      assert(settled);
      assert(runner->ledger->Snapshot().persistence_pinned_bytes == 0);
      // Registering the partition charges metadata; joining it again does not.
      const auto charged = [&] {
        const auto before = runner->ledger->Snapshot().total_bytes;
        acquire(cache, std::vector<TextRunnerToken>{95}, own, false)
            ->Invalidate();
        return runner->ledger->Snapshot().total_bytes - before;
      };
      registered = charged() == charged();
      auto lease = acquire(cache, adapted, own, false);
      reached = lease->cached_tokens() == adapted.size();
      lease->Invalidate();
    });
    const auto released = log.find("unjoined-write-released");
    assert(released != std::string::npos);
    const bool retired =
        log.find("event=disk_entry_evicted", released) != std::string::npos;
    assert(!retired || registered);
    if (unjoined && reached)
      break;
    // The first refusal that left the partition out of a completed write:
    // the publication is on disk, and restart serves it to its selection.
    const bool written = std::ranges::none_of(
        LogLines(log.substr(released), "event=persistence_incomplete"),
        [](const auto& line) { return line.ends_with(" tokens=3"); });
    if (!unjoined && !registered && written) {
      unjoined = true;
      ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, false);
      auto lease = acquire(cache, adapted, own, false);
      assert(lease->restored_from_disk() &&
             lease->cached_tokens() == adapted.size());
      lease->Invalidate();
    }
  }
}
// Another conversation's writes queued on the slot an acquire takes: it
// waits only for the writes the writer runs now or next, rechecks what the
// rest save each time one publishes, and discards the queued writes whose
// rows it retires, before their admission can evict a disk checkpoint. Holds
// and releases are signals, as in InPlaceWriteWaits.
void InPlaceWriteWaitsForOtherConversations() {
  const auto contains = [](const std::string& line, std::string_view text) {
    return line.find(text) != std::string::npos;
  };
  std::vector<TextRunnerToken> prompt(512);
  std::iota(prompt.begin(), prompt.end(), 10);
  // The next turn of `prompt` after a reply, captured 520 tokens deep. Whole
  // chunks: each write reads every row in place, with no staging.
  auto deeper = prompt;
  for (const TextRunnerToken token : {4, 5, 20, 21, 22, 23, 24, 25})
    deeper.push_back(token);
  std::vector<TextRunnerToken> other(300);
  std::iota(other.begin(), other.end(), 3000);
  std::vector<TextRunnerToken> third(200);
  std::iota(third.begin(), third.end(), 7000);
  // Prefills `tokens` on the lease, captures them for disk only and leaves
  // the reply's frontier live. The write queues behind any held one, so
  // nothing waits for it to read. Returns its checkpoint ID.
  const auto write = [](HeldWriteRunner& runner,
                        std::unique_ptr<ComponentTextCache::Lease> lease,
                        const std::vector<TextRunnerToken>& tokens) {
    auto& state = dynamic_cast<TextRunnerState&>(lease->state());
    (void)runner.Prefill(state, tokens, lease->cached_tokens(), tokens.size());
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     tokens));
    auto snapshot = lease->Capture();
    assert(snapshot);
    (void)lease->PublishSnapshot(tokens, std::move(snapshot), false);
    auto frontier = tokens;
    frontier.push_back(4);
    frontier.push_back(5);
    runner.Advance(state, 4);
    runner.Advance(state, 5);
    (void)lease->Commit({}, {}, frontier);
    const auto ids = lease->Metrics().captured_checkpoint_ids;
    assert(!ids.empty());
    return ids.back();
  };
  // Should a case miss its signal, its assertions fail instead of hanging.
  const auto safety = [](HeldWriteRunner& runner) {
    return std::jthread([&runner](std::stop_token stop) {
      std::mutex mutex;
      std::condition_variable_any wake;
      std::unique_lock lock(mutex);
      if (!wake.wait_for(lock, stop, kDiskWriteHang, [] { return false; }))
        (void)runner.Hold(false);
    });
  };
  {
    // One slot. 120 ms per prefilled token and restores at 50 kB/s: each of
    // the two writes saves a minute over a cold prefill, but once the
    // shallower one publishes, the deeper one saves 0.96 s of prefill and
    // costs about 1.3 s to restore. The wait then stops, far within its
    // limit of about 61 s, and the conversation's next turn restores the
    // shallower. The limit outlasts a slow disk's write (Windows).
    const TemporaryDirectory temp("gufo-component-write-wait-recheck-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldWriteRunner>();
    runner->row_bytes = 64;
    runner->cost = cache::CostEstimate{0.12, 0, 1e12, 5e4};
    std::size_t cached{};
    bool from_disk{};
    std::uint64_t shallow{};
    // The shallower write's completion logs its publication before the
    // writer takes the deeper one: hold that one from then on. Its read
    // blocks reassignment, so let it through once the wait ends.
    const auto watch = [&runner](std::string_view line) {
      if (line.find("event=published tokens=512 ") != std::string_view::npos)
        (void)runner->Hold(true);
      if (line.find("event=disk_write_awaited") != std::string_view::npos)
        (void)runner->Hold(false);
    };
    // A loaded host may write slower than the 1.5 s cap.
    const ComponentTextCache::WriteWaitTesting caps(std::chrono::seconds(90));
    const auto log = CaptureCacheLog(
        [&] {
          ComponentTextCache cache(runner, 1, 1 << 22, disk, false, 0, false);
          const auto entered = runner->Hold(true);
          shallow = write(*runner, cache.Acquire(prompt, {}, {}, true, 0, true),
                          prompt);
          runner->AwaitReading(entered);
          (void)write(*runner, cache.Acquire(deeper, {}, {}, true, 0, true),
                      deeper);
          auto release = safety(*runner);
          // Acquire's third cancellation check, the wait's first, releases
          // the shallower write.
          std::atomic<int> checks{};
          const auto check = [&] {
            if (checks.fetch_add(1) == 2)
              (void)runner->Hold(false);
            return false;
          };
          auto lease = cache.Acquire(other, check, {}, true, 0, true);
          assert(lease && lease->cached_tokens() == 0);
          lease->Invalidate();
          lease.reset();
          release.request_stop();
          release.join();
          auto next = prompt;
          for (const TextRunnerToken token : {6, 7, 8, 9})
            next.push_back(token);
          auto again = cache.Acquire(next, {}, {}, true, 0, true);
          cached = again->cached_tokens();
          from_disk = again->restored_from_disk();
          again->Invalidate();
        },
        watch);
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(waits.size() == 1 &&
           contains(waits[0],
                    "tokens=520 own=0 writes=4 checkpoints=2 limit_ms=") &&
           contains(waits[0], "outcome=published"));
    // Within the deeper write's saving, past the lifted 1.5 s cap.
    const auto limit =
        std::stoul(waits[0].substr(waits[0].find("limit_ms=") + 9));
    assert(limit > 40000);
    // Only the recheck ends the wait before its limit: the deeper write is
    // held until this line is logged, before the safety releases it.
    assert(std::stoul(waits[0].substr(waits[0].find("waited_ms=") + 10)) <
           limit);
    assert(LogLines(log, "event=persistence_incomplete checkpoint_id=" +
                             std::to_string(shallow) + " ")
               .empty());
    assert(cached == prompt.size() && from_disk);
  }
  {
    // One slot, each cap per write: this conversation's 256-token write is
    // a prefix of the new prompt and saves 25.6 s, within its cap, lifted
    // from 5 s so that a slow disk (Windows) cannot outlast it. The
    // 768-token write queued behind it saves 51.2 s past the shared prefix,
    // but as another branch only within a cap lowered to 200 ms. The limit
    // is the longer of the two, not the deepest saving's cap. The shallower
    // write publishes only after that cap has passed, and the deeper one is
    // held from then on: its cap counts from the wait's start, so the
    // recheck ends the wait at the publication.
    const TemporaryDirectory temp("gufo-component-write-wait-mixed-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldWriteRunner>();
    runner->row_bytes = 64;
    runner->cost = cache::CostEstimate{0.1, 0, 1e12, 1e12};
    const std::vector<TextRunnerToken> base(prompt.begin(),
                                            prompt.begin() + 256);
    auto branch = base;
    branch.push_back(4);
    branch.push_back(5);
    for (TextRunnerToken token = 9000; branch.size() < 768; ++token)
      branch.push_back(token);
    auto diverged = base;
    for (const TextRunnerToken token : {6, 7, 8, 9})
      diverged.push_back(token);
    std::size_t cached{};
    bool from_disk{};
    using SteadyClock = std::chrono::steady_clock;
    constexpr auto kCap = std::chrono::milliseconds(200);
    std::atomic<SteadyClock::rep> published_at{}, ended_at{};
    // As in the first case: hold the deeper write from the shallower one's
    // publication until the wait ends, and note when each happened.
    const auto watch = [&](std::string_view line) {
      if (line.find("event=published tokens=256 ") != std::string_view::npos) {
        published_at = SteadyClock::now().time_since_epoch().count();
        (void)runner->Hold(true);
      }
      if (line.find("event=disk_write_awaited") != std::string_view::npos) {
        ended_at = SteadyClock::now().time_since_epoch().count();
        (void)runner->Hold(false);
      }
    };
    const ComponentTextCache::WriteWaitTesting caps(kCap,
                                                    std::chrono::seconds(60));
    const auto log = CaptureCacheLog(
        [&] {
          ComponentTextCache cache(runner, 1, 1 << 22, disk, false, 0, false);
          const auto entered = runner->Hold(true);
          (void)write(*runner, cache.Acquire(base, {}, {}, true, 0, true),
                      base);
          runner->AwaitReading(entered);
          (void)write(*runner, cache.Acquire(branch, {}, {}, true, 0, true),
                      branch);
          auto release = safety(*runner);
          // Acquire's third cancellation check is the wait's first, made
          // after the wait started. The first check at least the cap after
          // it releases the shallower write.
          std::atomic<int> checks{};
          std::atomic<bool> released{};
          std::atomic<SteadyClock::rep> first{};
          const auto check = [&] {
            const auto now = SteadyClock::now();
            const int call = ++checks;
            if (call == 3)
              first = now.time_since_epoch().count();
            else if (call > 3 && !released &&
                     now.time_since_epoch() -
                             SteadyClock::duration(first.load()) >=
                         kCap) {
              released = true;
              (void)runner->Hold(false);
            }
            return false;
          };
          auto lease = cache.Acquire(diverged, check, {}, true, 0, true);
          assert(lease);
          cached = lease->cached_tokens();
          from_disk = lease->restored_from_disk();
          lease->Invalidate();
          lease.reset();
          release.request_stop();
          release.join();
        },
        watch);
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(waits.size() == 1 &&
           contains(waits[0],
                    "tokens=768 own=0 writes=4 checkpoints=2 limit_ms="));
    const auto limit =
        std::stoul(waits[0].substr(waits[0].find("limit_ms=") + 9));
    assert(limit > 25500 && limit < 25700);
    // The shallower write published past the cap and short of the limit.
    // Only a shallower write slower than the 25.6 s limit fails this.
    const auto waited =
        std::stoul(waits[0].substr(waits[0].find("waited_ms=") + 10));
    assert(contains(waits[0], "outcome=published") && waited >= 200 &&
           waited < limit);
    // A cap counted from the recheck would keep the wait 200 ms past the
    // publication.
    assert(published_at.load() != 0 &&
           SteadyClock::duration(ended_at.load() - published_at.load()) < kCap);
    assert(cached == base.size() && from_disk);
  }
  {
    // Two slots, this conversation's 512-token prefix write first in line
    // and deepest: it saves 122.88 s, within its 5 s cap. Two writes of
    // another conversation's slot queue behind it, then another branch's
    // 768-token write of this slot, which saves 61.44 s past the shared
    // prefix within the lifted cap, beyond a slow disk's write (Windows).
    // The limit is that write's saving. Once the prefix write publishes, the
    // writes behind it are held, and the branch's write is the deepest left
    // but two writes back: the recheck's now-or-next rule drops it, and the
    // wait stops at the publication.
    const TemporaryDirectory temp("gufo-component-write-wait-backlog-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldWriteRunner>();
    runner->row_bytes = 64;
    runner->cost = cache::CostEstimate{0.24, 0, 1e12, 1e12};
    auto branch = prompt;
    branch.push_back(4);
    branch.push_back(5);
    for (TextRunnerToken token = 9000; branch.size() < 768; ++token)
      branch.push_back(token);
    auto longer = other;
    longer.push_back(4);
    longer.push_back(5);
    for (TextRunnerToken token = 5000; longer.size() < 320; ++token)
      longer.push_back(token);
    auto next = prompt;
    for (const TextRunnerToken token : {6, 7, 8, 9})
      next.push_back(token);
    std::size_t cached{};
    bool from_disk{};
    const auto watch = [&runner](std::string_view line) {
      if (line.find("event=published tokens=512 ") != std::string_view::npos)
        (void)runner->Hold(true);
      if (line.find("event=disk_write_awaited") != std::string_view::npos)
        (void)runner->Hold(false);
    };
    // A loaded host may write slower than the 1.5 s cap.
    const ComponentTextCache::WriteWaitTesting caps(std::chrono::seconds(90));
    const auto log = CaptureCacheLog(
        [&] {
          ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, false);
          const auto entered = runner->Hold(true);
          (void)write(*runner, cache.Acquire(prompt, {}, {}, true, 0, true),
                      prompt);
          runner->AwaitReading(entered);
          auto release = safety(*runner);
          (void)write(*runner, cache.Acquire(other, {}, {}, true, 0, true),
                      other);
          (void)write(*runner, cache.Acquire(longer, {}, {}, true, 0, true),
                      longer);
          (void)write(*runner, cache.Acquire(branch, {}, {}, true, 0, true),
                      branch);
          // The other conversation continues in place, so this one's
          // acquire takes its own slot.
          auto continued = longer;
          for (const TextRunnerToken token : {4, 5, 9})
            continued.push_back(token);
          auto side = cache.Acquire(continued, {}, {}, true, 0, true);
          assert(side && side->cached_tokens() == longer.size() + 2 &&
                 !side->restored_from_disk());
          // Acquire's third cancellation check, the wait's first, releases
          // the prefix write.
          std::atomic<int> checks{};
          const auto check = [&] {
            if (++checks == 3)
              (void)runner->Hold(false);
            return false;
          };
          auto lease = cache.Acquire(next, check, {}, true, 0, true);
          assert(lease);
          cached = lease->cached_tokens();
          from_disk = lease->restored_from_disk();
          lease->Invalidate();
          lease.reset();
          release.request_stop();
          release.join();
          side->Invalidate();
        },
        watch);
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(waits.size() == 1 &&
           contains(waits[0],
                    "tokens=512 own=1 writes=4 checkpoints=2 limit_ms=") &&
           contains(waits[0], "outcome=published"));
    const auto limit =
        std::stoul(waits[0].substr(waits[0].find("limit_ms=") + 9));
    assert(limit > 61000 && limit < 62000);
    // Keeping the branch's write would wait out the limit: it is held
    // until this line is logged, before the safety releases it.
    assert(std::stoul(waits[0].substr(waits[0].find("waited_ms=") + 10)) <
           limit);
    assert(cached == prompt.size() && from_disk);
  }
  {
    // Two slots. Another conversation's write holds the writer, and this
    // conversation's two writes queue behind it. A third conversation takes
    // this one's slot: it waits only for the shallower write, next in line,
    // and runs out at its 21 ms limit. Both queued writes are discarded
    // before they start, so they evict nothing.
    const TemporaryDirectory temp("gufo-component-write-wait-retire-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24,
                                          .min_checkpoint_step_tokens = 1};
    auto runner = std::make_shared<HeldWriteRunner>();
    runner->row_bytes = 64;
    runner->cost = cache::CostEstimate{4e-5, 0, 1e12, 1e12};
    std::uint64_t shallow{}, deep{};
    // The other conversation's write publishes once released, and only then
    // does that conversation's session end.
    std::mutex mutex;
    std::condition_variable changed;
    bool published = false;
    const auto watch = [&](std::string_view line) {
      if (line.find("event=published tokens=300 ") == std::string_view::npos)
        return;
      const std::lock_guard lock(mutex);
      published = true;
      changed.notify_all();
    };
    const auto log = CaptureCacheLog(
        [&] {
          ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, false);
          const auto entered = runner->Hold(true);
          (void)write(*runner, cache.Acquire(other, {}, {}, true, 0, true),
                      other);
          runner->AwaitReading(entered);
          auto release = safety(*runner);
          shallow = write(*runner, cache.Acquire(prompt, {}, {}, true, 0, true),
                          prompt);
          deep = write(*runner, cache.Acquire(deeper, {}, {}, true, 0, true),
                       deeper);
          // The other conversation continues in place, so the third takes this
          // conversation's slot.
          auto continued = other;
          for (const TextRunnerToken token : {4, 5, 9})
            continued.push_back(token);
          auto side = cache.Acquire(continued, {}, {}, true, 0, true);
          assert(side && side->cached_tokens() == other.size() + 2 &&
                 !side->restored_from_disk());
          auto lease =
              cache.Acquire(third, [] { return false; }, {}, true, 0, true);
          assert(lease && lease->cached_tokens() == 0);
          lease->Invalidate();
          lease.reset();
          (void)runner->Hold(false);
          {
            std::unique_lock lock(mutex);
            assert(changed.wait_for(lock, kDiskWriteHang,
                                    [&] { return published; }));
          }
          release.request_stop();
          release.join();
          side->Invalidate();
        },
        watch);
    const auto waits = LogLines(log, "event=disk_write_awaited");
    assert(waits.size() == 1 &&
           contains(waits[0],
                    "tokens=512 own=0 writes=2 checkpoints=1 limit_ms=21 ") &&
           contains(waits[0], "outcome=timeout"));
    const auto incomplete = LogLines(log, "event=persistence_incomplete");
    // Only this conversation's queued writes ended incomplete.
    assert(incomplete.size() == 2);
    for (const auto id : {shallow, deep})
      assert(std::ranges::count_if(incomplete, [&](const std::string& line) {
               return contains(line,
                               "checkpoint_id=" + std::to_string(id) + " ") &&
                      contains(line, " reason=retired");
             }) == 1);
    assert(!LogLines(log, "event=published tokens=300 ").empty());
    assert(LogLines(log, "event=disk_entry_evicted").empty());
  }
}
// An explicit RAM budget that cannot hold a checkpoint of the whole context
// warns once at startup with the tokens it covers. A budget that covers the
// context, an automatic one, or the RAM cache off does not warn.
void RamBudgetBelowContextWarns() {
  class LongRunner final : public Runner {
  public:
    TextRunnerDescriptor Descriptor() const override {
      auto d = Runner::Descriptor();
      d.max_context = 1 << 20;
      return d;
    }
  };
  constexpr std::size_t kContext = 1 << 20;
  constexpr std::size_t kToken = sizeof(cache::Token);
  // The fake keeps two append-row components of one token each per row and a
  // 32-byte private state. With a 6-row window in 4-row chunks, a checkpoint
  // also holds up to 6 + 4 - 1 window rows.
  for (const bool window : {false, true}) {
    auto runner = std::make_shared<LongRunner>();
    if (window) {
      runner->window_rows = 6;
      runner->ring_rows = 12;
    }
    const std::size_t per_token = 2 * kToken;
    const std::size_t fixed = 32 + (window ? 9 * kToken : 0);
    const std::size_t needed = fixed + kContext * per_token;
    const auto warnings = [&](std::size_t ram, bool automatic,
                              bool enabled = true) {
      return LogLines(CaptureCacheLog([&] {
                        ComponentTextCache cache(runner, 1, ram, std::nullopt,
                                                 automatic, 0, enabled);
                      }),
                      "event=ram_budget_below_context");
    };
    assert(warnings(1 << 22, true).empty());
    assert(warnings(1 << 22, false, false).empty());
    assert(warnings(needed, false).empty());
    // One token short leaves the last token uncovered.
    const auto below = warnings(needed - per_token, false);
    assert(below.size() == 1);
    assert(below[0].ends_with(
        "schema=component-cache-v1 event=ram_budget_below_context "
        "option=--cache-ram-bytes budget_bytes=" +
        std::to_string(needed - per_token) +
        " covered_tokens=" + std::to_string(kContext - 1) +
        " context_tokens=" + std::to_string(kContext) + " bytes_per_token=" +
        std::to_string(per_token) + " needed_bytes=" + std::to_string(needed)));
  }
}
// A limit from outside the host (a TP2 rank 1's ceiling) bounds an automatic
// RAM size once the slots exist: the cache commits within it and logs it. It
// is not asked for an explicit size, and a limit that leaves no grant refuses
// the load naming the peer, not the host reserve.
void AutomaticRamLimitBoundsTheGrant() {
  class CommitRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t bytes) {
        committed = bytes;
      };
      return resources;
    }
  };
  constexpr std::size_t kAutomatic = 1 << 22, kLimit = 3 << 20;
  {
    auto runner = std::make_shared<CommitRunner>();
    std::size_t asked = 0;
    std::size_t budget = 0;
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kAutomatic, std::nullopt, true,
                               kAutomatic, true, {}, [&] {
                                 ++asked;
                                 return kLimit;
                               });
      budget = cache.ram_budget();
    });
    Expect(asked == 1, "an automatic size asks the limit once");
    Expect(budget != 0 && budget <= kLimit && runner->committed == budget,
           "the automatic grant stays within the limit");
    Expect(
        LogLines(log, "event=ram_cache_limited").size() == 1 &&
            LogLines(log, " limit_bytes=" + std::to_string(kLimit)).size() == 1,
        "the bound is logged");
  }
  {
    auto runner = std::make_shared<CommitRunner>();
    std::size_t asked = 0;
    ComponentTextCache cache(runner, 1, kAutomatic, std::nullopt, false,
                             kAutomatic, true, {}, [&] {
                               ++asked;
                               return std::size_t{1};
                             });
    Expect(asked == 0 && cache.ram_budget() > kLimit,
           "an explicit size does not ask the limit");
  }
  {
    auto runner = std::make_shared<CommitRunner>();
    std::string message;
    try {
      ComponentTextCache cache(runner, 1, kAutomatic, std::nullopt, true,
                               kAutomatic, true, {},
                               [] { return std::size_t{0}; });
    } catch (const std::runtime_error& error) {
      message = error.what();
    }
    Expect(message.starts_with("the TP peer can hold 0 bytes") &&
               message.find("host reserve") == std::string::npos,
           "a limit with no room refuses the load naming the peer: " + message);
  }
}
// Continuing a live frontier that already holds over half of the shared state
// cap reserves only the incremental growth, pins that slot against reclaim and
// cold assignment until Acquire takes it, releases the pin if cancelled before
// Acquire, and reclaims the frontier when reuse is disabled (#1673). A
// read-only request keeps the frontier when anything else can be reclaimed.
void SharedStateReserveCreditsContinuedFrontier() {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 8000};
  class SharedRunner final : public Runner {
  public:
    mutable std::mutex mutex;
    mutable std::map<const cache::Slot*, std::shared_ptr<mem::StateAccount>>
        accounts;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 8000;
      return descriptor;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      const std::lock_guard lock(mutex);
      auto& account = accounts[&slot];
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(kShape, 1, [raw = account.get()](std::size_t rows) {
          const auto keep = mem::RegionPageBytes(kShape, rows);
          if (raw->mapped_bytes() > keep)
            raw->OnUnmap(raw->mapped_bytes() - keep);
        });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };

  auto& ledger = mem::StateLedger::Process();
  assert(ledger.ChargedBytes() == 0 && ledger.PromiseCap() == 0);
  ledger.SetPromiseCap(8 * kPage);
  {
    auto runner = std::make_shared<SharedRunner>();
    ComponentTextCache cache(runner, 2, 0, std::nullopt, false, 0, false);
    assert(cache.shared_state());

    std::vector<TextRunnerToken> turn1(5000);
    std::iota(turn1.begin(), turn1.end(), 100);
    {
      auto claim1 = cache.ReserveState(5 * kPage, turn1, nullptr);
      assert(claim1);
      auto lease1 =
          cache.Acquire(turn1, {}, {}, true, 0, true, false, turn1.size(),
                        &claim1->reservation, {}, 0, &claim1->pinned_slot);
      assert(lease1);
      auto& state1 = dynamic_cast<State&>(lease1->state());
      runner->adapter->Append(state1.slot, turn1, turn1);
      assert(state1.account->OnMap(5 * kPage));
      (void)lease1->Commit(turn1, {}, turn1);
    }
    // Idle live frontier holds 5 pages; only 3 pages remain chargeable.
    assert(ledger.ChargeableBytes() == 3 * kPage);

    std::vector<TextRunnerToken> turn2 = turn1;
    for (int i = 0; i < 1500; ++i)
      turn2.push_back(10000 + i);
    // 7 pages needed total, with 5 already on the frontier, reserves 2 pages.
    {
      auto cancelled_claim = cache.ReserveState(7 * kPage, turn2, nullptr);
      assert(cancelled_claim && cancelled_claim->pinned_slot);
      assert(cancelled_claim->reservation.bytes() == 2 * kPage);
      assert(ledger.ChargeableBytes() == kPage);
      // While pinned, neither ReclaimableStateBytes nor ReclaimState for
      // another prompt may touch the frontier.
      std::vector<TextRunnerToken> cold(4000, 99);
      assert(cache.ReclaimableStateBytes() == 0);
      assert(!cache.ReclaimState(4 * kPage, cold, nullptr));
      // Dropping the ticket (as on pre-Acquire cancellation) unpins the slot
      // and returns the incremental 2 pages.
    }
    assert(ledger.ChargeableBytes() == 3 * kPage);
    assert(cache.ReclaimableStateBytes() == 5 * kPage);

    // Admitting turn2 reuses the 5,000-token live frontier without reclaiming.
    auto claim2 = cache.ReserveState(7 * kPage, turn2, nullptr);
    assert(claim2 && claim2->pinned_slot);
    // A concurrent short cold acquire while turn2's ticket is pinned takes the
    // second slot instead of stealing slot 0.
    {
      std::vector<TextRunnerToken> short_cold{777, 778};
      auto side_claim = cache.ReserveState(kPage, short_cold, nullptr);
      assert(side_claim && !side_claim->pinned_slot);
      auto side_lease = cache.Acquire(
          short_cold, {}, {}, true, 0, true, false, short_cold.size(),
          &side_claim->reservation, {}, 0, &side_claim->pinned_slot);
      assert(side_lease && side_lease->cached_tokens() == 0);
      (void)side_lease->Commit(short_cold, {}, short_cold);
    }
    auto lease2 =
        cache.Acquire(turn2, {}, {}, true, 0, true, false, 7000,
                      &claim2->reservation, {}, 0, &claim2->pinned_slot);
    assert(lease2 && lease2->cached_tokens() == turn1.size());
    auto& state2 = dynamic_cast<State&>(lease2->state());
    assert(state2.account->charged_bytes() == 7 * kPage);
    const std::span<const TextRunnerToken> tail(turn2.data() + turn1.size(),
                                                turn2.size() - turn1.size());
    runner->adapter->Append(state2.slot, tail, turn2);
    assert(state2.account->OnMap(2 * kPage));
    (void)lease2->Commit(turn2, {}, turn2);
    lease2.reset();

    // With reuse=false on the same prefix, ReserveState does not protect the
    // unused frontier and reclaims it so the 7-page uncached request fits.
    auto uncached_claim =
        cache.ReserveState(7 * kPage, turn2, nullptr, {}, /*reuse=*/false);
    assert(uncached_claim && !uncached_claim->pinned_slot);
    auto uncached_lease = cache.Acquire(
        turn2, {}, {}, /*reuse=*/false, 0, true, false, 7000,
        &uncached_claim->reservation, {}, 0, &uncached_claim->pinned_slot);
    assert(uncached_lease && uncached_lease->cached_tokens() == 0);
  }
  assert(ledger.ChargedBytes() == 0);
  // A read-only request keeps no frontier when it ends. It first fits beside
  // the frontier it matches by reclaiming another idle session, so that
  // frontier survives. With nothing else to reclaim it is credited with the
  // pinned frontier instead of waiting for state that never frees.
  {
    auto runner = std::make_shared<SharedRunner>();
    ComponentTextCache cache(runner, 2, 0, std::nullopt, false, 0, false);
    const auto commit = [&](const std::vector<TextRunnerToken>& tokens,
                            std::size_t pages) {
      auto claim = cache.ReserveState(pages * kPage, tokens, nullptr);
      assert(claim && !claim->pinned_slot);
      auto lease =
          cache.Acquire(tokens, {}, {}, true, 0, true, false, tokens.size(),
                        &claim->reservation, {}, 0, &claim->pinned_slot);
      assert(lease && lease->cached_tokens() == 0);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, tokens, tokens);
      assert(state.account->OnMap(pages * kPage));
      (void)lease->Commit(tokens, {}, tokens);
    };
    // The other session is older, so cold selection takes its slot.
    commit(std::vector<TextRunnerToken>(2000, 55), 4);
    std::vector<TextRunnerToken> conversation(2000);
    std::iota(conversation.begin(), conversation.end(), 100);
    commit(conversation, 2);
    assert(ledger.ChargeableBytes() == 2 * kPage);

    auto side = conversation;
    side.push_back(42);
    constexpr auto kAllStable = static_cast<std::size_t>(-1);
    {
      auto claim = cache.ReserveState(3 * kPage, side, nullptr, {}, true,
                                      kAllStable, /*capture=*/false);
      assert(claim && !claim->pinned_slot);
      assert(claim->reservation.bytes() == 3 * kPage);
      auto lease = cache.Acquire(side, {}, {}, true, 0, true, false,
                                 side.size(), &claim->reservation, {}, 0,
                                 &claim->pinned_slot, /*capture=*/false);
      assert(lease && lease->cached_tokens() == 0);
      (void)lease->Commit(side, {}, side);
    }
    {
      auto claim = cache.ReserveState(7 * kPage, side, nullptr, {}, true,
                                      kAllStable, /*capture=*/false);
      assert(claim && claim->pinned_slot);
      assert(claim->reservation.bytes() == 5 * kPage);
    }
    // The conversation's next turn still continues its live frontier.
    auto next = conversation;
    next.push_back(43);
    auto claim = cache.ReserveState(3 * kPage, next, nullptr);
    assert(claim);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true, false, next.size(),
                               &claim->reservation, {}, 0, &claim->pinned_slot);
    assert(lease && lease->cached_tokens() == conversation.size());
  }
  assert(ledger.ChargedBytes() == 0);
  ledger.SetPromiseCap(0);
}
// Only selected handles that can change the arithmetic advance the cache tag.
void AdaptedIdentityNamesFactorNumerics() {
  auto snapshot = std::make_shared<ResolvedLora>();
  auto terms = std::make_shared<ext::TextLoraSelection>();
  snapshot->terms = terms;
  snapshot->identity = {1, 2, 3};
  const auto keyed = [&](std::string_view tag) {
    crypto::Sha256Hasher hasher;
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size()});
    hasher.Update(std::array<std::uint8_t, 8>{});
    hasher.Update(snapshot->identity);
    const auto digest = hasher.Finish();
    return std::vector<std::uint8_t>(digest.begin(), digest.end());
  };
  const auto add = [&](hip::LoraNumerics numerics) {
    auto handle = std::make_shared<hip::DeviceLoraHandle>();
    handle->numerics = numerics;
    terms->push_back({handle, 1, {1}});
    return RequestLora(snapshot, nullptr);
  };
  const RequestLora stock;
  const auto original = add(hip::LoraNumerics::Factors);
  assert(original.Selection() == keyed("gufo-text-lora-f16-v1"));
  assert(original.Selection() != keyed("gufo-text-lora-fp32-v1"));
  assert(add(hip::LoraNumerics::DenseTile).Selection() ==
         keyed("gufo-text-lora-f16-v2"));
  assert(add(hip::LoraNumerics::Factors).Selection() ==
         keyed("gufo-text-lora-f16-v2"));
  assert(add(hip::LoraNumerics::IndexedTile).Selection() ==
         keyed("gufo-text-lora-f16-v3"));
  assert(add(hip::LoraNumerics::DenseTile).Selection() ==
         keyed("gufo-text-lora-f16-v3"));
  assert(stock.Selection().empty() && stock.Inputs(nullptr) == nullptr);
}

// An adapted conversation continuing its idle live frontier over half of the
// shared state cap gets the same credit and pin as a stock one (#1673), from
// its own selection's tree. Stock, also with inputs that carry the
// selection's input bytes, and another selection with the same tokens get
// neither: they reserve the whole state and reclaim the frontier, as another
// conversation would.
void SharedStateReserveCreditsAdaptedFrontier() {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 8000};
  class SharedRunner final : public Runner, public ext::TextLoraCapability {
  public:
    mutable std::mutex mutex;
    mutable std::map<const cache::Slot*, std::shared_ptr<mem::StateAccount>>
        accounts;
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string&) override {
      return {};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 8000;
      return descriptor;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      const std::lock_guard lock(mutex);
      auto& account = accounts[&slot];
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(kShape, 1, [raw = account.get()](std::size_t rows) {
          const auto keep = mem::RegionPageBytes(kShape, rows);
          if (raw->mapped_bytes() > keep)
            raw->OnUnmap(raw->mapped_bytes() - keep);
        });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };

  const RequestLora own = TestSelection(1), stock, other = TestSelection(2);
  // Stock inputs that carry the selection's input bytes.
  auto carried = std::make_shared<TextPromptContext>();
  carried->cache_identity = own.Inputs(nullptr)->cache_identity;
  std::vector<TextRunnerToken> turn1(5000);
  std::iota(turn1.begin(), turn1.end(), 100);
  std::vector<TextRunnerToken> turn2 = turn1;
  for (int i = 0; i < 1500; ++i)
    turn2.push_back(10000 + i);
  const std::vector<TextRunnerToken> side{777, 778};
  auto& ledger = mem::StateLedger::Process();
  assert(ledger.ChargedBytes() == 0 && ledger.PromiseCap() == 0);
  ledger.SetPromiseCap(8 * kPage);
  // Stock with the selection's input bytes first: without the partition key
  // it, not the selection, would take the credit.
  for (const auto& [next, context] :
       {std::pair{&stock, carried}, std::pair{&own, decltype(carried){}},
        std::pair{&stock, decltype(carried){}},
        std::pair{&other, decltype(carried){}}}) {
    auto runner = std::make_shared<SharedRunner>();
    ComponentTextCache cache(runner, 2, 0, std::nullopt, false, 0, false);
    const auto commit = [&](const std::vector<TextRunnerToken>& tokens,
                            const RequestLora& lora, std::size_t pages) {
      auto claim =
          cache.ReserveState(pages * kPage, tokens, lora.Inputs(nullptr));
      assert(claim);
      auto lease = cache.Acquire(tokens, {}, {}, true, 0, true, false,
                                 tokens.size(), &claim->reservation, {}, 0,
                                 &claim->pinned_slot, true, lora);
      assert(lease);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, tokens, tokens);
      assert(state.account->OnMap(pages * kPage));
      (void)lease->Commit(tokens, {}, tokens);
    };
    // The other selection's tree exists, with a one-page frontier of its
    // own beside the five-page one.
    commit(side, other, 1);
    commit(turn1, own, 5);
    assert(ledger.ChargeableBytes() == 2 * kPage);
    auto claim =
        cache.ReserveState(7 * kPage, turn2, next->Inputs(context.get()));
    assert(claim);
    const bool credited = next == &own;
    assert(bool(claim->pinned_slot) == credited);
    assert(claim->reservation.bytes() == (credited ? 2 : 7) * kPage);
    auto lease = cache.Acquire(turn2, {}, context, true, 0, true, false, 7000,
                               &claim->reservation, {}, 0, &claim->pinned_slot,
                               true, *next);
    assert(lease && lease->cached_tokens() == (credited ? turn1.size() : 0));
    lease->Invalidate();
  }
  assert(ledger.ChargedBytes() == 0);
  ledger.SetPromiseCap(0);
}
int main() {
  TransferProviderCompatibility();
  SharedStateReclaimWaitsForDiskWrites();
  ConcurrentBoundedTransfers();
  BoundedTransferDiskProgress();
  RamCacheOffAllowsLargeDiskIndexMetadata();
  IndivisibleInputsAreNotSplit();
  PromptReuseCanBeDisabledPerRequest();
  StableChatPrefixSurvivesInterruptedFraming();
  WarmTurnsAdvanceTheStableCheckpoint();
  GeneratedFrontierKeepsTheCurrentRetryUnderPressure();
  OptionalFrontiersLeaveTheNextPromptACompleteCapture();
  PromptCaptureReclaimsUnusedGeneratedStateFirst();
  IdleFrontierSetupRefusalKeepsTheCompletedLiveExecution();
  FullLedgerLeavesTheFrontierUnindexed();
  FullLedgerReclaimsForTheLiveFrontier();
  FullLedgerRefusesTheDiskWriteNotTheReply();
  IdleFrontierCaptureReturnsBeforeCopyAndAdmissionWaits();
  GeneratedFrontierSurvivesReassignmentAndRestart();
  FullChatCheckpointRestoresWithoutSuffixPrefill();
  GeneratedFrontierForksBeforeMutation();
  InterruptedPrefillRetainsOnlyItsEntryFrontier();
  InPassPromptTargetSurvivesACancelledLaterPass();
  PublishedResidentCheckpointKeepsDiskStep();
  CancelledPrefillKeepsCompletedSteps();
  ShortSharedSystemPromptIsLearned();
  SharedPeerReusesTheCurrentStableCapture();
  BackingPreparationFollowsCaptures();
  DiskRestorePreparesCaptureBacking();
  PrefillLookaheadReachesTheNextFrontier();
  PrefillStepsSeeTheWholePromptEnd();
  PartialFrontierDoesNotServeAnEqualPrompt();
  RefusedFrontierServesFromShallowerBoundary();
  CompletedCancelledPromptGetsARetrySnapshot();
  BudgetUsesAllocatedSlotsInsteadOfLazyStateClaim();
  InPassCapturePreservesBoundaryAndLiveTail();
  AlignedPrefillKeepsAlignedBoundaries();
  UnalignedPromptEndPublishesBeforeDroppingTheFrontier();
  UnalignedRawPromptKeepsAnAlignedContinuation();
  DisabledCacheDoesNotPrepareARawPromptCheckpoint();
  GridCheckpointsCaptureInPass();
  HostPressureReleasesRamCache();
  PersistedGridServesAnotherQuestionAfterRestart();
  PromptTargetBeforeGridKeepsItsPurpose();
  ColdAcquireResetsOnce();
  ColdAssignmentAvoidsDrainingCancelledSlot();
  ColdAssignmentAvoidsDrainingCancelledSlot(true);
  ColdAssignmentKeepsOneDuplicateDeepFrontier();
  FailedRestoreResetsOnce();
  RestoreFromBusyBorrowedSource();
  SessionShedKeepsTheRestoringCheckpoint();
  ImageAfterCachedTextPrefixCaptures();
  ColdAssignmentPrefersPreservedSlot();
  ColdAssignmentKeepsLiveFrontiers();
  ColdSideRequestsKeepPreservedDeepFrontier();
  ReuseAndBranches();
  SharedRowsNeedNoBackingAndRestoreInPlace();
  UnsupportedInPassBoundaryIsNotAnError();
  EditBoundariesSurviveActualBackingPressure();
  ReusedConversationOutlivesOneUseRequests();
  RestartAndCorruption();
  CacheEventsFollowBothTiersAcrossRestart();
  FailedCaptureKeepsPublishedBoundary();
  BackingPressureKeepsSharedPrefix();
  BackingPressureKeepsSharedPrefix(true);
  FragmentedBackingKeepsCompletePrompt();
  DiskBudgetEvictsAnUnpinnedConversation();
  DiskMetadataAllowanceRetiresOlderConversations();
  LoweredDiskBudgetEvictsOldestAtStartup();
  DiskMaxAgeRetiresAtStartupAndWhileIdle();
  DiskMaxAgeRetiresBeforeTheMetadataTrim();
  UnpersistedRequestStaysOffDisk();
  UnpersistedOverRamCaptureIsRefused();
  UncapturedRequestReusesWithoutCapturing();
  ReadOnlySelectionRestoresItsOwnPrefix();
  UncapturedRequestSkipsPromptCheckpoints();
  UncapturedRequestKeepsAnotherConversationsLiveFrontier();
  OrphansLeaveBeforeCheckpoints();
  StagingIsInternal();
  LoraRestoreUsesEveryImageBoundary();
  WarmDiskReadsOnlyDiskCheckpoints();
  StagingCountsAgainstRamCeiling();
  PinnedSlotBytesCountOnce();
  RecoveredManifestStorageCountsOnce();
  UnpinnedRunnersKeepTheirLimit();
  DiskDirectoryHasOneOwner();
  GridDoesNotSuppressFirstDiskPrompt();
  NearTailDiskBranchSurvivesRestart();
  SharedStableTargetIsWrittenDespiteDiskStep();
  UnbackedDeepRowsSurviveDiskRestart();
  // Without private state is the shape of a model with only attention.
  for (const bool private_state : {true, false}) {
    WindowRowsReuseAndBranches(private_state);
    WindowedDeepRowsSurviveDiskRestart(private_state);
  }
  OverRamCaptureStagesPrivateStateUnderPressure(false);
  OverRamCaptureStagesPrivateStateUnderPressure(true);
  DiskOnlyCaptureRefusalsNameTheirSite();
  RamRefusalNamesRamOrDiskStep();
  DiskCaptureQueueRefusalIsLogged();
  OverBudgetCaptureReclaimsForItsMetadata();
  OverBudgetAgentAdvancesItsDiskCheckpoint(false);
  OverBudgetAgentAdvancesItsDiskCheckpoint(true);
  InPlaceWriteWaits();
  InPlaceWriteWaitsForOtherConversations();
  CaptureInheritsFromQueuedWrite();
  QueuedWriteKeepsNoOtherPartition();
  QueuedWriteServesOnlyItsSelection();
  ForeignWriteWaitsAsAnotherConversation();
  UnjoinedWriteStaysUntracked();
  RamBudgetBelowContextWarns();
  AutomaticRamLimitBoundsTheGrant();
  RamCacheOffCommitsNoBackingAndKeepsLiveFrontiers();
  RetokenizedAnswerContinuesTheLiveFrontier();
  RetokenizedAnswerMovesLaterImages();
  StockChargesMeetAFixedBudget();
  RamCacheOffWithDiskCommitsOnlyStagingBacking();
  HostBelowReserveRefusesUnlessRamCacheOff();
  TrimmedRamBudgetIsReported();
  RamCacheOffRefusesCapturesWithinTheDiskStep();
  SharedStateReserveCreditsContinuedFrontier();
  SharedStateReserveCreditsAdaptedFrontier();
  AdaptedIdentityNamesFactorNumerics();
}
