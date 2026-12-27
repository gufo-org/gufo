#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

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
namespace {

TEST_CASE("TransferProviderCompatibility") {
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

TEST_CASE("ConcurrentBoundedTransfers") {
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

TEST_CASE("BoundedTransferDiskProgress") {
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
TEST_CASE("BudgetUsesAllocatedSlotsInsteadOfLazyStateClaim") {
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

TEST_CASE("InPassCapturePreservesBoundaryAndLiveTail") {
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
TEST_CASE("AlignedPrefillKeepsAlignedBoundaries") {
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
TEST_CASE("UnalignedPromptEndPublishesBeforeDroppingTheFrontier") {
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
TEST_CASE("UnalignedRawPromptKeepsAnAlignedContinuation") {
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
TEST_CASE("DisabledCacheDoesNotPrepareARawPromptCheckpoint") {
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
TEST_CASE("GridCheckpointsCaptureInPass") {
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
TEST_CASE("HostPressureReleasesRamCache") {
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
// A runner that streams experts through its own cache: serving grants it what
// it holds plus what it may grow into, less the headroom and the prompt-cache
// budget still to commit, then asks it for memory before the prompt cache.
TEST_CASE("ExpertCacheIsFittedAndRelievedFirst") {
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  constexpr std::uint64_t relief = ComponentTextCache::kHostPressureReliefBytes;
  struct StreamingRunner final : Runner {
    mutable FakeExpertCache experts;
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.expert_cache = {.store = &experts, .headroom_bytes = 2 * gib};
      return claim;
    }
  };
  for (const bool in_device_memory : {false, true}) {
    auto runner = std::make_shared<StreamingRunner>();
    auto& experts = runner->experts;
    experts.cached = 10 * gib;
    experts.available = 50 * gib;
    experts.floor = gib;
    experts.in_device_memory = in_device_memory;
    std::size_t prompt_cache_asks = 0;
    runner->release_host = [&](std::size_t) {
      ++prompt_cache_asks;
      return std::size_t{0};
    };
    TextRunnerPool pool(runner, 1);
    // This runner's 4 MiB prompt-cache budget commits nothing up front, and
    // takes nothing from a cache in the device's own memory.
    const std::uint64_t pending = in_device_memory ? 0 : 1ULL << 22;
    assert((experts.grants == std::vector<std::uint64_t>{58 * gib - pending}));

    std::uint64_t available = 2 * gib;
    pool.SetHostSampler([&] {
      return ext::HostMemorySample{.available = available + experts.released};
    });
    // Below the 4 GiB host reserve but above the cache's floor: the steady
    // state of a cache that fills the host. In device memory the host reserve
    // applies, and the experts free none of it.
    pool.Idle();
    assert(experts.releases.empty());
    assert((prompt_cache_asks == 0) == !in_device_memory);
    if (in_device_memory)
      continue;
    assert(!pool.AdmissionShortfall());

    // Another process takes the memory: the experts cover it on their own.
    available = gib / 4;
    assert(pool.AdmissionShortfall() == 3 * gib / 4);
    pool.Idle();
    assert(
        (experts.releases == std::vector<std::uint64_t>{3 * gib / 4 + relief}));
    assert(prompt_cache_asks == 0);
    // What went is not free beyond the floor yet: the cache stays held.
    pool.Idle();
    assert(experts.releases.size() == 1 && experts.restores == 0);
    // Free again: it regrows to its grant.
    available = 8 * gib;
    pool.Idle();
    assert(experts.restores == 1 && experts.released == 0);
    assert(experts.cached == experts.grants.front());
  }
}
// A second question about a long document diverges inside the first
// question, below its persisted prompt checkpoint. The deepest grid far enough
// below that checkpoint is persisted too, so the document prefix survives a
// restart; a grid within the question's reach stays in RAM only.
TEST_CASE("PersistedGridServesAnotherQuestionAfterRestart") {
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
TEST_CASE("PromptTargetBeforeGridKeepsItsPurpose") {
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

}  // namespace
