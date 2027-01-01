#include "src/serving/text/component_cache_support.hpp"
#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("StagingIsInternal") {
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
TEST_CASE("StagingCountsAgainstRamCeiling") {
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
TEST_CASE("PinnedSlotBytesCountOnce") {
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
TEST_CASE("RecoveredManifestStorageCountsOnce") {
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
  const auto lender_grant_before_failures =
      mem::StateLedger::Process().LenderGrantBytes();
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
    assert(mem::StateLedger::Process().LenderGrantBytes() ==
           lender_grant_before_failures);
    // Both insufficient headroom and injected backing failure release all
    // directory ownership, and neither discards the valid persisted entry.
    assert(stored() == recovered);
  }
  run(false, 0);
}
// Without pins the limit ends at the requested budget, whether or not the
// runner commits backing, and a budget below what is already charged still
// fails at startup.
TEST_CASE("UnpinnedRunnersKeepTheirLimit") {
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
TEST_CASE("DiskDirectoryHasOneOwner") {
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
TEST_CASE("GridDoesNotSuppressFirstDiskPrompt") {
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
TEST_CASE("PublishedResidentCheckpointKeepsDiskStep") {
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
TEST_CASE("NearTailDiskBranchSurvivesRestart") {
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
TEST_CASE("SharedStableTargetIsWrittenDespiteDiskStep") {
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
TEST_CASE("UnbackedDeepRowsSurviveDiskRestart") {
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

// Backing given back to the host, lent or retired stays reserved in the ledger,
// but no capture holds it: a capture must not wait for a write to release it.
TEST_CASE("StagedBytesCountsOnlyCaptures") {
  using component_cache_detail::StagedBytes;
  cache::ResourceLedger ledger({1024, 1024, 0, 1024});
  std::vector<cache::ResourceCharge> blocks;
  for (int i = 0; i < 4; ++i)
    blocks.push_back(
        ledger.Reserve(cache::ResourceCategory::kBackingFree, 64).Convert());
  const auto reserved = cache::ResourceCharge::ReserveBacking(
      std::span(blocks).first(3), cache::ResourceCategory::kBackingAssigned);
  cache::ComponentCacheResources resources;
  CHECK(StagedBytes(ledger, &resources) == 3 * 64);
  resources.surrendered_backing_bytes = [] { return std::size_t{2 * 64}; };
  CHECK(StagedBytes(ledger, &resources) == 64);
  resources.lent_backing_bytes = [] { return std::size_t{64}; };
  CHECK(StagedBytes(ledger, &resources) == 0);
  const auto capture =
      blocks[3].ReserveBacking(cache::ResourceCategory::kPrivateState);
  CHECK(StagedBytes(ledger, &resources) == 64);
}

// Backing given back to the host is room for a capture a conversation needs,
// up to what the cache can hold, though can_capture leaves it out.
TEST_CASE("NeededCapturesCountSurrenderedBacking") {
  using component_cache_detail::NeededCaptureMayFit;
  cache::ResourceLedger ledger({1024, 1024, 0, 1024});
  const auto free =
      ledger.Reserve(cache::ResourceCategory::kBackingFree, 64).Convert();
  cache::ComponentCacheResources resources;
  const auto fits = [&](std::size_t bytes) {
    const cache::PayloadRequest request{cache::testing::kRecurrent,
                                        cache::ResourceCategory::kPrivateState,
                                        0, 0, bytes};
    return NeededCaptureMayFit(resources, ledger, std::span(&request, 1));
  };
  CHECK(fits(4096));  // Without a bound, the allocation decides.
  resources.can_capture = [](auto) { return false; };
  CHECK(!fits(64));  // Nothing was given back.
  resources.surrendered_backing_bytes = [] { return std::size_t{128}; };
  CHECK(fits(128 + 64));
  CHECK(!fits(128 + 64 + 1));
  resources.backing_capacity_bytes = [] { return std::size_t{512}; };
  resources.committed_backing_bytes = [] { return std::size_t{448}; };
  CHECK(fits(128 + 64 + 64));
  CHECK(!fits(128 + 64 + 64 + 1));
  resources.can_capture = [](auto) { return true; };
  CHECK(fits(4096));
}

// An off RAM cache commits no backing, grows none before prefill and takes no
// capture, yet a session keeps its own live frontier and its metrics stay
// whole.
TEST_CASE("RamCacheOffCommitsNoBackingAndKeepsLiveFrontiers") {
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

TEST_CASE("SingleSessionCompactionTailTrimmedUnderHostPressure") {
  // Exact production -j 1 path: PromiseCap() == 0 and state_tokens == 0.
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 8000};
  class SingleSessionRunner final : public Runner {
  public:
    mutable std::mutex mutex;
    mutable std::shared_ptr<mem::StateAccount> account;
    mutable std::size_t trim_calls{};
    mutable std::size_t release_host_calls{};
    mutable std::size_t last_trim_rows{};
    mutable cache::Slot* slot{};
    SingleSessionRunner() {
      total_row_bytes = 1 << 20;
      release_host = [this](std::size_t) -> std::size_t {
        ++release_host_calls;
        return 0;
      };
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
      this->slot = &slot;
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(
            kShape, 1, [this, raw = account.get()](std::size_t rows) {
              ++trim_calls;
              last_trim_rows = rows;
              const auto keep = mem::RegionPageBytes(kShape, rows);
              if (raw->mapped_bytes() > keep)
                raw->OnUnmap(raw->mapped_bytes() - keep);
            });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };
  REQUIRE(mem::StateLedger::Process().PromiseCap() == 0);
  auto runner = std::make_shared<SingleSessionRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> turn1(5000);
  std::iota(turn1.begin(), turn1.end(), 100);
  {
    auto lease = cache.Acquire(turn1, {}, {}, true, 0, true);
    REQUIRE(lease);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, turn1, turn1);
    REQUIRE(state.account->OnMap(5 * kPage));
    const auto bytes = lease->CaptureBytes();
    REQUIRE(lease->TryReserveSnapshot(bytes, turn1.size(), false,
                                      SnapshotPurpose::kContinuation, turn1));
    auto snap = lease->Capture();
    (void)lease->Commit(turn1, std::move(snap), turn1);
  }
  std::vector<TextRunnerToken> turn2(500);
  std::iota(turn2.begin(), turn2.end(), 50000);
  {
    auto lease = cache.Acquire(turn2, {}, {}, true, 0, true);
    REQUIRE(lease);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, turn2, turn2);
    (void)lease->Commit({}, {}, turn2);
  }
  // Cancelled work that has not ended keeps the slot's pages: an unmap would
  // wait for it.
  auto& slot = *runner->slot;
  runner->adapter->SetExecutionComplete(slot, false);
  const ext::HostMemorySample low_mem{.available = std::uint64_t{1} << 30};
  (void)cache.RelieveHostPressure(low_mem);
  CHECK(runner->trim_calls == 0);
  runner->adapter->SetExecutionComplete(slot, true);
  const std::size_t keep_bytes = runner->account->BytesFor(turn2.size());
  const std::size_t mapped_before = runner->account->mapped_bytes();
  (void)cache.RelieveHostPressure(low_mem);
  const std::size_t mapped_after = runner->account->mapped_bytes();
  CHECK(mapped_before > keep_bytes);
  CHECK(runner->trim_calls > 0);
  CHECK(mapped_after == keep_bytes);
  CHECK(mapped_after > 0);
}

// Host pressure leaves a session alone while a checkpoint still borrows its
// rows, and trims it to its live frontier once they are copied.
TEST_CASE("HostPressureSkipsSessionsACheckpointBorrowsFrom") {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 4000};
  struct BorrowingRunner final : Runner {
    mutable std::shared_ptr<mem::StateAccount> account;
    mutable std::vector<std::size_t> trims;
    BorrowingRunner() {
      defer_idle = true;  // The idle copy of borrowed rows does not run.
      release_host = [](std::size_t) { return std::size_t{1} << 40; };
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(kShape, 1, [this](std::size_t rows) {
          trims.push_back(rows);
          account->OnUnmap(account->mapped_bytes() -
                           mem::RegionPageBytes(kShape, rows));
        });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };
  auto runner = std::make_shared<BorrowingRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt(3000);
  std::iota(prompt.begin(), prompt.end(), 100);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  auto& slot = state.slot;
  runner->adapter->Append(slot, prompt, prompt);
  REQUIRE(state.account->OnMap(4 * kPage));
  REQUIRE(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                    SnapshotPurpose::kContinuation, prompt));
  REQUIRE(lease->PublishSnapshot(prompt, lease->Capture(), false));
  (void)lease->Commit({}, {}, prompt);
  const ext::HostMemorySample low_mem{.available = std::uint64_t{1} << 30};
  (void)cache.RelieveHostPressure(low_mem);
  CHECK(runner->trims.empty());
  CHECK(runner->account->mapped_bytes() == 4 * kPage);
  // The rows copied, nothing needs the pages.
  runner->adapter->GuardRows(slot, cache::testing::kTarget, 0, prompt.size());
  runner->adapter->GuardRows(slot, cache::testing::kDraft, 0, prompt.size());
  (void)cache.RelieveHostPressure(low_mem);
  CHECK(runner->trims == std::vector<std::size_t>{prompt.size()});
}

TEST_CASE("RelieveHostPressureWorksWhenRamCacheOff") {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 8000};
  class RamOffRunner final : public Runner {
  public:
    mutable std::shared_ptr<mem::StateAccount> account;
    mutable std::size_t trim_calls{};
    mutable std::size_t release_host_calls{};
    RamOffRunner() {
      release_host = [this](std::size_t) -> std::size_t {
        ++release_host_calls;
        return 0;
      };
    }
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 8000;
      return descriptor;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      if (!account) {
        account = std::make_shared<mem::StateAccount>();
        account->AddRegion(
            kShape, 1, [this, raw = account.get()](std::size_t rows) {
              ++trim_calls;
              const auto keep = mem::RegionPageBytes(kShape, rows);
              if (raw->mapped_bytes() > keep)
                raw->OnUnmap(raw->mapped_bytes() - keep);
            });
      }
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };
  auto runner = std::make_shared<RamOffRunner>();
  ComponentTextCache cache(runner, 1, 0, std::nullopt, false, 0, false);
  std::vector<TextRunnerToken> turn1(500);
  std::iota(turn1.begin(), turn1.end(), 100);
  {
    auto lease = cache.Acquire(turn1, {}, {}, true, 0, true);
    REQUIRE(lease);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, turn1, turn1);
    REQUIRE(state.account->OnMap(5 * kPage));
    (void)lease->Commit({}, {}, turn1);
  }
  const std::size_t keep_bytes = runner->account->BytesFor(turn1.size());
  const ext::HostMemorySample low_mem{.available = std::uint64_t{1} << 30};
  (void)cache.RelieveHostPressure(low_mem);
  CHECK(runner->trim_calls > 0);
  CHECK(runner->account->mapped_bytes() == keep_bytes);
  CHECK(runner->release_host_calls > 0);
}

// A failed fill of the expert cache only costs speed, but a lost GPU stops the
// startup, also when the fill itself reported no failure (#2609).
TEST_CASE("ExpertFitNeedsTheGpu") {
  class LossRunner final : public Runner {
  public:
    bool usable{true};
    bool DeviceUsable() const override { return usable; }
  };
  LossRunner runner;
  for (const bool fitted : {true, false}) {
    runner.usable = true;
    component_cache_detail::CheckExpertFit(runner, 1 << 30, fitted);
    runner.usable = false;
    std::string message;
    try {
      component_cache_detail::CheckExpertFit(runner, 1 << 30, fitted);
    } catch (const std::runtime_error& error) {
      message = error.what();
    }
    assert(message.find("--expert-cache-bytes") != std::string::npos);
  }
}

// Without private state is the shape of a model with only attention.
TEST_CASE("WindowRowsReuseAndBranches") {
  for (const bool private_state : {true, false})
    WindowRowsReuseAndBranches(private_state);
}

TEST_CASE("WindowedDeepRowsSurviveDiskRestart") {
  for (const bool private_state : {true, false})
    WindowedDeepRowsSurviveDiskRestart(private_state);
}

TEST_CASE("OverRamCaptureStagesPrivateStateUnderPressure") {
  OverRamCaptureStagesPrivateStateUnderPressure(false);
  OverRamCaptureStagesPrivateStateUnderPressure(true);
}

TEST_CASE("LiveFrontierPreservedWithoutStableFallback") {
  auto runner = std::make_shared<RefusingRunner>();
  runner->refuse_allocations = true;
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt1(12);
  std::iota(prompt1.begin(), prompt1.end(), 10);
  std::vector<TextRunnerToken> live = prompt1;
  live.insert(live.end(), {201, 202, 203, 204});
  {
    auto lease = cache.Acquire(prompt1, {}, {}, true, 0, true);
    REQUIRE(lease);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, live, live);
    (void)lease->Commit(prompt1, {}, live);
  }
  std::vector<TextRunnerToken> prompt2 = live;
  prompt2.push_back(301);
  prompt2.push_back(302);
  // Even with capture=true and zero checkpoints, live frontier is preserved.
  auto lease = cache.Acquire(prompt2, {}, {}, /*reuse=*/true, /*stable=*/14,
                             /*capture=*/true);
  REQUIRE(lease);
  CHECK(lease->cached_tokens() == 16);
  // Allow capture now: resuming without attested fallback must NOT stamp
  // established_stable_prefix=14 onto subsequent checkpoints.
  runner->refuse_allocations = false;
  auto& state = dynamic_cast<State&>(lease->state());
  const std::vector<TextRunnerToken> tail(prompt2.begin() + 16, prompt2.end());
  runner->adapter->Append(state.slot, tail, tail);
  const auto bytes = lease->CaptureBytes();
  REQUIRE(lease->TryReserveSnapshot(bytes, prompt2.size(), false,
                                    SnapshotPurpose::kContinuation, prompt2));
  auto snap = lease->Capture();
  (void)lease->Commit(prompt2, std::move(snap), prompt2);
  // Invalidate the live slot so only the committed 18-token checkpoint remains.
  // Because that checkpoint must NOT have stamped stable=14, querying prompt3
  // (extending prompt2) with stable=14 must reject it for BOTH capture=true
  // and read-only capture=false queries (cached_tokens == 0).
  {
    const std::vector<TextRunnerToken> unrelated{900, 901};
    auto evict_live = cache.Acquire(unrelated, {}, {}, false, 0, false);
    REQUIRE(evict_live);
    evict_live->Invalidate();
  }
  std::vector<TextRunnerToken> prompt3 = prompt2;
  prompt3.push_back(401);
  {
    auto check_no_false_attest = cache.Acquire(prompt3, {}, {}, /*reuse=*/true,
                                               /*stable=*/14, /*capture=*/true);
    REQUIRE(check_no_false_attest);
    CHECK(check_no_false_attest->cached_tokens() == 0);
    check_no_false_attest->Invalidate();
  }
  {
    auto check_read_only_stable_gate = cache.Acquire(
        prompt3, {}, {}, /*reuse=*/true, /*stable=*/14, /*capture=*/false);
    REQUIRE(check_read_only_stable_gate);
    CHECK(check_read_only_stable_gate->cached_tokens() == 0);
    check_read_only_stable_gate->Invalidate();
  }
  {
    ComponentTextCache ram_off(runner, 1, 0, std::nullopt, false, 0, false);
    auto l1 = ram_off.Acquire(prompt1, {}, {}, true, 0, true);
    REQUIRE(l1);
    auto& s1 = dynamic_cast<State&>(l1->state());
    runner->adapter->Append(s1.slot, live, live);
    (void)l1->Commit(prompt1, {}, live);
    auto l2 = ram_off.Acquire(prompt2, {}, {}, /*reuse=*/true, /*stable=*/14,
                              /*capture=*/true);
    REQUIRE(l2);
    CHECK(l2->cached_tokens() == 16);
    l2->Invalidate();
  }
  {
    ComponentTextCache read_only_test(runner, 1, 1 << 22, {});
    auto l1 = read_only_test.Acquire(prompt1, {}, {}, true, 0, true);
    REQUIRE(l1);
    auto& s1 = dynamic_cast<State&>(l1->state());
    runner->adapter->Append(s1.slot, live, live);
    (void)l1->Commit(prompt1, {}, live);
    auto l2 = read_only_test.Acquire(prompt2, {}, {}, /*reuse=*/true,
                                     /*stable=*/14, /*capture=*/false);
    REQUIRE(l2);
    CHECK(l2->cached_tokens() == 16);
    l2->Invalidate();
  }
}

TEST_CASE("ReserveStateAndReclaimStateKeepLiveFrontierWithoutFallback") {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 8000};
  class SharedSingleRunner final : public Runner {
  public:
    mutable std::shared_ptr<mem::StateAccount> account;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 8000;
      return descriptor;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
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
  struct PromiseCapGuard {
    mem::StateLedger& ledger;
    explicit PromiseCapGuard(std::size_t cap)
        : ledger(mem::StateLedger::Process()) {
      assert(ledger.ChargedBytes() == 0 && ledger.PromiseCap() == 0);
      ledger.SetPromiseCap(cap);
    }
    ~PromiseCapGuard() { ledger.SetPromiseCap(0); }
  } guard(6 * kPage);

  auto runner = std::make_shared<SharedSingleRunner>();
  ComponentTextCache cache(runner, 1, 1 << 22, {});
  std::vector<TextRunnerToken> prompt1(12);
  std::iota(prompt1.begin(), prompt1.end(), 10);
  std::vector<TextRunnerToken> live = prompt1;
  live.insert(live.end(), {201, 202, 203, 204});
  {
    auto claim = cache.ReserveState(5 * kPage, prompt1, nullptr);
    REQUIRE(claim);
    auto lease =
        cache.Acquire(prompt1, {}, {}, true, 0, true, false, prompt1.size(),
                      &claim->reservation, {}, 0, &claim->pinned_slot, true);
    REQUIRE(lease);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, live, live);
    claim.reset();
    REQUIRE(state.account->OnMap(5 * kPage));
    (void)lease->Commit({}, {}, live);
  }
  std::vector<TextRunnerToken> prompt2 = live;
  prompt2.push_back(301);
  // ReserveState with stable=14 < live(16) and no fallback must still credit
  // and pin the live slot instead of letting ReclaimState erase it.
  auto claim = cache.ReserveState(6 * kPage, prompt2, nullptr, {}, true, 14,
                                  /*capture=*/true);
  REQUIRE(claim);
  CHECK(bool(claim->pinned_slot));
  CHECK(claim->reservation.bytes() == kPage);
  auto lease =
      cache.Acquire(prompt2, {}, {}, true, 14, true, false, prompt2.size(),
                    &claim->reservation, {}, 0, &claim->pinned_slot, true);
  REQUIRE(lease);
  CHECK(lease->cached_tokens() == 16);
  auto& state = dynamic_cast<State&>(lease->state());
  const std::vector<TextRunnerToken> tail{301};
  runner->adapter->Append(state.slot, tail, tail);
  (void)lease->Commit({}, {}, prompt2);
  lease.reset();
  claim.reset();

  // ReclaimState on its own, without the pin ReserveState takes, trims the
  // slot's unused tail but must not free the frontier this prompt continues.
  std::vector<TextRunnerToken> prompt3 = prompt2;
  prompt3.push_back(302);
  CHECK(!cache.ReclaimState(6 * kPage, prompt3, nullptr, {}, /*reuse=*/true,
                            /*stable=*/14));
  auto next = cache.Acquire(prompt3, {}, {}, true, 14, true);
  REQUIRE(next);
  CHECK(next->cached_tokens() == 17);
  next->Invalidate();
}
