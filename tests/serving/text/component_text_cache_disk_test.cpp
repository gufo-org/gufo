#include "src/serving/text/component_cache_support.hpp"
#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("RestartAndCorruption") {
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
TEST_CASE("CacheEventsFollowBothTiersAcrossRestart") {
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
// --cache-events: a checkpoint past a new image links to the checkpoint before
// that image, and never to one whose earlier image differs, in both tiers and
// with the RAM cache off.
TEST_CASE("CacheEventsLinkAcrossImages") {
  for (const bool ram : {true, false}) {
    const TemporaryDirectory temp("gufo-cache-events-images-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20,
                                          .staging_capacity_bytes = 7,
                                          .min_checkpoint_step_tokens = 1};
    std::vector<TextRunnerToken> text(40);
    std::iota(text.begin(), text.end(), 10);
    // The image's placeholders are the same tokens whatever its pixels.
    auto image = text;
    image.insert(image.end(), 16, 7);
    auto context = std::make_shared<TextPromptContext>();
    context->cache_prefixes = {{text.size(), {}}};
    context->cache_identity = {1};
    auto second = image;
    second.insert(second.end(), 8, 60);
    auto second_context = std::make_shared<TextPromptContext>(*context);
    second_context->cache_prefixes.push_back({second.size(), {1}});
    second_context->cache_identity = {1, 2};
    second.insert(second.end(), 16, 7);
    auto changed = image;
    changed.insert(changed.end(), 32, 80);
    auto changed_context = std::make_shared<TextPromptContext>(*context);
    changed_context->cache_identity = {3};

    auto log = std::make_shared<cache::CheckpointEventLog>();
    cache::CheckpointEventLog::SetActive(log);
    {
      auto runner = std::make_shared<Runner>();
      TextRunnerPool pool(runner, 1, disk, {.enabled = ram});
      const auto serve =
          [&](const std::vector<TextRunnerToken>& prompt,
              const std::shared_ptr<const TextPromptContext>& inputs) {
            auto request = pool.Acquire(prompt, {}, {}, inputs);
            Prefill(request);
            (void)request.Commit();
            // Its write must finish: a longer one would supersede it.
            const auto on_disk = [&] {
              return std::ranges::any_of(
                  log->List().entries, [&](const auto& entry) {
                    return entry.tier == cache::CheckpointTier::kDisk &&
                           entry.depth == prompt.size();
                  });
            };
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (!on_disk()) {
              assert(std::chrono::steady_clock::now() < deadline);
              log->Wait(log->Sequence(), std::chrono::milliseconds(5));
            }
          };
      serve(text, nullptr);
      serve(image, context);
      serve(second, second_context);
      serve(changed, changed_context);
    }
    cache::CheckpointEventLog::SetActive(nullptr);
    // Each prompt's own checkpoint, by its depth.
    std::map<cache::Rows, cache::ContentId> ids;
    std::map<std::pair<cache::CheckpointTier, cache::Rows>, cache::Rows>
        parents;
    for (const auto& event : log->Since(0, SIZE_MAX).events) {
      if (event.kind != cache::CheckpointEventKind::kStored)
        continue;
      ids.emplace(event.depth, event.id);
      auto& parent = parents[{event.tier, event.depth}];
      parent = 0;
      for (const auto& [depth, id] : ids)
        if (event.parent == id)
          parent = depth;
    }
    for (const auto tier :
         {cache::CheckpointTier::kRam, cache::CheckpointTier::kDisk}) {
      if (!ram && tier == cache::CheckpointTier::kRam)
        continue;
      assert(parents.at({tier, text.size()}) == 0);
      assert(parents.at({tier, image.size()}) == text.size());
      assert(parents.at({tier, second.size()}) == image.size());
      assert(parents.at({tier, changed.size()}) == text.size());
    }
  }
}
// Every reason has its own string; none stands in for a new one.
TEST_CASE("CacheEventsNameEveryRemovalReason") {
  using component_cache_detail::RemovalReason;
  std::set<std::string_view> names;
  for (int i = 0; i <= static_cast<int>(cache::RetentionReason::kShutdown); ++i)
    names.insert(RemovalReason(static_cast<cache::RetentionReason>(i)));
  assert(names.size() == 10 && !names.contains("unknown"));
  assert(names.contains("explicit") && names.contains("byte_capacity"));
}
TEST_CASE("FailedCaptureKeepsPublishedBoundary") {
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
TEST_CASE("FragmentedBackingKeepsCompletePrompt") {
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
TEST_CASE("DiskBudgetEvictsAnUnpinnedConversation") {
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

std::uintmax_t ManagedBytes(const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::recursive_directory_iterator(directory / "v2"))
    if (file.is_regular_file())
      bytes += file.file_size();
  return bytes;
}
TEST_CASE("UnpersistedRequestStaysOffDisk") {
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
TEST_CASE("UnpersistedOverRamCaptureIsRefused") {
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
TEST_CASE("UncapturedRequestReusesWithoutCapturing") {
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
TEST_CASE("UncapturedRequestSkipsPromptCheckpoints") {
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
TEST_CASE("UncapturedRequestKeepsAnotherConversationsLiveFrontier") {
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
TEST_CASE("DiskMetadataAllowanceRetiresOlderConversations") {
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
    const auto restored = CaptureCacheLog([&] {
      auto retained = pool.Acquire(second);
      assert(retained.cache_disk_hit());
      retained.Invalidate();
    });
    const auto restores = LogLines(restored, "event=disk_restore tokens=9 ");
    assert(restores.size() == 1);
    const auto checkpoint_field = [&](const std::string& line) {
      const auto at = line.find(" checkpoint_id=");
      return at == std::string::npos
                 ? std::string()
                 : line.substr(at, line.find(' ', at + 1) - at);
    };
    const auto publications = LogLines(published, "event=published tokens=9 ");
    assert(publications.size() == 2);
    assert(!checkpoint_field(restores.front()).empty());
    assert(checkpoint_field(restores.front()) ==
           checkpoint_field(publications.back()));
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
TEST_CASE("LoweredDiskBudgetEvictsOldestAtStartup") {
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
TEST_CASE("DiskMaxAgeRetiresAtStartupAndWhileIdle") {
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
  // The depths of the disk checkpoints `run` retires for their age, as the
  // cache events report them.
  const auto expired = [](auto&& run) {
    auto log = std::make_shared<cache::CheckpointEventLog>();
    cache::CheckpointEventLog::SetActive(log);
    run();
    cache::CheckpointEventLog::SetActive(nullptr);
    std::multiset<cache::Rows> depths;
    for (const auto& event : log->Since(0, SIZE_MAX).events)
      if (event.kind == cache::CheckpointEventKind::kRemoved &&
          event.tier == cache::CheckpointTier::kDisk &&
          std::string_view(event.reason) == "expired")
        depths.insert(event.depth);
    return depths;
  };
  open([&](TextRunnerPool& pool) { publish(pool, first); });
  now = start + hours{20};
  open([&](TextRunnerPool& pool) { publish(pool, second); });
  const auto stored = ManagedBytes(directory);
  now = start + hours{30};
  // Without the limit nothing changes.
  assert(expired([&] { open([](TextRunnerPool&) {}); }).empty());
  assert(ManagedBytes(directory) == stored);
  disk.max_age = hours{24};
  // Each conversation stored its prompt (9 tokens) and its generated
  // frontier (10). At startup both of the conversation stored 30 h ago
  // leave; the one stored 10 h ago stays, and its restore counts as a use.
  // Startup retires them before recovery lists the disk tier, so the cache
  // events never see them; the log does.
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
    return expired([&] {
      open([&](TextRunnerPool& pool) {
        now = start + since_start + extra;
        pool.Idle();
      });
    });
  };
  assert(idle(hours{50}) == std::multiset<cache::Rows>{10});
  assert(ManagedBytes(directory) > 0);
  assert(idle(hours{54}, seconds{1}) == std::multiset<cache::Rows>{9});
  assert(ManagedBytes(directory) == 0);
  std::filesystem::remove_all(directory);
}
TEST_CASE("DiskMaxAgeRetiresBeforeTheMetadataTrim") {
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
TEST_CASE("OrphansLeaveBeforeCheckpoints") {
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
TEST_CASE("LoraRestoreUsesEveryImageBoundary") {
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
TEST_CASE("WarmDiskReadsOnlyDiskCheckpoints") {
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

TEST_CASE("BackingPressureKeepsSharedPrefix") {
  BackingPressureKeepsSharedPrefix();
}

TEST_CASE("BackingPressureKeepsSharedPrefixCapacityCheck") {
  BackingPressureKeepsSharedPrefix(true);
}

}  // namespace
