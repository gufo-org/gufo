#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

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
TEST_CASE("SharedStateReclaimWaitsForDiskWrites") {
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

// A capture larger than the RAM budget, or any capture with the RAM cache
// off, goes to disk only. Without persistence it is refused before any
// staging, and its event says so with the bytes it needed and the budget.
// With persistence, a refusal past staging names no specific site.
TEST_CASE("DiskOnlyCaptureRefusalsNameTheirSite") {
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
TEST_CASE("RamRefusalNamesRamOrDiskStep") {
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
                           "backing_lent_bytes=2048 "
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
TEST_CASE("DiskCaptureQueueRefusalIsLogged") {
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
TEST_CASE("OverBudgetCaptureReclaimsForItsMetadata") {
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
TEST_CASE("InPlaceWriteWaits") {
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
    // it then, since reassigning the slot waits for the read in flight. A
    // write that finishes before the acquire retires its rows still publishes.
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
              // The third turn's write is worth the whole cap, even where an
              // earlier turn's released write published and it saves only the
              // last tokens.
              if (turn == 2)
                runner->adapter->cost = cache::CostEstimate{20, 0, 1e12, 1e12};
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
    // The released write is reused if it published before its rows retired.
    const bool published =
        !LogLines(r.log, "event=published tokens=512").empty();
    assert(r.served && r.cached == (published ? 512 : 0) &&
           r.from_disk == published);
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
TEST_CASE("CaptureInheritsFromQueuedWrite") {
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
TEST_CASE("ReadOnlySelectionRestoresItsOwnPrefix") {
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
TEST_CASE("QueuedWriteKeepsNoOtherPartition") {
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
TEST_CASE("QueuedWriteServesOnlyItsSelection") {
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
TEST_CASE("ForeignWriteWaitsAsAnotherConversation") {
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
TEST_CASE("UnjoinedWriteStaysUntracked") {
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
TEST_CASE("InPlaceWriteWaitsForOtherConversations") {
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
TEST_CASE("RamBudgetBelowContextWarns") {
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
TEST_CASE("AutomaticRamLimitBoundsTheGrant") {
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
  // Lending-enabled outstanding state above the free floor does not bypass
  // the peer limit, for either a positive or a zero limit.
  {
    constexpr std::size_t kOutstanding = std::size_t{64} << 20;
    constexpr std::uint64_t kFloor = std::uint64_t{8} << 30;
    auto& ledger = mem::StateLedger::Process();
    const auto previous_grant = ledger.LenderGrantBytes();
    OutstandingStateScope outstanding(kOutstanding);
    gufo::mem::HostBudgetTesting host(kFloor + (std::uint64_t{2} << 30),
                                      kFloor);
    {
      auto runner = std::make_shared<CommitRunner>();
      std::size_t asked = 0, budget = 0;
      const auto log = CaptureCacheLog([&] {
        ComponentTextCache cache(runner, 1, kAutomatic, std::nullopt, true,
                                 kAutomatic, true, {}, [&] {
                                   ++asked;
                                   return kLimit;
                                 });
        budget = cache.ram_budget();
      });
      Expect(asked == 1 && budget != 0 && budget <= kLimit &&
                 runner->committed == budget,
             "borrowed state still stays within the peer limit");
      const auto limited = LogLines(log, "event=ram_cache_limited");
      Expect(limited.size() == 1 &&
                 limited[0].find(" limit_bytes=" + std::to_string(kLimit)) !=
                     std::string::npos,
             "the peer limit is logged with borrowable state");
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
             "a zero peer limit still refuses naming the peer: " + message);
    }
    Expect(ledger.LenderGrantBytes() == previous_grant,
           "peer-limit refusals leave no lender grant");
  }
}
// Continuing a live frontier that already holds over half of the shared state
// cap reserves only the incremental growth, pins that slot against reclaim and
// cold assignment until Acquire takes it, releases the pin if cancelled before
// Acquire, and reclaims the frontier when reuse is disabled (#1673). A
// read-only request keeps the frontier when anything else can be reclaimed.
TEST_CASE("SharedStateReserveCreditsContinuedFrontier") {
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
// Without a cap, idle sessions keep what they mapped for longer, older
// conversations. When the state pool is short and cannot get pages, an idle
// tick returns what lies past each live frontier, and only that. While the
// cache's pages are lent, it returns what lies past the rows sessions map
// ahead (#2351).
TEST_CASE("IdleReturnsSessionTailsWhilePagesAreShort") {
  constexpr std::size_t kPage = mem::kPageBytes;
  static constexpr mem::RegionShape kShape{.row_bytes = kPage / 1000,
                                           .rows = 40000};
  class TailRunner final : public Runner {
  public:
    bool starved{};
    std::size_t lent{};
    mutable std::map<const cache::Slot*, std::shared_ptr<mem::StateAccount>>
        accounts;
    TextRunnerDescriptor Descriptor() const override {
      auto descriptor = Runner::Descriptor();
      descriptor.max_context = 40000;
      return descriptor;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->state_starved = [this] { return starved; };
      resources->lent_backing_bytes = [this] { return lent; };
      return resources;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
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
  {
    auto runner = std::make_shared<TailRunner>();
    ComponentTextCache cache(runner, 2, 0, std::nullopt, false, 0, false);
    assert(!cache.shared_state());
    const auto idle = [&] {
      return cache.RelieveHostPressure({.available = std::uint64_t{64} << 30});
    };
    std::vector<TextRunnerToken> conversation(5000);
    std::iota(conversation.begin(), conversation.end(), 100);
    std::shared_ptr<mem::StateAccount> live;
    {
      auto lease = cache.Acquire(conversation, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      live = state.account;
      runner->adapter->Append(state.slot, conversation, conversation);
      // Thirty pages from an older conversation; this one needs five.
      assert(live->OnMap(30 * kPage));
      // Not idle: a session at work keeps its pages.
      runner->starved = true;
      runner->lent = kPage;
      (void)idle();
      assert(live->mapped_bytes() == 30 * kPage);
      (void)lease->Commit(conversation, {}, conversation);
    }
    // Idle, the pool has pages or can get them, and none is the cache's:
    // nothing changes.
    runner->starved = false;
    runner->lent = 0;
    (void)idle();
    assert(live->mapped_bytes() == 30 * kPage);
    // Sessions hold pages of the cache: all but the rows mapped ahead go, so
    // the ticks after later turns have nothing to unmap.
    runner->lent = kPage;
    assert(LogLines(CaptureCacheLog([&] { (void)idle(); }),
                    "event=session_tails_released")
               .size() == 1);
    assert(live->mapped_bytes() == 14 * kPage);  // 5000 + 8192 rows.
    assert(LogLines(CaptureCacheLog([&] { (void)idle(); }),
                    "event=session_tails_released")
               .empty());
    assert(live->mapped_bytes() == 14 * kPage);
    // Short: the tail goes, reported by the event, not as host memory.
    runner->starved = true;
    const auto log = CaptureCacheLog([&] { assert(idle() == 0); });
    assert(live->mapped_bytes() == 5 * kPage);
    const auto lines = LogLines(log, "event=session_tails_released");
    assert(lines.size() == 1);
    assert(lines[0].find(" bytes=" + std::to_string(9 * kPage) +
                         " sessions=1 ") != std::string::npos);
    // Nothing left past the frontier: later ticks do and log nothing.
    assert(LogLines(CaptureCacheLog([&] { (void)idle(); }),
                    "event=session_tails_released")
               .empty());
    assert(live->mapped_bytes() == 5 * kPage);
    // The frontier is still live: the next turn continues it.
    auto next = conversation;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == conversation.size());
    assert(!lease->restored_snapshot_bytes());
    // A session without a live frontier may lend its rows to checkpoints:
    // its pages stay.
    lease->Invalidate();
    lease.reset();
    assert(live->OnMap(3 * kPage));
    (void)idle();
    assert(live->mapped_bytes() == 8 * kPage);
  }
  assert(ledger.ChargedBytes() == 0);
}
// Only selected handles that can change the arithmetic advance the cache tag.
TEST_CASE("AdaptedIdentityNamesFactorNumerics") {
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
TEST_CASE("SharedStateReserveCreditsAdaptedFrontier") {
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

TEST_CASE("OverBudgetAgentAdvancesItsDiskCheckpoint") {
  OverBudgetAgentAdvancesItsDiskCheckpoint(false);
  OverBudgetAgentAdvancesItsDiskCheckpoint(true);
}
