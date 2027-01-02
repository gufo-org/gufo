#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("ReuseAndBranches") {
  auto runner = std::make_shared<Runner>();
  // Set before the first commit: its idle frontier worker reads on_bind.
  // Inject at the foreground bind only.
  std::atomic<bool> fail_transfer{false};
  runner->on_bind = [&, foreground = std::this_thread::get_id()] {
    if (fail_transfer && std::this_thread::get_id() == foreground)
      runner->adapter->FailNextTransfer();
  };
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
  fail_transfer = true;
  auto failed_restore = pool.Acquire(prompt);
  fail_transfer = false;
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

TEST_CASE("PromptReuseCanBeDisabledPerRequest") {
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
TEST_CASE("StableChatPrefixSurvivesInterruptedFraming") {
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
TEST_CASE("WarmTurnsAdvanceTheStableCheckpoint") {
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
TEST_CASE("GeneratedFrontierKeepsTheCurrentRetryUnderPressure") {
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
TEST_CASE("OptionalFrontiersLeaveTheNextPromptACompleteCapture") {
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
TEST_CASE("PromptCaptureReclaimsUnusedGeneratedStateFirst") {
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
TEST_CASE("IdleFrontierCaptureReturnsBeforeCopyAndAdmissionWaits") {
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
// The tick right after a request finds its frontier capture still running. It
// waits for the capture and then returns the session's tail: requests that
// follow each other closely may leave no later tick to do it (#2351).
TEST_CASE("IdleTrimWaitsForTheFrontierCapture") {
  constexpr std::size_t kPage = mem::kPageBytes;
  struct TailRunner final : Runner {
    std::shared_ptr<mem::StateAccount> account =
        std::make_shared<mem::StateAccount>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->lent_backing_bytes = [] { return std::size_t{1}; };
      return resources;
    }
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      auto state = Runner::BindComponentState(adapter, slot);
      dynamic_cast<State&>(*state).account = account;
      return state;
    }
  };
  auto runner = std::make_shared<TailRunner>();
  auto& account = *runner->account;
  // One page per row.
  account.AddRegion({.row_bytes = kPage, .rows = 1 << 14}, 1,
                    [&account](std::size_t rows) {
                      if (account.mapped_bytes() > rows * kPage)
                        account.OnUnmap(account.mapped_bytes() - rows * kPage);
                    });
  {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const std::vector<TextRunnerToken> prompt{1, 2, 3};
    const std::vector<TextRunnerToken> frontier{1, 2, 3, 4};
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    (void)runner->Prefill(dynamic_cast<TextRunnerState&>(lease->state()),
                          prompt, 0, prompt.size());
    runner->Advance(dynamic_cast<TextRunnerState&>(lease->state()), 4);
    assert(account.OnMap(10000 * kPage));
    std::binary_semaphore entered(0), finish(0);
    std::atomic<unsigned> binds{};
    runner->on_bind = [&] {
      if (binds.fetch_add(1) == 0) {
        entered.release();
        finish.acquire();
      }
    };
    (void)lease->Commit({}, {}, frontier);
    entered.acquire();
    auto idle = std::async(std::launch::async, [&] {
      return cache.RelieveHostPressure({.available = std::uint64_t{64} << 30});
    });
    const auto waiting = idle.wait_for(std::chrono::milliseconds(20));
    const auto mapped = account.mapped_bytes();
    finish.release();
    assert(waiting == std::future_status::timeout);
    assert(mapped == 10000 * kPage);
    assert(idle.get() == 0);
    assert(account.mapped_bytes() == (frontier.size() + 8192) * kPage);
    account.OnUnmap(account.mapped_bytes());
  }
}
TEST_CASE("IdleFrontierSetupRefusalKeepsTheCompletedLiveExecution") {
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
TEST_CASE("FullLedgerLeavesTheFrontierUnindexed") {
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
TEST_CASE("FullLedgerReclaimsForTheLiveFrontier") {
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
TEST_CASE("FullLedgerRefusesTheDiskWriteNotTheReply") {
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
TEST_CASE("GeneratedFrontierSurvivesReassignmentAndRestart") {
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
TEST_CASE("FullChatCheckpointRestoresWithoutSuffixPrefill") {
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
TEST_CASE("GeneratedFrontierForksBeforeMutation") {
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
TEST_CASE("InterruptedPrefillRetainsOnlyItsEntryFrontier") {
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
// A decode pass cancelled part way leaves a state no one can continue. The
// prompt's checkpoint was captured before that pass and must outlive it. When
// the prompt ends on the alignment, the complete prompt is its only
// checkpoint, still unpublished when the pass starts (#2395).
TEST_CASE("CancelledDecodePassKeepsThePromptCheckpoint") {
  class CancelledDecode final : public Runner {
  public:
    void Advance(TextRunnerState& state, TextRunnerToken token) const override {
      Runner::Advance(state, token);
      if (std::exchange(armed, false))
        throw std::runtime_error("generation cancelled");
    }
    mutable bool armed{};
  };
  for (const std::size_t length : {8U, 9U, 10U, 11U}) {
    CAPTURE(length);
    auto runner = std::make_shared<CancelledDecode>();
    runner->alignment = 4;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(length);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt);
    Finish(request);
    (void)request.SelectNext();
    runner->armed = true;
    CHECK_THROWS_WITH_AS(request.Advance(), "generation cancelled",
                         std::runtime_error);
    CHECK(request.Cancel().snapshot_bytes > 0);

    prompt.insert(prompt.end(), {500, 501, 502});
    auto resumed = pool.Acquire(prompt);
    CHECK(resumed.cached_prompt_tokens() == 8);
    Finish(resumed);
    const auto token = Generate(resumed);
    resumed.Invalidate();
    auto cold = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
    Finish(cold);
    CHECK(Generate(cold) == token);
    cold.Invalidate();
  }
}
// A runner whose later pass is cancelled returns the passes before it, as
// their separate steps would have (Qwen27). A step that then stops at an
// in-pass prompt target keeps that capture, as a step ending there does.
TEST_CASE("InPassPromptTargetSurvivesACancelledLaterPass") {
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
TEST_CASE("EditBoundariesSurviveActualBackingPressure") {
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
TEST_CASE("ReusedConversationOutlivesOneUseRequests") {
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
TEST_CASE("ShortPromptsDoNotDisplaceAConversation") {
  // Backing holds three private states and one session serves everything, so
  // a conversation's next turn needs its checkpoint. Enough unrelated short
  // prompts evict it, unless prompts of their length keep no checkpoint.
  for (const std::size_t min_tokens : {0U, 16U}) {
    auto runner = std::make_shared<Runner>();
    runner->private_blocks = 3;
    TextRunnerPool pool(
        runner, 1, {},
        {.capacity_bytes = 1 << 22, .min_prompt_tokens = min_tokens});
    const auto turn = [&](const std::vector<TextRunnerToken>& prompt) {
      auto request = pool.Acquire(prompt);
      const auto cached = request.cached_prompt_tokens();
      Finish(request);
      (void)Generate(request);
      (void)request.Commit();
      return cached;
    };
    std::vector<TextRunnerToken> conversation(16, 7);
    assert(turn(conversation) == 0);
    for (TextRunnerToken other = 100; other < 106; ++other)
      assert(turn(std::vector<TextRunnerToken>(12, other)) == 0);
    conversation.resize(20, 8);
    const auto cached = turn(conversation);
    assert(cached == (min_tokens ? 16 : 0));
  }
}
TEST_CASE("PromptsBelowTheMinimumKeepOnlyTheirLiveState") {
  // The stable boundary at 35 plans a checkpoint. A prompt below the minimum
  // skips it, in RAM and on disk, and prefills in one pass; its session still
  // continues it. A prompt of exactly the minimum keeps its checkpoints.
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto branch = prompt;
  branch.back() = 999;
  for (const bool below : {true, false}) {
    const TemporaryDirectory temp("gufo-component-min-prompt-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20,
                                          .min_checkpoint_step_tokens = 1};
    {
      auto runner = std::make_shared<Runner>();
      TextRunnerPool pool(runner, 1, disk,
                          {.capacity_bytes = 1 << 22,
                           .min_prompt_tokens = prompt.size() + below});
      auto request = pool.Acquire(prompt, {}, {}, {}, true, 35);
      assert(request.keeps_checkpoints() == !below);
      Finish(request);
      assert(runner->pass_ends == (below ? std::vector<std::size_t>{40}
                                         : std::vector<std::size_t>{35, 40}));
      auto next = prompt;
      next.push_back(Generate(request));
      const auto commit = request.Commit();
      assert(!below ||
             (commit.snapshot_bytes == 0 && commit.disk_queued_bytes == 0));
      assert(pool.CachedPrefixTokens(branch, nullptr) == (below ? 0 : 35));
      next.push_back(5);
      auto continued = pool.Acquire(next);
      assert(continued.cached_prompt_tokens() == prompt.size() + 1);
      assert(continued.cache_restore_bytes() == 0);
      continued.Invalidate();
    }
    assert(below == (ManagedBytes(temp.path()) == 0));
  }
}

}  // namespace
