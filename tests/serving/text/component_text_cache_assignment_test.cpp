#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("ColdAcquireResetsOnce") {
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
TEST_CASE("ColdAssignmentKeepsOneDuplicateDeepFrontier") {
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
TEST_CASE("FailedRestoreResetsOnce") {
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
TEST_CASE("RestoreFromBusyBorrowedSource") {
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
TEST_CASE("SessionShedKeepsTheRestoringCheckpoint") {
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
// The state pool sheds checkpoints to get pages for its sessions. One whose
// payloads all sit in storage that cannot reach a session (pinned host memory,
// or pages the session that wrote them still maps) frees nothing: it stays and
// restores, and the shed reports that nothing could go (#2351).
TEST_CASE("SessionShedKeepsCheckpointsThatReturnNoPage") {
  struct ShedRunner final : Runner {
    mutable std::function<bool()> shed;
    // Payloads allocated while `pin` is set return no page while they are in
    // `pinned`; with `copy` unset they stay borrowed from their slot.
    mutable std::set<const void*> pinned;
    bool pin{}, copy{true};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->allocate = [this, allocate = resources->allocate](
                                const cache::PayloadRequest& request) {
        auto buffer = allocate(request);
        if (pin)
          pinned.insert(buffer.bytes.data());
        if (copy) {
          buffer.borrow = {};
          buffer.allocation = nullptr;
        }
        return buffer;
      };
      resources->set_shed = [this](std::function<bool()> callback) {
        shed = std::move(callback);
      };
      resources->returns_page = [this](const void* owner) {
        return !pinned.contains(owner);
      };
      return resources;
    }
  };
  auto runner = std::make_shared<ShedRunner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  const auto prompt = [](TextRunnerToken first) {
    std::vector<TextRunnerToken> tokens(40);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
  };
  const auto capture = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    assert(!lease->cache_hit());
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, tokens, tokens);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     {}));
    assert(lease->PublishSnapshot(tokens, lease->Capture(), false));
    return lease;
  };
  const auto restored = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    lease->Invalidate();
    return cached;
  };
  const auto kept = prompt(10), yielding = prompt(100);
  runner->pin = true;
  capture(kept)->Invalidate();
  runner->pin = false;
  capture(yielding)->Invalidate();
  assert(!runner->pinned.empty() && runner->shed);
  // The older checkpoint would go first; it returns nothing.
  assert(runner->shed());
  assert(restored(yielding) == 0);
  assert(restored(kept) == kept.size());
  for (int i = 0; i < 3; ++i)
    assert(!runner->shed());
  assert(restored(kept) == kept.size());
  // Once its session maps the pages no more, they do come back.
  runner->pinned.clear();
  assert(runner->shed());
  assert(restored(kept) == 0);
  assert(!runner->shed());
  // Rows still borrowed from their slot hold backing for a later copy, which
  // an eviction returns.
  runner->pin = true;
  runner->copy = false;
  auto writer = capture(prompt(200));
  assert(runner->shed());
  assert(!runner->shed());
  writer->Invalidate();
}
// A provider that shares row storage instead of copying it: a checkpoint's
// rows take no pool backing and no borrow, stay valid when their slot moves
// on, and a restore takes them in place without a load.
TEST_CASE("SharedRowsNeedNoBackingAndRestoreInPlace") {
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
TEST_CASE("UnsupportedInPassBoundaryIsNotAnError") {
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

TEST_CASE("ColdAssignmentPrefersPreservedSlot") {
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
TEST_CASE("ImageAfterCachedTextPrefixCaptures") {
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
TEST_CASE("CancelledPrefillKeepsCompletedSteps") {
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
TEST_CASE("ShortSharedSystemPromptIsLearned") {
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
TEST_CASE("SharedPeerReusesTheCurrentStableCapture") {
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
TEST_CASE("PrefillLookaheadReachesTheNextFrontier") {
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
TEST_CASE("PrefillStepsSeeTheWholePromptEnd") {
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
TEST_CASE("BackingPreparationFollowsCaptures") {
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

TEST_CASE("DiskRestorePreparesCaptureBacking") {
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

TEST_CASE("PartialFrontierDoesNotServeAnEqualPrompt") {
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
TEST_CASE("RefusedFrontierServesFromShallowerBoundary") {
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
TEST_CASE("CompletedCancelledPromptGetsARetrySnapshot") {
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

TEST_CASE("ColdAssignmentKeepsLiveFrontiers") {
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
TEST_CASE("ColdSideRequestsKeepPreservedDeepFrontier") {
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

TEST_CASE("ColdAssignmentAvoidsDrainingCancelledSlot") {
  ColdAssignmentAvoidsDrainingCancelledSlot();
}

TEST_CASE("ColdAssignmentAvoidsDrainingCancelledSlotDeep") {
  ColdAssignmentAvoidsDrainingCancelledSlot(true);
}

}  // namespace
