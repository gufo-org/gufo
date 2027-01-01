#include "src/runtime/hip/transfer_pool.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <latch>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/page_pin.hpp"
#include "src/platform/os/pages.hpp"
#include "src/runtime/cache/streaming.hpp"
#include "src/runtime/hip/committed_backing.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/hip/copy_engine.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"

namespace {
std::map<void*, std::size_t> registered;
std::size_t hip_host_allocations{};
// The device address of the next registration; its own address when null.
void* next_device_address{};
bool fail_device_address{};
std::atomic<std::size_t> registered_bytes{};
std::atomic<unsigned> native_creations{}, live_streams{}, live_events{};
std::atomic<unsigned> system_release_events{}, stream_synchronizations{};
std::atomic<unsigned> event_waits{}, event_records{};
int fail_native_creation{-1};
bool fail_event_record{};
std::atomic<bool> fail_copy_after_submission{}, fail_event_wait{};
std::atomic<bool> fail_stream_wait{}, fail_event_query{}, fail_stream_query{};

// HIP calls enqueue bounded work here. Waiting for an event advances only its
// recorded prefix, so a whole-stream drain cannot masquerade as a lease fence.
struct NativeGate {
  std::latch entered{1}, release{1};
};
struct NativeWork {
  std::size_t sequence;
  std::function<void()> run;
};
struct NativeStream {
  std::mutex mutex;
  std::condition_variable changed;
  std::deque<NativeWork> work;
  std::size_t submitted{}, completed{};
  bool running{};
};
struct NativeEvent {
  NativeStream* stream{};
  std::size_t sequence{};
};
// Configured only by the submitting thread before its next copy.
thread_local NativeGate* next_copy_gate{};

void RunThrough(NativeStream& stream, std::size_t sequence) {
  std::unique_lock lock(stream.mutex);
  while (stream.completed < sequence) {
    if (stream.running) {
      stream.changed.wait(lock, [&] {
        return !stream.running || stream.completed >= sequence;
      });
      continue;
    }
    assert(!stream.work.empty());
    auto work = std::move(stream.work.front());
    stream.work.pop_front();
    stream.running = true;
    lock.unlock();
    work.run();
    lock.lock();
    stream.completed = work.sequence;
    stream.running = false;
    stream.changed.notify_all();
  }
}
constexpr std::size_t kMetadataBytes = 16384;
constexpr std::size_t kBudgetBytes = 1 << 20;

class Adapter final : public gufo::cache::testing::FakeAdapter {
public:
  std::vector<gufo::cache::BackingClass> BackingPlan(
      std::size_t) const override {
    return {
        {.block_bytes = 4096, .blocks = 4, .metadata_bytes = kMetadataBytes}};
  }
};

void TransferConstructionFailures() {
  using gufo::hip::TransferPool;
  assert(!live_streams && !live_events);
  // Fail each stream/event creation, including failures after complete pairs
  // and after a stream whose matching event could not be created.
  for (int failure = 0; failure < 10; ++failure) {
    native_creations = 0;
    fail_native_creation = failure;
    bool refused = false;
    try {
      TransferPool pool(5);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    assert(refused && native_creations == unsigned(failure + 1));
    assert(!live_streams && !live_events);
  }
  fail_native_creation = -1;
}

void TransferPreservationOwnership() {
  using namespace gufo;
  // A small synthetic pool exercises ownership, not a proposed production
  // minimum. Four session preservation leases remain held throughout three
  // concurrent transfers, as they do during serving capture/restore work.
  native_creations = 0;
  auto pool = std::make_unique<hip::TransferPool>(7);
  assert(native_creations == 14 && live_streams == 7 && live_events == 7);
  std::array<std::unique_ptr<hip::TransferStream>, 4> preservation;
  for (auto& stream : preservation) {
    stream = pool->TryAcquire();
    assert(stream);
  }
  std::barrier acquired(4), streams_released(4);
  std::latch release_streams(1), release_completions(1);
  std::array<std::thread, 3> workers;
  for (auto& worker : workers) {
    worker = std::thread([&] {
      auto stream = pool->TryAcquire();
      assert(stream);
      std::array<std::byte, 16> source{}, destination{};
      source.front() = std::byte{42};
      auto completion =
          stream->Copy(destination.data(), source.data(), source.size(),
                       hip::CopyDirection::kDeviceToHost, 4);
      acquired.arrive_and_wait();
      release_streams.wait();
      assert(completion.Wait() == cache::TransferResult::kSucceeded);
      assert(destination == source);
      stream.reset();
      streams_released.arrive_and_wait();
      release_completions.wait();
    });
  }
  acquired.arrive_and_wait();
  assert(!pool->TryAcquire());
  release_streams.count_down();
  streams_released.arrive_and_wait();
  // Synchronizing and releasing the stream do not release a pair while its
  // completion still owns it. No hidden native creation may cover exhaustion.
  assert(!pool->TryAcquire() && native_creations == 14);
  release_completions.count_down();
  for (auto& worker : workers)
    worker.join();
  {
    std::array<std::unique_ptr<hip::TransferStream>, 3> reused;
    for (auto& stream : reused) {
      stream = pool->TryAcquire();
      assert(stream);
    }
    assert(!pool->TryAcquire() && native_creations == 14);
  }
  pool.reset();
  assert(live_streams == 7 && live_events == 7);
  for (auto& stream : preservation)
    stream.reset();
  assert(!live_streams && !live_events && native_creations == 14);
}

void TransferQuarantine() {
  using namespace gufo;
  native_creations = 0;
  hip::TransferPool pool(5);
  std::array<std::unique_ptr<hip::TransferStream>, 4> preservation;
  for (auto& stream : preservation)
    stream = pool.TryAcquire();
  auto transfer = pool.TryAcquire();
  assert(transfer && !pool.TryAcquire());
  fail_event_record = true;
  bool failed = false;
  try {
    (void)transfer->Complete();
  } catch (const std::runtime_error&) {
    failed = true;
  }
  fail_event_record = false;
  assert(failed);
  transfer.reset();
  // A failed pair cannot be reused or silently replaced by a native allocation.
  assert(!pool.TryAcquire() && native_creations == 10);
  preservation.front().reset();
  transfer = pool.TryAcquire();
  assert(transfer);
  auto completion = transfer->Complete();
  assert(completion.Wait() == cache::TransferResult::kSucceeded);
  assert(native_creations == 10);
}

void TransferCompletionOwnership() {
  using namespace gufo;
  native_creations = 0;
  std::optional<cache::Completion> completion;
  {
    hip::TransferPool pool(1);
    auto transfer = pool.TryAcquire();
    assert(transfer);
    completion.emplace(transfer->Complete());
  }
  // Even without the facade or stream, the completion owns the native pair.
  // No copies are queued in this case; queued-work tests below cover draining.
  assert(live_streams == 1 && live_events == 1 && native_creations == 2);
  assert(completion->Wait() == cache::TransferResult::kSucceeded);
  assert(live_streams == 1 && live_events == 1);
  completion.reset();
  assert(!live_streams && !live_events && native_creations == 2);
}

void SharedTransferConstructionAndCounts() {
  using namespace gufo;
  for (int failure = 0; failure < 7; ++failure) {
    native_creations = 0;
    fail_native_creation = failure;
    bool refused = false;
    try {
      hip::TransferPool pool(5, 2);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    assert(refused && native_creations == unsigned(failure + 1));
    assert(!live_streams && !live_events);
  }
  fail_native_creation = -1;
  struct Case {
    std::size_t sessions, streams, leases;
  };
  for (const auto c :
       {Case{1, 2, 19}, Case{2, 3, 37}, Case{4, 5, 73}, Case{8, 9, 145}}) {
    const auto plan = hip::PlanComponentTransfers(c.sessions);
    assert(plan.native_streams == c.streams && plan.leases == c.leases);
    native_creations = system_release_events = 0;
    {
      hip::TransferPool pool(plan.leases, plan.native_streams);
      assert(live_streams == c.streams && live_events == c.leases);
      assert(system_release_events == c.leases);
      std::vector<std::unique_ptr<hip::TransferStream>> held;
      for (std::size_t i = 0; i < plan.leases; ++i) {
        held.push_back(pool.TryAcquire());
        assert(held.back());
      }
      assert(!pool.TryAcquire());
      assert(native_creations == c.streams + c.leases);
    }
    assert(!live_streams && !live_events);
  }
  for (const auto sessions :
       {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
    bool refused = false;
    try {
      (void)hip::PlanComponentTransfers(sessions);
    } catch (const std::exception&) {
      refused = true;
    }
    assert(refused);
  }
}

// Without a shed (the RAM cache is off) the backing only stages disk captures:
// host pressure must not take it. A cache that retains checkpoints gives it up.
void StagingBackingStaysUnderPressure() {
  using namespace gufo;
  cache::ResourceLedger ledger(
      {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
  hip::ComponentCacheHooks hooks;
  hooks.transfer_streams = 1;
  hooks.host_ceiling = [] { return kBudgetBytes; };
  auto resources = hip::CreateHipComponentCacheResources(
      std::make_unique<Adapter>(), ledger, std::move(hooks));
  resources->commit_backing(kBudgetBytes);
  const auto committed = resources->committed_backing_bytes();
  assert(committed);
  assert(resources->release_host(committed) == 0);
  assert(resources->surrendered_backing_bytes() == 0);
  resources->set_shed([] { return false; });
  assert(resources->release_host(committed) == committed);
}

// Copies queue until the test finishes them, as a copy engine would.
class FakeEngine final : public gufo::hip::CopyEngine {
public:
  Fence CreateFence() override {
    const std::lock_guard lock(mutex_);
    ++live_fences;
    pending_[next_];
    return next_++;
  }
  void DestroyFence(Fence fence) noexcept override {
    const std::lock_guard lock(mutex_);
    assert(pending_.at(fence).empty());
    pending_.erase(fence);
    --live_fences;
  }
  bool Copy(void* destination, const void* source, std::size_t bytes,
            Fence fence) noexcept override {
    const std::lock_guard lock(mutex_);
    if (refuse)
      return false;
    pending_.at(fence).push_back(
        [=] { std::memcpy(destination, source, bytes); });
    ++copies;
    return true;
  }
  bool Done(Fence fence) const noexcept override {
    const std::lock_guard lock(mutex_);
    return pending_.at(fence).empty();
  }
  // The engine finishes on its own: a wait runs whatever is queued.
  void Wait(Fence fence) noexcept override {
    ++waits;
    Finish(fence);
  }
  void Finish(Fence fence) {
    std::vector<std::function<void()>> work;
    {
      const std::lock_guard lock(mutex_);
      work.swap(pending_.at(fence));
    }
    for (const auto& copy : work)
      copy();
  }
  void FinishAll() {
    std::vector<Fence> fences;
    {
      const std::lock_guard lock(mutex_);
      for (const auto& [fence, work] : pending_)
        fences.push_back(fence);
    }
    for (const auto fence : fences)
      Finish(fence);
  }
  bool refuse{};
  unsigned live_fences{}, copies{}, waits{};

private:
  mutable std::mutex mutex_;
  std::map<Fence, std::vector<std::function<void()>>> pending_;
  Fence next_{1};
};
FakeEngine* device_engine{};

void SurrenderedPinnedSegmentRecommitsAtCapacity() {
  using namespace gufo;
  cache::ResourceLedger ledger(
      {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
  hip::ComponentCacheHooks hooks;
  hooks.transfer_streams = 1;
  hooks.host_ceiling = [] { return kBudgetBytes; };
  hooks.warn = [](std::string_view) {};
  hooks.info = [](std::string_view) {};
  auto resources = hip::CreateHipComponentCacheResources(
      std::make_unique<Adapter>(), ledger, std::move(hooks));
  resources->commit_backing(kBudgetBytes);
  // As a cache that retains checkpoints does.
  resources->set_shed([] { return false; });
  const std::size_t capacity = resources->backing_capacity_bytes();
  assert(capacity == 16384);
  const cache::PayloadRequest req{cache::testing::kRecurrent,
                                  cache::ResourceCategory::kPrivateState, 0, 0,
                                  32};
  {
    std::vector<cache::ComponentCaptureBuffer> held;
    for (std::size_t i = 0; i < 4; ++i)
      held.push_back(resources->allocate(req));
    assert(resources->committed_backing_bytes() == capacity);
  }
  const std::size_t released = resources->release_host(capacity);
  assert(released == capacity);
  assert(resources->surrendered_backing_bytes() == capacity);
  assert(resources->committed_backing_bytes() == capacity);
  assert(resources->can_capture(std::span(&req, 1)));
  resources->prepare_capture(4096);
  resources->await_capture();
  assert(resources->surrendered_backing_bytes() < capacity);
  {
    auto buf = resources->allocate(req);
    assert(!buf.bytes.empty());
  }
  assert(resources->surrendered_backing_bytes() == 0);
  resources.reset();
  assert(registered.empty() && registered_bytes == 0);
}

void SurrenderedRecommitHeadroomAndGrowCap() {
  using namespace gufo;
  // 1) can_capture_headroom must exclude surrendered backing even when
  // can_capture includes it.
  {
    cache::ResourceLedger ledger(
        {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
    hip::ComponentCacheHooks hooks;
    hooks.transfer_streams = 1;
    hooks.host_ceiling = [] { return kBudgetBytes; };
    hooks.warn = [](std::string_view) {};
    hooks.info = [](std::string_view) {};
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(), ledger, std::move(hooks));
    resources->commit_backing(kBudgetBytes);
    // As a cache that retains checkpoints does.
    resources->set_shed([] { return false; });
    const std::size_t capacity = resources->backing_capacity_bytes();
    const cache::PayloadRequest req{cache::testing::kRecurrent,
                                    cache::ResourceCategory::kPrivateState, 0,
                                    0, 32};
    assert(resources->release_host(capacity) == capacity);
    assert(resources->surrendered_backing_bytes() == capacity);
    assert(resources->can_capture(std::span(&req, 1)));
    assert(resources->can_capture_headroom &&
           !resources->can_capture_headroom(std::span(&req, 1)));
    // Once recommitted, can_capture_headroom accepts it again.
    {
      auto block = resources->allocate(req);
      assert(!block.bytes.empty());
      assert(resources->can_capture_headroom(std::span(&req, 1)));
    }
    resources.reset();
    assert(registered.empty() && registered_bytes == 0);
  }
  // 2) Direct CommittedBackingPool::admit_segment vs admit_recommit_segment:
  // segment 0 commits via admit_segment, surrenders, recommits via
  // admit_recommit_segment, and growing segment 1 still routes through
  // admit_segment (never bypassing payload_capacity via surrendered bytes).
  {
    constexpr std::size_t kBlock = 4096;
    constexpr std::size_t kCap = 2 * kBlock;
    constexpr std::size_t kMeta = 16384;
    cache::ResourceLedger ledger({kCap + kMeta, kCap + kMeta, 0, kCap + kMeta});
    std::size_t grow_admits = 0, recommit_admits = 0;
    hip::BackingPoolConfig cfg{};
    cfg.ram_bytes = kCap + kMeta;
    cfg.block_bytes = kBlock;
    cfg.metadata_headroom_bytes = kMeta;
    cfg.segment_bytes = kBlock;
    cfg.admit_segment = [&](std::size_t) {
      ++grow_admits;
      return grow_admits == 1;
    };
    cfg.admit_recommit_segment = [&](std::size_t) {
      ++recommit_admits;
      return true;
    };
    hip::CommittedBackingPool pool(ledger, std::move(cfg));
    {
      auto first = pool.TryAcquire(cache::ResourceCategory::kPrivateState, 32);
      assert(first && grow_admits == 1 && recommit_admits == 0);
    }
    assert(pool.Surrender(kBlock) == kBlock);
    assert(pool.SurrenderedBytes() == kBlock);
    // Re-acquiring fits in surrendered segment 0 via admit_recommit_segment.
    auto recommitted =
        pool.TryAcquire(cache::ResourceCategory::kPrivateState, 32);
    assert(recommitted && grow_admits == 1 && recommit_admits == 1);
    assert(pool.SurrenderedBytes() == 0);
    // A second concurrent block requires new segment 1 via admit_segment, which
    // refuses cleanly.
    assert(!pool.TryAcquire(cache::ResourceCategory::kPrivateState, 32));
    assert(grow_admits == 2 && recommit_admits == 1);
  }
  // 3) Partial tail segment smaller than min_blocks is skipped during Recommit.
  {
    constexpr std::size_t kBlock = 4096;
    constexpr std::size_t kSeg = 2 * kBlock;
    constexpr std::size_t kCap = 3 * kBlock;  // seg 0 = 2 blocks, seg 1 = 1
    constexpr std::size_t kMeta = 16384;
    cache::ResourceLedger ledger({kCap + kMeta, kCap + kMeta, 0, kCap + kMeta});
    hip::BackingPoolConfig cfg{};
    cfg.ram_bytes = kCap + kMeta;
    cfg.block_bytes = kBlock;
    cfg.metadata_headroom_bytes = kMeta;
    cfg.segment_bytes = kSeg;
    hip::CommittedBackingPool pool(ledger, std::move(cfg));
    {
      auto a = pool.TryAcquire(cache::ResourceCategory::kPrivateState, kSeg);
      auto b = pool.TryAcquire(cache::ResourceCategory::kPrivateState, kBlock);
      assert(a && b);
      // Surrender only the 1-block tail segment while seg 0 stays occupied.
      b.reset();
      assert(pool.Surrender(kBlock) == kBlock);
      assert(pool.SurrenderedBytes() == kBlock);
      // Requesting a 2-block allocation must not recommit the 1-block tail.
      assert(!pool.TryAcquire(cache::ResourceCategory::kPrivateState, kSeg));
      assert(pool.SurrenderedBytes() == kBlock);
    }
    // Releasing seg 0 and surrendering it lets a 2-block allocation skip tail
    // seg 1 and recommit full seg 0 directly.
    assert(pool.Surrender(kSeg) == kSeg);
    assert(pool.SurrenderedBytes() == kCap);
    auto big = pool.TryAcquire(cache::ResourceCategory::kPrivateState, kSeg);
    assert(big);
    assert(pool.SurrenderedBytes() == kBlock);
  }
  assert(registered.empty() && registered_bytes == 0);
}

// Engine leases complete when their engine copies do, with no event on the
// native stream, so nothing waits behind work queued there. Native work in the
// same lease is covered too. Every lease drains its engine copies before its
// slot returns, and the pool's fences go with the pool.
void EngineTransfers() {
  using namespace gufo;
  FakeEngine engine;
  {
    hip::TransferPool pool(4, 1, -1, &engine);
    assert(pool.HasEngine() && engine.live_fences == 4);
    // Without asking, a lease copies on the stream.
    auto plain = pool.TryAcquire();
    assert(!plain->OnEngine());
    bool refused = false;
    try {
      (void)plain->EngineCopy(nullptr, nullptr, 0);
    } catch (const std::logic_error&) {
      refused = true;
    }
    assert(refused);
    plain.reset();

    std::array<std::byte, 8> source{std::byte{7}, std::byte{8}}, destination{};
    auto lease = pool.TryAcquire(true);
    assert(lease->OnEngine());
    const auto records = event_records.load();
    assert(lease->EngineCopy(destination.data(), source.data(), 8));
    auto completion = lease->Complete();
    assert(event_records == records);
    assert(!completion.Ready() && destination != source);
    engine.FinishAll();
    assert(completion.Ready() && destination == source);
    assert(completion.Wait() == cache::TransferResult::kSucceeded);
    lease.reset();

    // Engine and Native work in one lease: both must land.
    std::array<std::byte, 8> second{}, third{};
    lease = pool.TryAcquire(true);
    assert(lease->EngineCopy(second.data(), source.data(), 8));
    assert(hipMemcpyAsync(third.data(), source.data(), 8, hipMemcpyHostToDevice,
                          lease->Native()) == hipSuccess);
    completion = lease->Complete();
    assert(event_records == records + 1);
    engine.FinishAll();
    assert(completion.Wait() == cache::TransferResult::kSucceeded);
    assert(second == source && third == source);
    lease.reset();

    // Releasing a lease waits for its engine copies.
    std::array<std::byte, 8> fourth{};
    lease = pool.TryAcquire(true);
    assert(lease->EngineCopy(fourth.data(), source.data(), 8));
    const auto waits = engine.waits;
    lease.reset();
    assert(engine.waits > waits && fourth == source);

    // A refused copy fails the lease, not the native lane.
    engine.refuse = true;
    lease = pool.TryAcquire(true);
    assert(!lease->EngineCopy(fourth.data(), source.data(), 8));
    assert(lease->Synchronize() == cache::TransferResult::kFailed);
    engine.refuse = false;
    auto other = pool.TryAcquire(true);
    assert(other && other->Synchronize() == cache::TransferResult::kSucceeded);
    lease.reset();
    other.reset();

    // A bound execution stream's pending work lands before the engine copies.
    hipStream_t external{};
    assert(hipStreamCreateWithFlags(&external, hipStreamNonBlocking) ==
           hipSuccess);
    auto owner = std::shared_ptr<void>(external, [](void* stream) {
      assert(hipStreamSynchronize(stream) == hipSuccess);
      assert(hipStreamDestroy(stream) == hipSuccess);
    });
    std::array<std::byte, 8> fifth{};
    assert(hipMemcpyAsync(fifth.data(), source.data(), 8, hipMemcpyHostToDevice,
                          external) == hipSuccess);
    lease = pool.TryAcquire(true);
    lease->BindTo(external, owner);
    owner.reset();
    assert(fifth != source);
    assert(lease->EngineCopy(destination.data(), source.data(), 8));
    assert(fifth == source);
    completion = lease->Complete();
    engine.FinishAll();
    assert(completion.Wait() == cache::TransferResult::kSucceeded);
    lease.reset();
  }
  assert(engine.live_fences == 0);
  // A pool without an engine leases stream copies only.
  hip::TransferPool pool(2, 1);
  assert(!pool.HasEngine() && !pool.TryAcquire(true)->OnEngine());
}

// With a device copy engine, restores beside decode lease engine copies and
// the provider says restores may run there; others keep the copy kernel.
void ComponentRestoreEngine() {
  using namespace gufo;
  FakeEngine engine;
  for (auto* const present : {&engine, static_cast<FakeEngine*>(nullptr)}) {
    device_engine = present;
    cache::ResourceLedger ledger(
        {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
    hip::ComponentCacheHooks hooks;
    hooks.transfer_streams = 4;
    hooks.host_ceiling = [] { return kBudgetBytes; };
    hooks.warn = [](std::string_view) {};
    hooks.info = [](std::string_view) {};
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(), ledger, std::move(hooks));
    assert(resources->restore_beside_decode == (present != nullptr));
    const auto on_engine = [](const std::unique_ptr<cache::Stream>& stream) {
      return dynamic_cast<hip::TransferStream&>(*stream).OnEngine();
    };
    assert(!on_engine(resources->restore_stream()));
    {
      const cache::BesideDecodeScope scope;
      assert(on_engine(resources->restore_stream()) == (present != nullptr));
    }
    assert(!on_engine(resources->restore_stream()));
  }
  device_engine = nullptr;
  assert(engine.live_fences == 0);
}

void ComponentTransferFactoryCounts() {
  using namespace gufo;
  // Zero selects the existing generic provider configuration. Serving passes
  // its actual session count to the production plan before creating resources.
  for (const std::size_t sessions : {0, 1, 4, 8}) {
    cache::ResourceLedger ledger(
        {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
    hip::ComponentCacheHooks hooks;
    assert(hooks.transfer_streams == 64 && hooks.transfer_leases == 0);
    auto streams = hooks.transfer_streams;
    auto leases = hooks.transfer_streams;
    if (sessions) {
      const auto plan = hip::PlanComponentTransfers(sessions);
      streams = hooks.transfer_streams = plan.native_streams;
      leases = hooks.transfer_leases = plan.leases;
    }
    hooks.host_ceiling = [] { return kBudgetBytes; };
    hooks.warn = [](std::string_view) {};
    hooks.info = [](std::string_view) {};
    native_creations = system_release_events = 0;
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(), ledger, std::move(hooks));
    // Every native handle already exists at resource construction. No cache
    // payload has committed, and borrowing cannot create a later native cost.
    // Besides the shared pool: restores (2 streams, 16 leases) and disk
    // persistence (1 stream, 8 leases), both on shared native streams.
    constexpr std::size_t kClassStreams = 3, kClassLeases = 24;
    assert(live_streams == streams + kClassStreams &&
           live_events == leases + kClassLeases);
    assert(system_release_events == (sessions ? leases : 0) + kClassLeases);
    assert(resources->restore_stream && resources->background_stream);
    assert(registered.empty() && registered_bytes == 0);
    std::vector<std::unique_ptr<cache::Stream>> held;
    for (std::size_t i = 0; i < leases; ++i) {
      held.push_back(resources->stream());
      assert(held.back());
    }
    assert(!resources->stream());
    resources.reset();
    assert(live_streams == streams && live_events == leases);
    held.clear();
    assert(!live_streams && !live_events);
    assert(native_creations == streams + leases + kClassStreams + kClassLeases);
  }
}

bool ComponentDiagnosticCallbacks() {
  using namespace gufo;
  try {
    for (const bool with_info : {false, true})
      for (const bool with_warn : {false, true})
        for (const bool grow : {false, true}) {
          cache::ResourceLedger ledger(
              {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
          std::size_t ceiling = 0;
          std::vector<std::string> information, warnings;
          hip::ComponentCacheHooks hooks;
          hooks.transfer_streams = 1;
          hooks.host_ceiling = [&] { return ceiling; };
          if (with_info)
            hooks.info = [&](std::string_view message) {
              information.emplace_back(message);
            };
          if (with_warn)
            hooks.warn = [&](std::string_view message) {
              warnings.emplace_back(message);
            };
          auto resources = hip::CreateHipComponentCacheResources(
              std::make_unique<Adapter>(), ledger, std::move(hooks));
          resources->commit_backing(kBudgetBytes);
          assert(resources->committed_backing_bytes() == 0);
          // StartServing cleared the live limit; the load-time reason stays.
          assert(resources->backing_limit() == nullptr);
          assert(resources->backing_load_limit &&
                 std::string_view(resources->backing_load_limit()) ==
                     "host_reserve");
          const cache::PayloadRequest request{
              cache::testing::kRecurrent,
              cache::ResourceCategory::kPrivateState, 0, 0, 32};
          if (grow) {
            ceiling = kBudgetBytes;
            auto capture = resources->allocate(request);
            assert(capture.bytes.size() >= request.bytes);
            assert(resources->committed_backing_bytes() != 0);
          } else {
            bool refused = false;
            try {
              (void)resources->allocate(request);
            } catch (const cache::ResourceExhausted&) {
              refused = true;
            }
            assert(refused);
          }
          const auto logged = [&](std::string_view event) {
            return std::any_of(information.begin(), information.end(),
                               [&](const auto& line) {
                                 return line.find(event) != std::string::npos;
                               });
          };
          assert(logged("event=backing_prepared ") == with_info);
          assert(logged("event=backing_grown ") == (with_info && grow));
          // Without state pages, host pages are the normal case.
          assert(!logged("event=backing_host_pages "));
          assert(warnings.empty() == !with_warn);
        }
  } catch (const std::bad_function_call&) {
    // Report the pre-fix failure without an abort/core from the test process.
    return false;
  }
  assert(registered.empty() && registered_bytes == 0);
  return true;
}

// With RAM to spare, the cache still leaves the host reserve below the commit
// limit, at load and while serving, and grows once commit frees (#2500).
void ComponentCommitReserve() {
  using namespace gufo;
  const std::uint64_t reserve = mem::HostReserveBytes();
  struct Case {
    std::optional<std::uint64_t> available;
    bool grows;
  };
  // The plan is one segment of four 4096-byte blocks.
  constexpr std::uint64_t kSegment = 4 * 4096;
  for (const auto [available, grows] : {
           Case{std::nullopt, true},
           Case{reserve + kSegment, true},
           Case{reserve + kSegment - 1, false},
           Case{reserve - 1, false},
           Case{0, false},
       }) {
    cache::ResourceLedger ledger(
        {kBudgetBytes, kBudgetBytes, kBudgetBytes, kBudgetBytes});
    auto commit = available;
    std::vector<std::string> warnings;
    hip::ComponentCacheHooks hooks;
    hooks.transfer_streams = 1;
    hooks.host_ceiling = [] { return kBudgetBytes; };
    hooks.available_commit = [&] { return commit; };
    hooks.warn = [&](std::string_view message) {
      warnings.emplace_back(message);
    };
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(), ledger, std::move(hooks));
    resources->commit_backing(kBudgetBytes);
    assert((resources->committed_backing_bytes() != 0) == grows);
    assert(warnings.empty() == grows);
    const cache::PayloadRequest request{cache::testing::kRecurrent,
                                        cache::ResourceCategory::kPrivateState,
                                        0, 0, 32};
    if (!grows) {
      assert(std::string_view(resources->backing_load_limit()) ==
             "commit_reserve");
      assert(warnings.back().find("reason=commit_reserve") !=
             std::string::npos);
      commit = reserve + kSegment;
    }
    assert(resources->allocate(request).bytes.size() >= request.bytes);
    assert(resources->backing_limit() == nullptr);
  }
  assert(registered.empty() && registered_bytes == 0);
}

// HIP takes ordinary memory at the device address of registered pages for
// those pages, so the pool keeps the process out of that address while it is
// registered, and uses hipHostMalloc memory when it cannot (#2679).
void BackingDeviceAddress() {
  using namespace gufo;
  constexpr std::size_t kBlock = 64 << 10, kMetadata = 16 << 10;
  constexpr std::size_t kPool = 2 * kBlock + kMetadata;
  auto* const pages =
      static_cast<std::byte*>(platform::CommitZeroedPages(64 * kBlock));
  assert(pages);
  // Where the runtime reserves device addresses itself, nothing is held.
  const bool holds = !platform::HoldAddresses(pages, 64 * kBlock);
  const auto check = [&](void* device, bool registers) {
    cache::ResourceLedger ledger({kPool, kPool, 0, kPool});
    next_device_address = device;
    {
      hip::CommittedBackingPool pool(ledger, {kPool, kBlock, kMetadata});
      assert(pool.CommittedBytes() == 2 * kBlock);
      assert(registered.size() == (registers ? 1 : 0));
      assert(hip_host_allocations == (registers ? 0 : 1));
      auto block = pool.TryAcquire(cache::ResourceCategory::kPrivateState);
      assert(block);
      std::ranges::fill(block->Bytes(), std::byte{7});
      if (device)
        assert(platform::HoldAddresses(device, kBlock) == !holds);
    }
    next_device_address = nullptr;
    assert(registered.empty() && hip_host_allocations == 0);
  };
  check(nullptr, true);
  fail_device_address = true;
  check(nullptr, false);
  fail_device_address = false;

  // The process uses the address, then nothing does. The pool's own pages can
  // take the start of the freed range, so use its middle.
  void* const device = pages + 32 * kBlock;
  check(device, !holds);
  platform::ReleaseCommittedPages(pages, 64 * kBlock);
  for (int i = 0; i < 2; ++i)
    check(device, true);
}

void SharedTransferFences() {
  using namespace gufo;
  hip::TransferPool pool(3, 1);
  auto first = pool.TryAcquire();
  auto later = pool.TryAcquire();
  const std::array<std::byte, 4> a{std::byte{11}}, b{std::byte{22}};
  std::array<std::byte, 4> out_a{}, out_b{};
  assert(first->Native() == later->Native());
  auto done_a = first->Copy(out_a.data(), a.data(), a.size(),
                            hip::CopyDirection::kDeviceToHost, a.size());
  auto done_b = later->Copy(out_b.data(), b.data(), b.size(),
                            hip::CopyDirection::kDeviceToHost, b.size());
  assert(!done_a.Ready() && !done_b.Ready());
  const auto synchronizations = stream_synchronizations.load();
  assert(done_a.Wait() == cache::TransferResult::kSucceeded);
  // A whole native-stream synchronization would also write out_b here.
  assert(out_a == a && out_b != b && !done_b.Ready());
  assert(stream_synchronizations == synchronizations);
  first.reset();
  assert(out_b != b && !done_b.Ready());
  assert(done_b.Wait() == cache::TransferResult::kSucceeded && out_b == b);

  auto unsealed = pool.TryAcquire();
  out_a = {};
  assert(hipMemcpyAsync(out_a.data(), a.data(), a.size(), hipMemcpyDeviceToHost,
                        unsealed->Native()) == hipSuccess);
  assert(unsealed->Synchronize() == cache::TransferResult::kSucceeded);
  assert(out_a == a);
  // Manual synchronization may be followed by more Native submissions. The
  // same preallocated event must be re-recorded after the new work.
  out_a = {};
  assert(hipMemcpyAsync(out_a.data(), a.data(), a.size(), hipMemcpyDeviceToHost,
                        unsealed->Native()) == hipSuccess);
  auto final = unsealed->Complete();
  assert(!final.Ready());
  assert(final.Wait() == cache::TransferResult::kSucceeded && out_a == a);
  assert(stream_synchronizations == synchronizations);
}

void SharedCachedNativeCleanup() {
  using namespace gufo;
  hip::TransferPool pool(3, 1);
  const auto creations = native_creations.load();
  const auto synchronizations = stream_synchronizations.load();
  const std::array<std::byte, 4> source{std::byte{33}};
  std::array<std::byte, 4> first{}, later{};
  bool interrupted = false;
  try {
    auto transfer = pool.TryAcquire();
    const auto native = transfer->Native();
    assert(hipMemcpyAsync(first.data(), source.data(), source.size(),
                          hipMemcpyDeviceToHost, native) == hipSuccess);
    assert(transfer->Synchronize() == cache::TransferResult::kSucceeded);
    assert(first == source);
    // Native() need not be called again: an unsealed saved handle remains
    // usable after an explicit synchronization.
    assert(hipMemcpyAsync(later.data(), source.data(), source.size(),
                          hipMemcpyDeviceToHost, native) == hipSuccess);
    assert(transfer->Synchronize() == cache::TransferResult::kSucceeded);
    assert(later == source);
    later = {};
    assert(hipMemcpyAsync(later.data(), source.data(), source.size(),
                          hipMemcpyDeviceToHost, native) == hipSuccess);
    throw std::runtime_error("interrupt before Complete");
  } catch (const std::runtime_error&) {
    interrupted = true;
  }
  // Check before pool destruction: its whole-stream shutdown must not hide
  // missing cleanup of the transfer's last submissions.
  assert(interrupted && later == source);
  assert(stream_synchronizations == synchronizations);
  assert(native_creations == creations);
}

void SharedTransferServingBound() {
  using namespace gufo;
  const auto plan = hip::PlanComponentTransfers(4);
  native_creations = 0;
  auto pool =
      std::make_unique<hip::TransferPool>(plan.leases, plan.native_streams);
  std::array<std::unique_ptr<hip::TransferStream>, 4> preservation;
  for (auto& stream : preservation)
    stream = pool->TryAcquire();
  std::array<std::array<std::byte, 4>, 5> background_source{},
      background_copy{};
  std::array<std::unique_ptr<hip::TransferStream>, 5> background;
  std::array<std::optional<cache::Completion>, 5> background_done;
  NativeGate delayed;
  for (std::size_t i = 0; i < background.size(); ++i) {
    background_source[i][0] = std::byte(i + 1);
    background[i] = pool->TryAcquire();
    if (i == 0)
      next_copy_gate = &delayed;
    background_done[i].emplace(background[i]->Copy(
        background_copy[i].data(), background_source[i].data(), 4,
        hip::CopyDirection::kDeviceToHost, 4));
  }
  // Conservative production bound: four permanent leases, four foreground
  // batches of sixteen, plus four already submitted idle pieces and disk work.
  // Logical batch width deliberately exceeds the five physical streams.
  std::barrier admitted(5);
  std::latch start_waiting(1);
  std::array<std::thread, 4> callers;
  for (auto& caller : callers) {
    caller = std::thread([&] {
      std::array<std::array<std::byte, 4>, 16> source{}, destination{};
      std::array<std::unique_ptr<hip::TransferStream>, 16> streams;
      std::array<std::optional<cache::Completion>, 16> completions;
      for (std::size_t i = 0; i < streams.size(); ++i) {
        streams[i] = pool->TryAcquire();
        assert(streams[i]);
        source[i][0] = std::byte(i + 10);
        completions[i].emplace(
            streams[i]->Copy(destination[i].data(), source[i].data(), 4,
                             hip::CopyDirection::kDeviceToHost, 4));
      }
      admitted.arrive_and_wait();
      start_waiting.wait();
      for (std::size_t i = 0; i < completions.size(); ++i) {
        assert(completions[i]->Wait() == cache::TransferResult::kSucceeded);
        assert(source[i] == destination[i]);
      }
    });
  }
  admitted.arrive_and_wait();
  assert(!pool->TryAcquire());
  assert(native_creations == plan.native_streams + plan.leases);
  start_waiting.count_down();
  delayed.entered.wait();
  assert(background_copy[0] != background_source[0]);
  assert(live_streams == plan.native_streams && live_events == plan.leases);
  delayed.release.count_down();
  for (auto& caller : callers)
    caller.join();
  for (auto& completion : background_done)
    assert(completion->Wait() == cache::TransferResult::kSucceeded);
  assert(background_source == background_copy);
  for (auto& stream : preservation)
    stream.reset();
  for (auto& stream : background)
    stream.reset();
  pool.reset();
  assert(live_streams == plan.native_streams && live_events == plan.leases);
  for (auto& completion : background_done)
    completion.reset();
  assert(!live_streams && !live_events);
  assert(native_creations == plan.native_streams + plan.leases);
}

void SharedTransferCancellation() {
  using namespace gufo;
  auto pool = std::make_unique<hip::TransferPool>(2, 1);
  NativeGate delayed;
  std::latch submitted(1);
  std::atomic<bool> unwound{};
  std::array<std::byte, 4> source{std::byte{42}}, destination{};
  std::jthread caller([&](std::stop_token stop) {
    {
      auto stream = pool->TryAcquire();
      next_copy_gate = &delayed;
      auto completion = stream->Copy(destination.data(), source.data(), 4,
                                     hip::CopyDirection::kDeviceToHost, 4);
      submitted.count_down();
      std::mutex mutex;
      std::condition_variable_any wake;
      std::unique_lock lock(mutex);
      wake.wait(lock, stop, [] { return false; });
      // Cancellation unwinds the owner; it cannot release submitted operands
      // or make the physical stream disappear before its completion settles.
    }
    unwound = true;
  });
  submitted.wait();
  caller.request_stop();
  delayed.entered.wait();
  pool.reset();
  assert(!unwound && live_streams == 1 && live_events == 2);
  delayed.release.count_down();
  caller.join();
  assert(unwound && source == destination && !live_streams && !live_events);
}

void SharedTransferConcurrentDrain() {
  using namespace gufo;
  hip::TransferPool pool(2, 1);
  auto stream = pool.TryAcquire();
  NativeGate delayed;
  std::array<std::byte, 4> source{std::byte{7}}, destination{};
  next_copy_gate = &delayed;
  auto completion = stream->Copy(destination.data(), source.data(), 4,
                                 hip::CopyDirection::kDeviceToHost, 4);
  const auto before = event_waits.load();
  auto waiter =
      std::async(std::launch::async, [&] { return completion.Wait(); });
  delayed.entered.wait();
  std::latch other_started(1);
  auto synchronizer = std::async(std::launch::async, [&] {
    other_started.count_down();
    return stream->Synchronize();
  });
  other_started.wait();
  delayed.release.count_down();
  assert(waiter.get() == cache::TransferResult::kSucceeded);
  assert(synchronizer.get() == cache::TransferResult::kSucceeded);
  assert(source == destination && event_waits == before + 1);
}

void SharedTransferFailures() {
  using namespace gufo;
  for (unsigned failure = 0; failure < 6; ++failure) {
    native_creations = 0;
    hip::TransferPool pool(4, 2);
    auto failing = pool.TryAcquire();
    auto healthy = pool.TryAcquire();
    auto peer = pool.TryAcquire();
    auto second_healthy = pool.TryAcquire();
    assert(failing->Native() == peer->Native());
    assert(failing->Native() != healthy->Native());
    std::array<std::byte, 4> source{std::byte{9}}, destination{}, peer_copy{};
    auto peer_done = peer->Copy(peer_copy.data(), source.data(), 4,
                                hip::CopyDirection::kDeviceToHost, 4);
    bool failed = false;
    fail_event_record = failure == 0 || failure == 3;
    fail_copy_after_submission = failure == 1;
    fail_event_wait = failure == 2;
    fail_stream_wait = failure == 3;
    fail_event_query = failure == 4;
    // An asynchronous stream error, which only the query reports.
    fail_stream_query = failure == 5;
    try {
      auto done = failing->Copy(destination.data(), source.data(), 4,
                                hip::CopyDirection::kDeviceToHost, 4);
      if (failure == 4)
        assert(!done.Ready());
      failed = done.Wait() == cache::TransferResult::kFailed;
    } catch (const std::runtime_error&) {
      failed = true;
    }
    fail_event_record = false;
    fail_copy_after_submission = fail_event_wait = false;
    fail_stream_wait = fail_event_query = fail_stream_query = false;
    assert(failed && destination == source && peer_copy == source);
    assert(peer_done.Wait() == cache::TransferResult::kFailed);
    failing.reset();
    peer.reset();
    bool exhausted = false;
    try {
      (void)pool.TryAcquire();
    } catch (const std::runtime_error&) {
      exhausted = true;
    }
    // Permanent lane loss is a terminating failure, never null-and-poll.
    assert(exhausted && native_creations == 6);
    healthy.reset();
    auto reused = pool.TryAcquire();
    assert(reused && reused->Native() == second_healthy->Native());
    auto done = reused->Complete();
    assert(done.Wait() == cache::TransferResult::kSucceeded);
  }
  assert(!live_streams && !live_events);
}

void SharedBoundFailure() {
  using namespace gufo;
  hip::TransferPool pool(3, 1);
  auto bound = pool.TryAcquire();
  auto independent = pool.TryAcquire();
  hipStream_t external{};
  assert(hipStreamCreateWithFlags(&external, hipStreamNonBlocking) ==
         hipSuccess);
  auto owner = std::shared_ptr<void>(external, [](void* stream) {
    assert(hipStreamSynchronize(stream) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);
  });
  bound->BindTo(external, owner);
  owner.reset();
  std::array<std::byte, 4> source{std::byte{3}}, destination{};
  fail_event_record = true;
  bool failed = false;
  try {
    (void)bound->Copy(destination.data(), source.data(), 4,
                      hip::CopyDirection::kDeviceToHost, 4);
  } catch (const std::runtime_error&) {
    failed = true;
  }
  fail_event_record = false;
  assert(failed && source == destination && live_streams == 2);
  bound.reset();
  assert(live_streams == 1);
  // An external execution stream's failure loses its logical slot, not the
  // pool's unrelated native lane or the other event slots mapped to it.
  auto spare = pool.TryAcquire();
  assert(spare && spare->Native() == independent->Native());
  auto done = independent->Complete();
  assert(done.Wait() == cache::TransferResult::kSucceeded);
}

void SharedBoundCompletionOwnership() {
  using namespace gufo;
  auto pool = std::make_unique<hip::TransferPool>(2, 1);
  auto bound = pool->TryAcquire();
  hipStream_t external{};
  assert(hipStreamCreateWithFlags(&external, hipStreamNonBlocking) ==
         hipSuccess);
  bool destroyed = false;
  auto owner = std::shared_ptr<void>(external, [&](void* stream) {
    assert(hipStreamSynchronize(stream) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);
    destroyed = true;
  });
  bound->BindTo(external, owner);
  std::optional<cache::Completion> completion(bound->Complete());
  owner.reset();
  bound.reset();
  pool.reset();
  assert(!destroyed && live_streams == 2 && live_events == 2);
  assert(completion->Wait() == cache::TransferResult::kSucceeded);
  assert(!destroyed);
  completion.reset();
  assert(destroyed && !live_streams && !live_events);
}

}  // namespace

hipError_t hipHostMalloc(void** pointer, std::size_t bytes, unsigned) {
  *pointer = std::malloc(bytes);
  hip_host_allocations += *pointer != nullptr;
  return *pointer ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipHostFree(void* pointer) {
  std::free(pointer);
  --hip_host_allocations;
  return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void** device, void* host, unsigned) {
  if (fail_device_address)
    return hipErrorInvalidValue;
  *device = next_device_address ? next_device_address : host;
  return hipSuccess;
}
hipError_t hipHostRegister(void* pointer, std::size_t bytes, unsigned) {
  registered.emplace(pointer, bytes);
  registered_bytes.fetch_add(bytes);
  return hipSuccess;
}
hipError_t hipHostUnregister(void* pointer) {
  registered_bytes.fetch_sub(registered.at(pointer));
  assert(registered.erase(pointer) == 1);
  return hipSuccess;
}
hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total) {
  *free = *total = std::size_t{8} << 30;
  return hipSuccess;
}
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned) {
  if (int(native_creations.fetch_add(1)) == fail_native_creation)
    return hipErrorOutOfMemory;
  *stream = new NativeStream;
  ++live_streams;
  return hipSuccess;
}
hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned flags,
                                       int) {
  return hipStreamCreateWithFlags(stream, flags);
}
hipError_t hipStreamDestroy(hipStream_t stream) {
  const auto* native = static_cast<NativeStream*>(stream);
  assert(native->work.empty() && !native->running);
  delete native;
  assert(live_streams.fetch_sub(1));
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
  ++stream_synchronizations;
  auto& native = *static_cast<NativeStream*>(stream);
  std::size_t submitted;
  {
    const std::lock_guard lock(native.mutex);
    submitted = native.submitted;
  }
  RunThrough(native, submitted);
  return fail_stream_wait.exchange(false) ? hipErrorOutOfMemory : hipSuccess;
}
hipError_t hipStreamQuery(hipStream_t stream) {
  if (fail_stream_query.exchange(false))
    return hipErrorOutOfMemory;
  auto& native = *static_cast<NativeStream*>(stream);
  const std::lock_guard lock(native.mutex);
  return native.completed == native.submitted ? hipSuccess : hipErrorNotReady;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags) {
  if (int(native_creations.fetch_add(1)) == fail_native_creation)
    return hipErrorOutOfMemory;
  *event = new NativeEvent;
  if (flags & hipEventReleaseToSystem)
    ++system_release_events;
  ++live_events;
  return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t event) {
  delete static_cast<NativeEvent*>(event);
  assert(live_events.fetch_sub(1));
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  ++event_records;
  if (fail_event_record)
    return hipErrorOutOfMemory;
  auto& native = *static_cast<NativeStream*>(stream);
  const std::lock_guard lock(native.mutex);
  *static_cast<NativeEvent*>(event) = {&native, native.submitted};
  return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t event) {
  if (fail_event_query.exchange(false))
    return hipErrorOutOfMemory;
  const auto& native = *static_cast<NativeEvent*>(event);
  if (!native.stream)
    return hipSuccess;
  const std::lock_guard lock(native.stream->mutex);
  return native.stream->completed >= native.sequence ? hipSuccess
                                                     : hipErrorNotReady;
}
hipError_t hipEventSynchronize(hipEvent_t event) {
  ++event_waits;
  if (fail_event_wait.exchange(false))
    return hipErrorOutOfMemory;
  const auto& native = *static_cast<NativeEvent*>(event);
  if (native.stream)
    RunThrough(*native.stream, native.sequence);
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* destination, const void* source,
                          std::size_t bytes, hipMemcpyKind,
                          hipStream_t stream) {
  auto& native = *static_cast<NativeStream*>(stream);
  const std::lock_guard lock(native.mutex);
  auto* gate = std::exchange(next_copy_gate, nullptr);
  native.work.push_back({++native.submitted, [=] {
                           if (gate) {
                             gate->entered.count_down();
                             gate->release.wait();
                           }
                           std::memcpy(destination, source, bytes);
                         }});
  return fail_copy_after_submission.exchange(false) ? hipErrorOutOfMemory
                                                    : hipSuccess;
}
const char* hipGetErrorString(hipError_t) {
  return "simulated HIP failure";
}
namespace gufo::hip {
CopyEngine* DeviceCopyEngine() noexcept {
  return device_engine;
}
}  // namespace gufo::hip

int main() {
  TransferConstructionFailures();
  TransferPreservationOwnership();
  TransferQuarantine();
  TransferCompletionOwnership();
  SharedTransferConstructionAndCounts();
  ComponentTransferFactoryCounts();
  if (!ComponentDiagnosticCallbacks()) {
    std::fputs("omitted cache diagnostic callback was invoked\n", stderr);
    return 1;
  }
  ComponentCommitReserve();
  BackingDeviceAddress();
  SharedTransferFences();
  SharedCachedNativeCleanup();
  SharedTransferServingBound();
  SharedTransferCancellation();
  SharedTransferConcurrentDrain();
  SharedTransferFailures();
  SharedBoundFailure();
  SharedBoundCompletionOwnership();
  StagingBackingStaysUnderPressure();
  EngineTransfers();
  ComponentRestoreEngine();
  SurrenderedPinnedSegmentRecommitsAtCapacity();
  SurrenderedRecommitHeadroomAndGrowCap();
  assert(!live_streams && !live_events);
}
