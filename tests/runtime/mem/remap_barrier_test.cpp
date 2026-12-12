// CPU checks of the remap barrier's bookkeeping
// (src/runtime/mem/remap_barrier.hpp): which addresses are clean, which remaps
// wait for a barrier, when it drains the device and flushes its translations,
// and how other threads' device work is held back while one runs. Whether the
// device then reaches the new memory is the part of mem_region_test and
// mem_remap_barrier_device_test.
#include "src/runtime/mem/remap_barrier.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

namespace {
// Allocations this thread made while it counts them.
thread_local bool counting = false;
thread_local int counted = 0;
}  // namespace

// Inlined, GCC pairs the replacement new with free and warns.
#if defined(__GNUC__)
#define BARRIER_TEST_NOINLINE [[gnu::noinline]]
#else
#define BARRIER_TEST_NOINLINE
#endif

BARRIER_TEST_NOINLINE void* operator new(std::size_t bytes) {
  if (counting)
    ++counted;
  if (void* memory = std::malloc(bytes ? bytes : 1))
    return memory;
  throw std::bad_alloc();
}
BARRIER_TEST_NOINLINE void operator delete(void* memory) noexcept {
  std::free(memory);
}
BARRIER_TEST_NOINLINE void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace {

using gufo::mem::DeviceWorkScope;
using gufo::mem::RemapBarrier;
using Clock = std::chrono::steady_clock;

// The barrier's calls allocate nothing, its first use included: they are
// noexcept, so a failed allocation would end the process. Also with several
// threads holding at once.
void AllocatesNothing() {
  const auto calls = [] {
    counting = true;
    RemapBarrier::Hold();
    RemapBarrier::Hold();
    RemapBarrier::Release();
    {
      const DeviceWorkScope work;
    }
    RemapBarrier::NoteRemap();
    const bool settled = RemapBarrier::Settle();
    RemapBarrier::Hold();
    RemapBarrier::ReleaseAll();
    (void)RemapBarrier::Stats();
    counting = false;
    assert(settled && counted == 0);
  };
  calls();
  constexpr int kThreads = 8;
  std::atomic<int> holding{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i)
    threads.emplace_back([&] {
      counting = true;
      RemapBarrier::Hold();
      ++holding;
      while (holding.load() < kThreads)
        std::this_thread::yield();
      RemapBarrier::Release();
      counting = false;
      assert(counted == 0);
      calls();
    });
  for (auto& thread : threads)
    thread.join();
}

std::atomic<int> drains{0};
std::atomic<bool> in_drain{false};
std::atomic<int> entered_during_drain{0};

void Stamps() {
  // An address that never had a mapping is clean.
  assert(RemapBarrier::Clean(0));
  const auto first = RemapBarrier::Stamp();
  assert(first != 0 && !RemapBarrier::Clean(first) && !RemapBarrier::Pending());
  RemapBarrier::NoteRemap();
  assert(RemapBarrier::Pending());
  const auto before = RemapBarrier::Stats();
  const auto start = Clock::now();
  assert(RemapBarrier::Settle());
  // The barrier kept the device idle for its whole idle time.
  assert(Clock::now() - start >=
         std::chrono::microseconds(RemapBarrier::kIdleMicros));
  assert(RemapBarrier::Clean(first) && !RemapBarrier::Pending());
  // What is unmapped afterwards waits for the next barrier.
  const auto second = RemapBarrier::Stamp();
  assert(second > first && !RemapBarrier::Clean(second));
  const auto after = RemapBarrier::Stats();
  assert(after.settles == before.settles + 1 &&
         after.micros >= before.micros + RemapBarrier::kIdleMicros);
  assert(RemapBarrier::Settle());
  assert(RemapBarrier::Clean(second));
}

void Drain() {
  RemapBarrier::SetDeviceDrain(+[]() noexcept {
    // Returns at once, as a wait on an idle device does: a slow one would
    // read as work still running.
    in_drain.store(true);
    ++drains;
    in_drain.store(false);
  });
  const int before = drains.load();
  assert(RemapBarrier::Settle());
  // Once before the idle time and once after it, to find work still running.
  assert(drains.load() >= before + 2);
}

std::atomic<int> flushes{0};
std::atomic<int> drains_at_flush{0};
// Attempts that fail before one works; negative: all fail.
std::atomic<int> flush_failures{0};

bool CountingFlush() noexcept {
  drains_at_flush.store(drains.load());
  ++flushes;
  const int failures = flush_failures.load();
  if (failures == 0)
    return true;
  if (failures > 0)
    flush_failures.store(failures - 1);
  return false;
}

// The barrier flushes the device's translations once per call, after its
// drains, and then keeps no idle time. A flush that keeps failing fails the
// call: nothing it covers is clean or answered until a later call flushes.
void Flush() {
  RemapBarrier::SetTranslationFlush(&CountingFlush);
  const int drained = drains.load();
  const auto before = RemapBarrier::Stats();
  assert(RemapBarrier::Settle());
  assert(flushes.load() == 1 && drains_at_flush.load() >= drained + 2);
  assert(RemapBarrier::Stats().unflushed == before.unflushed);
  // One failed attempt: the next one flushes.
  flush_failures.store(1);
  const auto retried = RemapBarrier::Stamp();
  assert(RemapBarrier::Settle());
  assert(flushes.load() == 3 && RemapBarrier::Clean(retried));
  assert(RemapBarrier::Stats().unflushed == before.unflushed);
  // Every attempt fails: the address stays dirty, the remap waits.
  flush_failures.store(-1);
  const auto stamp = RemapBarrier::Stamp();
  RemapBarrier::NoteRemap();
  assert(!RemapBarrier::Settle());
  assert(flushes.load() == 3 + RemapBarrier::kFlushAttempts);
  assert(!RemapBarrier::Clean(stamp) && RemapBarrier::Pending());
  assert(RemapBarrier::Stats().unflushed == before.unflushed + 1);
  // The next call that flushes settles both.
  flush_failures.store(0);
  assert(RemapBarrier::Settle());
  assert(RemapBarrier::Clean(stamp) && !RemapBarrier::Pending());
  // With a flush the barrier keeps no idle time. The fastest of many
  // calls, so a preempted one does not count.
  auto fastest = Clock::duration::max();
  for (int i = 0; i < 50; ++i) {
    const auto start = Clock::now();
    assert(RemapBarrier::Settle());
    fastest = std::min(fastest, Clock::now() - start);
  }
  assert(fastest < std::chrono::microseconds(RemapBarrier::kIdleMicros));
  // Without a flush the barrier relies on the idle time alone.
  RemapBarrier::SetTranslationFlush(nullptr);
  const int flushed = flushes.load();
  const auto start = Clock::now();
  assert(RemapBarrier::Settle());
  assert(Clock::now() - start >=
         std::chrono::microseconds(RemapBarrier::kIdleMicros));
  assert(flushes.load() == flushed);
  assert(RemapBarrier::Stats().unflushed == before.unflushed + 1);
  // The checks below run as the HIP backend does: with a flush.
  RemapBarrier::SetTranslationFlush(&CountingFlush);
}

// Device work another thread brackets never starts inside a barrier, and a
// barrier waits for the work that is open when it begins; also when that
// thread holds itself (`hold`), as a model's thread does between its unmaps
// and its settle.
void HoldsOthersBack(bool hold) {
  std::atomic<bool> stop{false};
  std::atomic<long> scopes{0};
  std::thread worker([&] {
    while (!stop.load()) {
      if (hold)
        RemapBarrier::Hold();
      {
        const DeviceWorkScope work;
        if (in_drain.load())
          ++entered_during_drain;
        ++scopes;
      }
      if (hold)
        RemapBarrier::Release();
      std::this_thread::yield();
    }
  });
  while (scopes.load() < 100)
    std::this_thread::yield();
  const auto before = RemapBarrier::Stats();
  for (int i = 0; i < 20; ++i) {
    const auto stamp = RemapBarrier::Stamp();
    RemapBarrier::NoteRemap();
    assert(RemapBarrier::Settle());
    assert(RemapBarrier::Clean(stamp) && !RemapBarrier::Pending());
    // The held worker resumes once the barrier ends. Barriers back to back
    // close the gate again before a waiter wakes, so give it the chance.
    const long resumed = scopes.load();
    const auto deadline = Clock::now() + std::chrono::seconds(1);
    while (scopes.load() == resumed && Clock::now() < deadline)
      std::this_thread::yield();
    assert(scopes.load() > resumed);
  }
  stop.store(true);
  worker.join();
  // The worker ran between barriers and was never inside one.
  assert(entered_during_drain.load() == 0);
  // Whether each barrier found the device quiet depends on this machine's
  // scheduling; that all of them returned is the point.
  assert(RemapBarrier::Stats().settles == before.settles + 20);
}

// A hold keeps other threads' device work back until it is released, and
// one that nobody releases ends by itself.
void HoldAndRelease() {
  std::atomic<bool> entered{false};
  RemapBarrier::Hold();
  std::thread worker([&] {
    const DeviceWorkScope work;
    entered.store(true);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(!entered.load());
  RemapBarrier::Release();
  worker.join();
  assert(entered.load());
  // Released by Settle() as well.
  entered.store(false);
  RemapBarrier::Hold();
  std::thread second([&] {
    const DeviceWorkScope work;
    entered.store(true);
  });
  assert(RemapBarrier::Settle());
  second.join();
  assert(entered.load());
  // Never released: the gate opens after kHoldLimit.
  RemapBarrier::Hold();
  const auto start = Clock::now();
  std::thread third([] { const DeviceWorkScope work; });
  third.join();
  assert(Clock::now() - start >= RemapBarrier::kHoldLimit / 2);
  RemapBarrier::Release();
}

// Holds belong to their thread and count: another thread's Settle() or
// Release() ends none of this thread's, a nested Release() not the outer
// hold, ReleaseAll() all of them. A thread that holds itself is not held
// back by another thread's hold.
void HoldsPerThread() {
  using std::chrono::milliseconds;
  // Work another thread starts while this one holds, and when it started.
  struct Worker {
    std::atomic<bool> entered{false};
    Clock::time_point at{};
    std::thread thread;
    void Start() {
      thread = std::thread([this] {
        const DeviceWorkScope work;
        at = Clock::now();
        entered.store(true);
      });
    }
  };
  // Releases this thread's last hold, begun at `held`, after a while: the
  // worker starts only then, unless the hold ran out first.
  const auto starts_after_release = [](Worker& worker, Clock::time_point held) {
    std::this_thread::sleep_for(milliseconds(5));
    const auto released = Clock::now();
    RemapBarrier::Release();
    worker.thread.join();
    assert(worker.entered.load());
    assert(released - held >= RemapBarrier::kHoldLimit ||
           worker.at >= released);
  };
  {
    Worker worker;
    const auto held = Clock::now();
    RemapBarrier::Hold();
    std::thread([] {
      RemapBarrier::Hold();
      assert(RemapBarrier::Settle());
      RemapBarrier::Hold();
      RemapBarrier::Release();
      RemapBarrier::Release();
    }).join();
    worker.Start();
    starts_after_release(worker, held);
  }
  {
    Worker worker;
    const auto held = Clock::now();
    RemapBarrier::Hold();
    RemapBarrier::Hold();
    RemapBarrier::Release();
    worker.Start();
    starts_after_release(worker, held);
  }
  {
    // ReleaseAll() ends a nested hold: work another thread started enters
    // after it, before the hold would have run out. Tried a few times, so
    // that a preempted try does not count; a hold that only runs out never
    // lets it in that early.
    bool early = false;
    for (int attempt = 0; attempt < 20 && !early; ++attempt) {
      Worker worker;
      const auto held = Clock::now();
      RemapBarrier::Hold();
      RemapBarrier::Hold();
      worker.Start();
      const auto released = Clock::now();
      RemapBarrier::ReleaseAll();
      worker.thread.join();
      assert(worker.entered.load());
      assert(released - held >= RemapBarrier::kHoldLimit ||
             worker.at >= released);
      early = worker.at - held < RemapBarrier::kHoldLimit;
    }
    assert(early);
    // Nothing left to end.
    RemapBarrier::Release();
  }
  // Two holding threads: the other one's work starts while this thread
  // renews its hold, which would keep it back all along.
  std::atomic<bool> entered{false};
  RemapBarrier::Hold();
  std::thread other([&] {
    RemapBarrier::Hold();
    {
      const DeviceWorkScope work;
      entered.store(true);
    }
    RemapBarrier::Release();
  });
  const auto end = Clock::now() + std::chrono::seconds(2);
  while (!entered.load() && Clock::now() < end) {
    RemapBarrier::Hold();
    std::this_thread::yield();
    RemapBarrier::Release();
  }
  const bool early = entered.load();
  RemapBarrier::Release();
  other.join();
  assert(early);
}

// With kHolders threads holding, another thread's Hold() waits until one
// of their holds ends, unless they ran out first.
void HoldsWaitForAPlace() {
  constexpr std::size_t kHolders = RemapBarrier::kHolders;
  std::atomic<std::size_t> ready{0}, holding{0};
  std::atomic<bool> go{false}, release{false};
  std::vector<std::thread> holders;
  for (std::size_t i = 0; i < kHolders; ++i)
    holders.emplace_back([&] {
      ++ready;
      while (!go.load())
        std::this_thread::yield();
      RemapBarrier::Hold();
      ++holding;
      while (!release.load())
        std::this_thread::yield();
      RemapBarrier::Release();
    });
  // All started before the holds begin, so that they run out only after
  // `start` plus kHoldLimit however slowly threads start.
  while (ready.load() < kHolders)
    std::this_thread::yield();
  const auto start = Clock::now();
  go.store(true);
  while (holding.load() < kHolders)
    std::this_thread::yield();
  Clock::time_point held{};
  std::thread another([&] {
    RemapBarrier::Hold();
    held = Clock::now();
    RemapBarrier::Release();
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const auto released = Clock::now();
  release.store(true);
  another.join();
  for (auto& holder : holders)
    holder.join();
  assert(released - start >= RemapBarrier::kHoldLimit || held >= released);
}

// A scope that never closes cannot hang the model: the barrier gives up
// after a bounded wait and says so.
void BoundedWait() {
  RemapBarrier::Enter();
  const auto before = RemapBarrier::Stats();
  std::thread settler([] { assert(RemapBarrier::Settle()); });
  settler.join();
  assert(RemapBarrier::Stats().unquiet > before.unquiet);
  RemapBarrier::Leave();
}

}  // namespace

int main() {
  AllocatesNothing();
  Stamps();
  Drain();
  Flush();
  HoldsOthersBack(false);
  HoldsOthersBack(true);
  HoldAndRelease();
  HoldsPerThread();
  HoldsWaitForAPlace();
  BoundedWait();
  std::puts("mem_remap_barrier_test: ok");
  return 0;
}
