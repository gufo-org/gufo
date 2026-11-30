#include "src/runtime/mem/remap_barrier.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <new>
#include <span>
#include <thread>

namespace gufo::mem {
namespace {

using Clock = std::chrono::steady_clock;

// A thread that holds other threads' device work back: Hold() calls not
// yet ended, and when its hold ends whatever happens, in steady-clock
// nanoseconds (a Hold() nobody follows with a Settle() must not stop other
// threads).
struct ThreadHold {
  std::thread::id thread;
  int depth{0};
  std::int64_t until{0};
};

struct State {
  // Stamps handed out now, and the last stamp a finished Settle() covers.
  std::atomic<std::uint64_t> epoch{1};
  std::atomic<std::uint64_t> clean{0};
  // NoteRemap() calls, and how many of them a finished Settle() answered.
  std::atomic<std::uint64_t> notes{0};
  std::atomic<std::uint64_t> answered{0};
  // Device work other threads bracket: scopes open now, and scopes ever
  // opened (to tell whether one opened during an idle wait).
  std::atomic<std::int64_t> open{0};
  std::atomic<std::uint64_t> entered{0};
  // The threads that hold now, a running Settle()'s included, in the first
  // `holding` places, and the thread of that Settle(); under gate_mutex.
  // `holders` counts them and `gate_until` is the latest end of any, for
  // Enter() to read first.
  std::array<ThreadHold, RemapBarrier::kHolders> holds{};
  std::size_t holding{0};
  std::thread::id settler{};
  std::atomic<std::size_t> holders{0};
  std::atomic<std::int64_t> gate_until{0};
  std::atomic<void (*)() noexcept> drain{nullptr};
  std::atomic<bool (*)() noexcept> flush{nullptr};
  std::atomic<std::uint64_t> settles{0}, unquiet{0}, micros{0}, unflushed{0};
  // One Settle() at a time; `gate` wakes the threads Enter() held back.
  std::mutex settle_mutex;
  std::mutex gate_mutex;
  std::condition_variable gate;
};

// Whether this thread may hold: set by BeginHold(), cleared by EndHold().
thread_local bool may_hold = false;

State& Shared() {
  // Never destroyed: regions and leases may still call during exit. Not on
  // the heap either: the noexcept calls allocate nothing, the first one too.
  alignas(State) static std::byte storage[sizeof(State)];
  static State* const state = new (storage) State();
  return *state;
}

std::span<ThreadHold> Holds(State& s) {
  return std::span(s.holds).first(s.holding);
}
std::span<const ThreadHold> Holds(const State& s) {
  return std::span(s.holds).first(s.holding);
}

// Keeps the holds that `drop` does not match; under gate_mutex.
template<typename Drop>
void DropHolds(State& s, Drop drop) {
  const auto held = Holds(s);
  s.holding = static_cast<std::size_t>(
      std::remove_if(held.begin(), held.end(), drop) - held.begin());
}

std::int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}

// Until when other threads hold `me` back, as of `now`, in steady-clock
// nanoseconds: the latest end of the holds that do, or 0 when none does;
// under gate_mutex. A thread that holds itself waits only for a Settle()
// another thread runs: two holds must not keep each other's threads back
// until they run out.
std::int64_t GateEndLocked(const State& s, std::thread::id me,
                           std::int64_t now) {
  bool mine = false;
  std::int64_t others = 0, settle = 0;
  for (const auto& hold : Holds(s)) {
    if (hold.until <= now)
      continue;
    if (hold.thread == me) {
      mine = true;
    } else {
      others = std::max(others, hold.until);
      if (hold.thread == s.settler)
        settle = hold.until;
    }
  }
  return mine ? settle : others;
}

// Whether another thread holds this one back now. Two atomic reads while
// nobody holds.
bool Gated(State& s) {
  if (s.holders.load(std::memory_order_acquire) == 0)
    return false;
  const auto now = NowNs();
  if (now >= s.gate_until.load(std::memory_order_acquire))
    return false;
  const std::lock_guard lock(s.gate_mutex);
  return GateEndLocked(s, std::this_thread::get_id(), now) > now;
}

// Starts or renews this thread's hold, for kHoldLimit from now, `depth`
// more Hold() calls deep, and drops the holds that ran out; `settle` marks
// it as the running Settle()'s. True when this thread held nothing before.
// With every place taken, a new hold waits until one ends or runs out.
bool BeginHold(State& s, int depth, bool settle) {
  const auto me = std::this_thread::get_id();
  std::unique_lock lock(s.gate_mutex);
  std::int64_t now = 0;
  ThreadHold* mine = nullptr;
  for (;;) {
    now = NowNs();
    DropHolds(s, [&](const ThreadHold& hold) { return hold.until <= now; });
    const auto held = Holds(s);
    const auto found =
        std::find_if(held.begin(), held.end(),
                     [&](const ThreadHold& hold) { return hold.thread == me; });
    if (found != held.end()) {
      mine = &*found;
      break;
    }
    if (s.holding < s.holds.size())
      break;
    const auto earliest = std::min_element(
        held.begin(), held.end(), [](const ThreadHold& a, const ThreadHold& b) {
          return a.until < b.until;
        });
    s.gate.wait_until(
        lock, Clock::time_point(std::chrono::nanoseconds(earliest->until)));
  }
  const auto until =
      now + std::chrono::nanoseconds(RemapBarrier::kHoldLimit).count();
  const bool first = mine == nullptr;
  if (first) {
    mine = &s.holds[s.holding++];
    *mine = ThreadHold{me, 0, until};
  }
  mine->depth += depth;
  mine->until = until;
  if (settle)
    s.settler = me;
  may_hold = true;
  // Before the count: a thread that reads the count reads this end too.
  if (until > s.gate_until.load(std::memory_order_relaxed))
    s.gate_until.store(until, std::memory_order_release);
  s.holders.store(s.holding, std::memory_order_release);
  return first;
}

// Ends this thread's hold, all of its Hold() calls, and wakes the threads
// held back.
void EndHold(State& s) {
  const auto me = std::this_thread::get_id();
  {
    const std::lock_guard lock(s.gate_mutex);
    DropHolds(s, [&](const ThreadHold& hold) { return hold.thread == me; });
    if (s.settler == me)
      s.settler = {};
    s.holders.store(s.holding, std::memory_order_release);
  }
  may_hold = false;
  s.gate.notify_all();
}

void WaitForOthers(const State& s, std::chrono::milliseconds patience) {
  const auto end = Clock::now() + patience;
  while (s.open.load(std::memory_order_acquire) > 0 && Clock::now() < end)
    std::this_thread::yield();
}

void SpinFor(std::chrono::microseconds time) {
  // A sleep would round up by the timer slack, and a yield is enough to let
  // the threads that were held back reach their wait.
  const auto end = Clock::now() + time;
  while (Clock::now() < end)
    std::this_thread::yield();
}

}  // namespace

std::uint64_t RemapBarrier::Stamp() noexcept {
  return Shared().epoch.load(std::memory_order_acquire);
}

bool RemapBarrier::Clean(std::uint64_t stamp) noexcept {
  return stamp <= Shared().clean.load(std::memory_order_acquire);
}

void RemapBarrier::NoteRemap() noexcept {
  Shared().notes.fetch_add(1, std::memory_order_acq_rel);
}

bool RemapBarrier::Pending() noexcept {
  const auto& s = Shared();
  return s.notes.load(std::memory_order_acquire) >
         s.answered.load(std::memory_order_acquire);
}

void RemapBarrier::Enter() noexcept {
  auto& s = Shared();
  const auto me = std::this_thread::get_id();
  for (;;) {
    if (Gated(s)) {
      std::unique_lock lock(s.gate_mutex);
      // Until the holds that keep this thread back end, or run out: a
      // renewed one has a later end by the time the wait returns.
      for (auto now = NowNs();; now = NowNs()) {
        const auto end = GateEndLocked(s, me, now);
        if (end <= now)
          break;
        s.gate.wait_until(lock,
                          Clock::time_point(std::chrono::nanoseconds(end)));
      }
    }
    s.open.fetch_add(1, std::memory_order_acq_rel);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // A Hold() or Settle() that began between the check and the count has
    // not seen this scope: step back and wait for it.
    if (!Gated(s))
      break;
    s.open.fetch_sub(1, std::memory_order_acq_rel);
  }
  s.entered.fetch_add(1, std::memory_order_acq_rel);
}

void RemapBarrier::Hold() noexcept {
  auto& s = Shared();
  if (!BeginHold(s, 1, false))
    return;
  // Pairs with the fence in Enter(): either this thread sees the scope's
  // count or that thread sees the hold. Release/acquire alone lets both
  // loads run before the other thread's store is visible.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  // Their work in flight ends within a piece; an unmap behind it would
  // wait for all of it.
  WaitForOthers(s, std::chrono::milliseconds(2));
}

void RemapBarrier::Release() noexcept {
  auto& s = Shared();
  const auto me = std::this_thread::get_id();
  {
    const std::lock_guard lock(s.gate_mutex);
    const auto held = Holds(s);
    const auto it =
        std::find_if(held.begin(), held.end(),
                     [&](const ThreadHold& hold) { return hold.thread == me; });
    if (it == held.end())
      return;
    if (it->depth > 1) {
      --it->depth;
      return;
    }
  }
  EndHold(s);
}

void RemapBarrier::ReleaseAll() noexcept {
  if (may_hold)
    EndHold(Shared());
}

void RemapBarrier::Leave() noexcept {
  Shared().open.fetch_sub(1, std::memory_order_acq_rel);
}

void RemapBarrier::SetDeviceDrain(void (*drain)() noexcept) noexcept {
  Shared().drain.store(drain, std::memory_order_release);
}

void RemapBarrier::SetTranslationFlush(bool (*flush)() noexcept) noexcept {
  Shared().flush.store(flush, std::memory_order_release);
}

RemapBarrier::Counts RemapBarrier::Stats() noexcept {
  const auto& s = Shared();
  return {s.settles.load(std::memory_order_relaxed),
          s.unquiet.load(std::memory_order_relaxed),
          s.micros.load(std::memory_order_relaxed),
          s.unflushed.load(std::memory_order_relaxed)};
}

bool RemapBarrier::Settle() noexcept {
  using std::chrono::microseconds;
  auto& s = Shared();
  const std::lock_guard settle_lock(s.settle_mutex);
  (void)BeginHold(s, 0, true);
  // Pairs with the fence in Enter(), as in Hold().
  std::atomic_thread_fence(std::memory_order_seq_cst);
  // What this call covers: addresses stamped and remaps noted before it. A
  // thread that unmaps or maps during the call gets the next stamp and
  // waits for the next call.
  const auto covered = s.epoch.fetch_add(1, std::memory_order_acq_rel);
  const auto noted = s.notes.load(std::memory_order_acquire);
  // The flush drops the old translations whatever else runs on the device,
  // so where there is one the idle time would only add its cost.
  const auto flush = s.flush.load(std::memory_order_acquire);
  // Bounded: a scope this thread opened itself, or one that never closes,
  // must not hang the model. The drain below still covers their kernels.
  const auto start = Clock::now();
  const auto deadline = start + std::chrono::milliseconds(20);
  bool quiet = false;
  for (;;) {
    WaitForOthers(s, std::chrono::milliseconds(2));
    const auto mark = s.entered.load(std::memory_order_acquire);
    const auto drain = s.drain.load(std::memory_order_acquire);
    if (drain)
      drain();
    if (!flush)
      SpinFor(microseconds(kIdleMicros));
    // Work nobody bracketed shows only while it runs: a wait that does not
    // return at once found some.
    const auto before = Clock::now();
    if (drain)
      drain();
    quiet = Clock::now() - before < microseconds(100) &&
            s.entered.load(std::memory_order_acquire) == mark &&
            s.open.load(std::memory_order_acquire) <= 0;
    if (quiet || Clock::now() >= deadline)
      break;
  }
  // After the snapshot above: every remap it covers is in the page tables,
  // so translations the device caches after the flush are the new ones. The
  // idle time alone does not drop them while another process keeps the
  // device busy, so without the flush nothing it covers is clean.
  bool flushed = true;
  if (flush) {
    flushed = flush();
    for (int attempt = 1; !flushed && attempt < kFlushAttempts; ++attempt) {
      SpinFor(std::chrono::milliseconds(1));
      flushed = flush();
    }
  }
  s.settles.fetch_add(1, std::memory_order_relaxed);
  if (!quiet)
    s.unquiet.fetch_add(1, std::memory_order_relaxed);
  if (!flushed)
    s.unflushed.fetch_add(1, std::memory_order_relaxed);
  s.micros.fetch_add(
      static_cast<std::uint64_t>(
          std::chrono::duration_cast<microseconds>(Clock::now() - start)
              .count()),
      std::memory_order_relaxed);
  if (flushed) {
    s.clean.store(covered, std::memory_order_release);
    s.answered.store(noted, std::memory_order_release);
  }
  // This thread's holds end with it; other threads' go on.
  EndHold(s);
  return flushed;
}

}  // namespace gufo::mem
