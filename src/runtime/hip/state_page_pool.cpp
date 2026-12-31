#include "src/runtime/hip/state_page_pool.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <map>
#include <utility>

#include "src/platform/os/os_info.hpp"
#include "src/platform/os/pages.hpp"
#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/state_lendable_range.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace gufo::mem {
namespace {

bool SupportsDemandMapping(int device, const hipMemAllocationProp& prop) {
  // The ledger holds outstanding state back from host budgets, which is
  // only right where device pages are host RAM.
  if (!platform::DevicePagesUseHostMemory())
    return false;
  int supported = 0;
  if (hipDeviceGetAttribute(&supported,
                            hipDeviceAttributeVirtualMemoryManagementSupported,
                            device) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (!supported)
    return false;
  std::size_t granularity = 0;
  if (hipMemGetAllocationGranularity(&granularity, &prop,
                                     hipMemAllocationGranularityMinimum) !=
      hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return granularity != 0 && kPageBytes % granularity == 0;
}

hipMemAllocationProp DeviceProp(int device) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  return prop;
}

// Pages that can be exported as device-memory files, so the RAM cache can
// give its payload pages a CPU view. Probed once: the driver may refuse.
bool SupportsExport(hipMemAllocationProp prop) {
  if (!platform::CanMapDeviceFiles())
    return false;
  prop.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
  hipMemGenericAllocationHandle_t handle{};
  if (hipMemCreate(&handle, kPageBytes, &prop, 0) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  int fd = -1;
  const bool exported =
      hipMemExportToShareableHandle(
          &fd, handle, hipMemHandleTypePosixFileDescriptor, 0) == hipSuccess;
  (void)hipGetLastError();
  if (exported)
    platform::CloseDeviceFile(fd);
  (void)hipMemRelease(handle);
  return exported;
}

// Per pool, the copies and clears this thread queued: `owner` counts those
// left and is marked when another thread's SettleRemaps() gave some up, and
// `since_settle` is set while some may be left, so the fast path of a thread
// with none left reads no atomic. The work holds `owner`, so a thread that
// ends first leaves nothing dangling; pools live for the whole process.
struct QueuedWork {
  const PagePool* pool;
  std::shared_ptr<QueuedWorkOwner> owner;
  bool since_settle;
};
thread_local std::vector<QueuedWork> queued_work;

QueuedWork* FindQueuedWork(const PagePool* pool) {
  for (auto& work : queued_work)
    if (work.pool == pool)
      return &work;
  return nullptr;
}

}  // namespace

struct QueuedWorkOwner {
  std::atomic<std::size_t> open{0};
  std::atomic<bool> failed{false};
};

namespace {

// This thread's record of the work it queues on `pool`, made on first use.
QueuedWork& QueuedWorkOn(const PagePool* pool) {
  QueuedWork* work = FindQueuedWork(pool);
  if (work == nullptr)
    work = &queued_work.emplace_back(
        QueuedWork{pool, std::make_shared<QueuedWorkOwner>(), false});
  return *work;
}

// Counts work this thread has just queued.
void CountQueued(QueuedWork& work) {
  work.since_settle = true;
  work.owner->open.fetch_add(1, std::memory_order_acq_rel);
}

// Room for one more in `items`, ahead of a push_back that must not fail.
template<typename T>
void MakeRoom(std::vector<T>& items) {
  if (items.size() == items.capacity())
    items.reserve(std::max<std::size_t>(2 * items.capacity(), 64));
}

// Work of `owner` that ran, was given up or dropped: none of it is left to
// wait for. Under fixup_mutex_, after marking it failed.
void WorkDone(QueuedWorkOwner& owner) {
  owner.open.fetch_sub(1, std::memory_order_acq_rel);
}

// Whether none of the work this thread queued on `pool` is left.
bool QueuedWorkDone(const PagePool* pool) {
  const QueuedWork* const work = FindQueuedWork(pool);
  return work == nullptr || !work->since_settle ||
         work->owner->open.load(std::memory_order_acquire) == 0;
}

// Whether work this thread queued on `pool` was given up; clears that. With
// `all_done`, none of that work is left (read after unfinished_ or the
// owner's count: work given up is marked before either drops), and later
// work starts afresh.
bool TakeQueuedWorkFailure(const PagePool* pool, bool all_done) {
  QueuedWork* const work = FindQueuedWork(pool);
  if (work == nullptr || !work->since_settle)
    return false;
  if (all_done)
    work->since_settle = false;
  return work->owner->failed.exchange(false, std::memory_order_acq_rel);
}

}  // namespace

namespace {
std::mutex pools_mutex;
// Pools live for the whole process: their pages outlast every region, and
// releasing them during static destruction would race the HIP runtime's own
// teardown.
auto* const pools = new std::map<int, std::shared_ptr<PagePool>>();
}  // namespace

std::shared_ptr<PagePool> PagePool::ForDevice(int device) {
  static auto* unsupported = new std::map<int, bool>();
  std::lock_guard lock(pools_mutex);
  // Registered after the HIP runtime initialized, so it runs before the
  // runtime's teardown: a pool thread still releasing pages then would call
  // into a runtime that is being destroyed.
  static const bool stop_at_exit = [] {
    std::atexit([] {
      std::vector<std::shared_ptr<PagePool>> all;
      {
        std::lock_guard lock(pools_mutex);
        for (const auto& [id, pool] : *pools)
          all.push_back(pool);
      }
      for (const auto& pool : all)
        pool->Stop();
    });
    return true;
  }();
  (void)stop_at_exit;
  if (const auto it = pools->find(device); it != pools->end())
    return it->second;
  if (unsupported->contains(device))
    return nullptr;
  if (!SupportsDemandMapping(device, DeviceProp(device))) {
    (*unsupported)[device] = true;
    return nullptr;
  }
  const auto memory = platform::QueryHostMemory();
  auto pool = std::make_shared<PagePool>(
      device,
      [](std::uint64_t bytes) { return CanCreatePagesWithoutReclaim(bytes); },
      [] { return HostAvailableBytes(); },
      BackgroundFloorBytes(memory ? memory->total_bytes : 0),
      [] { return HostRefaultedFileBytes(); });
  (*pools)[device] = pool;
  return pool;
}

PagePool::PagePool(int device, std::function<bool(std::uint64_t)> may_create,
                   std::function<std::uint64_t()> host_available,
                   std::uint64_t floor_bytes,
                   std::function<std::optional<std::uint64_t>()> refaulted)
    : device_(device),
      may_create_(std::move(may_create)),
      host_available_(std::move(host_available)),
      floor_bytes_(floor_bytes),
      refaulted_(std::move(refaulted)),
      prop_(DeviceProp(device)) {
  // Lend only where borrowed pages do not compete for a GPU heap smaller
  // than host memory; otherwise the cache keeps pinned host pages, as
  // without state memory.
  std::size_t heap_free = 0, heap_total = 0;
  const auto memory = platform::QueryHostMemory();
  if (hipMemGetInfo(&heap_free, &heap_total) != hipSuccess)
    (void)hipGetLastError();
  exportable_ = HeapCoversHost(heap_total, memory ? memory->total_bytes : 0) &&
                SupportsExport(prop_);
  if (exportable_) {
    prop_.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
    StateLedger::Process().EnableLending();
    SetLendableRangeFactory(&CreateVmmLendableRange);
    SetSharedRowsFactory(&CreateParkedRows);
  }
  // Every demand-mapped region remaps addresses (RemapBarrier).
  InstallRemapBarrierDevice();
  access_.location = prop_.location;
  access_.flags = hipMemAccessFlagsProtReadWrite;
  thread_ = std::thread([this] { Run(); });
}

void PagePool::Stop() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id())
    thread_.join();
}

PagePool::~PagePool() {
  Stop();
  for (auto* list : {&free_, &recycled_})
    for (const auto handle : *list) {
      (void)hipMemRelease(handle);
      StateLedger::Process().RemovePooled(kPageBytes);
    }
  if (zero_stream_)
    (void)hipStreamDestroy(zero_stream_);
}

bool PagePool::CreatePage(hipMemGenericAllocationHandle_t* handle) {
  if (hipMemCreate(handle, kPageBytes, &prop_, 0) == hipSuccess)
    return true;
  (void)hipGetLastError();
  return false;
}

bool PagePool::Acquire(hipMemGenericAllocationHandle_t* handle, bool* recycled,
                       bool clear_pressure_pause) {
  {
    std::lock_guard lock(mutex_);
    if (clear_pressure_pause)
      pressure_paused_until_ = {};
    auto& list = recycled_.empty() ? free_ : recycled_;
    *recycled = !recycled_.empty();
    if (!list.empty()) {
      *handle = list.back();
      list.pop_back();
      StateLedger::Process().RemovePooled(kPageBytes);
      ++in_use_;
      if (free_.size() + recycled_.size() < kLowPages)
        wake_.notify_one();
      return true;
    }
    ++created_on_demand_;
  }
  wake_.notify_one();
  if (!CreatePage(handle))
    return false;
  std::lock_guard lock(mutex_);
  ++in_use_;
  return true;
}

void PagePool::Release(hipMemGenericAllocationHandle_t handle) {
  // A done or stuck alias that holds no page of its own and still maps this
  // one (its unmap refused, or not run yet) keeps it: it comes back once the
  // alias is unmapped (FreeAliases()). Such an alias was given back before
  // its page's last holder let go.
  if (bare_aliases_.load(std::memory_order_acquire) != 0) {
    const std::lock_guard lock(fixup_mutex_);
    for (auto& alias : aliases_)
      if (Bare(alias) && alias.handle == handle) {
        alias.release = true;
        // Neither mapped nor pooled meanwhile: no region can take it, so it
        // does not lower the outstanding bytes.
        CountFixups();
        return;
      }
  }
  if (ReturnHome(handle)) {
    std::lock_guard lock(mutex_);
    --in_use_;
    return;
  }
  {
    std::lock_guard lock(mutex_);
    recycled_.push_back(handle);
    StateLedger::Process().AddPooled(kPageBytes);
    --in_use_;
  }
  wake_.notify_one();
}

bool PagePool::Bare(const Alias& alias) noexcept {
  return (alias.state == Alias::State::kDone ||
          alias.state == Alias::State::kStuck) &&
         !alias.keep && !alias.release;
}

bool PagePool::ReturnHome(hipMemGenericAllocationHandle_t handle) {
  std::shared_ptr<PageLender> home;
  {
    std::lock_guard lock(lender_mutex_);
    const auto it = homes_.find(handle);
    if (it == homes_.end())
      return false;
    home = it->second.lock();
    if (!home) {
      homes_.erase(it);
      return false;
    }
  }
  if (!home->TakeBack(handle))
    return false;
  std::lock_guard lock(mutex_);
  ++returned_;
  return true;
}

bool PagePool::AcquireForLender(hipMemGenericAllocationHandle_t* handle,
                                bool may_reclaim) {
  // Always a new page: the free pages are the regions' working set, and a
  // restore right after load that found them gone made its pages on the
  // scheduler thread (+40 ms for 3,143 Qwen 27B rows).
  if (may_create_(kPageBytes))
    return CreatePage(handle);
  if (!may_reclaim)
    return false;
  {
    std::lock_guard lock(mutex_);
    if (!MayReclaim(Clock::now()))
      return false;
  }
  if (!CreatePage(handle))
    return false;
  bool opened = false;
  {
    std::lock_guard lock(mutex_);
    opened = window_reclaimed_ == 0;
    NoteReclaimed(Clock::now());
    opened = opened && window_reclaimed_ > 0;
  }
  // The pool thread may sleep a whole idle second: the new window is
  // checked at its own pace.
  if (opened)
    wake_.notify_one();
  return true;
}

bool PagePool::MayReclaim(Clock::time_point now) {
  return now >= reclaim_paused_until_ && host_available_ &&
         host_available_() >= floor_bytes_ + kPageBytes;
}

void PagePool::NoteReclaimed(Clock::time_point now) {
  ++created_by_reclaim_;
  if (!refaulted_)
    return;
  if (window_reclaimed_ == 0) {
    const auto base = refaulted_();
    if (!base)
      return;
    window_refault_base_ = *base;
    window_start_ = window_checked_ = now;
  }
  window_reclaimed_ += kPageBytes;
}

std::vector<hipMemGenericAllocationHandle_t> PagePool::CheckRefaults(
    Clock::time_point now) {
  std::vector<hipMemGenericAllocationHandle_t> surplus;
  if (window_reclaimed_ == 0 || now - window_checked_ < kRefaultCheck)
    return surplus;
  window_checked_ = now;
  const auto total = refaulted_();
  const std::uint64_t refaulted = total && *total > window_refault_base_
                                      ? *total - window_refault_base_
                                      : 0;
  if (refaulted <
      std::clamp(window_reclaimed_ / 4, kRefaultMinBytes, kRefaultCapBytes)) {
    // Cache not read back within the window was cold: its pages stay.
    if (!total || now - window_start_ >= kRefaultWindow)
      window_reclaimed_ = 0;
    return surplus;
  }
  // The evicted cache held files in use: stop evicting more, and give back
  // the pages made from it beyond the high watermark so they can return.
  ++reclaim_brakes_;
  reclaim_paused_until_ = now + kReclaimPause;
  warm_bytes_ = 0;
  for (std::size_t pages = window_reclaimed_ / kPageBytes;
       pages > 0 && free_.size() + recycled_.size() > kHighPages; --pages) {
    auto& list = recycled_.empty() ? free_ : recycled_;
    surplus.push_back(list.back());
    list.pop_back();
    StateLedger::Process().BeginRelease(kPageBytes);
  }
  window_reclaimed_ = 0;
  return surplus;
}

void PagePool::Recycle(hipMemGenericAllocationHandle_t handle) {
  {
    std::lock_guard lock(mutex_);
    recycled_.push_back(handle);
    StateLedger::Process().AddPooled(kPageBytes);
  }
  wake_.notify_one();
}

void PagePool::AddLender(const std::shared_ptr<PageLender>& lender) {
  std::lock_guard lock(lender_mutex_);
  lenders_.push_back(lender);
}

void PagePool::RemoveLender(const PageLender* lender) {
  std::lock_guard lock(lender_mutex_);
  std::erase_if(lenders_, [&](const auto& weak) {
    const auto strong = weak.lock();
    return !strong || strong.get() == lender;
  });
  std::erase_if(homes_, [&](const auto& entry) {
    const auto strong = entry.second.lock();
    return !strong || strong.get() == lender;
  });
}

void PagePool::SetHome(hipMemGenericAllocationHandle_t handle,
                       const std::shared_ptr<PageLender>& lender) {
  std::lock_guard lock(lender_mutex_);
  homes_[handle] = lender;
}

void PagePool::ClearHome(hipMemGenericAllocationHandle_t handle) {
  std::lock_guard lock(lender_mutex_);
  homes_.erase(handle);
}

std::size_t PagePool::Borrow(std::size_t pages) {
  std::vector<std::shared_ptr<PageLender>> lenders;
  {
    std::lock_guard lock(lender_mutex_);
    for (const auto& weak : lenders_)
      if (auto lender = weak.lock())
        lenders.push_back(std::move(lender));
  }
  std::vector<hipMemGenericAllocationHandle_t> handles;
  for (const auto& lender : lenders) {
    if (handles.size() >= pages)
      break;
    (void)lender->Lend(pages - handles.size(), handles);
  }
  if (handles.empty())
    return 0;
  // A lent page holds the cache's bytes: it joins the recycled pages, which
  // a region clears before use.
  std::lock_guard lock(mutex_);
  for (const auto handle : handles)
    recycled_.push_back(handle);
  StateLedger::Process().AddPooled(handles.size() * kPageBytes);
  lent_ += handles.size();
  return handles.size();
}

void PagePool::BorrowBelowFloor(std::size_t pages) {
  {
    std::lock_guard lock(mutex_);
    if (free_.size() + recycled_.size() >= pages)
      return;
  }
  if (!may_create_(pages * kPageBytes))
    (void)Borrow(std::max(pages, kBorrowBatchPages));
}

hipStream_t PagePool::ZeroStream() {
  std::lock_guard lock(mutex_);
  if (zero_stream_ == nullptr &&
      hipStreamCreateWithFlags(&zero_stream_, hipStreamNonBlocking) !=
          hipSuccess) {
    (void)hipGetLastError();
    zero_stream_ = nullptr;
  }
  return zero_stream_;
}

std::size_t PagePool::ReleaseFree(std::size_t bytes) {
  // Pages that done or stuck aliases keep come back once those are
  // unmapped: try that first. No device work is in flight, so the unmap
  // does not wait.
  bool waiting = false;
  {
    const std::lock_guard lock(fixup_mutex_);
    waiting = DoneAliases().any();
  }
  if (waiting) {
    // As PagePark::Sweep(): other threads' device work is held back.
    RemapBarrier::Hold();
    UnmapDoneAliases();
    RemapBarrier::Release();
  }
  std::size_t released = 0;
  std::size_t returned = 0;
  while (released < bytes) {
    hipMemGenericAllocationHandle_t handle{};
    {
      std::lock_guard lock(mutex_);
      auto& list = recycled_.empty() ? free_ : recycled_;
      if (list.empty())
        break;
      handle = list.back();
      list.pop_back();
      StateLedger::Process().RemovePooled(kPageBytes);
    }
    // A page the cache lent goes back to it; the cache gives up its own.
    if (ReturnHome(handle)) {
      returned += kPageBytes;
      continue;
    }
    (void)hipMemRelease(handle);
    (void)hipGetLastError();
    released += kPageBytes;
  }
  if (bytes > 0) {
    std::lock_guard lock(mutex_);
    if (released > 0 || returned > 0 || (free_.empty() && recycled_.empty())) {
      pressure_paused_until_ = Clock::now() + kPressureRefillPause;
      warm_bytes_ = 0;
      refilling_ = false;
    }
  }
  return released;
}

PagePool::CopySource::CopySource(CopySource&& other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)),
      address_(std::exchange(other.address_, nullptr)) {}

PagePool::CopySource& PagePool::CopySource::operator=(
    CopySource&& other) noexcept {
  if (this != &other) {
    Return();
    pool_ = std::exchange(other.pool_, nullptr);
    address_ = std::exchange(other.address_, nullptr);
  }
  return *this;
}

PagePool::CopySource::~CopySource() {
  Return();
}

void PagePool::CopySource::Return(std::shared_ptr<void> keep) noexcept {
  if (address_ != nullptr)
    pool_->ReturnAlias(address_, std::move(keep));
  pool_ = nullptr;
  address_ = nullptr;
}

std::vector<PagePool::CopySource> PagePool::AliasesForCopy(
    std::span<const hipMemGenericAllocationHandle_t> handles,
    std::chrono::steady_clock::duration* patience) {
  std::vector<CopySource> sources;
  if (handles.empty() || handles.size() > kScratchPages)
    return sources;
  // Before any slot is taken: from then on nothing may fail on host memory
  // until each taken one is mapped and has its CopySource, or is free again.
  sources.reserve(handles.size());
  // Free slots taken all at once: a thread that kept some while it waited
  // for more could wait for one that does the same.
  std::array<std::size_t, kScratchPages> slots{};
  std::size_t taken = 0;
  std::byte* scratch = nullptr;
  std::size_t want = handles.size();
  // For other threads' aliases, and the settles after the first.
  auto own = std::chrono::steady_clock::duration(kAliasWait);
  auto& left = patience != nullptr ? *patience : own;
  for (bool settled = false;; settled = true) {
    bool bounded = false;
    {
      std::unique_lock lock(fixup_mutex_);
      if (scratch_ == nullptr) {
        // Whatever these addresses had before, an alias reaches its page
        // only after a barrier anyway (below).
        std::uint64_t freed_at = 0;
        void* const base =
            ReserveAddresses(kScratchPages * kPageBytes, &freed_at);
        if (base == nullptr)
          return sources;
        scratch_ = static_cast<std::byte*>(base);
      }
      scratch = scratch_;
      const auto free_slots = [&] {
        return static_cast<std::size_t>(std::count_if(
            aliases_.begin(), aliases_.end(), [](const Alias& alias) {
              return alias.state == Alias::State::kFree;
            }));
      };
      // After a settle that freed too few: stuck ones never come back for
      // good, so the run goes on shorter; other threads hold the rest. Wait
      // for one to come back or be queued, which a settle frees, and once
      // the wait ran out go on with those free.
      if (settled && free_slots() < want) {
        want = std::min(want, UsableSlots());
        if (free_slots() < want &&
            left > std::chrono::steady_clock::duration::zero()) {
          // Nothing to hold back for while this thread waits: its next
          // unmap holds again.
          lock.unlock();
          RemapBarrier::ReleaseAll();
          lock.lock();
          const auto start = std::chrono::steady_clock::now();
          ++alias_waits_;
          // Also when another thread's settle made one stuck meanwhile,
          // which leaves too few for good.
          alias_change_.wait_for(lock, left, [&] {
            return free_slots() >= want || UsableSlots() < want ||
                   std::any_of(
                       aliases_.begin(), aliases_.end(),
                       [](const Alias& alias) {
                         return alias.state == Alias::State::kQueued ||
                                alias.state == Alias::State::kDone;
                       });
          });
          --alias_waits_;
          left -= std::chrono::steady_clock::now() - start;
          want = std::min(want, UsableSlots());
        }
        // Once the wait ran out, only those free count: aliases queued or
        // given back since the last settle are for the next call. With one
        // thread asking, its first settle freed all of its own, so only
        // another thread's come back this late.
        if (left <= std::chrono::steady_clock::duration::zero())
          want = std::min(want, free_slots());
        if (want == 0)
          return sources;
      }
      if (free_slots() >= want) {
        for (std::size_t slot = 0; taken < want; ++slot)
          if (aliases_[slot].state == Alias::State::kFree) {
            aliases_[slot].state = Alias::State::kHeld;
            slots[taken++] = slot;
          }
        break;
      }
      // With none free, giving up on another thread's settle leaves nothing
      // to take: the write would fail where that settle frees its aliases.
      // Those free now stay free while this thread waits only because one
      // thread per process asks for aliases: the one that runs the model,
      // drafters included. With two models in a process, the other one's
      // thread could take them while a restore holds the settle lock, and
      // this call would end with none.
      bounded = settled && free_slots() > 0;
    }
    // The aliases of queued copies go once those ran, done ones at once.
    // Settles after the first count against the wait: each follows a wake
    // for an alias queued or given back, which a thread that holds another
    // meanwhile may keep doing. With some free, they wait for another
    // thread's settle only while the wait lasts; those free are taken then.
    const auto start = std::chrono::steady_clock::now();
    if (!Settle(false, bounded ? &left : nullptr))
      return sources;
    if (settled)
      left -= std::chrono::steady_clock::now() - start;
  }
  bool mapped = true;
  for (std::size_t i = 0; i < taken; ++i) {
    const std::size_t slot = slots[i];
    std::byte* const address = scratch + slot * kPageBytes;
    if (mapped &&
        hipMemMap(address, kPageBytes, 0, handles[i], 0) == hipSuccess) {
      if (hipMemSetAccess(address, kPageBytes, &access_, 1) == hipSuccess) {
        {
          const std::lock_guard lock(fixup_mutex_);
          aliases_[slot].handle = handles[i];
        }
        sources.push_back(CopySource(this, address));
        continue;
      }
      // Unmapped by the next SettleRemaps(), with the others.
      (void)hipGetLastError();
      mapped = false;
      const std::lock_guard lock(fixup_mutex_);
      aliases_[slot].handle = handles[i];
      AliasDone(aliases_[slot], nullptr);
      CountFixups();
      alias_change_.notify_all();
      continue;
    }
    // This one and those after it map nothing: free again.
    (void)hipGetLastError();
    mapped = false;
    const std::lock_guard lock(fixup_mutex_);
    aliases_[slot].state = Alias::State::kFree;
    alias_change_.notify_all();
  }
  if (!mapped) {
    // Given back, for the next SettleRemaps() to unmap.
    sources.clear();
    return sources;
  }
  // The scratch addresses had other pages until an earlier SettleRemaps():
  // they reach these only after the next, which runs before the copies.
  RemapBarrier::NoteRemap();
  return sources;
}

std::size_t PagePool::UsableSlots() const {
  return static_cast<std::size_t>(std::count_if(
      aliases_.begin(), aliases_.end(),
      [](const Alias& alias) { return alias.state != Alias::State::kStuck; }));
}

std::size_t PagePool::CopyRunLimit() const {
  const std::lock_guard lock(fixup_mutex_);
  return UsableSlots();
}

PagePool::CopySource PagePool::AliasForCopy(
    hipMemGenericAllocationHandle_t handle) {
  auto sources = AliasesForCopy({&handle, 1});
  return sources.empty() ? CopySource() : std::move(sources.front());
}

std::size_t PagePool::SlotOf(const std::byte* address) const {
  if (scratch_ == nullptr || address < scratch_ ||
      address >= scratch_ + kScratchPages * kPageBytes)
    return kScratchPages;
  return static_cast<std::size_t>(address - scratch_) / kPageBytes;
}

PagePool::Alias* PagePool::AliasAt(const std::byte* address) {
  const std::size_t slot = SlotOf(address);
  return slot < kScratchPages ? &aliases_[slot] : nullptr;
}

void PagePool::AliasDone(Alias& alias, std::shared_ptr<void> keep) {
  alias.state = Alias::State::kDone;
  alias.keep = std::move(keep);
}

void PagePool::QueueCopy(std::byte* destination, CopySource source,
                         std::shared_ptr<void> keep) {
  // A fixup without a source is a clear: the page would lose its rows.
  assert(source && "QueueCopy() needs a CopySource that holds an alias");
  // Should the room below not be had, this gives the alias back before
  // `keep` lets go of the page it maps, and Release() waits for its unmap.
  CopySource held = std::move(source);
  const std::lock_guard lock(fixup_mutex_);
  auto& work = QueuedWorkOn(this);
  MakeRoom(fixups_);
  // Nothing below fails: the alias goes with the work, counted once queued.
  const std::byte* const address = std::exchange(held.address_, nullptr);
  held.pool_ = nullptr;
  fixups_.push_back(
      {destination, address, kPageBytes, std::move(keep), work.owner});
  CountQueued(work);
  if (auto* const alias = AliasAt(address);
      alias != nullptr && alias->state == Alias::State::kHeld)
    alias->state = Alias::State::kQueued;
  CountFixups();
  alias_change_.notify_all();
}

void PagePool::ReturnAlias(const std::byte* address,
                           std::shared_ptr<void> keep) {
  const std::lock_guard lock(fixup_mutex_);
  auto* const alias = AliasAt(address);
  if (alias == nullptr || alias->state != Alias::State::kHeld)
    return;
  AliasDone(*alias, std::move(keep));
  CountFixups();
  alias_change_.notify_all();
}

void PagePool::UnmapDoneAliases() {
  // Released after the locks, as in SettleRemaps().
  Freed freed(*this);
  const std::lock_guard settle_lock(settle_mutex_);
  std::bitset<kScratchPages> unmap;
  std::byte* scratch = nullptr;
  {
    const std::lock_guard lock(fixup_mutex_);
    scratch = scratch_;
    unmap = DoneAliases();
  }
  if (unmap.none())
    return;
  const auto unmapped = UnmapAliases(scratch, unmap);
  const std::lock_guard lock(fixup_mutex_);
  FreeAliases(unmap, unmapped, freed);
  CountFixups();
}

std::bitset<PagePool::kScratchPages> PagePool::DoneAliases() const {
  std::bitset<kScratchPages> done;
  for (std::size_t slot = 0; slot < kScratchPages; ++slot)
    done[slot] = aliases_[slot].state == Alias::State::kDone ||
                 aliases_[slot].state == Alias::State::kStuck;
  return done;
}

void PagePool::Forget(Fixup& fixup,
                      std::vector<std::shared_ptr<void>>& released) {
  if (auto* const alias = AliasAt(fixup.source);
      alias != nullptr && alias->state == Alias::State::kQueued)
    AliasDone(*alias, std::move(fixup.keep));
  else if (fixup.keep)
    released.push_back(std::move(fixup.keep));
}

void PagePool::DropFixups(const std::byte* begin, const std::byte* end) {
  // Zero only when no SettleRemaps() runs work it took either.
  if (unfinished_.load(std::memory_order_acquire) == 0)
    return;
  const auto into = [&](const Fixup& fixup) {
    return fixup.destination < end && fixup.destination + fixup.bytes > begin;
  };
  // Released after the lock: the last reference to a page sends it back to
  // the pool or to a lender.
  std::vector<std::shared_ptr<void>> released;
  bool launched = false;
  {
    const std::lock_guard lock(fixup_mutex_);
    const auto dropped =
        std::stable_partition(fixups_.begin(), fixups_.end(),
                              [&](const Fixup& fixup) { return !into(fixup); });
    for (auto it = dropped; it != fixups_.end(); ++it) {
      Forget(*it, released);
      WorkDone(*it->owner);
    }
    fixups_.erase(dropped, fixups_.end());
    // A SettleRemaps() runs these: it launches them no more, and lets go of
    // them when it ends.
    for (auto& fixup : taken_)
      if (into(fixup) && !fixup.cancelled) {
        fixup.cancelled = true;
        launched = launched || fixup.launched;
        WorkDone(*fixup.owner);
      }
    CountFixups();
  }
  // One it launched already ends before the caller unmaps these pages.
  if (launched) {
    if (const hipStream_t stream = ZeroStream(); stream != nullptr)
      (void)hipStreamSynchronize(stream);
    (void)hipGetLastError();
  }
}

void PagePool::QueueClear(std::byte* destination, std::size_t bytes) {
  const std::lock_guard lock(fixup_mutex_);
  auto& work = QueuedWorkOn(this);
  MakeRoom(fixups_);
  fixups_.push_back({destination, nullptr, bytes, nullptr, work.owner});
  CountQueued(work);
  CountFixups();
}

void PagePool::CountFixups() {
  const auto done = std::count_if(
      aliases_.begin(), aliases_.end(),
      [](const Alias& alias) { return alias.state == Alias::State::kDone; });
  done_aliases_.store(static_cast<std::size_t>(done),
                      std::memory_order_release);
  unfinished_.store(
      fixups_.size() + taken_.size() + static_cast<std::size_t>(done),
      std::memory_order_release);
  bare_aliases_.store(static_cast<std::size_t>(std::count_if(
                          aliases_.begin(), aliases_.end(), Bare)),
                      std::memory_order_release);
}

bool PagePool::SettleRemaps() {
  const bool settled = Settle(true);
  // The holds before this thread's unmaps end here, also where another
  // thread's barrier answered its remaps and none ran here.
  RemapBarrier::ReleaseAll();
  return settled;
}

bool PagePool::SettleBarrier() {
  // Within a map, a park or a cache capture only the barrier is needed:
  // queued work waits for its owners' SettleRemaps(), as another model's
  // copies would within this model's capture. Their call runs a barrier of
  // its own before the work anyway.
  return !RemapBarrier::Pending() || RemapBarrier::Settle();
}

bool PagePool::Settle(bool report,
                      const std::chrono::steady_clock::duration* patience) {
  // Work another thread's call runs counts as unfinished: it may be this
  // thread's, so this call waits for it below. So does a done alias (its
  // copy dropped, or given back): a barrier another caller runs directly
  // unmaps none, and AliasesForCopy() needs a free one.
  if (unfinished_.load(std::memory_order_acquire) == 0 &&
      !RemapBarrier::Pending())
    return !report || !TakeQueuedWorkFailure(this, true);
  // Released after the lock and the aliases: a copy may hold the last
  // reference to its source page, which goes back to the pool or to a
  // lender.
  std::vector<Fixup> done;
  Freed freed(*this);
  // Another model's thread may be settling: its barrier does not cover what
  // this thread remapped after it began, and it may run this thread's work.
  // Otherwise what it runs is other threads' to wait for: with no remap
  // pending and no alias to unmap, this call has nothing to do.
  std::unique_lock settle_lock(settle_mutex_, std::try_to_lock);
  if (!settle_lock.owns_lock()) {
    if (report && !RemapBarrier::Pending() &&
        done_aliases_.load(std::memory_order_acquire) == 0 &&
        QueuedWorkDone(this))
      return !report || !TakeQueuedWorkFailure(this, true);
    if (patience == nullptr) {
      settle_lock.lock();
    } else {
      // try_lock_until() may fail before the deadline: only the deadline
      // ends the wait.
      const auto deadline = std::chrono::steady_clock::now() + *patience;
      while (!settle_lock.try_lock_until(deadline))
        if (std::chrono::steady_clock::now() >= deadline)
          // Nothing ran here: AliasesForCopy() takes the aliases free now.
          return true;
    }
  }
  bool any = false;
  // The aliases this call unmaps: those done now, and those its copies read
  // once they ran. An alias handed out and not queued yet stays mapped: a
  // ReplaceRun() between AliasesForCopy() and QueueCopy() queues its copy
  // later.
  std::bitset<kScratchPages> unmap;
  std::bitset<kScratchPages> copied;
  std::byte* scratch = nullptr;
  {
    const std::lock_guard lock(fixup_mutex_);
    // Still unfinished, and visible to DropFixups(), until it ran or is
    // queued again. Only this call changes taken_ itself, so it reads it
    // unlocked; DropFixups() marks entries in it cancelled, under the lock.
    taken_.swap(fixups_);
    any = !taken_.empty();
    scratch = scratch_;
    unmap = DoneAliases();
    for (const auto& fixup : taken_)
      if (const std::size_t slot = SlotOf(fixup.source); slot < kScratchPages)
        copied.set(slot);
  }
  if ((RemapBarrier::Pending() || any) && !RemapBarrier::Settle()) {
    // The device may still reach the old pages: nothing runs through them.
    // Other threads' regions queued some of this work, and their own call
    // must still find it, so it waits, with the aliases its copies read, for
    // the next barrier that succeeds. What a region dropped meanwhile goes
    // (DropFixups()). The done aliases go now: the device never read them,
    // and an unmap needs no barrier.
    std::bitset<kScratchPages> unmapped;
    if (unmap.any()) {
      RemapBarrier::Hold();
      unmapped = UnmapAliases(scratch, unmap);
      RemapBarrier::Release();
    }
    const std::lock_guard lock(fixup_mutex_);
    std::vector<Fixup> kept;
    for (auto& fixup : taken_)
      if (fixup.cancelled)
        Forget(fixup, freed.sources);
      else
        kept.push_back(std::move(fixup));
    kept.insert(kept.end(), std::make_move_iterator(fixups_.begin()),
                std::make_move_iterator(fixups_.end()));
    fixups_.swap(kept);
    taken_.clear();
    FreeAliases(unmap, unmapped, freed);
    CountFixups();
    // This call fails anyway: work given up before is reported with it. This
    // thread's work may wait here still, for a later call to report.
    if (report)
      (void)TakeQueuedWorkFailure(this, false);
    return false;
  }
  unmap |= copied;
  // The copies read aliases this thread unmaps right after: other threads'
  // device work stays held back until both are done.
  const bool held = any || unmap.any();
  if (held)
    RemapBarrier::Hold();
  bool ok = true;
  if (any) {
    const hipStream_t stream = ZeroStream();
    ok = stream != nullptr;
    for (auto& fixup : taken_) {
      if (!ok)
        break;
      // Checked and launched under the lock: a region that drops the work
      // after this waits for the launch before it unmaps the pages.
      const std::lock_guard lock(fixup_mutex_);
      if (fixup.cancelled)
        continue;
      ok = (fixup.source != nullptr
                ? hipMemcpyAsync(fixup.destination, fixup.source, fixup.bytes,
                                 hipMemcpyDeviceToDevice, stream)
                : hipMemsetAsync(fixup.destination, 0, fixup.bytes, stream)) ==
           hipSuccess;
      fixup.launched = true;
    }
    // Wait even after a failure: queued copies still read their sources.
    if (stream != nullptr && hipStreamSynchronize(stream) != hipSuccess)
      ok = false;
    if (!ok)
      (void)hipGetLastError();
  }
  // Idle here: nothing reads these aliases any more.
  const auto unmapped = UnmapAliases(scratch, unmap);
  {
    // Done, or a copy failed and the work is given up: callers waiting for
    // it may go on, and those whose work this was fail their next call.
    // Dropped work counted as done when it was dropped.
    const std::lock_guard lock(fixup_mutex_);
    for (auto& fixup : taken_) {
      if (!fixup.cancelled) {
        if (!ok)
          fixup.owner->failed.store(true, std::memory_order_relaxed);
        WorkDone(*fixup.owner);
      }
      // A stuck alias still maps the page its copy read: it keeps it.
      if (const std::size_t slot = SlotOf(fixup.source);
          slot < kScratchPages && unmap[slot] && !unmapped[slot] &&
          !aliases_[slot].keep)
        aliases_[slot].keep = std::move(fixup.keep);
    }
    FreeAliases(unmap, unmapped, freed);
    done.swap(taken_);
    CountFixups();
  }
  if (held)
    RemapBarrier::Release();
  // None of this thread's work is left: this call ran or gave up what it
  // took, and another call that held some ended before this one began.
  return !report || (!TakeQueuedWorkFailure(this, true) && ok);
}

std::bitset<PagePool::kScratchPages> PagePool::UnmapAliases(
    std::byte* scratch, const std::bitset<kScratchPages>& unmap) const {
  std::bitset<kScratchPages> unmapped;
  if (unmap.none())
    return unmapped;
  const auto unmap_pages = [&](std::size_t first, std::size_t end) {
    const hipError_t status =
        hipMemUnmap(scratch + first * kPageBytes, (end - first) * kPageBytes);
    if (status == hipSuccess) {
      for (std::size_t slot = first; slot < end; ++slot)
        unmapped.set(slot);
      return true;
    }
    // A run's failed unmap may have unmapped some of its pages. The driver
    // refuses to unmap such a page again and to tell its access, as for any
    // address with nothing mapped (hipErrorInvalidValue on ROCm 10.1). Any
    // other answer leaves the alias stuck.
    const auto not_mapped = [](hipError_t answer) {
      return answer == hipErrorInvalidValue || answer == hipErrorNotMapped;
    };
    if (end - first > 1 || !not_mapped(status))
      return false;
    unsigned long long flags = 0;
    const hipMemLocation location = access_.location;
    if (not_mapped(
            hipMemGetAccess(&flags, &location, scratch + first * kPageBytes)))
      unmapped.set(first);
    return bool{unmapped[first]};
  };
  for (std::size_t slot = 0; slot < kScratchPages;) {
    if (!unmap[slot]) {
      ++slot;
      continue;
    }
    std::size_t end = slot + 1;
    while (end < kScratchPages && unmap[end])
      ++end;
    // One call per run: each waits for device work in flight.
    if (!unmap_pages(slot, end) && end - slot > 1)
      for (std::size_t one = slot; one < end; ++one)
        (void)unmap_pages(one, one + 1);
    slot = end;
  }
  (void)hipGetLastError();
  return unmapped;
}

PagePool::Freed::~Freed() {
  sources.clear();
  for (const auto handle : pages)
    pool.Release(handle);
}

void PagePool::FreeAliases(const std::bitset<kScratchPages>& tried,
                           const std::bitset<kScratchPages>& unmapped,
                           Freed& freed) {
  for (std::size_t slot = 0; slot < kScratchPages; ++slot) {
    if (!tried[slot])
      continue;
    if (!unmapped[slot]) {
      // Still mapped: AliasForCopy() would map over it. It keeps what it
      // holds.
      aliases_[slot].state = Alias::State::kStuck;
      continue;
    }
    if (aliases_[slot].keep)
      freed.sources.push_back(std::move(aliases_[slot].keep));
    if (aliases_[slot].release)
      freed.pages.push_back(aliases_[slot].handle);
    aliases_[slot].release = false;
    aliases_[slot].state = Alias::State::kFree;
  }
  alias_change_.notify_all();
}

void PagePool::MapAhead(const std::shared_ptr<Region>& region,
                        std::size_t rows) {
  {
    std::lock_guard lock(mutex_);
    pressure_paused_until_ = {};
    auto& job = jobs_[region.get()];
    const auto gen = region->trim_gen();
    const bool same_region = !job.region.expired() &&
                             !job.region.owner_before(region) &&
                             !region.owner_before(job.region);
    if (!same_region || job.trim_gen != gen) {
      job.region = region;
      job.rows = rows;
      job.trim_gen = gen;
    } else {
      job.rows = std::max(job.rows, rows);
    }
  }
  wake_.notify_one();
}

void PagePool::CancelMapAhead(const Region* region, std::size_t max_rows) {
  if (region == nullptr)
    return;
  // Never call weak_ptr::lock() while holding mutex_: if the last external
  // owner dropped concurrently, destroying Region here would re-enter
  // PagePool::Release() and deadlock on mutex_. Reading region->backed_rows()
  // is a lock-free atomic load on the caller-kept Region.
  std::lock_guard lock(mutex_);
  if (active_job_region_ == region)
    active_job_max_rows_ = std::min(active_job_max_rows_, max_rows);
  const auto it = jobs_.find(region);
  if (it == jobs_.end())
    return;
  if (max_rows == 0) {
    jobs_.erase(it);
    return;
  }
  it->second.rows = std::min(it->second.rows, max_rows);
  if (it->second.rows <= region->backed_rows())
    jobs_.erase(it);
}

void PagePool::Warm(std::size_t bytes) {
  {
    std::lock_guard lock(mutex_);
    pressure_paused_until_ = {};
    warm_bytes_ = std::min(kWarmCapBytes, warm_bytes_ + bytes);
  }
  wake_.notify_one();
}

void PagePool::Drain() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [&] { return !busy_ && (jobs_.empty() || stop_); });
}

std::size_t PagePool::TargetFreePages() {
  // Refill from the low to the high watermark, plus any warm-up still owed,
  // but never beyond the pages regions may still map: demand mapping must
  // not commit more than allocating every region whole did.
  const std::size_t free = free_.size() + recycled_.size();
  if (free < kLowPages)
    refilling_ = true;
  else if (free >= kHighPages)
    refilling_ = false;
  const std::size_t unmapped =
      StateLedger::Process().UnmappedBytes() / kPageBytes;
  const std::size_t wanted = std::max(refilling_ ? kHighPages : kLowPages,
                                      free + warm_bytes_ / kPageBytes);
  return std::min(unmapped, wanted);
}

PagePoolStats PagePool::Stats() const {
  PagePoolStats stats;
  {
    const std::lock_guard lock(fixup_mutex_);
    stats.fixups = fixups_.size() + taken_.size();
    for (const auto& alias : aliases_) {
      stats.aliases += alias.state != Alias::State::kFree;
      stats.held_sources += alias.keep != nullptr || alias.release;
    }
    stats.alias_waits = alias_waits_;
  }
  std::lock_guard lock(mutex_);
  stats.free_pages = free_.size() + recycled_.size();
  stats.pages_in_use = in_use_;
  stats.starved = starved_ && stats.free_pages < kLowPages;
  stats.created_on_demand = created_on_demand_;
  stats.created_ahead = created_ahead_;
  stats.skipped_below_floor = skipped_below_floor_;
  stats.created_by_reclaim = created_by_reclaim_;
  stats.reclaim_brakes = reclaim_brakes_;
  stats.lent = lent_;
  stats.returned = returned_;
  return stats;
}

void PagePool::Run() {
  (void)hipSetDevice(device_);
  std::unique_lock lock(mutex_);
  while (!stop_) {
    if (auto surplus = CheckRefaults(Clock::now()); !surplus.empty()) {
      lock.unlock();
      for (const auto handle : surplus) {
        if (!ReturnHome(handle))
          (void)hipMemRelease(handle);
        StateLedger::Process().EndRelease(kPageBytes);
      }
      lock.lock();
      continue;
    }
    if (!jobs_.empty()) {
      const Region* job_key = jobs_.begin()->first;
      auto job = std::move(jobs_.begin()->second);
      jobs_.erase(jobs_.begin());
      busy_ = true;
      active_job_region_ = job_key;
      active_job_max_rows_ = job.rows;
      lock.unlock();
      if (auto region = job.region.lock()) {
        // A few pages per segment at a time, so a writer that needs the
        // region now never waits for the whole window.
        const std::size_t step = std::max<std::size_t>(
            1, 4 * kPageBytes / region->shape().row_bytes);
        for (std::size_t rows = region->backed_rows();;) {
          if (region->trim_gen() != job.trim_gen)
            break;
          std::size_t target_rows = 0;
          {
            std::lock_guard job_lock(mutex_);
            target_rows = active_job_max_rows_;
          }
          if (rows >= region->AheadLimit(target_rows))
            break;
          // Below the floor, take the cache's borrowed pages before Ensure
          // would create new ones from compaction.
          BorrowBelowFloor(4 * region->shape().segments);
          if (!region->EnsureAhead(std::min(target_rows, rows + step),
                                   job.trim_gen))
            break;
          // No further: the next address needs the remap barrier, which
          // the writer runs (Region::Ensure).
          if (region->backed_rows() == rows)
            break;
          rows = region->backed_rows();
        }
      }
      lock.lock();
      active_job_region_ = nullptr;
      active_job_max_rows_ = 0;
      busy_ = false;
      continue;
    }
    const auto now = Clock::now();
    const bool pressure_paused = now < pressure_paused_until_;
    if (!pressure_paused &&
        free_.size() + recycled_.size() < TargetFreePages()) {
      // Free 2 MiB blocks first: a page made from them costs no reclaim.
      // Warm-up pages past the high watermark also leave the free floor
      // free a second time: on a 128 GiB host whose model left 25 GB free,
      // an 8 GiB warm-up from free blocks alone brought memory pressure
      // (PSI full 28%) and compaction stalls into serving.
      const std::size_t free = free_.size() + recycled_.size();
      bool create = may_create_(
          free >= kHighPages ? kPageBytes + HostFreeFloorBytes() : kPageBytes);
      if (!create && free < kLowPages) {
        // Otherwise take pages the RAM cache borrowed from the promised
        // state: a map, no new memory. Only up to the low watermark: pages
        // beyond it would sit idle here while the cache could serve them.
        lock.unlock();
        const std::size_t borrowed =
            Borrow(std::min(kBorrowBatchPages, kLowPages - free));
        lock.lock();
        // An eviction may also have returned pages a checkpoint shared with
        // sessions straight to the free pages.
        if (borrowed || free_.size() + recycled_.size() > free)
          continue;
      }
      // Pages from reclaim (possibly compaction) only for the warm-up at
      // load, or when writers would otherwise make them on their own
      // threads, never below the floor of MemAvailable, and not while the
      // cache evicted last is being read back (CheckRefaults).
      bool by_reclaim = false;
      if (!create && (warm_bytes_ > 0 || free < kLowPages) &&
          MayReclaim(Clock::now()))
        create = by_reclaim = true;
      if (!create) {
        // Writers take pooled or on-demand pages. Look again once memory
        // may have freed.
        ++skipped_below_floor_;
        starved_ = free < kLowPages;
        warm_bytes_ = 0;
        // Nothing more this thread can do until memory frees: Drain() must
        // not wait for a refill that may never come.
        idle_.notify_all();
        wake_.wait_for(lock, std::chrono::milliseconds(250), [&] {
          return stop_ || !jobs_.empty() ||
                 free_.size() + recycled_.size() < free;
        });
        continue;
      }
      starved_ = false;
      lock.unlock();
      hipMemGenericAllocationHandle_t handle{};
      const bool created = CreatePage(&handle);
      lock.lock();
      if (!created) {
        warm_bytes_ = 0;
        idle_.notify_all();
        wake_.wait_for(lock, std::chrono::milliseconds(250),
                       [&] { return stop_ || !jobs_.empty(); });
        continue;
      }
      free_.push_back(handle);
      StateLedger::Process().AddPooled(kPageBytes);
      ++created_ahead_;
      if (by_reclaim)
        NoteReclaimed(Clock::now());
      warm_bytes_ = warm_bytes_ > kPageBytes ? warm_bytes_ - kPageBytes : 0;
      continue;
    }
    starved_ = false;
    warm_bytes_ = 0;
    // Pages of released regions that no region promises any more go back to
    // the driver, on this thread only: a release may wait for the device.
    const std::size_t keep =
        StateLedger::Process().UnmappedBytes() / kPageBytes;
    if (jobs_.empty() && free_.size() + recycled_.size() > keep) {
      auto& list = recycled_.empty() ? free_ : recycled_;
      const auto handle = list.back();
      list.pop_back();
      StateLedger::Process().BeginRelease(kPageBytes);
      lock.unlock();
      // A page the cache lent goes back to it: the cache still maps it, so
      // releasing it to the driver would free nothing.
      if (!ReturnHome(handle))
        (void)hipMemRelease(handle);
      StateLedger::Process().EndRelease(kPageBytes);
      lock.lock();
      continue;
    }
    idle_.notify_all();
    // Regions notify when they reserve or release; the timeout covers
    // mapped bytes that change the target without a notification, and an
    // open refault window is checked at its own pace (CheckRefaults).
    const bool window = window_reclaimed_ > 0;
    auto wait_duration =
        window ? kRefaultCheck : std::chrono::milliseconds(1000);
    if (pressure_paused) {
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              pressure_paused_until_ - now) +
          std::chrono::milliseconds(1);
      wait_duration = std::min(wait_duration, remaining);
    }
    wake_.wait_for(lock, wait_duration, [&] {
      return stop_ || !jobs_.empty() || (!window && window_reclaimed_ > 0) ||
             (pressure_paused &&
              pressure_paused_until_ == Clock::time_point{}) ||
             (!pressure_paused &&
              free_.size() + recycled_.size() < TargetFreePages());
    });
  }
  idle_.notify_all();
}

}  // namespace gufo::mem
