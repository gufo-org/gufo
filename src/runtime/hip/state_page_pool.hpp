#ifndef GUFO_CORE_HIP_STATE_PAGE_POOL_HPP_
#define GUFO_CORE_HIP_STATE_PAGE_POOL_HPP_

#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/runtime/mem/ledger.hpp"

namespace gufo::mem {

class Region;
/// The copies and clears one thread queued on a pool (PagePool): how many
/// have not run, been given up or dropped yet, and whether one was given up
/// since that thread last learned of it.
struct QueuedWorkOwner;

/// Something that holds pool pages it can give up: the RAM cache, whose
/// payloads live in pool pages. Lend() frees up to `pages` of them (evicting
/// what they held) and appends their handles; they stay mapped where the
/// lender keeps them, unused until TakeBack(). The pool maps them into
/// regions as they are, so lending a page is a map, never an unmap: no
/// device drain and no page creation under memory pressure.
class PageLender {
public:
  virtual ~PageLender() = default;
  virtual std::size_t Lend(
      std::size_t pages, std::vector<hipMemGenericAllocationHandle_t>& out) = 0;
  /// A lent page a region no longer maps. False when the lender cannot take
  /// it (it is shutting down); the pool then keeps the page.
  virtual bool TakeBack(hipMemGenericAllocationHandle_t handle) = 0;
};

struct PagePoolStats {
  std::size_t free_pages{0};
  std::size_t pages_in_use{0};
  /// Fewer free pages than the low watermark, and the pool's thread found no
  /// way to add any when it last tried: the host is below its floor and no
  /// lender gave a page.
  bool starved{false};
  /// Pages created on a caller's thread because the pool was empty.
  std::size_t created_on_demand{0};
  /// Pages created by the pool thread.
  std::size_t created_ahead{0};
  /// Background creations skipped because the host was below its floor.
  std::size_t skipped_below_floor{0};
  /// Pages created beyond the free 2 MiB blocks, by reclaim.
  std::size_t created_by_reclaim{0};
  /// Times reclaim stopped because the page cache it evicted was read back.
  std::size_t reclaim_brakes{0};
  /// Pages the RAM cache lent to regions, and pages back with it.
  std::size_t lent{0};
  std::size_t returned{0};
  /// Copies and clears queued, or taken by a SettleRemaps() that has not
  /// finished them.
  std::size_t fixups{0};
  /// Scratch aliases mapped as copy sources, until a SettleRemaps() unmaps
  /// them, and the source pages held until then.
  std::size_t aliases{0};
  std::size_t held_sources{0};
  /// AliasesForCopy() calls waiting for other threads' aliases now.
  std::size_t alias_waits{0};
};

/// Physical 2 MiB pages of one device, created ahead of use and never freed
/// while serving. hipMemCreate costs 50-80 us idle and 150-310 ms under
/// memory pressure; mapping a pooled page costs about 8 us. Releasing a
/// mapping waits for all in-flight GPU work, so pages go back to the pool,
/// not to the driver.
///
/// One thread per pool creates pages while free host pages stay above the
/// background floor, and maps rows ahead of each region's frontier, so the
/// scheduler normally finds its rows mapped and makes no HIP call. Below the
/// floor it takes pages the RAM cache lends before it creates any: a new
/// page then comes from reclaim and compaction. Reclaim stops for a while
/// once the cache it evicted is read back (workingset refaults): that cache
/// held files in use, and the pool then gives back its pages beyond the high
/// watermark. Cache no one reads again stays evicted. The pool
/// never holds more free pages than regions have promised but not mapped:
/// with demand mapping, the host never commits more than it did with all
/// state allocated up front.
class PagePool {
public:
  /// The process's pool for `device`, or null when the device has no
  /// virtual memory management (regions then allocate their full size).
  [[nodiscard]] static std::shared_ptr<PagePool> ForDevice(int device);

  /// `may_create(bytes)`: pages can be made from free 2 MiB blocks without
  /// reclaim. `host_available` reads MemAvailable. `refaulted` reads the
  /// host's cumulative refaulted file bytes (mem::HostRefaultedFileBytes);
  /// empty, or returning nothing, means no brake on reclaim.
  PagePool(int device, std::function<bool(std::uint64_t)> may_create,
           std::function<std::uint64_t()> host_available,
           std::uint64_t floor_bytes,
           std::function<std::optional<std::uint64_t>()> refaulted = {});
  ~PagePool();
  PagePool(const PagePool&) = delete;
  PagePool& operator=(const PagePool&) = delete;

  /// A page from the pool, else a new one created here. False when the
  /// driver has no memory left. `*recycled` is set when the page held
  /// another region's rows: new pages are zero, recycled ones are not.
  /// Background map-ahead passes `clear_pressure_pause = false` so it does
  /// not cancel a post-ReleaseFree refill pause.
  [[nodiscard]] bool Acquire(hipMemGenericAllocationHandle_t* handle,
                             bool* recycled, bool clear_pressure_pause = true);
  /// A stream of the pool's own for zeroing recycled pages, created once.
  [[nodiscard]] hipStream_t ZeroStream();
  /// Returns a page no region maps any more. One a scratch alias still maps
  /// (AliasForCopy()) comes back once that alias is unmapped.
  void Release(hipMemGenericAllocationHandle_t handle);
  /// Maps `rows` of `region` on the pool thread. Requests for the same
  /// region coalesce; the larger target wins.
  void MapAhead(const std::shared_ptr<Region>& region, std::size_t rows);
  /// Clamps or drops any queued or in-flight MapAhead job for `region` past
  /// `max_rows`.
  void CancelMapAhead(const Region* region, std::size_t max_rows);
  /// Creates up to `bytes` more pages ahead of use, while the host stays
  /// above the floor. Called when regions are reserved, so the expected working
  /// set is created at load, before memory fragments.
  void Warm(std::size_t bytes);
  /// Blocks until queued map-ahead work has finished. For tests.
  void Drain();
  /// Stops the pool thread; pages stay where they are. At process exit.
  void Stop();

  /// Whether pages can back a CPU view (exported as device-memory files),
  /// which RAM-cache payloads need, and the GPU heap covers host memory
  /// (mem::HeapCoversHost), so the cache may borrow them.
  [[nodiscard]] bool exportable() const noexcept { return exportable_; }
  /// A new page for a lender, never one of the free pages (the regions'
  /// working set). Made from free 2 MiB blocks above the free floor, or,
  /// with `may_reclaim` (while loading, when a compaction stall costs
  /// nothing), by reclaim while MemAvailable stays above the background
  /// floor and reclaim is not paused by refaults.
  [[nodiscard]] bool AcquireForLender(hipMemGenericAllocationHandle_t* handle,
                                      bool may_reclaim);
  /// Takes back a page that is mapped nowhere (any more) and was not
  /// acquired through Acquire(); it is cleared before a region uses it.
  void Recycle(hipMemGenericAllocationHandle_t handle);
  /// Registers a lender; its pages may be lent to regions. A call already in
  /// progress keeps the lender alive; pages it lent stay with the pool.
  void AddLender(const std::shared_ptr<PageLender>& lender);
  void RemoveLender(const PageLender* lender);
  /// Takes up to `pages` pages from lenders into the free pages now. The
  /// pool thread does this while the host is below its floor; callers must
  /// not hold a lender's locks.
  std::size_t Borrow(std::size_t pages);
  /// Records that `handle` belongs to `lender`: when a region releases it,
  /// it returns there instead of to the free pages.
  void SetHome(hipMemGenericAllocationHandle_t handle,
               const std::shared_ptr<PageLender>& lender);
  /// Forgets the lender of a page about to be released to the driver, so a
  /// later page with the same handle value never goes there.
  void ClearHome(hipMemGenericAllocationHandle_t handle);

  [[nodiscard]] const hipMemAllocationProp& prop() const noexcept {
    return prop_;
  }
  [[nodiscard]] const hipMemAccessDesc& access() const noexcept {
    return access_;
  }
  [[nodiscard]] PagePoolStats Stats() const;

  /// Gives up to `bytes` of free pages back to the driver, and so to the
  /// host, and returns the bytes released; the pool makes pages again as
  /// regions need them. Pages that stuck scratch aliases keep come back
  /// first where their unmap now succeeds. Releasing
  /// waits for the device: call it only while no GPU work is in flight.
  std::size_t ReleaseFree(std::size_t bytes);

  // Remaps and what must follow them. Memory mapped at an address that
  // just lost a mapping is not reachable there until a barrier flushed the
  // translations (RemapBarrier): a page that replaces another is filled or
  // cleared only after the barrier. Regions queue that work here;
  // SettleRemaps() runs the barrier once for everything queued, then the work.

  /// A scratch address that maps a page a second time, as the source of a
  /// copy (AliasesForCopy()). QueueCopy() takes it; one that goes out of
  /// scope unqueued is given back. SettleRemaps() unmaps it once its copy
  /// ran, was dropped or it came back.
  class CopySource {
  public:
    CopySource() noexcept = default;
    CopySource(CopySource&& other) noexcept;
    CopySource& operator=(CopySource&& other) noexcept;
    CopySource(const CopySource&) = delete;
    CopySource& operator=(const CopySource&) = delete;
    ~CopySource();
    [[nodiscard]] const std::byte* data() const noexcept { return address_; }
    explicit operator bool() const noexcept { return address_ != nullptr; }
    /// Gives the alias back now, for no copy to read; `keep` holds the page
    /// it maps until SettleRemaps() or UnmapDoneAliases() unmaps it.
    void Return(std::shared_ptr<void> keep = nullptr) noexcept;

  private:
    friend class PagePool;
    CopySource(PagePool* pool, std::byte* address) noexcept
        : pool_(pool), address_(address) {}
    PagePool* pool_{nullptr};
    std::byte* address_{nullptr};
  };
  /// Maps `handles` (at most CopyRunLimit()) a second time, at scratch
  /// addresses, as the sources of copies queued with QueueCopy(), in order:
  /// as many as scratch addresses can be had, all taken at once; none when
  /// the driver refuses a map or the barrier fails. With too few free it
  /// runs the queued copies, which frees theirs, and asks for no more than
  /// the stuck addresses leave, also those that settle made stuck. It then
  /// waits for other threads to give theirs back or queue them, after it
  /// ended this thread's RemapBarrier::Hold()s, and settles again for those
  /// queued, out of `patience` (kAliasWait when null; a write passes one for
  /// all its runs), and takes those free once that ran out. Its first settle,
  /// which may wait for another thread's, is not part of that. A later one
  /// is: it waits for another thread's only while `patience` lasts and some
  /// aliases are free to take instead, otherwise to the end.
  [[nodiscard]] std::vector<CopySource> AliasesForCopy(
      std::span<const hipMemGenericAllocationHandle_t> handles,
      std::chrono::steady_clock::duration* patience = nullptr);
  /// The most copies one AliasesForCopy() call can serve: the scratch
  /// addresses whose unmap the driver did not refuse.
  [[nodiscard]] std::size_t CopyRunLimit() const;
  /// AliasesForCopy() for one page; empty when it fails.
  [[nodiscard]] CopySource AliasForCopy(hipMemGenericAllocationHandle_t handle);
  /// Unmaps the aliases given back or of dropped copies now, without a
  /// barrier: the device never read them. Call it within this thread's
  /// RemapBarrier::Hold(): an unmap waits for device work in flight.
  void UnmapDoneAliases();
  /// After the barrier: copy one page from `source` (an alias
  /// AliasesForCopy() handed out, not an empty one) to `destination`;
  /// `keep` holds the page `source` maps until then.
  void QueueCopy(std::byte* destination, CopySource source,
                 std::shared_ptr<void> keep);
  /// After the barrier: clear `bytes` at `destination`.
  void QueueClear(std::byte* destination, std::size_t bytes);
  /// Forgets the queued copies and clears into [begin, end): a region calls
  /// it for the pages it unmaps. A SettleRemaps() that runs some of them now
  /// skips those it has not launched yet. It waits for none of that call,
  /// only for a copy or clear into these pages it launched already.
  void DropFixups(const std::byte* begin, const std::byte* end);
  /// Runs the barrier when a remap waits for one (RemapBarrier::Pending())
  /// or work is queued, then the queued work, and waits for it. While
  /// another thread's call runs, it waits for that call only when that may
  /// run this thread's work, a remap is pending or an alias waits to be
  /// unmapped: other threads' work is theirs to wait for. False when the
  /// barrier failed, and then no queued work runs and it waits for the next
  /// call, or when a copy or a clear it ran failed, and then that work is
  /// given up. Work given up in another call (another thread's, or a
  /// SettleBarrier()) fails this thread's next call, when this thread queued
  /// any of it. Ends this thread's RemapBarrier::Hold()s. Call it after a
  /// batch of Region::PrepareWrite() or Region::Restore() calls and before
  /// the device uses those rows, on the thread that runs the model, between
  /// its launches. With no remap pending, no work queued or running in any
  /// thread and no alias left to unmap, it costs two atomic reads and a look
  /// at this thread's list of pools.
  [[nodiscard]] bool SettleRemaps();
  /// For a call within a map, a park or a cache capture that needs only the
  /// barrier (a region that maps a dirty address): runs it when a remap
  /// waits for one (RemapBarrier::Pending()), and none of the queued work,
  /// which waits for its owners' SettleRemaps(). False only when the barrier
  /// failed. Same thread rule; two atomic reads when nothing waits.
  [[nodiscard]] bool SettleBarrier();
  static constexpr std::size_t kScratchPages = 64;
  /// How long a write waits, in all, for other threads' scratch addresses
  /// and the settles after its first that free them: they queue them once
  /// their unmap returned, which waits for the device's work in flight.
  static constexpr std::chrono::milliseconds kAliasWait{250};

  /// Free pages kept for map-ahead and first writes.
  static constexpr std::size_t kLowPages = 256;
  static constexpr std::size_t kHighPages = 512;
  /// The working set created at load: 8 GiB, about 200 ms. Pages beyond the
  /// high watermark are made only while the host keeps twice its free floor:
  /// a 100+ GiB model on a 128 GiB host leaves too little.
  static constexpr std::size_t kWarmCapBytes = std::size_t{8} << 30;
  /// Pages taken from lenders per pass: 128 MiB, a bounded eviction.
  static constexpr std::size_t kBorrowBatchPages = 64;
  /// Refaults are checked this often while pages made by reclaim may still
  /// be given back, for at most kRefaultWindow after the first of them.
  static constexpr std::chrono::milliseconds kRefaultCheck{250};
  static constexpr std::chrono::seconds kRefaultWindow{600};
  /// Reclaim stops once the refaulted bytes reach a quarter of the bytes
  /// reclaimed (at least kRefaultMinBytes, at most kRefaultCapBytes), for
  /// kReclaimPause.
  static constexpr std::uint64_t kRefaultMinBytes = std::uint64_t{32} << 20;
  static constexpr std::uint64_t kRefaultCapBytes = std::uint64_t{512} << 20;
  static constexpr std::chrono::seconds kReclaimPause{60};
  /// After ReleaseFree() returns pages under host pressure, pause idle
  /// background refill/borrowing so the pool thread does not undo the release
  /// or shed RAM checkpoints on the next idle tick.
  static constexpr std::chrono::seconds kPressureRefillPause{5};

private:
  struct Job {
    std::weak_ptr<Region> region;
    std::size_t rows{0};
    std::uint64_t trim_gen{0};
  };
  struct Fixup {
    std::byte* destination;
    const std::byte* source;  // Null: clear.
    std::size_t bytes;
    std::shared_ptr<void> keep;
    /// The thread that queued it: its next SettleRemaps() fails when the
    /// work is given up after it failed, and waits for it while it runs.
    std::shared_ptr<QueuedWorkOwner> owner;
    /// Dropped (DropFixups()) while a SettleRemaps() had taken it: that call
    /// launches it no more. Launched by that call. Under fixup_mutex_.
    bool cancelled{false};
    bool launched{false};
  };
  /// A scratch address: handed out by AliasForCopy(), read by a queued copy,
  /// or done (its copy ran or was dropped, or it came back) and waiting for
  /// SettleRemaps() to unmap it, with the page it maps held until then.
  /// Stuck: the driver refused its unmap. It is never handed out again
  /// while mapped; a SettleRemaps() that runs work, UnmapDoneAliases() or
  /// ReleaseFree() tries the unmap again. The fast paths do not wait for
  /// it.
  struct Alias {
    enum class State : std::uint8_t { kFree, kHeld, kQueued, kDone, kStuck };
    State state{State::kFree};
    std::shared_ptr<void> keep;
    /// The page it maps, and whether that came back to the pool meanwhile
    /// (Release()): released once the alias is unmapped, and counted as
    /// neither mapped nor pooled until then.
    hipMemGenericAllocationHandle_t handle{};
    bool release{false};
  };
  void Run();
  [[nodiscard]] bool CreatePage(hipMemGenericAllocationHandle_t* handle);
  [[nodiscard]] std::size_t TargetFreePages();
  /// Borrows when fewer than `pages` are free and the host is near its
  /// floor. Pool thread only, without the pool lock.
  void BorrowBelowFloor(std::size_t pages);
  /// Sends a page with a home back to it. Called without the pool lock.
  [[nodiscard]] bool ReturnHome(hipMemGenericAllocationHandle_t handle);
  /// Done or stuck, holding no page of its own, and its mapped page not
  /// come back yet: Release() looks for these.
  [[nodiscard]] static bool Bare(const Alias& alias) noexcept;
  /// Stores unfinished_ and bare_aliases_, under fixup_mutex_.
  void CountFixups();
  /// The scratch slot of `address`, kScratchPages for any other address.
  [[nodiscard]] std::size_t SlotOf(const std::byte* address) const;
  /// The alias at `address`, or null; under fixup_mutex_.
  [[nodiscard]] Alias* AliasAt(const std::byte* address);
  /// The scratch addresses not stuck; under fixup_mutex_.
  [[nodiscard]] std::size_t UsableSlots() const;
  /// Marks an alias done, holding `keep`; under fixup_mutex_.
  static void AliasDone(Alias& alias, std::shared_ptr<void> keep);
  /// Gives back an alias no copy will read (CopySource::Return()); `keep`
  /// holds the page it maps until it is unmapped. Ignored for an address
  /// that is not a handed-out alias.
  void ReturnAlias(const std::byte* alias, std::shared_ptr<void> keep);
  /// Lets go of a copy or clear that will not run; under fixup_mutex_. The
  /// alias of a copy still maps its source page: it holds that page until
  /// it is unmapped. Other pages it held go into `released`.
  void Forget(Fixup& fixup, std::vector<std::shared_ptr<void>>& released);
  /// SettleRemaps() with `report`. Without, for AliasesForCopy(): it waits
  /// for another thread's call, up to `patience` when given (true then,
  /// with nothing run, once that ran out), runs every queued copy and
  /// reports nothing.
  [[nodiscard]] bool Settle(
      bool report,
      const std::chrono::steady_clock::duration* patience = nullptr);
  /// Unmaps the aliases marked in `unmap` at `scratch`, one call per run of
  /// neighbours, and returns those that are unmapped: a run whose unmap
  /// fails is tried again page by page, and a page the driver says has
  /// nothing mapped any more counts as unmapped.
  [[nodiscard]] std::bitset<kScratchPages> UnmapAliases(
      std::byte* scratch, const std::bitset<kScratchPages>& unmap) const;
  /// The done and the stuck aliases; under fixup_mutex_.
  [[nodiscard]] std::bitset<kScratchPages> DoneAliases() const;
  /// What FreeAliases() lets go, released when this goes out of scope,
  /// after the caller's locks: what the aliases held, and the pages that
  /// came back to the pool while an alias mapped them.
  struct Freed {
    explicit Freed(PagePool& owner) : pool(owner) {}
    Freed(const Freed&) = delete;
    Freed& operator=(const Freed&) = delete;
    ~Freed();
    PagePool& pool;
    std::vector<std::shared_ptr<void>> sources;
    std::vector<hipMemGenericAllocationHandle_t> pages;
  };
  /// Frees the slots marked in `unmapped`, moving what they held into
  /// `freed`, and marks the others of `tried` stuck, keeping what they hold;
  /// under fixup_mutex_.
  void FreeAliases(const std::bitset<kScratchPages>& tried,
                   const std::bitset<kScratchPages>& unmapped, Freed& freed);

  using Clock = std::chrono::steady_clock;

  /// Whether a page may be made by reclaim now: MemAvailable above the
  /// floor and no refault pause. With mutex_ held.
  [[nodiscard]] bool MayReclaim(Clock::time_point now);
  /// Counts a page made by reclaim, opening a refault window. With mutex_.
  void NoteReclaimed(Clock::time_point now);
  /// Closes or brakes the refault window; returns the pages beyond the high
  /// watermark to give back after a brake. With mutex_ held.
  [[nodiscard]] std::vector<hipMemGenericAllocationHandle_t> CheckRefaults(
      Clock::time_point now);

  int device_;
  std::function<bool(std::uint64_t)> may_create_;
  std::function<std::uint64_t()> host_available_;
  std::uint64_t floor_bytes_;
  std::function<std::optional<std::uint64_t>()> refaulted_;
  hipMemAllocationProp prop_{};
  hipMemAccessDesc access_{};

  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable idle_;
  std::vector<hipMemGenericAllocationHandle_t> free_;
  /// Released by a region; handed out before new pages.
  std::vector<hipMemGenericAllocationHandle_t> recycled_;
  hipStream_t zero_stream_{nullptr};
  /// One SettleRemaps() at a time; never held with mutex_.
  std::timed_mutex settle_mutex_;
  mutable std::mutex fixup_mutex_;
  std::vector<Fixup> fixups_;
  /// The fixups a SettleRemaps() took from fixups_ and has neither finished
  /// nor queued again. That call changes it under fixup_mutex_; others read
  /// it under fixup_mutex_.
  std::vector<Fixup> taken_;
  /// fixups_, taken_ and the done aliases, stored under fixup_mutex_
  /// (CountFixups()): zero only when SettleRemaps() has no copy or clear to
  /// finish and no alias to unmap but stuck ones. The fast paths of
  /// SettleRemaps() and DropFixups() read it.
  std::atomic<std::size_t> unfinished_{0};
  /// The done aliases, stored with unfinished_.
  std::atomic<std::size_t> done_aliases_{0};
  /// Wakes AliasesForCopy() when an alias comes back, is queued or freed;
  /// with fixup_mutex_.
  std::condition_variable alias_change_;
  /// AliasesForCopy() calls waiting on alias_change_; with fixup_mutex_.
  std::size_t alias_waits_{0};
  /// The Bare() aliases, stored with unfinished_: Release() looks for one
  /// that maps its page only while there are any.
  std::atomic<std::size_t> bare_aliases_{0};
  std::byte* scratch_{nullptr};
  /// Under fixup_mutex_: the scratch addresses.
  std::array<Alias, kScratchPages> aliases_;
  std::unordered_map<const Region*, Job> jobs_;
  const Region* active_job_region_{nullptr};
  std::size_t active_job_max_rows_{0};
  bool exportable_{false};
  /// Lenders, and the lender each lent page belongs to. lender_mutex_ is
  /// never held with mutex_ or during a call into a lender.
  std::mutex lender_mutex_;
  std::vector<std::weak_ptr<PageLender>> lenders_;
  std::unordered_map<hipMemGenericAllocationHandle_t, std::weak_ptr<PageLender>>
      homes_;
  std::size_t lent_{0};
  std::size_t returned_{0};
  std::size_t warm_bytes_{0};
  std::size_t in_use_{0};
  std::size_t created_on_demand_{0};
  std::size_t created_ahead_{0};
  std::size_t skipped_below_floor_{0};
  std::size_t created_by_reclaim_{0};
  std::size_t reclaim_brakes_{0};
  /// The open refault window: bytes reclaimed in it, the refault counter at
  /// its start, when it opened and when it was last checked.
  std::uint64_t window_reclaimed_{0};
  std::uint64_t window_refault_base_{0};
  Clock::time_point window_start_{};
  Clock::time_point window_checked_{};
  Clock::time_point reclaim_paused_until_{};
  Clock::time_point pressure_paused_until_{};
  bool refilling_{false};
  bool starved_{false};
  bool busy_{false};
  bool stop_{false};
  std::thread thread_;
};

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_STATE_PAGE_POOL_HPP_
