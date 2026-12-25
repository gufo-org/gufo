#ifndef GUFO_MEM_LEDGER_HPP_
#define GUFO_MEM_LEDGER_HPP_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>

namespace gufo::mem {

/// One physical page of demand-mapped state. A single size keeps the pool
/// free of external fragmentation, and 2 MiB pages read as fast as hipMalloc
/// memory (64 KiB pages lose a third of random-gather bandwidth on gfx1151).
inline constexpr std::size_t kPageBytes = std::size_t{2} << 20;

[[nodiscard]] constexpr std::size_t RoundUpToPage(std::size_t bytes) noexcept {
  return (bytes + kPageBytes - 1) / kPageBytes * kPageBytes;
}

struct StateMemoryTotals {
  /// Bytes promised to state regions at their full size, at most the
  /// promise cap.
  std::size_t reserved_bytes{0};
  /// Bytes of those regions backed by physical pages.
  std::size_t mapped_bytes{0};
  /// Physical pages created ahead of use and not mapped yet.
  std::size_t pooled_bytes{0};
  /// Promised bytes the host has not committed yet: reserved minus mapped
  /// minus pooled, less what the RAM cache borrowed; never negative.
  std::size_t outstanding_bytes{0};
  /// RAM-cache pages that are state pool pages, which the cache lends back
  /// to regions on demand.
  std::size_t lendable_bytes{0};
  /// The part of them beyond the cache's own grant, which only exists
  /// because it borrowed promised but unwritten state; at most the
  /// uncommitted promise.
  std::size_t borrowed_bytes{0};
};

/// Process-wide account of demand-mapped state, header-only so a consumer
/// (the host budget, admission queries) needs no link to this package. Sessions
/// promise their full context when created, as before, but only the rows they
/// write take physical pages. Every budget sized from free memory (the RAM
/// cache grant, admission, deferred scratch) subtracts the outstanding bytes,
/// so it sees the same memory it would have seen with the state committed up
/// front: the pages a session may still grow into are never handed to another
/// owner, and the unwritten rows stay free for the kernel instead.
///
/// The RAM cache is the one exception. Its payloads live in pool pages, and
/// it may grow past its own grant into the promised but unwritten state:
/// when a region needs a page and the host is at its floor, the pool takes a
/// page from the cache (evicting what it held) instead of creating one. The
/// borrowed bytes already stand for that promise, so they are not
/// outstanding a second time: every other budget sees what it saw before.
class StateLedger {
public:
  [[nodiscard]] static StateLedger& Process() noexcept {
    static StateLedger ledger;
    return ledger;
  }

  void AddReserved(std::size_t bytes) noexcept { Add(reserved_, bytes); }
  void RemoveReserved(std::size_t bytes) noexcept { Sub(reserved_, bytes); }
  void AddMapped(std::size_t bytes) noexcept { Add(mapped_, bytes); }
  void RemoveMapped(std::size_t bytes) noexcept { Sub(mapped_, bytes); }
  void AddPooled(std::size_t bytes) noexcept { Add(pooled_, bytes); }
  void RemovePooled(std::size_t bytes) noexcept { Sub(pooled_, bytes); }
  void AddLendable(std::size_t bytes) noexcept { Add(lendable_, bytes); }
  void RemoveLendable(std::size_t bytes) noexcept { Sub(lendable_, bytes); }
  /// The RAM cache's own grant: lendable bytes up to it are not borrowed.
  void AddLenderGrant(std::size_t bytes) noexcept { Add(lender_grant_, bytes); }
  void RemoveLenderGrant(std::size_t bytes) noexcept {
    Sub(lender_grant_, bytes);
  }
  [[nodiscard]] std::size_t LenderGrantBytes() const noexcept {
    return lender_grant_.load(std::memory_order_relaxed);
  }
  /// Set once a pool can lend RAM-cache pages to regions; only then may
  /// the cache borrow outstanding state.
  void EnableLending() noexcept {
    lending_.store(true, std::memory_order_relaxed);
  }
  /// Tests only: clears the lending capability so tests can restore process
  /// state.
  void DisableLending() noexcept {
    lending_.store(false, std::memory_order_relaxed);
  }
  [[nodiscard]] bool LendingEnabled() const noexcept {
    return lending_.load(std::memory_order_relaxed);
  }

  /// Caps the bytes sessions may charge (StateAccount), and the promise
  /// every other budget sees, at `bytes`: set when more sessions are
  /// configured at full context than fit (#715). Zero removes the cap.
  void SetPromiseCap(std::size_t bytes) noexcept {
    cap_.store(bytes, std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t PromiseCap() const noexcept {
    return cap_.load(std::memory_order_relaxed);
  }
  /// Charges `bytes` to the sessions' total unless that passes the cap.
  [[nodiscard]] bool TryCharge(std::size_t bytes) noexcept {
    const std::size_t cap = cap_.load(std::memory_order_relaxed);
    std::size_t current = charged_.load(std::memory_order_relaxed);
    do {
      if (cap != 0 && (current > cap || bytes > cap - current))
        return false;
    } while (!charged_.compare_exchange_weak(current, current + bytes,
                                             std::memory_order_relaxed));
    return true;
  }
  void Uncharge(std::size_t bytes) noexcept { Sub(charged_, bytes); }
  [[nodiscard]] std::size_t ChargedBytes() const noexcept {
    return charged_.load(std::memory_order_relaxed);
  }
  /// Bytes sessions may still charge; the maximum without a cap.
  [[nodiscard]] std::size_t ChargeableBytes() const noexcept {
    const std::size_t cap = cap_.load(std::memory_order_relaxed);
    if (cap == 0)
      return static_cast<std::size_t>(-1);
    const std::size_t charged = charged_.load(std::memory_order_relaxed);
    return cap > charged ? cap - charged : 0;
  }

  [[nodiscard]] StateMemoryTotals Totals() const noexcept {
    const std::size_t cap = cap_.load(std::memory_order_relaxed);
    const std::size_t reserved = reserved_.load(std::memory_order_relaxed);
    StateMemoryTotals totals{
        .reserved_bytes = cap != 0 ? std::min(reserved, cap) : reserved,
        .mapped_bytes = mapped_.load(std::memory_order_relaxed),
        .pooled_bytes = pooled_.load(std::memory_order_relaxed),
        .lendable_bytes = lendable_.load(std::memory_order_relaxed),
    };
    const std::size_t committed = totals.mapped_bytes + totals.pooled_bytes;
    const std::size_t promised = totals.reserved_bytes > committed
                                     ? totals.reserved_bytes - committed
                                     : 0;
    const std::size_t grant = lender_grant_.load(std::memory_order_relaxed);
    const std::size_t beyond =
        totals.lendable_bytes > grant ? totals.lendable_bytes - grant : 0;
    totals.borrowed_bytes = std::min(beyond, promised);
    totals.outstanding_bytes = promised - totals.borrowed_bytes;
    return totals;
  }
  /// Outstanding bytes the RAM cache may borrow: zero unless pages can be
  /// lent back to regions.
  [[nodiscard]] std::size_t BorrowableBytes() const noexcept {
    return LendingEnabled() ? OutstandingBytes() : 0;
  }
  [[nodiscard]] std::size_t OutstandingBytes() const noexcept {
    return Totals().outstanding_bytes;
  }
  /// Reads the free bytes of GPU memory that is not host RAM, which state
  /// pages fill before any host page. Set by the page pool on hosts that have
  /// it (platform::DevicePagesUseHostMemory is false).
  using DedicatedFree = std::uint64_t (*)() noexcept;
  void SetDedicatedFree(DedicatedFree free) noexcept {
    dedicated_free_.store(free, std::memory_order_relaxed);
  }
  /// True when state pages fill GPU memory that is not host RAM.
  [[nodiscard]] bool UsesDedicatedMemory() const noexcept {
    return dedicated_free_.load(std::memory_order_relaxed) != nullptr;
  }
  /// The outstanding bytes that will take host RAM, which the host budgets
  /// hold back: all of them, unless dedicated GPU memory holds the first.
  [[nodiscard]] std::size_t HostOutstandingBytes() const noexcept {
    const std::size_t outstanding = OutstandingBytes();
    const auto free = dedicated_free_.load(std::memory_order_relaxed);
    if (outstanding == 0 || free == nullptr)
      return outstanding;
    const std::uint64_t dedicated = free();
    return outstanding > dedicated
               ? outstanding - static_cast<std::size_t>(dedicated)
               : 0;
  }
  /// Reserved bytes not mapped yet, pooled or not: what the pool may still
  /// create pages for without committing more than the regions promised.
  [[nodiscard]] std::size_t UnmappedBytes() const noexcept {
    const std::size_t cap = cap_.load(std::memory_order_relaxed);
    std::size_t reserved = reserved_.load(std::memory_order_relaxed);
    if (cap != 0)
      reserved = std::min(reserved, cap);
    const std::size_t mapped = mapped_.load(std::memory_order_relaxed);
    return reserved > mapped ? reserved - mapped : 0;
  }

private:
  static void Add(std::atomic<std::size_t>& value, std::size_t bytes) noexcept {
    value.fetch_add(bytes, std::memory_order_relaxed);
  }
  static void Sub(std::atomic<std::size_t>& value, std::size_t bytes) noexcept {
    value.fetch_sub(bytes, std::memory_order_relaxed);
  }
  std::atomic<std::size_t> reserved_{0};
  std::atomic<std::size_t> mapped_{0};
  std::atomic<std::size_t> pooled_{0};
  std::atomic<std::size_t> lendable_{0};
  std::atomic<std::size_t> lender_grant_{0};
  std::atomic<std::size_t> cap_{0};
  std::atomic<std::size_t> charged_{0};
  std::atomic<bool> lending_{false};
  std::atomic<DedicatedFree> dedicated_free_{nullptr};
};

/// Borrowable state a host can back from `available` memory above `floor`.
[[nodiscard]] inline std::size_t BorrowableAboveFreeFloor(
    std::size_t borrowable, std::uint64_t available,
    std::uint64_t floor) noexcept {
  if (borrowable == 0 || available <= floor)
    return 0;
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(borrowable, available - floor));
}

/// `available` less the state the host has promised but not committed.
[[nodiscard]] inline std::uint64_t LessOutstanding(
    std::uint64_t available) noexcept {
  const std::uint64_t outstanding = StateLedger::Process().OutstandingBytes();
  return available > outstanding ? available - outstanding : 0;
}

/// MemAvailable minus CmaFree from /proc/meminfo text, in bytes. Free CMA
/// pages count as available but hold only movable pages, never GPU memory.
[[nodiscard]] std::optional<std::uint64_t> ParseMeminfoAvailable(
    std::string_view meminfo);

/// MemFree minus CmaFree from /proc/meminfo text, in bytes.
[[nodiscard]] std::optional<std::uint64_t> ParseMeminfoFree(
    std::string_view meminfo);

/// Free host pages, without the page cache MemAvailable also counts:
/// MemFree minus CmaFree where /proc/meminfo exists, else
/// HostAvailableBytes(). A 2 MiB page made beyond them comes from reclaim
/// and compaction, and compaction that touches GPU-visible pages evicts the
/// process's GPU queues (measured: 2,335 compaction stalls and 4.6 s of
/// evictions with MemAvailable at 20 GB but 2-4 GB free). Serving creates
/// state pages only above the floor of these.
[[nodiscard]] std::uint64_t HostFreeBytes();

/// Bytes in free blocks of at least `kPageBytes` from /proc/buddyinfo text
/// (order 9 and up with 4 KiB pages), over all zones.
[[nodiscard]] std::optional<std::uint64_t> ParseBuddyinfoPageBlocks(
    std::string_view buddyinfo);

/// Default host RAM the cache leaves to the OS and other processes.
inline constexpr std::uint64_t kDefaultHostReserveBytes = std::uint64_t{4}
                                                          << 30;
namespace detail {
// The reserve changes at startup. Keep its presence and all 64 value bits
// together so readers also see a coherent setting during reconfiguration.
struct HostReserve {
  std::mutex mutex;
  std::optional<std::uint64_t> bytes;
};
inline HostReserve& ConfiguredHostReserve() noexcept {
  static HostReserve reserve;
  return reserve;
}
}  // namespace detail
[[nodiscard]] inline bool HostReserveConfigured() noexcept {
  auto& reserve = detail::ConfiguredHostReserve();
  const std::lock_guard lock(reserve.mutex);
  return reserve.bytes.has_value();
}
[[nodiscard]] inline std::uint64_t HostReserveBytes() noexcept {
  auto& reserve = detail::ConfiguredHostReserve();
  const std::lock_guard lock(reserve.mutex);
  return reserve.bytes.value_or(kDefaultHostReserveBytes);
}
/// Sets the process reserve before a model loads. Nullopt restores the default.
inline void SetHostReserveBytes(std::optional<std::uint64_t> bytes) noexcept {
  auto& reserve = detail::ConfiguredHostReserve();
  const std::lock_guard lock(reserve.mutex);
  reserve.bytes = bytes;
}

/// Free pages state memory leaves while serving: the background floor plus
/// the larger of 4 GiB and HostReserveBytes(). A smaller reserve keeps the
/// 4 GiB: the floor guards free pages against compaction, not the reserve.
/// Disk-tier writes fill free pages with page cache (7-8 GB in a round of four
/// agents), and with 7-9 GB free the kernel's page migration evicted the GPU
/// queues for about 1 s per round (11-15 GB free: none).
[[nodiscard]] std::uint64_t HostFreeFloorBytes();

/// Whether `bytes` of 2 MiB pages can be made from free blocks as they are:
/// free pages stay above HostFreeFloorBytes() and free 2 MiB blocks cover
/// them with a margin. Free pages alone are not enough: fragmented, they still
/// need compaction (measured with 7-9 GB free: hundreds of compaction stalls
/// and GPU queue evictions). Without /proc/buddyinfo, free pages decide.
[[nodiscard]] bool CanCreatePagesWithoutReclaim(std::uint64_t bytes);

/// Host memory the kernel can hand out without reclaiming anything that
/// matters: MemAvailable minus CmaFree where /proc/meminfo exists, else the
/// platform's physical-available figure. Not reduced by outstanding state.
[[nodiscard]] std::uint64_t HostAvailableBytes();

/// Borrowable state that host memory above HostFreeFloorBytes() can back
/// with state pages at load, and the floor measured with it. Zero without
/// lending or below the floor.
struct UsableBorrow {
  std::size_t bytes{};
  std::uint64_t host_free_floor_bytes{};
};
[[nodiscard]] UsableBorrow UsableBorrowForHost(std::size_t borrowable);

/// Tests only. While one is alive on a thread, HostAvailableBytes() and
/// HostFreeFloorBytes() on that thread return these figures instead of
/// reading the host; other threads are unaffected.
class HostBudgetTesting {
public:
  HostBudgetTesting(std::uint64_t available_bytes,
                    std::uint64_t free_floor_bytes) noexcept;
  ~HostBudgetTesting();
  HostBudgetTesting(const HostBudgetTesting&) = delete;
  HostBudgetTesting& operator=(const HostBudgetTesting&) = delete;
  std::uint64_t available_bytes;
  std::uint64_t free_floor_bytes;

private:
  const HostBudgetTesting* previous_;
};

/// The counter `name` from /proc/vmstat text, e.g. "workingset_refault_file".
[[nodiscard]] std::optional<std::uint64_t> ParseVmstatCounter(
    std::string_view vmstat, std::string_view name);

/// Bytes of file pages the kernel read back soon after evicting them
/// (workingset_refault_file times the page size), cumulative since boot.
/// Reclaim that evicts page cache still in use shows up here within a
/// second or two; cache no one reads again never does. Empty without
/// /proc/vmstat.
[[nodiscard]] std::optional<std::uint64_t> HostRefaultedFileBytes();

/// Free host memory below which no 2 MiB page is created in the background.
/// Creating order-9 pages with a few GiB free forces direct compaction, and
/// every compaction pass that touches GPU-visible pages evicts all of the
/// process's GPU queues: prefill ran 10-100x slower for seconds at a time
/// with 3.3 GB free on a 125 GB host. One sixteenth of RAM, 4-8 GiB.
[[nodiscard]] inline std::uint64_t BackgroundFloorBytes(
    std::uint64_t total_bytes) noexcept {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  return std::clamp<std::uint64_t>(total_bytes / 16, 4 * kGiB, 8 * kGiB);
}

/// BackgroundFloorBytes() of this host's physical memory.
[[nodiscard]] std::uint64_t HostFloorBytes();

/// Whether the GPU heap (`heap_total_bytes`, from hipMemGetInfo; on Linux
/// the GTT limit) reaches host memory less its background floor. State pages
/// the RAM cache borrows are charged to this heap; the pinned host pages it
/// otherwise uses are not. With a GTT limit below host memory the heap runs
/// out first, and borrowed pages are pages graphs and scratch allocations
/// cannot get (measured: 100 GiB heap on 128 GiB, Flash-Next graph
/// instantiation out of memory with 18 MB of heap left).
[[nodiscard]] inline bool HeapCoversHost(
    std::uint64_t heap_total_bytes, std::uint64_t host_total_bytes) noexcept {
  return host_total_bytes != 0 &&
         heap_total_bytes + BackgroundFloorBytes(host_total_bytes) >=
             host_total_bytes;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_LEDGER_HPP_
