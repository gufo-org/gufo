#ifndef GUFO_CORE_HIP_SCRATCH_ARENA_HPP_
#define GUFO_CORE_HIP_SCRATCH_ARENA_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace gufo::mem {

/// Pass scratch at fixed addresses whose rows past a resident width take
/// memory only while a wider pass needs them (#952). Buffers are carved at
/// their widest size, so kernel arguments and captured graphs never change.
/// Resident ranges (what narrow passes touch) are backed for the arena's
/// life; MapTransient() backs the other pages of one set, and
/// ReleaseTransient() returns those pages to the driver, not to the state
/// page pool, so the memory is free again for the RAM cache and the rest of
/// the host. Sets (StartSet()) carve the same buffers at several widths in
/// their own addresses, so a pass maps only the width it needs: creating
/// pages costs the driver about 11 ms per GiB.
///
/// Unlike state regions, the arena promises nothing to the state ledger: a
/// caller maps transient pages only when the host has them to spare.
class ScratchArena {
public:
  /// Reserves `capacity` bytes of address space. Null where device memory
  /// is not demand-mapped (no virtual memory management, or device pages
  /// that are not host RAM): callers then allocate their narrow scratch
  /// whole, as before.
  [[nodiscard]] static std::unique_ptr<ScratchArena> Reserve(
      std::size_t capacity, std::string* error);
  ~ScratchArena();
  ScratchArena(const ScratchArena&) = delete;
  ScratchArena& operator=(const ScratchArena&) = delete;

  /// Carves `bytes` at a 2 MiB boundary and backs its first `resident`
  /// bytes now. Null when the reservation is exhausted or a page cannot be
  /// made.
  [[nodiscard]] void* Take(std::size_t bytes, std::size_t resident,
                           std::string* error);
  /// Backs [pointer, pointer + bytes) for the arena's life, for buffers
  /// carved together (sub-buffers of one Take). Runs the remap barrier first
  /// where other pages left these addresses; false when it fails.
  [[nodiscard]] bool MapResident(const void* pointer, std::size_t bytes,
                                 std::string* error);

  /// Starts a transient set: pages carved from here until the next call
  /// belong to it. Pages carved before the first call form set 0. Returns
  /// the new set's index.
  std::size_t StartSet();
  /// Bytes MapTransient(set) maps: the set's carved pages that are not
  /// resident.
  [[nodiscard]] std::size_t transient_bytes(std::size_t set) const noexcept;
  /// The most any one set maps.
  [[nodiscard]] std::size_t transient_bytes() const noexcept;
  [[nodiscard]] std::size_t resident_bytes() const noexcept {
    return resident_pages_ * kPage;
  }
  [[nodiscard]] bool transient_mapped() const noexcept {
    return transient_mapped_;
  }
  /// The set MapTransient() backed; meaningful while transient_mapped().
  [[nodiscard]] std::size_t mapped_set() const noexcept { return mapped_set_; }
  /// Backs every carved page of `set`. False, with nothing changed, while
  /// another set is mapped. On failure nothing stays mapped beyond the
  /// resident pages.
  [[nodiscard]] bool MapTransient(std::string* error, std::size_t set = 0);
  /// Unmaps the transient pages and frees them on a thread of its own:
  /// freeing the 4.6 GiB of a Qwen4-35B-A3B wide set takes the driver about
  /// 7 ms, which launches need not wait for. Unmapping waits for all
  /// in-flight GPU work on the device: call it only where no pass uses them.
  void ReleaseTransient() noexcept;
  /// Waits until the pages ReleaseTransient() let go of are free, before
  /// measuring free memory. Mapping waits for them itself.
  void FinishRelease() noexcept;

  static constexpr std::size_t kPage = std::size_t{2} << 20;

private:
  ScratchArena() = default;
  struct Run {
    std::size_t first{0};
    std::size_t pages{0};
    hipMemGenericAllocationHandle_t handle{};
  };
  [[nodiscard]] bool MapRun(std::size_t first, std::size_t pages, Run* run,
                            std::string* error);
  void UnmapRun(const Run& run) noexcept;

  hipMemAllocationProp prop_{};
  hipMemAccessDesc access_{};
  std::uint8_t* base_{nullptr};
  std::size_t capacity_{0};
  std::size_t used_pages_{0};
  /// One flag per page of the reservation.
  std::vector<bool> resident_;
  std::size_t resident_pages_{0};
  std::vector<Run> resident_runs_;
  std::vector<Run> transient_runs_;
  bool transient_mapped_{false};
  std::size_t mapped_set_{0};
  /// The first page of each set.
  std::vector<std::size_t> set_first_{0};
  /// Frees releasing_, the handles of the last ReleaseTransient(); both
  /// are the caller's again after FinishRelease().
  std::thread releaser_;
  std::vector<hipMemGenericAllocationHandle_t> releasing_;
  /// RemapBarrier::Stamp() of the last ReleaseTransient() that unmapped
  /// rows; before the first, the stamp the addresses were reserved with
  /// (ReserveAddresses()). Pages mapped while it is not clean settle first.
  std::uint64_t released_at_{0};
};

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_SCRATCH_ARENA_HPP_
