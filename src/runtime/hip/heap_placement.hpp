#ifndef GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
#define GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_

#include <atomic>
#include <cstdint>

namespace gufo::hip {

/// Keep this much free in the device heap for driver command submission.
inline constexpr std::uint64_t kDispatchReserve = 4ull << 30;

/// True when `bytes` can be taken from `free_bytes` and still leave
/// kDispatchReserve.
[[nodiscard]] inline bool HeapFitsAboveReserve(std::uint64_t free_bytes,
                                               std::uint64_t bytes) {
  return bytes <= free_bytes && free_bytes - bytes >= kDispatchReserve;
}

/// GPU memory a device allocation of `bytes` takes from the kernel. The
/// runtime rounds one above 1 MiB up to whole 2 MiB blocks and packs smaller
/// ones together. Measured with ROCm 10.1 on gfx1151.
[[nodiscard]] constexpr std::uint64_t DeviceHeapBytes(std::uint64_t bytes) {
  constexpr std::uint64_t kBlock = 2ull << 20;
  return bytes <= kBlock / 2 ? bytes : (bytes + kBlock - 1) / kBlock * kBlock;
}

/// Memory a managed allocation of `bytes` takes: whole pages.
[[nodiscard]] constexpr std::uint64_t ManagedMemoryBytes(std::uint64_t bytes) {
  constexpr std::uint64_t kPage = 4096;
  return (bytes + kPage - 1) / kPage * kPage;
}

inline std::atomic<std::uint64_t> managed_bytes{0};

/// Notes a managed allocation of `bytes` for the memory need. The kernel does
/// not count it as GPU memory of the process.
inline void CountManaged(std::uint64_t bytes) noexcept {
  managed_bytes.fetch_add(ManagedMemoryBytes(bytes), std::memory_order_relaxed);
}

/// Takes one off again. Only a load's temporary buffers do so; memory that is
/// freed later stays counted.
inline void UncountManaged(std::uint64_t bytes) noexcept {
  managed_bytes.fetch_sub(ManagedMemoryBytes(bytes), std::memory_order_relaxed);
}

/// The managed memory this process has taken for its memory need. A cache is
/// not in it: mem::ReleasableMemory tells that.
[[nodiscard]] inline std::uint64_t ManagedBytes() noexcept {
  return managed_bytes.load(std::memory_order_relaxed);
}

enum class Placement { kMalloc, kManaged };

[[nodiscard]] inline Placement ChooseWeightPlacement(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes) {
  return HeapFitsAboveReserve(free_bytes, total_weight_bytes)
             ? Placement::kMalloc
             : Placement::kManaged;
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
