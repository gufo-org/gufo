#ifndef GUFO_CORE_PLATFORM_GPU_BUDGET_HPP_
#define GUFO_CORE_PLATFORM_GPU_BUDGET_HPP_

#include <cstdint>
#include <optional>
#include <span>

namespace gufo::platform {

/// The OS's accounting of one GPU's local video memory for this process.
struct GpuLocalBudget {
  std::uint64_t budget_bytes{0};
  std::uint64_t usage_bytes{0};
  /// The adapter's dedicated video memory (DXGI's DedicatedVideoMemory): on
  /// an integrated GPU, the RAM the firmware reserves for it (a BIOS carve-out
  /// such as Variable Graphics Memory), which the host does not see. 0 when
  /// unknown.
  std::uint64_t dedicated_bytes{0};
};

/// Budget and current usage of the local memory segment group of the GPU
/// adapter whose LUID is `luid`, on adapter node `node`, for the calling
/// process. Windows asks DXGI once per call and keeps no adapter between
/// calls. The budget is a ceiling for this process: it does not see other
/// processes or pressure on host memory. Returns nullopt when the adapter or
/// the query is unavailable, and always on hosts without such a budget
/// (Linux).
std::optional<GpuLocalBudget> QueryGpuLocalBudget(
    std::span<const std::uint8_t, 8> luid, unsigned node) noexcept;

/// Makes room for the addresses that sessions reserve for their full context.
/// Call before the first HIP call: the runtime reads the setting once. An
/// OCL_SET_SVM_SIZE in the environment stays. Does nothing on Linux.
void WidenGpuAddressRange();

/// Device addresses that reservations may take together. The HIP runtime on
/// Windows places all device memory in one range, 256 GiB by default, and
/// ends the process when a reservation finds no room there, so part of the
/// range stays free for allocations. The largest value on Linux, where the
/// driver refuses instead.
std::uint64_t GpuAddressReserveLimit() noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_GPU_BUDGET_HPP_
