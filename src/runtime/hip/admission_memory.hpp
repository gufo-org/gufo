#ifndef GUFO_CORE_HIP_ADMISSION_MEMORY_HPP_
#define GUFO_CORE_HIP_ADMISSION_MEMORY_HPP_

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <string_view>

#include "src/platform/os/gpu_budget.hpp"
#include "src/runtime/hip/arch.hpp"

namespace gufo::hip {

/// The DXGI node index of the adapter behind a HIP device, from the device's
/// luidDeviceNodeMask. One set bit names the node. TheRock 10.0.0 leaves the
/// mask zero on the RDNA 3.5 APUs, which are single-node parts, so a zero mask
/// means node 0 there and on no other architecture. The architecture is the
/// part of `gcn_arch_name` before any feature flags, as in "gfx1151:xnack-":
/// pass the name alone, without the NUL padding that follows it in
/// hipDeviceProp_t::gcnArchName. Several bits, or a zero mask on another
/// architecture, leave no node to query.
[[nodiscard]] inline std::optional<unsigned> DxgiNodeFromMask(
    unsigned node_mask, std::string_view gcn_arch_name) {
  if (node_mask == 0) {
    const std::string_view arch =
        gcn_arch_name.substr(0, gcn_arch_name.find(':'));
    if (arch == kGfx1150 || arch == kGfx1151)
      return 0u;
    return std::nullopt;
  }
  if (!std::has_single_bit(node_mask))
    return std::nullopt;
  return static_cast<unsigned>(std::countr_zero(node_mask));
}

/// Free bytes a state-capacity check may count on. On a Windows iGPU,
/// hipMemGetInfo reports a pool smaller than the video-memory budget the OS
/// grants the process, so weights can leave it empty while the budget still
/// has room. The result is the larger of HIP's figure and the budget left
/// (budget minus usage), the latter capped by the host RAM available above
/// `host_margin`, since that memory is system RAM. Without a budget or a RAM
/// reading, HIP's figure stands. The result is never below `hip_free`.
[[nodiscard]] inline std::uint64_t AdmissionFreeBytes(
    std::uint64_t hip_free, std::optional<platform::GpuLocalBudget> local,
    std::optional<std::uint64_t> host_available, std::uint64_t host_margin) {
  if (!local.has_value() || !host_available.has_value())
    return hip_free;
  const auto saturating_subtract = [](std::uint64_t value,
                                      std::uint64_t amount) {
    return value > amount ? value - amount : std::uint64_t{0};
  };
  const std::uint64_t budget_left =
      saturating_subtract(local->budget_bytes, local->usage_bytes);
  const std::uint64_t host_left =
      saturating_subtract(*host_available, host_margin);
  return std::max(hip_free, std::min(budget_left, host_left));
}

/// Whether memory that lasts, such as a streamed model's expert cache, belongs
/// in the integrated GPU's dedicated memory rather than in host RAM: the
/// firmware reserved more for the GPU (`dedicated`, 0 when unknown) than the
/// host has available. A Strix Halo under Windows with 96 GiB of its 128 set
/// aside for the GPU leaves the host about 17 GiB. Only where device memory
/// is not host memory (platform::DevicePagesUseHostMemory is false).
[[nodiscard]] inline bool PrefersDedicatedMemory(
    std::uint64_t dedicated, std::uint64_t host_available) noexcept {
  return dedicated > host_available;
}

/// Free bytes of the device heap's dedicated part. Windows reports a heap of
/// the dedicated memory plus part of host RAM (`hip_total` above
/// `dedicated`) and fills the dedicated part first, so the dedicated memory
/// left is HIP's free figure less that shared part. Without a dedicated size
/// (0), or one that covers the heap, HIP's figure stands.
[[nodiscard]] inline std::uint64_t DedicatedFreeBytes(
    std::uint64_t hip_free, std::uint64_t hip_total,
    std::uint64_t dedicated) noexcept {
  if (dedicated == 0 || dedicated >= hip_total)
    return hip_free;
  const std::uint64_t shared = hip_total - dedicated;
  return hip_free > shared ? hip_free - shared : 0;
}

/// Host RAM kept out of the state capacity on such a GPU. On a Strix Halo under
/// Windows, a Flash-Next session costs about its state and lazy scratch, so one
/// admitted at the limit leaves the OS about this much, more than the 4 GiB an
/// explicit host cache limit leaves (kHostSnapshotHeadroomBytes).
inline constexpr std::uint64_t kAdmissionHostMarginBytes =
    (std::uint64_t{11} << 30) / 2;

/// Host RAM kept free of discrete-GPU KV GTT spillover (OS, page cache, host
/// buffers).
inline constexpr std::uint64_t kDiscreteGttHostReserveBytes = std::uint64_t{16}
                                                              << 30;

/// Upper bound on overflow KV state bytes admitted into host-mapped GTT on a
/// discrete GPU.
inline constexpr std::uint64_t kDiscreteGttMaxSpillBytes = std::uint64_t{48}
                                                           << 30;

/// Host-pinned GTT bytes a discrete GPU may spill overflow KV state regions
/// into once VRAM is full, leaving `host_reserve` of available host RAM and
/// capping at half of physical RAM (Linux amdgpu's default GTT limit) and
/// `max_spill`.
[[nodiscard]] inline std::uint64_t DiscreteGttSpillBytes(
    std::uint64_t host_available, std::uint64_t host_total,
    std::uint64_t host_reserve = kDiscreteGttHostReserveBytes,
    std::uint64_t max_spill = kDiscreteGttMaxSpillBytes) noexcept {
  if (host_available <= host_reserve || host_total == 0)
    return 0;
  const std::uint64_t above_reserve = host_available - host_reserve;
  const std::uint64_t gtt_cap = std::min(host_total / 2, max_spill);
  return std::min(above_reserve, gtt_cap);
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_ADMISSION_MEMORY_HPP_
