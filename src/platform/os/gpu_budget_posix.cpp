#include <limits>

#include "src/platform/os/gpu_budget.hpp"

namespace gufo::platform {

// Linux reports no per-process video-memory budget; callers keep the
// runtime's own figures.
std::optional<GpuLocalBudget> QueryGpuLocalBudget(
    std::span<const std::uint8_t, 8>, unsigned) noexcept {
  return std::nullopt;
}

void WidenGpuAddressRange() {}

std::uint64_t GpuAddressReserveLimit() noexcept {
  return std::numeric_limits<std::uint64_t>::max();
}

}  // namespace gufo::platform
