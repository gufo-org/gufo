#ifndef GUFO_CORE_PLATFORM_PAGE_PIN_HPP_
#define GUFO_CORE_PLATFORM_PAGE_PIN_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>

namespace gufo::platform {

/// Pins host pages for DMA, reducing request-side page faults. Returns a
/// non-negative pin token, or -1 when pinning is unavailable. The pin owns
/// no memory; callers keep the allocation alive until UnpinHostPages(). On
/// Linux, errno tells why it failed.
int PinHostPages(void* data, std::size_t bytes) noexcept;

/// Releases a pin from PinHostPages(). A negative token is ignored.
void UnpinHostPages(int pin) noexcept;

/// What a trial pin found.
struct HostPinTrial {
  std::size_t bytes{};
  bool pinned{};
  /// The errno of the failed pin; 0 when it was pinned.
  int error{};
  /// This process's locked-memory limit (RLIMIT_MEMLOCK); empty when there is
  /// none.
  std::optional<std::uint64_t> limit_bytes;
};

/// Commits `bytes` of anonymous memory, pins it with PinHostPages() and frees
/// both again. Returns nullopt when nothing could be tried: always on Windows,
/// which has no such pin, and when the memory is not there.
std::optional<HostPinTrial> TryPinHostPages(std::size_t bytes) noexcept;

/// Calls `report` once, for the next PinHostPages() that fails: a trial can
/// pass under a limit too low for the buffers of a model. Never on Windows.
void ReportNextPinFailure(
    void (*report)(const HostPinTrial&) noexcept) noexcept;

/// Keeps the addresses [address, address + bytes) of this process unused, so
/// no later allocation or mapping gets one of them. Needed on Windows, where
/// the device runtime gives registered host memory device addresses that it
/// does not reserve for the CPU, but looks up in every pointer it is given.
/// False when the process already uses one of them. On Linux the runtime
/// reserves them itself, so this does nothing there and returns true.
bool HoldAddresses(const void* address, std::size_t bytes) noexcept;

/// Ends a successful HoldAddresses() of `address`.
void ReleaseHeldAddresses(const void* address) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_PAGE_PIN_HPP_
