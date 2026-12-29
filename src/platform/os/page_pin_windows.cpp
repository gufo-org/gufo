#include "src/platform/os/page_pin.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace gufo::platform {
namespace {

// Reservations start on an allocation granularity boundary (64 KiB).
void* ReservationBase(const void* address) noexcept {
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  const auto value = reinterpret_cast<std::uintptr_t>(address);
  return reinterpret_cast<void*>(value - value % info.dwAllocationGranularity);
}

}  // namespace

// Windows exposes no io_uring-style register-pinned-buffer facility; HIP
// registration alone retains the allocation.
int PinHostPages(void*, std::size_t) noexcept {
  return -1;
}

void UnpinHostPages(int) noexcept {}

std::optional<HostPinTrial> TryPinHostPages(std::size_t) noexcept {
  return std::nullopt;
}

void ReportNextPinFailure(void (*)(const HostPinTrial&) noexcept) noexcept {}

bool HoldAddresses(const void* address, std::size_t bytes) noexcept {
  void* const base = ReservationBase(address);
  const auto offset = static_cast<std::size_t>(
      static_cast<const char*>(address) - static_cast<const char*>(base));
  return VirtualAlloc(base, offset + bytes, MEM_RESERVE, PAGE_NOACCESS) !=
         nullptr;
}

void ReleaseHeldAddresses(const void* address) noexcept {
  VirtualFree(ReservationBase(address), 0, MEM_RELEASE);
}

}  // namespace gufo::platform
