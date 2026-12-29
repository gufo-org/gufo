#include <linux/io_uring.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <new>
#include <vector>

#include "src/platform/os/page_pin.hpp"
#include "src/platform/os/pages.hpp"

namespace gufo::platform {
namespace {

std::atomic<void (*)(const HostPinTrial&) noexcept> next_failure{nullptr};

HostPinTrial Trial(std::size_t bytes, int error) noexcept {
  HostPinTrial trial{
      .bytes = bytes, .pinned = error == 0, .error = error, .limit_bytes = {}};
  rlimit limit{};
  if (getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY)
    trial.limit_bytes = limit.rlim_cur;
  return trial;
}

int Failed(std::size_t bytes, int error) noexcept {
  if (const auto report = next_failure.exchange(nullptr))
    report(Trial(bytes, error));
  errno = error;
  return -1;
}

}  // namespace

int PinHostPages(void* data, std::size_t bytes) noexcept {
  if (data == nullptr || bytes == 0)
    return -1;
  // Bound each kernel pinning range so request-side CPU page faults can
  // progress between ranges. One ring still owns the complete allocation.
  constexpr std::size_t max_buffer = 8ULL << 20;
  std::vector<iovec> ranges;
  try {
    for (std::size_t offset = 0; offset < bytes;) {
      const auto length = std::min(max_buffer, bytes - offset);
      ranges.push_back({static_cast<std::byte*>(data) + offset, length});
      offset += length;
    }
  } catch (const std::bad_alloc&) {
    return Failed(bytes, ENOMEM);
  }
  io_uring_params parameters{};
  const int ring = syscall(SYS_io_uring_setup, 1, &parameters);
  if (ring < 0)
    return Failed(bytes, errno);
  if (syscall(SYS_io_uring_register, ring, IORING_REGISTER_BUFFERS,
              ranges.data(), ranges.size()) == 0)
    return ring;
  const int error = errno;
  close(ring);
  return Failed(bytes, error);
}

void UnpinHostPages(int pin) noexcept {
  if (pin >= 0) {
    (void)syscall(SYS_io_uring_register, pin, IORING_UNREGISTER_BUFFERS,
                  nullptr, 0);
    close(pin);
  }
}

std::optional<HostPinTrial> TryPinHostPages(std::size_t bytes) noexcept {
  void* data = CommitZeroedPages(bytes);
  if (data == nullptr)
    return std::nullopt;
  const int pin = PinHostPages(data, bytes);
  const auto trial = Trial(bytes, pin < 0 ? errno : 0);
  UnpinHostPages(pin);
  ReleaseCommittedPages(data, bytes);
  return trial;
}

void ReportNextPinFailure(
    void (*report)(const HostPinTrial&) noexcept) noexcept {
  next_failure = report;
}

bool HoldAddresses(const void*, std::size_t) noexcept {
  return true;
}

void ReleaseHeldAddresses(const void*) noexcept {}

}  // namespace gufo::platform
