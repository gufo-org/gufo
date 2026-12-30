// Bounded wait and QoS helpers for the XRT NPU backend.
//
// Header-only with no XRT or Gufo runtime dependencies so it can be used by
// xrt_backend.cpp (which must not bind to Gufo symbols) and unit-tested
// directly on CPU without an NPU device.
#pragma once

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <string_view>
#include <system_error>
#include <thread>

#include "src/platform/npu/interrupted.hpp"

namespace gufo::npu {

/// AMDXDNA_QOS_NORMAL_PRIORITY (0x200) for Linux amdxdna hardware contexts so
/// Gufo shares the XDNA2 NPU fairly alongside co-resident NPU workloads.
inline constexpr std::uint32_t kAmdxdnaQosNormalPriority = 0x200u;

/// Default bounded wait / quiesce ceiling (10 s XDNA2 TDR window).
inline constexpr std::uint64_t kDefaultRunWaitTimeoutMs = 10000u;
inline constexpr std::uint64_t kMinRunWaitTimeoutMs = 1u;
inline constexpr std::uint64_t kMaxRunWaitTimeoutMs = 600000u;

/// Maximum per-call wait slice so wall-clock deadlines hold even when XRT's
/// wait(timeout) masks timeouts under concurrent command completions.
inline constexpr std::uint64_t kMaxWaitSliceMs = 1000u;

/// Whether `error` indicates the driver/platform rejected QoS parameters as
/// unsupported (`EINVAL`, `EOPNOTSUPP`, `ENOTSUP`), as opposed to a transient
/// busy (`EBUSY`) or real xclbin/device failure.
inline bool IsUnsupportedQosError(const std::exception& error) noexcept {
  if (const auto* system = dynamic_cast<const std::system_error*>(&error)) {
    const int code = system->code().value();
    return code == EINVAL || code == EOPNOTSUPP || code == ENOTSUP;
  }
  const std::string_view msg(error.what());
  return msg.find("Invalid argument") != std::string_view::npos ||
         msg.find("Operation not supported") != std::string_view::npos ||
         msg.find("Not supported") != std::string_view::npos ||
         msg.find("not supported") != std::string_view::npos;
}

/// Parses an optional millisecond timeout override (e.g. from
/// `GUFO_NPU_WAIT_TIMEOUT_MS`), falling back to `kDefaultRunWaitTimeoutMs` on
/// null/empty/non-digit input (including negative values) and clamping to
/// `[kMinRunWaitTimeoutMs, kMaxRunWaitTimeoutMs]`.
inline std::uint64_t ParseWaitTimeoutMs(const char* env_value) noexcept {
  if (env_value == nullptr || *env_value == '\0')
    return kDefaultRunWaitTimeoutMs;
  const std::string_view text(env_value);
  for (const char ch : text) {
    if (ch < '0' || ch > '9')
      return kDefaultRunWaitTimeoutMs;
  }
  std::uint64_t parsed = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (error == std::errc::result_out_of_range)
    return kMaxRunWaitTimeoutMs;
  if (error != std::errc{} || end != text.data() + text.size())
    return kDefaultRunWaitTimeoutMs;
  return std::clamp<std::uint64_t>(parsed, kMinRunWaitTimeoutMs,
                                   kMaxRunWaitTimeoutMs);
}

/// Default backoff when `wait_slice` returns immediately in a pending state.
struct DefaultWaitBackoff {
  void operator()() const {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
};

/// Polls `wait_slice(slice)` in bounded slices until the command leaves the
/// pending set (`is_pending(state) == false`) or `timeout` elapses on a
/// monotonic clock. Retries `EINTR` instead of failing a healthy run, and
/// invokes `backoff()` if `wait_slice` returns immediately (< 1 ms elapsed)
/// while still pending so spurious wakeups cannot hot-spin at 100% CPU. If
/// still pending at expiry, performs a final `poll_state()` check; if still
/// pending or if either callback throws a non-`EINTR` error, sets
/// `*stuck = true`.
template<typename Clock = std::chrono::steady_clock, typename WaitSliceFn,
         typename PollStateFn, typename IsPendingFn,
         typename BackoffFn = DefaultWaitBackoff>
int WaitBoundedRun(std::chrono::milliseconds timeout, int timeout_state,
                   WaitSliceFn&& wait_slice, PollStateFn&& poll_state,
                   IsPendingFn&& is_pending, bool* stuck,
                   std::chrono::milliseconds max_slice =
                       std::chrono::milliseconds(kMaxWaitSliceMs),
                   BackoffFn&& backoff = DefaultWaitBackoff{}) {
  if (stuck != nullptr)
    *stuck = false;
  const auto clamped_timeout =
      std::max(timeout, std::chrono::milliseconds(kMinRunWaitTimeoutMs));
  const auto clamped_slice = std::max(max_slice, std::chrono::milliseconds(1));
  const auto deadline = Clock::now() + clamped_timeout;

  try {
    int state = timeout_state;
    for (;;) {
      const auto before = Clock::now();
      if (before >= deadline)
        break;
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline -
                                                                before);
      // xrt::run::wait(0ms) means an infinite blocking wait in XRT, so
      // clamping slice to >= 1ms is load-bearing.
      const auto slice =
          std::clamp(remaining, std::chrono::milliseconds(1), clamped_slice);
      try {
        state = wait_slice(slice);
        if (!is_pending(state))
          return state;
      } catch (const std::exception& e) {
        if (!Interrupted(e))
          throw;
      }
      const auto after = Clock::now();
      if (after < deadline && (after - before) < std::chrono::milliseconds(1))
        backoff();
    }

    RetryInterrupted([&] { state = poll_state(); });
    if (!is_pending(state))
      return state;
    if (stuck != nullptr)
      *stuck = true;
    return timeout_state;
  } catch (...) {
    if (stuck != nullptr)
      *stuck = true;
    throw;
  }
}

}  // namespace gufo::npu
