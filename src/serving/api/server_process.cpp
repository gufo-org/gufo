#include "src/serving/api/server_process.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string_view>

#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

std::atomic<int> shutdown_signal{0};
static_assert(std::atomic<int>::is_always_lock_free);

void RequestShutdown(int signal) noexcept {
  // A signal may arrive on any model/HTTP worker. Only a lock-free atomic
  // operation belongs here; the server polls it and does the rest.
  shutdown_signal.store(signal, std::memory_order_relaxed);
}

void HandleSignals(bool on) noexcept {
  static std::optional<platform::ShutdownSignalGuard> guard;
  guard.reset();
  if (!on)
    return;
  // Reset before installation: a signal landing between the previous
  // guard's uninstall and this store must not be erased afterwards.
  shutdown_signal.store(0, std::memory_order_relaxed);
  guard.emplace(&RequestShutdown);
}

std::string_view View(GufoHttpSliceView text) {
  return {reinterpret_cast<const char*>(text.data), text.len};
}

}  // namespace

bool ShutdownRequested() noexcept {
  return shutdown_signal.load(std::memory_order_relaxed) != 0;
}

const GufoServerProcess& ServerProcess() noexcept {
  static constexpr GufoServerProcess kProcess{
      .handle_signals = HandleSignals,
      .signal = []() noexcept -> int {
        return shutdown_signal.load(std::memory_order_relaxed);
      },
      .raise_signal = []() noexcept { platform::RaiseShutdownSignal(); },
      .signal_handled = []() noexcept { platform::NotifyShutdownHandled(); },
      .monotonic_us = []() noexcept -> std::int64_t {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
      },
      .log =
          [](std::uint32_t level, GufoHttpSliceView component,
             GufoHttpSliceView text) noexcept {
            Logger::Log(static_cast<LogLevel>(level), View(component),
                        View(text));
          },
  };
  return kProcess;
}

}  // namespace gufo::server
