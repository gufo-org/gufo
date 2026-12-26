// Trying again when a signal interrupts the opening of the NPU.
//
// A process's first mapping of NPU memory registers it with the kernel's
// memory notifiers, and the kernel gives that up with EINTR when any signal is
// pending for the thread (mm_take_all_locks). It does not restart the call, so
// SA_RESTART on a handler makes no difference. The signal is delivered as the
// call returns, so the next try normally succeeds.
#pragma once

#include <cerrno>
#include <exception>
#include <string_view>
#include <system_error>

namespace gufo::npu {

/// How often an interrupted call is made in all.
inline constexpr int kInterruptedTries = 5;

/// Whether `error` says EINTR: by its error number if it has one, and by the
/// system's text for it only if not.
inline bool Interrupted(const std::exception& error) {
  if (const auto* system = dynamic_cast<const std::system_error*>(&error))
    return system->code().value() == EINTR;
  return std::string_view(error.what()).find("Interrupted system call") !=
         std::string_view::npos;
}

/// Calls `f` again while a signal interrupts it, at most `kInterruptedTries`
/// times in all. Every other error, and the last EINTR, passes through.
template<typename F>
void RetryInterrupted(F&& f) {
  for (int tries = 1;; ++tries) {
    try {
      f();
      return;
    } catch (const std::exception& e) {
      if (tries == kInterruptedTries || !Interrupted(e))
        throw;
    }
  }
}

}  // namespace gufo::npu
