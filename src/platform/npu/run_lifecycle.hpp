// Lifecycle guard for XRT run handles (xrt_backend.cpp).
//
// xrt::run_impl::~run_impl() calls std::abort() if a started run is destroyed
// while incomplete and std::uncaught_exceptions() == 0. Inside the C boundary
// of xrt_backend.cpp, RunWait catches exceptions in Guard() and RunClose
// catches exceptions from its fallback wait(), so std::uncaught_exceptions() is
// always 0 when the Run handle is destroyed. Track whether wait() observed a
// terminal ERT command state and deliberately leak the handle if not, keeping
// a driver error from crashing the process.
#pragma once

#include <memory>

namespace gufo::npu {

/// Whether an XRT `ert_cmd_state` value represents a terminal command state
/// (as opposed to NEW=1, QUEUED=2, RUNNING=3, SUBMITTED=7, or unknown).
[[nodiscard]] constexpr bool IsTerminalRunState(int state) noexcept {
  switch (state) {
    case 4:   // ERT_CMD_STATE_COMPLETED
    case 5:   // ERT_CMD_STATE_ERROR
    case 6:   // ERT_CMD_STATE_ABORT
    case 8:   // ERT_CMD_STATE_TIMEOUT
    case 9:   // ERT_CMD_STATE_NORESPONSE
    case 10:  // ERT_CMD_STATE_SKERROR
    case 11:  // ERT_CMD_STATE_SKCRASHED
      return true;
    default:
      return false;
  }
}

/// Runs `wait()` and records `settled = true` only when `wait()` returns
/// normally with a terminal ERT state. Exceptions propagate to the caller with
/// `settled` unchanged.
template<typename WaitFn>
int WaitRun(bool& settled, WaitFn&& wait) {
  const int state = static_cast<int>(wait());
  if (IsTerminalRunState(state))
    settled = true;
  return state;
}

/// Closes a run handle safely. If the run has not yet settled and has not been
/// waited on, attempts one fallback `wait(*owned)` (swallowing exceptions).
/// Destroys `owned` only if it reached a terminal state; otherwise releases it
/// so XRT's `~run_impl()` cannot call `std::abort()`.
///
/// Returns true if `owned` was destroyed (or null), false if it was leaked.
template<typename Handle, typename WaitFn>
bool CloseRun(std::unique_ptr<Handle> owned, bool waited,
              WaitFn&& wait) noexcept {
  if (!owned)
    return true;
  if (!owned->settled && !waited) {
    try {
      if (IsTerminalRunState(static_cast<int>(wait(*owned))))
        owned->settled = true;
    } catch (...) {
    }
  }
  if (!owned->settled) {
    (void)owned.release();
    return false;
  }
  return true;
}

}  // namespace gufo::npu
