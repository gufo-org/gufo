#include "src/platform/os/sleep.hpp"

#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gufo::platform {

void SleepBriefly(std::chrono::microseconds time) noexcept {
#ifdef _WIN32
  struct Timer {
    HANDLE handle = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        TIMER_ALL_ACCESS);
    ~Timer() {
      if (handle != nullptr)
        CloseHandle(handle);
    }
  };
  static thread_local const Timer timer;
  // Negative: from now, in 100 ns units.
  LARGE_INTEGER due{};
  due.QuadPart = -10 * static_cast<LONGLONG>(time.count());
  if (timer.handle != nullptr &&
      SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) &&
      WaitForSingleObject(timer.handle, INFINITE) == WAIT_OBJECT_0)
    return;
#endif
  std::this_thread::sleep_for(time);
}

}  // namespace gufo::platform
