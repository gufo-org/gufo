#ifndef GUFO_CORE_PLATFORM_SLEEP_HPP_
#define GUFO_CORE_PLATFORM_SLEEP_HPP_

#include <chrono>

namespace gufo::platform {

/// Sleeps for `time`, a fraction of a millisecond to a few of them, between
/// two looks at work that reports no completion. Windows rounds
/// std::this_thread::sleep_for up to its next timer tick, up to 15.6 ms away;
/// this wakes within about 0.5 ms there.
void SleepBriefly(std::chrono::microseconds time) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_SLEEP_HPP_
