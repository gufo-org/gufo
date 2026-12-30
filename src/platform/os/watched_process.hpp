#ifndef GUFO_PLATFORM_OS_WATCHED_PROCESS_HPP_
#define GUFO_PLATFORM_OS_WATCHED_PROCESS_HPP_

// Runs a media program that must not block its caller: it can be cancelled,
// and one that stops working is ended. Implemented in process_posix.cpp and
// process_windows.cpp, RunCapture in process.cpp.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>

#include "src/platform/os/process.hpp"

namespace gufo::platform {

struct ProcessLimits {
  /// How long a program may read nothing and leave its output file alone. A
  /// stopped or sleeping machine does not count. Encoding noisy 4K video on a
  /// quarter of a core takes two minutes between two such signs.
  std::chrono::milliseconds stall{std::chrono::minutes(5)};
  /// Between the signal to end and the forced end (POSIX). On Windows a
  /// program without a console has no such signal and is ended at once.
  std::chrono::milliseconds grace{std::chrono::seconds(2)};
  /// How long a killed program, on Windows with all it started, may take to
  /// disappear. After that nothing waits for it but a background thread
  /// (POSIX): one stuck in the kernel can take forever.
  std::chrono::milliseconds disappear{std::chrono::seconds(5)};
};

struct ProcessWatch {
  /// The file the program writes, if any: a change to it is progress.
  std::filesystem::path output;
  std::function<bool()> is_cancelled;
  ProcessLimits limits{};
  /// The most it may print when its output is captured.
  std::size_t capture_bytes{std::size_t{1} << 20U};
};

enum class ProcessEnd : std::uint8_t {
  kExited,
  /// It did not start, printed too much, or its status is unknown.
  kFailed,
  kCancelled,
  kStalled,
};

struct ProcessResult {
  ProcessEnd end{ProcessEnd::kFailed};
  /// The exit status, for `kExited`.
  int status{-1};
  /// Why it failed, for `kFailed`.
  std::string error;
};

/// Runs `program` (searched on PATH) with `arguments`, which exclude the
/// program name, in a process group (POSIX) or job (Windows) of its own, and
/// ends all of it when `watch` says so. Standard error is this process's.
/// Standard output is too, or goes to `captured`.
[[nodiscard]] ProcessResult RunWatched(const char* program,
                                       std::span<const std::string> arguments,
                                       const ProcessWatch& watch,
                                       std::string* captured = nullptr);

/// Why RunWatched ended a program that printed more than `limit` bytes.
[[nodiscard]] inline std::string TooMuchOutput(std::size_t limit) {
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  return "media inspection output exceeded " +
         std::to_string((limit + kMiB - 1U) / kMiB) + " MiB";
}

/// RunMediaMux with other limits, for tests. The caller holds all frames and
/// samples, so FFmpeg always has something to do and the stall limit applies
/// from its start to its end.
[[nodiscard]] bool RunMediaMux(const std::filesystem::path& destination,
                               std::span<const std::uint8_t> rgb24,
                               int frame_count, int input_width,
                               int input_height, int output_width,
                               int output_height, int fps,
                               std::span<const float> channel_major_pcm,
                               int samples, int channels, int sample_rate,
                               const std::function<bool()>& is_cancelled,
                               MuxProcessTelemetry* telemetry,
                               std::string* error, const ProcessLimits& limits);

/// What shows that a program works. Bytes it writes are left out: a stuck one
/// may repeat a message.
struct ProcessProgress {
  std::uint64_t bytes_read{0};
  std::uint64_t output_bytes{0};
  std::int64_t output_time{0};
  bool operator==(const ProcessProgress&) const = default;
};

/// Measures how long a program has made no progress.
class StallClock {
public:
  using Clock = std::chrono::steady_clock;

  StallClock(std::chrono::milliseconds limit, Clock::time_point now)
      : limit_(limit), last_(now) {}

  /// Whether the limit has passed without a change. Call it often: a longer
  /// break between two calls, as when the machine slept, counts as one second.
  [[nodiscard]] bool Expired(const ProcessProgress& progress,
                             Clock::time_point now) {
    const auto passed = std::min<Clock::duration>(now - last_, kLongestStep);
    last_ = now;
    if (progress != progress_) {
      progress_ = progress;
      quiet_ = {};
      return false;
    }
    quiet_ += passed;
    return quiet_ >= limit_;
  }

private:
  static constexpr std::chrono::seconds kLongestStep{1};

  std::chrono::milliseconds limit_;
  Clock::time_point last_;
  Clock::duration quiet_{};
  ProcessProgress progress_{};
};

}  // namespace gufo::platform

#endif  // GUFO_PLATFORM_OS_WATCHED_PROCESS_HPP_
