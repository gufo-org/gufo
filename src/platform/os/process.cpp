#include "src/platform/os/process.hpp"

#include <chrono>
#include <string>
#include <utility>

#include "src/platform/os/watched_process.hpp"

namespace gufo::platform {

bool RunCapture(const char* program, std::span<const std::string> arguments,
                std::string* output, std::string* error) {
  return RunCapture(program, arguments, CaptureOptions{}, output, error);
}

bool RunCapture(const char* program, std::span<const std::string> arguments,
                const CaptureOptions& options, std::string* output,
                std::string* error) {
  ProcessWatch watch;
  watch.is_cancelled = options.is_cancelled;
  watch.capture_bytes = options.max_bytes;
  ProcessResult result = RunWatched(program, arguments, watch, output);
  if (result.end == ProcessEnd::kExited && result.status == 0)
    return true;
  if (result.end == ProcessEnd::kExited) {
    result.error = std::string(program) + " exited with status " +
                   std::to_string(result.status);
  } else if (result.end == ProcessEnd::kStalled) {
    result.error =
        std::string(program) + " made no progress for " +
        std::to_string(
            std::chrono::duration_cast<std::chrono::seconds>(watch.limits.stall)
                .count()) +
        " s";
  } else if (result.end == ProcessEnd::kCancelled) {
    result.error = std::string(program) + " was cancelled";
  }
  if (error != nullptr)
    *error = std::move(result.error);
  return false;
}

}  // namespace gufo::platform
