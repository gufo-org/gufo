#include "src/platform/os/process.hpp"

#include <chrono>
#include <string>
#include <utility>

#include "src/platform/os/watched_process.hpp"

namespace gufo::platform {

bool RunCapture(const char* program, std::span<const std::string> arguments,
                std::string* output, std::string* error) {
  const ProcessWatch watch;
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
  }
  if (error != nullptr)
    *error = std::move(result.error);
  return false;
}

}  // namespace gufo::platform
