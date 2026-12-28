#include "src/runtime/diagnostics/kfd_refusal.hpp"

#include <system_error>

#include "src/platform/os/kfd_map.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::diagnostics {

std::string DescribeKfdMapRefusal(int error) {
  if (error == 0)
    return {};
  return "the system refuses to map /dev/kfd (" +
         std::generic_category().message(error) +
         "), so no model can run on the GPU; ROCm reports this as \"Memory in"
         " use\". SELinux does this to containers on Fedora and similar hosts."
         " To allow it: https://github.com/gufo-org/gufo/blob/main/docs/"
         "troubleshooting.md#the-gpu-isnt-found";
}

void LogKfdMapRefusal() {
  if (const int error = platform::KfdMapRefusal(); error != 0)
    server::Logger::Error("gpu", DescribeKfdMapRefusal(error));
}

}  // namespace gufo::diagnostics
