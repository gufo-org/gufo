#include "src/runtime/diagnostics/host_pin.hpp"

#include <cerrno>
#include <cstdint>
#include <system_error>

namespace gufo::diagnostics {
namespace {

std::string Size(std::uint64_t bytes) {
  constexpr std::uint64_t mib = 1ULL << 20;
  return bytes % mib == 0 ? std::to_string(bytes / mib) + " MiB"
                          : std::to_string(bytes / 1024) + " KiB";
}

}  // namespace

bool HostPinHitsLimit(const platform::HostPinTrial& trial) {
  // The kernel reports a pin over the limit as ENOMEM.
  return !trial.pinned && trial.error == ENOMEM && trial.limit_bytes;
}

std::string DescribeHostPinFailure(const platform::HostPinTrial& trial) {
  if (trial.pinned)
    return {};
  const bool hits_limit = HostPinHitsLimit(trial);
  std::string text = "cannot pin host memory: ";
  if (!hits_limit)
    text += "the system refuses it (" +
            std::generic_category().message(trial.error) + "), and ";
  text += "the locked-memory limit (memlock) is " +
          (trial.limit_bytes ? Size(*trial.limit_bytes) : "unlimited") +
          ". The kernel may move buffers the GPU uses and pause GPU work"
          " meanwhile, so requests can become slower. ";
  const std::string guide =
      "https://github.com/gufo-org/gufo/blob/main/docs/install/";
  if (hits_limit)
    return text + "Raise the limit: " + guide + "host.md";
  if (trial.error == EPERM || trial.error == ENOSYS)
    return text +
           "A container's seccomp profile or kernel.io_uring_disabled can block"
           " io_uring_setup and io_uring_register: " +
           guide + "container.md";
  return text + "See " + guide + "host.md";
}

}  // namespace gufo::diagnostics
