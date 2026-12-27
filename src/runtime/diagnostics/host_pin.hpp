#ifndef GUFO_DIAGNOSTICS_HOST_PIN_HPP_
#define GUFO_DIAGNOSTICS_HOST_PIN_HPP_

#include <cstddef>
#include <string>

#include "src/platform/os/page_pin.hpp"

namespace gufo::diagnostics {

/// Above the 8 MiB locked-memory limit many Linux systems default to: a
/// smaller trial can pass under a limit that fails every large buffer.
inline constexpr std::size_t kHostPinTrialBytes = std::size_t{16} << 20;

/// True when the locked-memory limit fails the pin, which a user can raise;
/// false when the pin was made or the system refuses it for another reason.
bool HostPinHitsLimit(const platform::HostPinTrial& trial);

/// Why host memory cannot be pinned, what that can do and how to repair it,
/// for the log of `gufo serve` and for `gufo diagnose`. Empty when it was
/// pinned.
std::string DescribeHostPinFailure(const platform::HostPinTrial& trial);

}  // namespace gufo::diagnostics

#endif  // GUFO_DIAGNOSTICS_HOST_PIN_HPP_
