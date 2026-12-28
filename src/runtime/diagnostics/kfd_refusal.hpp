#ifndef GUFO_DIAGNOSTICS_KFD_REFUSAL_HPP_
#define GUFO_DIAGNOSTICS_KFD_REFUSAL_HPP_

#include <string>

namespace gufo::diagnostics {

/// What `platform::KfdMapRefusal()` means and how to repair it, for
/// `gufo diagnose` and the log before a model loads: ROCm itself aborts with
/// an unrelated memory error. Empty when `error` is 0.
std::string DescribeKfdMapRefusal(int error);

/// Logs an error when the system refuses to map /dev/kfd; call it before a
/// model loads. Stopping is not up to it: a model on the NPU still runs.
void LogKfdMapRefusal();

}  // namespace gufo::diagnostics

#endif  // GUFO_DIAGNOSTICS_KFD_REFUSAL_HPP_
