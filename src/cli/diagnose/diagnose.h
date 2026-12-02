#ifndef GUFO_CLI_DIAGNOSE_H_
#define GUFO_CLI_DIAGNOSE_H_

#include <span>
#include <string_view>

#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/diagnostics/report.hpp"

namespace gufo::cli {

[[nodiscard]] diagnostics::DiagnosticReport CollectDiagnostics(
    const diagnostics::LinuxSysfs& sysfs = diagnostics::LinuxSysfs(),
    std::string_view section = "all");

int RunDiagnose(std::span<const char* const> args);
int RunProbe(std::span<const char* const> args);

}  // namespace gufo::cli

#endif  // GUFO_CLI_DIAGNOSE_H_
