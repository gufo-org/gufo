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
// `gufo probe`, whose command line the Rust dispatcher reads: prints the
// build and the GPUs it finds.
int RunProbe();

}  // namespace gufo::cli

#endif  // GUFO_CLI_DIAGNOSE_H_
