#ifndef GUFO_CLI_DIAGNOSE_H_
#define GUFO_CLI_DIAGNOSE_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/diagnostics/report.hpp"

namespace gufo::cli {

[[nodiscard]] diagnostics::DiagnosticReport CollectDiagnostics(
    const diagnostics::LinuxSysfs& sysfs = diagnostics::LinuxSysfs(),
    std::string_view section = "all");

// `gufo diagnose`, whose command line the Rust dispatcher reads.
struct DiagnoseOptions {
  bool json = false;
  bool fingerprint = false;
  std::string validate_artifact;
  std::string benchmark;
  std::string backends = "cpu,hip";
  std::uint32_t warmup = 3;
  std::uint32_t repetitions = 10;
  std::uint32_t duration_ms = 2000;
  std::string working_set_mib = "64";
  std::string section = "all";
};

// Renders the report into `output`; the Rust command prints it and writes
// `--output`.
int RunDiagnose(const DiagnoseOptions& options, std::string* output);

}  // namespace gufo::cli

#endif  // GUFO_CLI_DIAGNOSE_H_
