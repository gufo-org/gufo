#ifndef GUFO_CLI_DIAGNOSE_H_
#define GUFO_CLI_DIAGNOSE_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/runtime/diagnostics/linux_sysfs.hpp"

namespace gufo::cli {

// Reads what `section` of the `gufo diagnose` report needs and calls `result`
// with it; the Rust command builds the checks and the report.
void CollectMachine(const diagnostics::LinuxSysfs& sysfs,
                    std::string_view section, bool json, void* context,
                    GufoCliMachineResultFn result);

// `gufo diagnose --validate-artifact`, `--benchmark` and `--fingerprint`,
// whose command line the Rust dispatcher read and checked. Exactly the first
// one set runs; without the first two it is the fingerprint.
struct DiagnoseOptions {
  bool json = false;
  std::string validate_artifact;
  std::string benchmark;
  std::string backends;
  std::uint32_t warmup = 0;
  std::uint32_t repetitions = 0;
  std::uint32_t duration_ms = 0;
  std::string working_set_mib;
};

// Renders the result into `output`; the Rust command prints it and writes
// `--output`.
int RunDiagnose(const DiagnoseOptions& options, std::string* output);

}  // namespace gufo::cli

#endif  // GUFO_CLI_DIAGNOSE_H_
