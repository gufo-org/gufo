#ifndef GUFO_CLI_DIAGNOSE_H_
#define GUFO_CLI_DIAGNOSE_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "gufo/cli.h"

namespace gufo::cli {

// Asks HIP, the OS, and for the sections that report them the NPU and RDMA,
// and calls `result` with the answers; the Rust command reads the kernel's
// files and builds the report.
void CollectMachine(std::string_view section, void* context,
                    GufoCliMachineResultFn result);

// `gufo diagnose --validate-artifact` and `--benchmark`, whose command line the
// Rust dispatcher read and checked. Exactly the first one set runs.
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
