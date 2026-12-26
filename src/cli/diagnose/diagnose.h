#ifndef GUFO_CLI_DIAGNOSE_H_
#define GUFO_CLI_DIAGNOSE_H_

#include <string_view>

#include "gufo/cli.h"

namespace gufo::cli {

// Asks HIP, the OS, and for the sections that report them the NPU and RDMA,
// and calls `result` with the answers; the Rust command reads the kernel's
// files and builds the report.
void CollectMachine(std::string_view section, void* context,
                    GufoCliMachineResultFn result);

}  // namespace gufo::cli

#endif  // GUFO_CLI_DIAGNOSE_H_
