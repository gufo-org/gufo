#include <cstdint>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/cli/cli_host.hpp"
#include "src/cli/diagnose/diagnose.h"

namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

void DiagnoseCollect(void* context, const GufoCliDiagnoseRequest* request,
                     GufoCliDiagnoseCollectResultFn result) noexcept {
  if (request == nullptr || result == nullptr)
    return;

  gufo::cli::DiagnoseOptions options{
      .json = request->json,
      .validate_artifact = gufo::cli::Native(request->validate_artifact),
      .benchmark = gufo::cli::Native(request->benchmark),
      .backends = gufo::cli::Native(request->backends),
      .warmup = request->warmup,
      .repetitions = request->repetitions,
      .duration_ms = request->duration_ms,
      .working_set_mib = gufo::cli::Native(request->working_set_mib),
  };
  std::string content;
  const int status = gufo::cli::RunDiagnose(options, &content);
  gufo::cli::FlushOutput();
  // The result callback copies content before this string is destroyed.
  result(context, Bytes(content), status);
}

void DiagnoseMachine(GufoCliBytes section, bool json, void* context,
                     GufoCliMachineResultFn result) noexcept {
  gufo::cli::CollectMachine(gufo::diagnostics::LinuxSysfs(),
                            gufo::cli::View(section), json, context, result);
  gufo::cli::FlushOutput();
}
