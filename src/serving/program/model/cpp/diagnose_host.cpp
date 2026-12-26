#include <cstdint>
#include <string_view>
#include <vector>

#include "gufo/cli.h"
#include "src/runtime/diagnostics/allocation_benchmark.hpp"
#include "src/runtime/diagnostics/bandwidth.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/diagnose.hpp"

namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

void MeasureBandwidth(const GufoCliBenchmarkOptions* options, void* context,
                      GufoCliBandwidthPathFn path) noexcept {
  const auto results = gufo::diagnostics::MeasureHipBandwidth(
      {.warmup = options->warmup,
       .repetitions = options->repetitions,
       .duration_ms = options->duration_ms,
       .working_set_bytes = options->working_set_bytes[0]});
  for (const auto& result : results) {
    const GufoCliBandwidthPath view{
        .path_name = Bytes(result.path_name),
        .allocation_type = Bytes(result.allocation_type),
        .working_set_bytes = result.working_set_bytes,
        .warmup_runs = result.warmup_runs,
        .elapsed_ms = result.elapsed_ms,
        .sentinel_verified = result.sentinel_verified,
        .status = Bytes(result.status),
        .reason = Bytes(result.reason),
        .samples = result.raw_repetitions_gbps.data(),
        .sample_count = result.raw_repetitions_gbps.size(),
    };
    path(context, &view);
  }
}

bool MeasureAllocation(const GufoCliBenchmarkOptions* options,
                       GufoCliPages* pages, void* context,
                       GufoCliAllocationPathFn path) noexcept {
#if defined(ENGINE_ENABLE_HIP)
  const auto measured = gufo::diagnostics::MeasureHipAllocation(
      {.working_set_bytes = {options->working_set_bytes,
                             options->working_set_bytes +
                                 options->working_set_count},
       .warmup = options->warmup,
       .repetitions = options->repetitions,
       .transfer_chunk_bytes = options->transfer_chunk_bytes});
  *pages = {.size_bytes = measured.page_size_bytes,
            .huge_total = measured.huge_pages_total,
            .huge_size_bytes = measured.huge_page_size_bytes};
  for (const auto& result : measured.paths) {
    std::vector<GufoCliAllocationPhase> phases;
    for (const auto& phase : result.phases)
      phases.push_back({.name = Bytes(phase.name),
                        .operation = Bytes(phase.operation),
                        .unit = Bytes(phase.unit),
                        .status = Bytes(phase.status),
                        .reason = Bytes(phase.reason),
                        .samples = phase.raw_repetitions.data(),
                        .sample_count = phase.raw_repetitions.size(),
                        .minor_faults = phase.faults.minor,
                        .major_faults = phase.faults.major});
    const GufoCliAllocationPath view{
        .path_name = Bytes(result.path_name),
        .allocation_api = Bytes(result.allocation_api),
        .flags = Bytes(result.flags),
        .status = Bytes(result.status),
        .reason = Bytes(result.reason),
        .pointer_memory_type = Bytes(result.pointer_memory_type),
        .residency_evidence = Bytes(result.residency_evidence),
        .placement_inference = Bytes(result.placement_inference),
        .working_set_bytes = result.working_set_bytes,
        .expected_checksum = result.expected_checksum,
        .cpu_checksum = result.cpu_checksum,
        .gpu_checksum = result.gpu_checksum,
        .checksum_verified = result.checksum_verified,
        .managed = result.managed,
        .phases = phases.data(),
        .phase_count = phases.size(),
    };
    path(context, &view);
  }
  return true;
#else
  static_cast<void>(options);
  static_cast<void>(pages);
  static_cast<void>(context);
  static_cast<void>(path);
  return false;
#endif
}

void DiagnoseMachine(GufoCliBytes section, void* context,
                     GufoCliMachineResultFn result) noexcept {
  gufo::cli::CollectMachine(gufo::cli::View(section), context, result);
  gufo::cli::FlushOutput();
}
