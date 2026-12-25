#include "src/cli/diagnose/diagnose.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/npu/npu.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/diagnostics/allocation_benchmark.hpp"
#include "src/runtime/diagnostics/artifact_validator.hpp"
#include "src/runtime/diagnostics/bandwidth.hpp"
#include "src/runtime/diagnostics/compatibility.hpp"
#include "src/runtime/diagnostics/fingerprint.hpp"
#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/diagnostics/system_inventory.hpp"
#include "src/runtime/hip/arch.hpp"

namespace gufo::cli {

namespace {

std::vector<std::string> SplitCommaSeparated(std::string_view csv) {
  std::vector<std::string> result;
  std::size_t start = 0;
  while (start < csv.size()) {
    const auto end = csv.find(',', start);
    if (end == std::string_view::npos) {
      result.emplace_back(csv.substr(start));
      break;
    }
    result.emplace_back(csv.substr(start, end - start));
    start = end + 1;
  }
  return result;
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string CurrentIso8601Utc() {
  std::tm utc{};
  platform::UtcTime(std::time(nullptr), &utc);
  std::ostringstream out;
  out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return out.str();
}

// XDNA accel nodes (sysfs) and whether XRT opens the first.
struct NpuState {
  std::vector<npu::DeviceInfo> devices{npu::ProbeDevices()};
  bool opens = false;
  std::string xrt_device;
  std::string error;

  NpuState() {
    if (devices.empty())
      return;
    try {
      xrt_device = npu::Device::Open().name();
      opens = true;
    } catch (const std::exception& e) {
      error = e.what();
    }
  }

  [[nodiscard]] GufoCliNpu View() const {
    GufoCliNpu view{.device_count = devices.size(),
                    .opens = opens,
                    .xrt_device = Bytes(xrt_device),
                    .error = Bytes(error)};
    if (!devices.empty()) {
      const auto& first = devices.front();
      view.node = Bytes(first.node);
      view.driver = Bytes(first.driver);
      view.pci_id = Bytes(first.pci_id);
      view.firmware = Bytes(first.firmware);
    }
    return view;
  }
};

std::int32_t LinkLayerNumber(platform::rdma::LinkLayer layer) {
  switch (layer) {
    case platform::rdma::LinkLayer::kInfiniBand:
      return 1;
    case platform::rdma::LinkLayer::kEthernet:
      return 2;
    default:
      return 0;
  }
}

// libibverbs and the verbs devices a TP=2 link over RDMA uses.
struct RdmaState {
  std::string error;
  bool available = platform::rdma::Available(&error);
  std::vector<platform::rdma::DeviceInfo> devices;
  bool listed = available && platform::rdma::ListDevices(&devices, &error);
  std::vector<std::vector<GufoCliRdmaPort>> ports;
  std::vector<GufoCliRdmaDevice> views;

  RdmaState() {
    for (const auto& device : devices) {
      auto& list = ports.emplace_back();
      for (const auto& port : device.ports) {
        list.push_back(
            {.number = port.number,
             .active = port.active,
             .mtu = port.mtu,
             .link_layer = LinkLayerNumber(port.link_layer),
             .gid_count = port.gids.size(),
             .roce_v2_gid_count = static_cast<std::size_t>(
                 std::ranges::count(port.gids, platform::rdma::GidType::kRoceV2,
                                    &platform::rdma::GidEntry::type))});
      }
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
      views.push_back({.name = Bytes(devices[i].name),
                       .error = Bytes(devices[i].error),
                       .ports = ports[i].data(),
                       .port_count = ports[i].size()});
    }
  }

  [[nodiscard]] GufoCliRdma View() const {
    return {.available = available,
            .listed = listed,
            .error = Bytes(error),
            .devices = views.data(),
            .device_count = views.size()};
  }
};

GufoCliGtt GttOf(const diagnostics::GttInfo& gtt, std::uint64_t memory_bytes,
                 bool rdna35) {
  return {
      .total_bytes = gtt.total_bytes,
      .used_bytes = gtt.used_bytes,
      .vram_bytes = gtt.vram_total_bytes,
      .recommended_bytes = diagnostics::RecommendedGttBytes(memory_bytes),
      .below_recommended =
          diagnostics::GttBelowRecommended(gtt.total_bytes, memory_bytes),
      // A BIOS reserve is missing from RAM, so a GTT derived from RAM would
      // stay small: the reserve is the setting to change first (#2105). Only
      // an RDNA 3.5 APU's VRAM is such a reserve; a discrete card's is its
      // own memory.
      .bios_reserve =
          rdna35 && diagnostics::CarveOutAboveMinimum(gtt.vram_total_bytes),
  };
}

}  // namespace

void CollectMachine(const diagnostics::LinuxSysfs& sysfs,
                    std::string_view section, bool json, void* context,
                    GufoCliMachineResultFn result) {
  const std::string revision = diagnostics::BuildRevision();
  const std::string timestamp = CurrentIso8601Utc();
  const auto inventory = diagnostics::CollectSystemInventory(sysfs);
  const auto compatibility =
      diagnostics::EvaluateCompatibility(inventory, section);
  const auto fingerprint = diagnostics::GenerateMachineFingerprint(inventory);
  const auto render = [json](const auto& part) {
    return json ? part.ToJson() : part.ToHuman();
  };
  const std::string fingerprint_text = render(fingerprint);
  const std::string inventory_text = render(inventory);
  const std::string compatibility_text = render(compatibility);

  const auto& [cpu, memory, gpu, toolchain] = inventory;
  const bool rdna35 = hip::IsRdna35(gpu.architecture);
  const bool supported_gpu = hip::IsSupportedGpu(gpu.architecture);
  const std::string product(
      supported_gpu
          ? hip::GpuMarketingName(gpu.architecture, gpu.name, cpu.model_name)
          : std::string_view());
  const bool everything = section == "all" || section == "inventory";
  // The GTT pool caps how much system memory an APU can map. Skip APU GTT
  // sizing warnings on discrete RDNA 4 cards with dedicated VRAM.
  std::optional<GufoCliGtt> gtt;
  if (!hip::IsRdna4(gpu.architecture) && (everything || section == "gpu") &&
      gpu.gtt && memory.total_bytes != 0)
    gtt = GttOf(*gpu.gtt, memory.total_bytes, rdna35);
  std::optional<NpuState> npu;
  std::optional<GufoCliNpu> npu_view;
  if (everything || section == "npu")
    npu_view = npu.emplace().View();
  std::optional<RdmaState> rdma;
  std::optional<GufoCliRdma> rdma_view;
  if (everything || section == "rdma")
    rdma_view = rdma.emplace().View();

  const GufoCliMachine machine{
      .engine_revision = Bytes(revision),
      .timestamp = Bytes(timestamp),
      .fingerprint = Bytes(fingerprint_text),
      .inventory = Bytes(inventory_text),
      .compatibility = Bytes(compatibility_text),
      .fingerprint_id = Bytes(fingerprint.fingerprint_id),
      .compatible = compatibility.overall_verdict !=
                    diagnostics::CompatibilityVerdict::kUnsupported,
      .os_name = Bytes(toolchain.os_name),
      .target_platform = Bytes(toolchain.target_platform),
      .kernel_release = Bytes(toolchain.kernel_release),
      .amdgpu_status = Bytes(toolchain.amdgpu_status),
      .rocm_version = Bytes(toolchain.rocm_version),
      .cpu_model = Bytes(cpu.model_name),
      .logical_cores = cpu.logical_cores,
      .physical_cores = cpu.physical_cores,
      .memory_total_bytes = memory.total_bytes,
      .memory_available_bytes = memory.available_bytes,
      .cgroup_limit_bytes = memory.cgroup_limit_bytes,
      .memory_type = Bytes(memory.memory_type),
      .gpu_name = Bytes(gpu.name),
      .gpu_architecture = Bytes(gpu.architecture),
      .compute_units = gpu.compute_units,
      .gpu_driver = Bytes(gpu.driver_name),
      .gpu_pci_id = Bytes(gpu.pci_id),
      .gpu_power_mode = Bytes(gpu.power_mode),
      .gpu_availability = Bytes(gpu.availability),
      .hip_device_index = gpu.hip_device_index,
      .gpu_supported = supported_gpu,
      .gpu_product = Bytes(product),
      .gtt = gtt ? &*gtt : nullptr,
      .npu = npu_view ? &*npu_view : nullptr,
      .rdma = rdma_view ? &*rdma_view : nullptr,
  };
  result(context, &machine);
}

int RunDiagnose(const DiagnoseOptions& options, std::string* output) {
  const auto render = [&options](const auto& report) {
    return options.json ? report.ToJson() : report.ToHuman();
  };

  if (!options.validate_artifact.empty()) {
    const auto result =
        diagnostics::ValidateArtifactFile(options.validate_artifact);
    *output = render(result);
    return result.is_valid ? 0 : 1;
  }

  const auto inventory =
      diagnostics::CollectSystemInventory(diagnostics::LinuxSysfs());
  const auto fingerprint = diagnostics::GenerateMachineFingerprint(inventory);

  if (options.benchmark.empty()) {
    *output = render(fingerprint);
    return 0;
  }

  if (options.benchmark == "bandwidth") {
    diagnostics::BandwidthOptions bandwidth;
    bandwidth.backends = SplitCommaSeparated(options.backends);
    bandwidth.warmup = options.warmup;
    bandwidth.repetitions = options.repetitions;
    bandwidth.duration_ms = options.duration_ms;
    *output =
        render(diagnostics::RunBandwidthBenchmark(bandwidth, fingerprint));
    return 0;
  }

  diagnostics::AllocationBenchmarkOptions allocation;
  allocation.warmup = options.warmup;
  allocation.repetitions = options.repetitions;
  std::string size_error;
  if (!diagnostics::ParseWorkingSetSizes(options.working_set_mib,
                                         &allocation.working_set_bytes,
                                         &size_error)) {
    std::cerr << "Error: " << size_error << "\n";
    return 2;
  }
  const auto report = diagnostics::RunHipAllocationBenchmark(
      allocation, inventory, fingerprint);
  *output = render(report);
  return report.Success() ? 0 : 1;
}

}  // namespace gufo::cli
