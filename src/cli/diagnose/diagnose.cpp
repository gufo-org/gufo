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
#include "src/runtime/diagnostics/machine_inventory.hpp"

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

}  // namespace

void CollectMachine(std::string_view section, void* context,
                    GufoCliMachineResultFn result) {
  const std::string timestamp = CurrentIso8601Utc();
  const diagnostics::MachineHost host;
  const bool everything = section == "all" || section == "inventory";
  std::optional<NpuState> npu;
  std::optional<GufoCliNpu> npu_view;
  if (everything || section == "npu")
    npu_view = npu.emplace().View();
  std::optional<RdmaState> rdma;
  std::optional<GufoCliRdma> rdma_view;
  if (everything || section == "rdma")
    rdma_view = rdma.emplace().View();

  const GufoCliMachine machine{
      .timestamp = Bytes(timestamp),
      .host = &host.View(),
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

  const auto machine = diagnostics::CollectMachineSummary();

  if (options.benchmark == "bandwidth") {
    diagnostics::BandwidthOptions bandwidth;
    bandwidth.backends = SplitCommaSeparated(options.backends);
    bandwidth.warmup = options.warmup;
    bandwidth.repetitions = options.repetitions;
    bandwidth.duration_ms = options.duration_ms;
    *output = render(
        diagnostics::RunBandwidthBenchmark(bandwidth, machine.fingerprint_id));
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
  const auto report =
      diagnostics::RunHipAllocationBenchmark(allocation, machine);
  *output = render(report);
  return report.Success() ? 0 : 1;
}

}  // namespace gufo::cli
