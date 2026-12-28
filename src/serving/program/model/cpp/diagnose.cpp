#include "src/serving/program/model/cpp/diagnose.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/npu/npu.hpp"
#include "src/platform/os/kfd_map.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/diagnostics/host_pin.hpp"
#include "src/runtime/diagnostics/kfd_refusal.hpp"
#include "src/runtime/diagnostics/machine_inventory.hpp"

namespace gufo::cli {

namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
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

// The numbers of GufoCliRdmaPort::link_layer.
static_assert(static_cast<int>(platform::rdma::LinkLayer::kUnspecified) == 0 &&
              static_cast<int>(platform::rdma::LinkLayer::kInfiniBand) == 1 &&
              static_cast<int>(platform::rdma::LinkLayer::kEthernet) == 2);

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
             .link_layer = static_cast<std::int32_t>(port.link_layer),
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

// Whether a buffer larger than the usual locked-memory limit can be pinned.
struct HostPinState {
  std::optional<platform::HostPinTrial> trial{
      platform::TryPinHostPages(diagnostics::kHostPinTrialBytes)};
  std::string failure{trial ? diagnostics::DescribeHostPinFailure(*trial) : ""};

  [[nodiscard]] std::optional<GufoCliHostPin> View() const {
    if (!trial)
      return std::nullopt;
    return GufoCliHostPin{
        .pinned = trial->pinned,
        .trial_bytes = trial->bytes,
        .limit_bytes = trial->limit_bytes.value_or(UINT64_MAX),
        .failure = Bytes(failure)};
  }
};

}  // namespace

void CollectMachine(std::string_view section, void* context,
                    GufoCliMachineResultFn result) {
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
  std::optional<HostPinState> pin;
  std::optional<GufoCliHostPin> pin_view;
  std::string gpu_refusal;
  if (everything || section == "gpu") {
    pin_view = pin.emplace().View();
    gpu_refusal = diagnostics::DescribeKfdMapRefusal(platform::KfdMapRefusal());
  }

  const GufoCliMachine machine{
      .host = &host.View(),
      .npu = npu_view ? &*npu_view : nullptr,
      .rdma = rdma_view ? &*rdma_view : nullptr,
      .host_pin = pin_view ? &*pin_view : nullptr,
      .gpu_refusal = Bytes(gpu_refusal),
  };
  result(context, &machine);
}

}  // namespace gufo::cli
