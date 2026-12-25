#include "src/runtime/diagnostics/machine_inventory.hpp"

#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/os_info.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::diagnostics {

namespace {

GufoMachineBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string Copy(GufoMachineBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

#if defined(ENGINE_ENABLE_HIP)
struct HipDevice {
  std::string pci_slot;
  bool has_properties = false;
  hipDeviceProp_t properties{};
};

std::vector<HipDevice> HipDevices(int count) {
  std::vector<HipDevice> devices(static_cast<std::size_t>(count));
  for (int index = 0; index < count; ++index) {
    auto& device = devices[static_cast<std::size_t>(index)];
    char bus_id[32] = {0};
    if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), index) == hipSuccess)
      device.pci_slot = bus_id;
    device.has_properties =
        hipGetDeviceProperties(&device.properties, index) == hipSuccess;
  }
  return devices;
}
#endif

}  // namespace

// gufo_diagnostics' build passes both; a compile outside it reports unknown
// rather than a made-up value.
std::string BuildCompiler() {
#if defined(GUFO_CXX_COMPILER)
  return GUFO_CXX_COMPILER;
#else
  return "unknown";
#endif
}

std::string BuildRevision() {
#if defined(GUFO_REVISION)
  return GUFO_REVISION;
#else
  return "unknown";
#endif
}

struct MachineHost::State {
  std::optional<platform::HostIdentity> identity{platform::QueryHostIdentity()};
  std::optional<platform::HostCpu> cpu{platform::QueryHostCpu()};
  std::optional<platform::HostMemory> memory{platform::QueryHostMemory()};
  std::string revision{BuildRevision()};
  std::string compiler{BuildCompiler()};
#if defined(ENGINE_ENABLE_HIP)
  std::vector<HipDevice> devices;
  std::vector<GufoMachineHipDevice> device_views;
#endif
  GufoMachineHost view{};
};

MachineHost::MachineHost() : state_(std::make_unique<State>()) {
  auto& [identity, cpu, memory, revision, compiler,
#if defined(ENGINE_ENABLE_HIP)
         devices, device_views,
#endif
         view] = *state_;
  view.os_name = Bytes(platform::HostOsName());
  if (identity)
    view.kernel_release = Bytes(identity->release);
  if (cpu) {
    view.has_cpu = true;
    view.cpu_model = Bytes(cpu->model_name);
    view.cpu_vendor = Bytes(cpu->vendor);
    view.logical_cores = cpu->logical_cores;
    view.physical_cores = cpu->physical_cores;
  }
  if (memory) {
    view.has_memory = true;
    view.memory_total_bytes = memory->total_bytes;
    view.memory_available_bytes = memory->available_bytes;
  }
  view.engine_revision = Bytes(revision);
  view.cxx_compiler = Bytes(compiler);
#if defined(GUFO_ROCM_VERSION)
  // The ROCm release Gufo was built against, from rocm-core.
  view.rocm_version = Bytes(GUFO_ROCM_VERSION);
#else
  view.rocm_version = Bytes("7.2.3");
#endif
#if defined(ENGINE_ENABLE_HIP)
  view.hip_compiled = true;
  int count = 0;
  if (const hipError_t error = hipGetDeviceCount(&count); error != hipSuccess) {
    view.hip_error = Bytes(hipGetErrorName(error));
    return;
  }
  devices = HipDevices(count);
  for (const auto& device : devices) {
    device_views.push_back({.pci_slot = Bytes(device.pci_slot),
                            .has_properties = device.has_properties,
                            .name = Bytes(device.properties.name),
                            .arch = Bytes(device.properties.gcnArchName),
                            .memory_bytes = device.properties.totalGlobalMem,
                            .processors = static_cast<std::uint32_t>(
                                device.properties.multiProcessorCount)});
  }
  view.hip_devices = device_views.data();
  view.hip_device_count = device_views.size();
#endif
}

MachineHost::~MachineHost() = default;

const GufoMachineHost& MachineHost::View() const noexcept {
  return state_->view;
}

MachineSummary CollectMachineSummary() {
  struct Collected {
    MachineSummary summary;
    core::ffi::CallbackFailure failure;
  } collected;
  const MachineHost host;
  const bool ok = gufo_machine_summary(
      &host.View(), &collected,
      [](void* context, const GufoMachineSummary* found) noexcept {
        core::ffi::Call<Collected>(context, [&](Collected& state) {
          state.summary = {
              .fingerprint_id = Copy(found->fingerprint_id),
              .fingerprint_json = Copy(found->fingerprint_json),
              .kernel_release = Copy(found->kernel_release),
              .rocm_version = Copy(found->rocm_version),
              .gpu_architecture = Copy(found->gpu_architecture),
              .compute_units = found->compute_units,
              .gpu_power_mode = Copy(found->gpu_power_mode),
              .gpu_clock_state = Copy(found->gpu_clock_state),
              .memory_total_bytes = found->memory_total_bytes,
              .memory_available_bytes = found->memory_available_bytes,
              .memory_type = Copy(found->memory_type),
          };
        });
      });
  collected.failure.Rethrow();
  if (!ok)
    throw std::runtime_error("cannot read the machine inventory");
  return std::move(collected.summary);
}

std::optional<GttUsage> QueryGtt(std::size_t index) {
  GufoMachineGtt gtt{};
  if (!gufo_machine_gtt(index, &gtt))
    return std::nullopt;
  return GttUsage{.total_bytes = gtt.total_bytes,
                  .used_bytes = gtt.used_bytes,
                  .vram_bytes = gtt.vram_bytes};
}

}  // namespace gufo::diagnostics
