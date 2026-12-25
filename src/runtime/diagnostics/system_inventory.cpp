#include "src/runtime/diagnostics/system_inventory.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include "src/platform/os/os_info.hpp"
#include "src/runtime/hip/arch.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::diagnostics {

namespace {

std::string EscapeJsonStr(std::string_view str) {
  std::ostringstream oss;
  for (const char ch : str) {
    if (ch == '"') {
      oss << "\\\"";
    } else if (ch == '\\') {
      oss << "\\\\";
    } else if (ch == '\n') {
      oss << "\\n";
    } else if (ch == '\t') {
      oss << "\\t";
    } else {
      oss << ch;
    }
  }
  return oss.str();
}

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

const SysfsGpuDevice* SelectRdna35Device(
    const std::vector<SysfsGpuDevice>& gpus) noexcept {
  for (const auto& gpu : gpus) {
    if (!gufo::hip::Rdna35PciArch(gpu.pci_id).empty()) {
      return &gpu;
    }
  }
  for (const auto& gpu : gpus) {
    if (!gufo::hip::Rdna4PciArch(gpu.pci_id).empty()) {
      return &gpu;
    }
  }
  return nullptr;
}

SystemInventory CollectSystemInventory(const LinuxSysfs& sysfs) {
  SystemInventory inv;

  inv.toolchain.os_name = platform::HostOsName();
  std::string os_id = inv.toolchain.os_name;
  for (char& ch : os_id) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const bool linux_host = os_id == "linux";

  // 1. CPU: /proc/cpuinfo on Linux, the OS processor query elsewhere.
  if (const auto cpu_opt = sysfs.QueryCpuInfo()) {
    inv.cpu.model_name = cpu_opt->model_name;
    inv.cpu.vendor = cpu_opt->vendor_id;
    inv.cpu.architecture = cpu_opt->architecture;
    inv.cpu.logical_cores = cpu_opt->logical_cores;
    inv.cpu.physical_cores = cpu_opt->physical_cores;
    inv.cpu.numa_nodes = cpu_opt->numa_nodes;
  } else if (const auto host_cpu = platform::QueryHostCpu();
             host_cpu && !linux_host) {
    inv.cpu.model_name = host_cpu->model_name.empty()
                             ? "unavailable (processor name not reported)"
                             : host_cpu->model_name;
    inv.cpu.vendor = host_cpu->vendor;
    inv.cpu.logical_cores = host_cpu->logical_cores;
    inv.cpu.physical_cores = host_cpu->physical_cores;
    inv.cpu.source = "OS processor query";
  } else {
    inv.cpu.model_name = "unavailable (could not read /proc/cpuinfo)";
  }
  inv.toolchain.target_platform = inv.cpu.architecture + "-" + os_id;

  // 2. Memory: /proc/meminfo on Linux, the OS memory status elsewhere.
  if (const auto mem_opt = sysfs.QueryMemInfo()) {
    inv.memory.total_bytes = mem_opt->total_bytes;
    inv.memory.available_bytes = mem_opt->available_bytes;
    inv.memory.free_bytes = mem_opt->free_bytes;
    inv.memory.is_unified = mem_opt->is_unified_memory;
    // LXCFS reports the container's limit as MemTotal; the node files still
    // count the host's RAM, which the GTT limit is measured against.
    if (const auto nodes = sysfs.QueryNodeMemTotal();
        nodes && *nodes > inv.memory.total_bytes)
      inv.memory.total_bytes = *nodes;
    inv.memory.cgroup_limit_bytes = sysfs.QueryCgroupMemoryLimit().value_or(0);
  } else if (const auto host_mem = platform::QueryHostMemory();
             host_mem && !linux_host) {
    inv.memory.total_bytes = host_mem->total_bytes;
    inv.memory.available_bytes = host_mem->available_bytes;
    inv.memory.free_bytes = host_mem->available_bytes;
    inv.memory.source = "OS memory status";
  }

  // 3. Linux Kernel & Driver Inventory
  if (const auto uname_opt = sysfs.QueryUname()) {
    inv.toolchain.kernel_release = uname_opt->release;
  } else {
    inv.toolchain.kernel_release = "unknown";
  }

#if defined(GUFO_ROCM_VERSION)
  // The ROCm release Gufo was built against, from rocm-core.
  inv.toolchain.rocm_version = GUFO_ROCM_VERSION;
#endif

  // 4. GPU (Sysfs + HIP query). Without DRM sysfs (Windows) only HIP
  // describes the device.
  const auto gpus = sysfs.QueryDrmGpuDevices();
  // Prefer the card that is the RDNA 3.5 iGPU. A discrete AMD GPU in the same
  // machine is a different device and must not supply the PCI id, the
  // compute-unit count or the GTT counters of the part Gufo runs on; nor may
  // HIP's device 0 be assumed to be it.
  [[maybe_unused]] const SysfsGpuDevice* selected = SelectRdna35Device(gpus);
  // The card the inventory describes: the RDNA 3.5 one, else the first. HIP's
  // numbers are merged only from the device at its PCI slot.
  [[maybe_unused]] const SysfsGpuDevice* described =
      selected != nullptr ? selected : (gpus.empty() ? nullptr : &gpus[0]);
  if (gpus.empty() && !linux_host) {
    inv.gpu.driver_name = "AMD display driver";
    inv.gpu.pci_id = "unavailable";
    inv.gpu.power_mode = "unavailable";
    inv.gpu.source = "HIP";
  }
  if (!gpus.empty()) {
    const SysfsGpuDevice& primary_gpu = selected ? *selected : gpus[0];
    inv.gpu.driver_name =
        primary_gpu.driver.empty() ? "amdgpu" : primary_gpu.driver;
    inv.gpu.pci_id = primary_gpu.pci_id;
    inv.gpu.pci_slot = primary_gpu.pci_slot;
    inv.gpu.power_mode = primary_gpu.power_mode;
    inv.gpu.gtt = primary_gpu.gtt;
    inv.gpu.temperatures = primary_gpu.hwmon_sensors;
    if (primary_gpu.compute_units != 0)
      inv.gpu.compute_units = primary_gpu.compute_units;

    const std::string_view pci_view = primary_gpu.pci_id;
    if (const std::string_view pci_arch =
            gufo::hip::SupportedGpuPciArch(pci_view);
        !pci_arch.empty()) {
      inv.gpu.architecture = std::string(pci_arch);
      inv.gpu.availability = "available";
      inv.memory.memory_type = std::string(gufo::hip::GpuMemoryType(pci_arch));
    } else {
      inv.gpu.architecture = primary_gpu.pci_id;
      inv.gpu.availability = "unsupported GPU (" + primary_gpu.pci_id + ")";
    }
  }

#if defined(ENGINE_ENABLE_HIP)
  // HIP numbers its devices independently of `/sys/class/drm`: the order
  // follows the ROCr topology, not the card index, so on a machine with a
  // discrete AMD GPU the iGPU can be any index or hidden altogether. Match the
  // selected card against the HIP devices by PCI slot, so that the name,
  // architecture and compute-unit count describe one part. When sysfs knows an
  // RDNA 3.5 card that HIP does not expose, the sysfs inventory already
  // identifies it; the HIP numbers would come from another device, so they are
  // not merged in, and the availability line says how to point the runtime at
  // the right one.
  int dev_count = 0;
  const hipError_t err = hipGetDeviceCount(&dev_count);
  const int chosen = [&] {
    if (described == nullptr || described->pci_slot.empty()) {
      return 0;
    }
    std::string want = described->pci_slot;
    std::transform(want.begin(), want.end(), want.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    for (int device = 0; device < dev_count; ++device) {
      char bus_id[32] = {0};
      if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != hipSuccess) {
        continue;
      }
      std::string have(bus_id);
      std::transform(
          have.begin(), have.end(), have.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (have == want) {
        return device;
      }
    }
    return -1;
  }();
  if (err == hipSuccess && dev_count > 0 && chosen >= 0) {
    inv.gpu.hip_device_index = chosen;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, chosen) == hipSuccess) {
      inv.gpu.name = prop.name;
      inv.gpu.raw_arch_name = prop.gcnArchName;
      inv.gpu.total_memory_bytes = prop.totalGlobalMem;
      // multiProcessorCount counts WGPs (two CUs each) when HIP runs in WGP
      // mode, the RDNA default; prefer the KFD CU count rocminfo reports.
      if (selected == nullptr || selected->compute_units == 0) {
        inv.gpu.compute_units =
            static_cast<std::uint32_t>(prop.multiProcessorCount);
      }

      // Keep the driver's architecture string. gfx1150 and gfx1151 are
      // distinct machines and must not share a fingerprint or a disk-cache
      // identity.
      const std::string_view raw_view(prop.gcnArchName);
      if (gufo::hip::IsSupportedGpu(raw_view)) {
        if (gufo::hip::IsRdna35(raw_view)) {
          inv.gpu.architecture = std::string(gufo::hip::IsStrixPoint(raw_view)
                                                 ? gufo::hip::kGfx1150
                                                 : gufo::hip::kGfx1151);
        } else {
          inv.gpu.architecture = std::string(
              raw_view.starts_with(gufo::hip::kGfx1201) ? gufo::hip::kGfx1201
                                                        : gufo::hip::kGfx1200);
        }
        inv.gpu.availability = "available";
        inv.memory.memory_type =
            std::string(gufo::hip::GpuMemoryType(inv.gpu.architecture));
      } else {
        inv.gpu.architecture = prop.gcnArchName;
        inv.gpu.availability = "unsupported architecture";
      }
    }
  } else if (err == hipSuccess && dev_count > 0 && selected != nullptr) {
    inv.gpu.availability =
        "available (no HIP device matches the RDNA 3.5 card " +
        selected->pci_slot + "; run with ROCR_VISIBLE_DEVICES=<index>)";
  } else {
    inv.gpu.availability =
        "unavailable (" + std::string(hipGetErrorName(err)) + ")";
  }
#else
  inv.gpu.availability = "uncompiled (ENGINE_ENABLE_HIP=OFF)";
#endif

  if (!linux_host) {
    // No amdgpu module to inspect: the display driver is loaded when HIP
    // enumerates the device.
    inv.toolchain.amdgpu_status =
        inv.gpu.availability == "available" ? "loaded" : "unavailable";
    inv.toolchain.source = "HIP runtime";
  }

  return inv;
}

std::string SystemInventory::ToJson() const {
  std::ostringstream oss;
  oss << "{\n";

  // CPU
  oss << "  \"cpu\": {\n";
  oss << "    \"modelName\": \"" << EscapeJsonStr(cpu.model_name) << "\",\n";
  oss << "    \"vendor\": \"" << EscapeJsonStr(cpu.vendor) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(cpu.architecture)
      << "\",\n";
  oss << "    \"logicalCores\": " << cpu.logical_cores << ",\n";
  oss << "    \"physicalCores\": " << cpu.physical_cores << ",\n";
  oss << "    \"numaNodes\": " << cpu.numa_nodes << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(cpu.source) << "\"\n";
  oss << "  },\n";

  // Memory
  oss << "  \"memory\": {\n";
  oss << "    \"totalBytes\": " << memory.total_bytes << ",\n";
  oss << "    \"availableBytes\": " << memory.available_bytes << ",\n";
  oss << "    \"freeBytes\": " << memory.free_bytes << ",\n";
  if (memory.cgroup_limit_bytes != 0) {
    oss << "    \"cgroupLimitBytes\": " << memory.cgroup_limit_bytes << ",\n";
  }
  oss << "    \"memoryType\": \"" << EscapeJsonStr(memory.memory_type)
      << "\",\n";
  oss << "    \"isUnified\": " << (memory.is_unified ? "true" : "false")
      << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(memory.source) << "\"\n";
  oss << "  },\n";

  // GPU
  oss << "  \"gpu\": {\n";
  oss << "    \"name\": \"" << EscapeJsonStr(gpu.name) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(gpu.architecture)
      << "\",\n";
  oss << "    \"rawArchName\": \"" << EscapeJsonStr(gpu.raw_arch_name)
      << "\",\n";
  oss << "    \"computeUnits\": " << gpu.compute_units << ",\n";
  oss << "    \"totalMemoryBytes\": " << gpu.total_memory_bytes << ",\n";
  oss << "    \"driverName\": \"" << EscapeJsonStr(gpu.driver_name) << "\",\n";
  oss << "    \"pciId\": \"" << EscapeJsonStr(gpu.pci_id) << "\",\n";
  oss << "    \"pciSlot\": \"" << EscapeJsonStr(gpu.pci_slot) << "\",\n";
  oss << "    \"powerMode\": \"" << EscapeJsonStr(gpu.power_mode) << "\",\n";
  oss << "    \"clockState\": \"" << EscapeJsonStr(gpu.clock_state) << "\",\n";
  oss << "    \"availability\": \"" << EscapeJsonStr(gpu.availability)
      << "\",\n";
  oss << "    \"temperatures\": {";
  if (!gpu.temperatures.empty()) {
    oss << "\n";
    std::size_t idx = 0;
    for (const auto& [k, v] : gpu.temperatures) {
      oss << "      \"" << EscapeJsonStr(k) << "\": \"" << EscapeJsonStr(v)
          << "\"";
      if (++idx < gpu.temperatures.size()) {
        oss << ",";
      }
      oss << "\n";
    }
    oss << "    },\n";
  } else {
    oss << "},\n";
  }
  oss << "    \"source\": \"" << EscapeJsonStr(gpu.source) << "\"\n";
  oss << "  },\n";

  // Toolchain & Drivers
  oss << "  \"toolchain\": {\n";
  oss << "    \"kernelRelease\": \"" << EscapeJsonStr(toolchain.kernel_release)
      << "\",\n";
  oss << "    \"amdgpuStatus\": \"" << EscapeJsonStr(toolchain.amdgpu_status)
      << "\",\n";
  oss << "    \"rocmVersion\": \"" << EscapeJsonStr(toolchain.rocm_version)
      << "\",\n";
  oss << "    \"cxxCompiler\": \"" << EscapeJsonStr(toolchain.cxx_compiler)
      << "\",\n";
  oss << "    \"cppStandard\": \"" << EscapeJsonStr(toolchain.cpp_standard)
      << "\",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(toolchain.source) << "\"\n";
  oss << "  }\n";

  oss << "}\n";
  return oss.str();
}

std::string SystemInventory::ToHuman() const {
  std::ostringstream oss;
  oss << "=== Hardware and Software Inventory ===\n\n";

  oss << "CPU Model           : " << cpu.model_name << " (" << cpu.logical_cores
      << " threads, " << cpu.architecture << ")\n";
  oss << "System Memory       : "
      << (memory.total_bytes / (1024ULL * 1024 * 1024)) << " GiB ("
      << memory.memory_type << ")\n";
  if (memory.cgroup_limit_bytes != 0) {
    constexpr std::uint64_t gib = std::uint64_t{1} << 30;
    oss << "Memory Limit        : ";
    if (memory.cgroup_limit_bytes < gib)
      oss << (memory.cgroup_limit_bytes >> 20) << " MiB (cgroup)\n";
    else
      oss << (memory.cgroup_limit_bytes / gib) << " GiB (cgroup)\n";
  }
  oss << "GPU Model           : " << gpu.name << " [" << gpu.architecture
      << ", " << gpu.compute_units << " CUs] (" << gpu.availability << ")\n";
  if (toolchain.os_name == "Linux") {
    oss << "Linux Kernel        : " << toolchain.kernel_release << "\n";
  } else {
    oss << "OS Release          : " << toolchain.os_name << " "
        << toolchain.kernel_release << "\n";
  }
  oss << "ROCm Version        : " << toolchain.rocm_version << "\n";

  return oss.str();
}

}  // namespace gufo::diagnostics
