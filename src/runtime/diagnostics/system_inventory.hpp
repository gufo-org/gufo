#ifndef GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_
#define GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "src/runtime/diagnostics/linux_sysfs.hpp"

namespace gufo::diagnostics {

struct CpuInventory {
  std::string model_name;
  std::string vendor;
  std::string architecture{"x86_64"};
  std::uint32_t logical_cores{0};
  std::uint32_t physical_cores{0};
  std::uint32_t numa_nodes{1};
  std::string source{"/proc/cpuinfo"};
};

struct MemoryInventory {
  /// Host physical memory. In a container whose /proc/meminfo reports its
  /// cgroup limit (LXCFS), the NUMA node total.
  std::uint64_t total_bytes{0};
  /// The process's cgroup v2 memory limit; 0 without one.
  std::uint64_t cgroup_limit_bytes{0};
  std::uint64_t available_bytes{0};
  std::uint64_t free_bytes{0};
  std::string memory_type{"Unified"};
  bool is_unified{true};
  std::string source{"/proc/meminfo"};
};

struct GpuInventory {
  std::string name;
  std::string architecture;
  std::string raw_arch_name;
  std::uint32_t compute_units{0};
  std::uint64_t total_memory_bytes{0};
  std::string driver_name{"amdgpu"};
  std::string pci_id;
  std::string pci_slot;
  std::string power_mode{"auto"};
  /// HIP's index of the RDNA 3.5 card, matched by PCI slot. HIP numbers its
  /// devices in ROCr topology order, so on a machine that also carries a
  /// discrete AMD GPU the iGPU is not necessarily 0 — and inference runs on
  /// device 0. Reported so `ROCR_VISIBLE_DEVICES` can name the right index.
  /// -1 when no HIP device matches the sysfs card.
  int hip_device_index{-1};
  /// The amdgpu GTT pool; absent without DRM sysfs (Windows).
  std::optional<GttInfo> gtt;
  std::string clock_state{"unavailable (sysfs unreadable or power-managed)"};
  std::map<std::string, std::string> temperatures;
  std::string availability{"available"};
  std::string source{"HIP + /sys/class/drm"};
};

/// The C++ compiler that built Gufo, such as "GCC 16.2.0".
[[nodiscard]] std::string BuildCompiler();

/// The Gufo source revision this binary was built from (GUFO_REVISION).
[[nodiscard]] std::string BuildRevision();

struct DriverToolchainInventory {
  // The OS Gufo runs on ("Linux", "Windows") and the target it matches.
  std::string os_name{"Linux"};
  std::string target_platform{"x86_64-linux"};
  std::string kernel_release;
  std::string amdgpu_status{"loaded"};
  std::string rocm_version{"7.2.3"};
  std::string cxx_compiler{BuildCompiler()};
  std::string cpp_standard{"C++20"};
  std::string source{"Nix Toolchain Pins + Linux UAPI"};
};

struct SystemInventory {
  CpuInventory cpu;
  MemoryInventory memory;
  GpuInventory gpu;
  DriverToolchainInventory toolchain;

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

// The DRM card that carries the RDNA 3.5 iGPU, or nullptr when none does.
// `/sys/class/drm` is walked in directory order, so `gpus[0]` is simply the
// lowest-numbered card: on a laptop with a discrete AMD GPU that is the
// dGPU/eGPU, and its PCI id, compute-unit count and GTT counters would then
// be reported for a machine Gufo runs on the iGPU. The parts are told apart
// by PCI device id alone (gfx1150 is 1002:150e, gfx1151 1002:1586/1587/1588),
// which is the only identifier sysfs exposes without the HIP runtime.
[[nodiscard]] const SysfsGpuDevice* SelectRdna35Device(
    const std::vector<SysfsGpuDevice>& gpus) noexcept;

[[nodiscard]] SystemInventory CollectSystemInventory(
    const LinuxSysfs& sysfs = LinuxSysfs());

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_SYSTEM_INVENTORY_HPP_
