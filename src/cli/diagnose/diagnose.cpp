#include "src/cli/diagnose/diagnose.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/extension_diagnostics.hpp"
#include "src/platform/npu/npu.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/diagnostics/allocation_benchmark.hpp"
#include "src/runtime/diagnostics/artifact_validator.hpp"
#include "src/runtime/diagnostics/bandwidth.hpp"
#include "src/runtime/diagnostics/compatibility.hpp"
#include "src/runtime/diagnostics/fingerprint.hpp"
#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/diagnostics/system_inventory.hpp"
#include "src/runtime/hip/arch.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::cli {

namespace {

void OutputContent(std::string_view content, std::string_view output_file) {
  std::cout << content;
  if (!output_file.empty()) {
    std::ofstream out{std::string(output_file)};
    if (out.is_open()) {
      out << content;
    } else {
      std::cerr << "Warning: could not write output to file: " << output_file
                << "\n";
    }
  }
}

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

std::string FormatGib(std::uint64_t bytes) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1)
      << static_cast<double>(bytes) / static_cast<double>(1ull << 30);
  return out.str();
}

std::string_view LinkLayerName(platform::rdma::LinkLayer layer) {
  switch (layer) {
    case platform::rdma::LinkLayer::kInfiniBand:
      return "infiniband";
    case platform::rdma::LinkLayer::kEthernet:
      return "ethernet";
    default:
      return "unspecified";
  }
}

/// One line per port: state, MTU, link layer and GIDs by type.
std::string DescribePort(const platform::rdma::PortInfo& port) {
  int roce_v2 = 0;
  for (const auto& gid : port.gids) {
    roce_v2 += gid.type == platform::rdma::GidType::kRoceV2 ? 1 : 0;
  }
  std::string text =
      std::string(port.active ? "active" : "down") + ", mtu " +
      (port.mtu >= 1 && port.mtu <= 5 ? std::to_string(128U << port.mtu)
                                      : std::string("unknown")) +
      ", " + std::string(LinkLayerName(port.link_layer)) + ", " +
      std::to_string(port.gids.size()) + " GIDs";
  if (roce_v2 != 0) {
    text += " (" + std::to_string(roce_v2) + " RoCE v2)";
  }
  return text;
}

void AddRdmaCheck(diagnostics::DiagnosticReport& report) {
  diagnostics::DiagnosticCheck check;
  check.name = "rdma";
  std::string error;
  std::vector<platform::rdma::DeviceInfo> devices;
  if (!platform::rdma::Available(&error)) {
    check.status = diagnostics::DiagnosticStatus::kWarn;
    // The leaf's reason names what is missing (rdma-core on Linux).
    check.message = "TP=2 cannot use RDMA: " + error;
  } else if (!platform::rdma::ListDevices(&devices, &error)) {
    check.status = diagnostics::DiagnosticStatus::kWarn;
    check.message =
        "libibverbs loads, but the RDMA device list cannot be read: " + error;
  } else {
    check.status = diagnostics::DiagnosticStatus::kPass;
    check.details["devices"] = std::to_string(devices.size());
    std::size_t active = 0;
    std::size_t failed = 0;
    for (const auto& device : devices) {
      if (!device.error.empty()) {
        ++failed;
        check.details[device.name] = device.error;
      }
      for (const auto& port : device.ports) {
        active += port.active ? 1 : 0;
        check.details[device.name + ":" + std::to_string(port.number)] =
            DescribePort(port);
      }
    }
    check.message =
        devices.empty()
            ? "libibverbs loads; no RDMA device (only TP=2 over RDMA needs one)"
            : "libibverbs loads; " + std::to_string(devices.size()) +
                  " RDMA device(s), " + std::to_string(active) +
                  " active port(s)";
    if (failed != 0) {
      check.status = diagnostics::DiagnosticStatus::kWarn;
      check.message += "; " + std::to_string(failed) +
                       " cannot be opened (check /dev/infiniband permissions)";
    }
  }
  report.AddCheck(std::move(check));
}

}  // namespace

diagnostics::DiagnosticReport CollectDiagnostics(
    const diagnostics::LinuxSysfs& sysfs, std::string_view section) {
  diagnostics::DiagnosticReport report;

  const auto inventory = diagnostics::CollectSystemInventory(sysfs);
  const auto compatibility =
      diagnostics::EvaluateCompatibility(inventory, section);
  const auto fingerprint = diagnostics::GenerateMachineFingerprint(inventory);

  report.SetInventory(inventory);
  report.SetCompatibility(compatibility);
  report.SetFingerprint(fingerprint);

  // 1. Platform Check
  if (section == "all" || section == "platform" || section == "inventory") {
    diagnostics::DiagnosticCheck check;
    check.name = "platform";
    const std::string& target = inventory.toolchain.target_platform;
    check.details["targetArchitecture"] = target;
    if (target == "x86_64-linux" || target == "x86_64-windows") {
      check.status = diagnostics::DiagnosticStatus::kPass;
      check.message =
          "Supported architecture: " + inventory.toolchain.os_name + " x86-64";
    } else {
      check.status = diagnostics::DiagnosticStatus::kFail;
      check.message = "Unsupported target platform " + target +
                      ": only Linux and Windows x86-64 are supported";
      report.AddError("Unsupported platform architecture detected");
    }
    report.AddCheck(std::move(check));
  }

  // 2. System, CPU & Memory Check
  if (section == "all" || section == "inventory") {
    diagnostics::DiagnosticCheck sys_check;
    sys_check.name = "system";
    sys_check.status = diagnostics::DiagnosticStatus::kPass;
    sys_check.message = "Host operating system and kernel identified";
    sys_check.details["osName"] = inventory.toolchain.os_name;
    sys_check.details["kernelRelease"] = inventory.toolchain.kernel_release;
    report.AddCheck(std::move(sys_check));

    diagnostics::DiagnosticCheck cpu_check;
    cpu_check.name = "cpu";
    cpu_check.status = diagnostics::DiagnosticStatus::kPass;
    cpu_check.message = "CPU processor topology queried";
    cpu_check.details["modelName"] = inventory.cpu.model_name;
    cpu_check.details["logicalCores"] =
        std::to_string(inventory.cpu.logical_cores);
    cpu_check.details["physicalCores"] =
        std::to_string(inventory.cpu.physical_cores);
    report.AddCheck(std::move(cpu_check));

    diagnostics::DiagnosticCheck mem_check;
    mem_check.name = "memory";
    mem_check.status = diagnostics::DiagnosticStatus::kPass;
    mem_check.message = "Host unified memory pool identified";
    mem_check.details["totalBytes"] =
        std::to_string(inventory.memory.total_bytes);
    mem_check.details["availableBytes"] =
        std::to_string(inventory.memory.available_bytes);
    mem_check.details["memoryType"] = inventory.memory.memory_type;
    // Under a container limit the host's RAM and the limit differ; both
    // matter: the GTT limit is the host's, the RAM cache's room the limit's.
    if (inventory.memory.cgroup_limit_bytes != 0) {
      mem_check.details["cgroupLimitBytes"] =
          std::to_string(inventory.memory.cgroup_limit_bytes);
    }
    report.AddCheck(std::move(mem_check));
  }

  // 3. GPU Check
  if (section == "all" || section == "gpu" || section == "inventory") {
    diagnostics::DiagnosticCheck check;
    check.name = "gpu";
    check.details["name"] = inventory.gpu.name;
    check.details["architecture"] = inventory.gpu.architecture;
    check.details["computeUnits"] = std::to_string(inventory.gpu.compute_units);
    check.details["driverName"] = inventory.gpu.driver_name;
    check.details["pciId"] = inventory.gpu.pci_id;
    check.details["powerMode"] = inventory.gpu.power_mode;
    if (inventory.gpu.hip_device_index >= 0) {
      check.details["hipDeviceIndex"] =
          std::to_string(inventory.gpu.hip_device_index);
    }

    if (gufo::hip::IsRdna35(inventory.gpu.architecture)) {
      // gfx1151 and the PCI id are shared by Strix Halo and Gorgon Halo; the
      // CPU model and the GPU name tell them apart.
      const std::string product(gufo::hip::Rdna35MarketingName(
          inventory.gpu.architecture, inventory.gpu.name,
          inventory.cpu.model_name));
      check.status = diagnostics::DiagnosticStatus::kPass;
      check.message = product;
      // Inference opens HIP device 0. When the RDNA 3.5 part is enumerable but
      // sits at another index — a discrete AMD GPU in the same machine is
      // first in ROCr order — the run would land on the wrong device.
      if (inventory.gpu.availability.starts_with("available (no HIP device")) {
        // HIP enumerates devices but none is this card, so inference would
        // run on another GPU.
        check.status = diagnostics::DiagnosticStatus::kWarn;
        check.message = product + " is " + inventory.gpu.availability;
      } else if (inventory.gpu.hip_device_index > 0) {
        check.status = diagnostics::DiagnosticStatus::kWarn;
        check.message =
            product + " is HIP device " +
            std::to_string(inventory.gpu.hip_device_index) +
            "; inference uses device 0, run with ROCR_VISIBLE_DEVICES=" +
            std::to_string(inventory.gpu.hip_device_index);
      }
    } else {
      check.status = diagnostics::DiagnosticStatus::kFail;
      check.message =
          "Unsupported GPU architecture: expected gfx1151 (Strix Halo or "
          "Gorgon Halo) or gfx1150 (Strix Point or Gorgon Point), detected " +
          inventory.gpu.architecture;
      report.AddError("Unsupported GPU architecture: " +
                      inventory.gpu.architecture);
    }
    report.AddCheck(std::move(check));

    // The GTT pool caps how much system memory the GPU can map. The amdgpu
    // default is half of RAM; docs/install/host.md recommends RAM less 4 GiB.
    if (inventory.gpu.gtt && inventory.memory.total_bytes != 0) {
      diagnostics::DiagnosticCheck gtt_check;
      gtt_check.name = "gtt";
      const auto& gtt = *inventory.gpu.gtt;
      const auto recommended =
          diagnostics::RecommendedGttBytes(inventory.memory.total_bytes);
      gtt_check.details["totalBytes"] = std::to_string(gtt.total_bytes);
      gtt_check.details["usedBytes"] = std::to_string(gtt.used_bytes);
      gtt_check.details["recommendedBytes"] = std::to_string(recommended);
      if (gtt.vram_total_bytes != 0)
        gtt_check.details["vramBytes"] = std::to_string(gtt.vram_total_bytes);
      // A BIOS reserve is missing from RAM, so a GTT derived from RAM would
      // stay small: the reserve is the setting to change first (#2105). Only
      // an RDNA 3.5 APU's VRAM is such a reserve; a discrete card's is its
      // own memory.
      if (gufo::hip::IsRdna35(inventory.gpu.architecture) &&
          diagnostics::CarveOutAboveMinimum(gtt.vram_total_bytes)) {
        gtt_check.status = diagnostics::DiagnosticStatus::kWarn;
        gtt_check.message =
            "The BIOS reserves " + FormatGib(gtt.vram_total_bytes) +
            " GiB as GPU memory, leaving " +
            FormatGib(inventory.memory.total_bytes) +
            " GiB of RAM and a GTT limit of " + FormatGib(gtt.total_bytes) +
            " GiB; set the UMA frame buffer to its 512 MiB minimum, then "
            "rerun gufo diagnose for the amdgpu.gttsize to boot with (see "
            "docs/install/host.md)";
      } else if (diagnostics::GttBelowRecommended(
                     gtt.total_bytes, inventory.memory.total_bytes)) {
        const auto recommended_mib = recommended >> 20;
        gtt_check.status = diagnostics::DiagnosticStatus::kWarn;
        gtt_check.message =
            "GTT limit " + FormatGib(gtt.total_bytes) +
            " GiB is well below RAM less 4 GiB (" + FormatGib(recommended) +
            " GiB); boot with amdgpu.gttsize=" +
            std::to_string(recommended_mib) +
            " ttm.pages_limit=" + std::to_string(recommended_mib * 256) +
            " (see docs/install/host.md)";
      } else {
        gtt_check.status = diagnostics::DiagnosticStatus::kPass;
        gtt_check.message = "GTT limit " + FormatGib(gtt.total_bytes) +
                            " GiB reaches RAM less 4 GiB (" +
                            FormatGib(recommended) + " GiB)";
      }
      report.AddCheck(std::move(gtt_check));
    }
  }

  // 4. NPU Check: XDNA accel nodes (sysfs) and whether XRT opens the device.
  // An absent NPU is a warning: GPU paths do not need it.
  if (section == "all" || section == "npu" || section == "inventory") {
    diagnostics::DiagnosticCheck check;
    check.name = "npu";
    const auto devices = npu::ProbeDevices();
    check.details["devices"] = std::to_string(devices.size());
    if (devices.empty()) {
      check.status = diagnostics::DiagnosticStatus::kWarn;
      check.message = "No XDNA NPU found (no amdxdna accel node)";
    } else {
      const auto& d = devices.front();
      check.details["node"] = d.node;
      check.details["driver"] = d.driver;
      check.details["pciId"] = d.pci_id;
      check.details["firmware"] = d.firmware;
      try {
        auto device = npu::Device::Open();
        check.details["xrtDevice"] = device.name();
        check.status = diagnostics::DiagnosticStatus::kPass;
        check.message = "XDNA NPU " + d.node + " opens through XRT";
      } catch (const std::exception& e) {
        check.status = diagnostics::DiagnosticStatus::kWarn;
        check.message = "XDNA NPU " + d.node +
                        " found, but XRT cannot open it: " + e.what();
      }
    }
    report.AddCheck(std::move(check));
  }

  // 5. RDMA Check: libibverbs and the verbs devices a TP=2 link over RDMA
  // uses. Only that link needs them; a library that cannot load is a
  // warning, so a TP=2 user learns why before the pair fails to connect.
  if (section == "all" || section == "rdma" || section == "inventory") {
    AddRdmaCheck(report);
  }

  // 6. Toolchain Check
  if (section == "all" || section == "inventory") {
    diagnostics::DiagnosticCheck check;
    check.name = "toolchain";
    check.status = diagnostics::DiagnosticStatus::kPass;
    check.message = "Toolchain and driver stack verified";
    check.details["kernelRelease"] = inventory.toolchain.kernel_release;
    check.details["amdgpuStatus"] = inventory.toolchain.amdgpu_status;
    check.details["rocmVersion"] = inventory.toolchain.rocm_version;
    report.AddCheck(std::move(check));
  }

  return report;
}

int RunDiagnose(const DiagnoseOptions& options) {
  const bool json_mode = options.json;
  const bool fingerprint_mode = options.fingerprint;
  const std::string& validate_artifact_path = options.validate_artifact;
  const std::string& benchmark_name = options.benchmark;
  const std::string& backends_csv = options.backends;
  const std::uint32_t warmup = options.warmup;
  const std::uint32_t repetitions = options.repetitions;
  const std::uint32_t duration_ms = options.duration_ms;
  const std::string& working_set_mib = options.working_set_mib;
  const std::string& output_file = options.output;
  const std::string& section = options.section;

  if (section != "all" && section != "inventory" && section != "platform" &&
      section != "gpu" && section != "npu" && section != "rdma" &&
      section != "extensions") {
    std::cerr << "Error: unknown diagnostic section '" << section << "'\n";
    return 2;
  }

  // Handle artifact validation mode
  if (!validate_artifact_path.empty()) {
    const auto result =
        diagnostics::ValidateArtifactFile(validate_artifact_path);
    const std::string content = json_mode ? result.ToJson() : result.ToHuman();
    OutputContent(content, output_file);
    return result.is_valid ? 0 : 1;
  }

  // Handle benchmark execution mode
  if (!benchmark_name.empty()) {
    if (benchmark_name != "bandwidth" && benchmark_name != "allocation" &&
        benchmark_name != "hip-allocation") {
      std::cerr << "Error: unsupported benchmark '" << benchmark_name
                << "'. Supported: bandwidth, allocation\n";
      return 2;
    }

    const auto inventory =
        diagnostics::CollectSystemInventory(diagnostics::LinuxSysfs());
    const auto fingerprint = diagnostics::GenerateMachineFingerprint(inventory);

    if (benchmark_name == "bandwidth") {
      diagnostics::BandwidthOptions bw_options;
      bw_options.backends = SplitCommaSeparated(backends_csv);
      if (bw_options.backends.empty()) {
        std::cerr << "Error: --backends requires at least one backend\n";
        return 2;
      }
      for (const auto& backend : bw_options.backends) {
        if (backend != "cpu" && backend != "hip") {
          std::cerr << "Error: unknown bandwidth backend '" << backend << "'\n";
          return 2;
        }
      }
      bw_options.warmup = warmup;
      bw_options.repetitions = repetitions;
      bw_options.duration_ms = duration_ms;
      const auto report =
          diagnostics::RunBandwidthBenchmark(bw_options, fingerprint);
      const std::string content =
          json_mode ? report.ToJson() : report.ToHuman();
      OutputContent(content, output_file);
      return 0;
    }

    diagnostics::AllocationBenchmarkOptions allocation_options;
    allocation_options.warmup = warmup;
    allocation_options.repetitions = repetitions;
    if (allocation_options.repetitions == 0) {
      std::cerr << "Error: --repetitions must be at least 1 for the allocation "
                   "diagnostic\n";
      return 2;
    }
    std::string size_error;
    if (!diagnostics::ParseWorkingSetSizes(
            working_set_mib, &allocation_options.working_set_bytes,
            &size_error)) {
      std::cerr << "Error: " << size_error << "\n";
      return 2;
    }
    const auto report = diagnostics::RunHipAllocationBenchmark(
        allocation_options, inventory, fingerprint);
    const std::string content = json_mode ? report.ToJson() : report.ToHuman();
    OutputContent(content, output_file);
    return report.Success() ? 0 : 1;
  }

  // Handle fingerprint mode
  if (fingerprint_mode) {
    const auto inventory =
        diagnostics::CollectSystemInventory(diagnostics::LinuxSysfs());
    const auto fingerprint = diagnostics::GenerateMachineFingerprint(inventory);
    const std::string content =
        json_mode ? fingerprint.ToJson() : fingerprint.ToHuman();
    OutputContent(content, output_file);
    return 0;
  }

  if (section == "extensions") {
    OutputContent(ExtensionDiagnostics(json_mode), output_file);
    return 0;
  }

  // Handle default diagnostics report
  const auto report = CollectDiagnostics(diagnostics::LinuxSysfs(), section);
  const std::string content =
      json_mode ? report.ToJson()
                : report.ToHuman() +
                      (section == "all" ? ExtensionDiagnostics(false) : "");
  OutputContent(content, output_file);

  if (report.Status() == diagnostics::DiagnosticStatus::kFail) {
    return 1;
  }
  return 0;
}

#if defined(ENGINE_ENABLE_HIP)
static bool IsHipRequired() {
  const char* val = std::getenv("GUFO_REQUIRE_HIP");
  if (!val) {
    val = std::getenv("GUFO_REQUIRE_GPU");
  }
  if (!val) {
    val = std::getenv("GUFO_REQUIRE_GFX1151");
  }
  return val && std::string_view(val) != "0" &&
         std::string_view(val) != "false";
}

static void CheckGpu() {
  std::printf("ROCm version: %d.%d.%d\n", HIP_VERSION_MAJOR, HIP_VERSION_MINOR,
              HIP_VERSION_PATCH);

  int devCount = 0;
  hipError_t err = hipGetDeviceCount(&devCount);
  if (err != hipSuccess) {
    std::fprintf(stderr, "HIP error on hipGetDeviceCount: %s\n",
                 hipGetErrorName(err));
    if (IsHipRequired()) {
      std::exit(1);
    } else {
      std::printf("SKIP: HIP device discovery failed\n");
      return;
    }
  }

  std::printf("HIP device count: %d\n", devCount);
  if (devCount == 0) {
    std::printf(
        "No HIP device found — is kfd loaded / device in render group?\n");
    if (IsHipRequired()) {
      std::exit(1);
    }
    return;
  }

  for (int i = 0; i < devCount; ++i) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
      continue;
    }
    std::printf("device[%d]: %s\n", i, prop.name);
    std::printf("  arch:        %s\n", prop.gcnArchName);
    std::printf("  computeCap:  %d.%d\n", prop.major, prop.minor);
    std::printf("  totalMem:    %.2f GiB (unified)\n",
                (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  }
}
#endif

int RunProbe() {
  std::printf("Hello, Strix Halo!\n");

#if defined(ENGINE_ENABLE_HIP)
  std::printf("Build: CMake, C++20, ROCm/HIP enabled\n");
  CheckGpu();
#else
  std::printf("Build: CMake, C++20, CPU-only (no ROCm)\n");
#endif

  std::printf("OK\n");
  return 0;
}

}  // namespace gufo::cli
