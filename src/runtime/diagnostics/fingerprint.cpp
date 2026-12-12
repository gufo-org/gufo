#include "src/runtime/diagnostics/fingerprint.hpp"

#include <cstdint>
#include <span>
#include <sstream>

#include "src/platform/crypto/sha256.hpp"

namespace gufo::diagnostics {

namespace {

std::string EscapeJsonStr(std::string_view str) {
  std::ostringstream oss;
  for (const char character : str) {
    if (character == '"') {
      oss << "\\\"";
    } else if (character == '\\') {
      oss << "\\\\";
    } else if (character == '\n') {
      oss << "\\n";
    } else if (character == '\t') {
      oss << "\\t";
    } else {
      oss << character;
    }
  }
  return oss.str();
}

}  // namespace

std::string ComputeSha256Hex(std::string_view data) {
  return crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(data.data()), data.size()));
}

std::string CanonicalFingerprint::CanonicalJson() const {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"cppStandard\": \"" << EscapeJsonStr(cpp_standard) << "\",\n";
  oss << "  \"cpuArchitecture\": \"" << EscapeJsonStr(cpu_architecture)
      << "\",\n";
  oss << "  \"cpuLogicalCores\": " << cpu_logical_cores << ",\n";
  oss << "  \"cpuModel\": \"" << EscapeJsonStr(cpu_model) << "\",\n";
  oss << "  \"cpuPhysicalCores\": " << cpu_physical_cores << ",\n";
  oss << "  \"cxxCompiler\": \"" << EscapeJsonStr(cxx_compiler) << "\",\n";
  oss << "  \"gpuArchitecture\": \"" << EscapeJsonStr(gpu_architecture)
      << "\",\n";
  oss << "  \"gpuComputeUnits\": " << gpu_compute_units << ",\n";
  oss << "  \"gpuDriver\": \"" << EscapeJsonStr(gpu_driver) << "\",\n";
  oss << "  \"gpuName\": \"" << EscapeJsonStr(gpu_name) << "\",\n";
  oss << "  \"gpuPciId\": \"" << EscapeJsonStr(gpu_pci_id) << "\",\n";
  oss << "  \"kernelRelease\": \"" << EscapeJsonStr(kernel_release) << "\",\n";
  oss << "  \"memoryTotalBytes\": " << memory_total_bytes << ",\n";
  oss << "  \"memoryType\": \"" << EscapeJsonStr(memory_type) << "\",\n";
  oss << "  \"rocmVersion\": \"" << EscapeJsonStr(rocm_version) << "\",\n";
  oss << "  \"schemaVersion\": \"" << EscapeJsonStr(schema_version) << "\"\n";
  oss << "}";
  return oss.str();
}

std::string CanonicalFingerprint::ComputeFingerprintId() const {
  return ComputeSha256Hex(CanonicalJson());
}

MachineFingerprint GenerateMachineFingerprint(
    const SystemInventory& inventory) {
  MachineFingerprint fp;
  fp.canonical.cpu_model = inventory.cpu.model_name;
  fp.canonical.cpu_architecture = inventory.cpu.architecture;
  fp.canonical.cpu_logical_cores = inventory.cpu.logical_cores;
  fp.canonical.cpu_physical_cores = inventory.cpu.physical_cores;
  fp.canonical.memory_total_bytes = inventory.memory.total_bytes;
  fp.canonical.memory_type = inventory.memory.memory_type;
  fp.canonical.gpu_name = inventory.gpu.name;
  fp.canonical.gpu_architecture = inventory.gpu.architecture;
  fp.canonical.gpu_compute_units = inventory.gpu.compute_units;
  fp.canonical.gpu_driver = inventory.gpu.driver_name;
  fp.canonical.gpu_pci_id = inventory.gpu.pci_id;
  fp.canonical.kernel_release = inventory.toolchain.kernel_release;
  fp.canonical.rocm_version = inventory.toolchain.rocm_version;
  fp.canonical.cxx_compiler = inventory.toolchain.cxx_compiler;
  fp.canonical.cpp_standard = inventory.toolchain.cpp_standard;

  fp.os_name = inventory.toolchain.os_name;
  fp.target_platform = inventory.toolchain.target_platform;

  fp.fingerprint_id = fp.canonical.ComputeFingerprintId();
  return fp;
}

std::string MachineFingerprint::ToJson() const {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"schemaVersion\": \"" << EscapeJsonStr(canonical.schema_version)
      << "\",\n";
  oss << "  \"fingerprintId\": \"" << EscapeJsonStr(fingerprint_id) << "\",\n";
  oss << "  \"canonical\": " << canonical.CanonicalJson() << "\n";
  oss << "}\n";
  return oss.str();
}

std::string MachineFingerprint::ToHuman() const {
  std::ostringstream oss;
  oss << "=== Machine Fingerprint ===\n";
  oss << "Fingerprint ID      : " << fingerprint_id << "\n";
  oss << "Target Platform     : " << target_platform << " (" << os_name << " "
      << canonical.kernel_release << ")\n";
  oss << "CPU Model           : " << canonical.cpu_model << " ("
      << canonical.cpu_logical_cores << " threads)\n";
  oss << "GPU Architecture    : " << canonical.gpu_name << " ["
      << canonical.gpu_architecture << ", " << canonical.gpu_compute_units
      << " CUs]\n";
  oss << "Pinned Toolchain    : ROCm " << canonical.rocm_version << "\n";
  return oss.str();
}

}  // namespace gufo::diagnostics
