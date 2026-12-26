#include "src/runtime/hip/expert_stream/residency.hpp"

#include <hip/hip_runtime.h>

#include <filesystem>
#include <fstream>

#include "src/platform/os/pages.hpp"
#include "src/runtime/hip/admission_query.hpp"
#include "src/runtime/hip/state_memory.hpp"

namespace gufo::expert_stream {
namespace {

uint64_t ReadBytes(const std::filesystem::path& path) {
  std::ifstream file(path);
  uint64_t value = 0;
  return file >> value ? value : 0;
}

std::optional<GpuHeapRoom> QueryGpuHeapRoom(const ext::HostMemorySample& host,
                                            uint64_t host_available) {
  size_t heap_free = 0, heap_total = 0;
  if (mem::MemGetInfo(&heap_free, &heap_total) != hipSuccess) {
    (void)hipGetLastError();
    return std::nullopt;
  }
  if (!platform::DevicePagesUseHostMemory()) {
    const auto dedicated = hip::QueryDedicatedMemory(host_available);
    if (!dedicated)
      return std::nullopt;
    return GpuHeapRoom{
        hip::DedicatedFreeBytes(heap_free, heap_total, *dedicated)};
  }
  int device = 0;
  char bus_id[32] = {};
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != hipSuccess) {
    (void)hipGetLastError();
    return std::nullopt;
  }
  const auto card = std::filesystem::path("/sys/bus/pci/devices") / bus_id;
  return ChooseGpuHeapRoom(
      {.heap_free = heap_free,
       .vram_total = ReadBytes(card / "mem_info_vram_total"),
       .vram_used = ReadBytes(card / "mem_info_vram_used"),
       .gtt_total = ReadBytes(card / "mem_info_gtt_total"),
       .gtt_used = ReadBytes(card / "mem_info_gtt_used")},
      host);
}

}  // namespace

ResidencyDecision DecideResidency(std::optional<bool> stream, uint64_t weights,
                                  uint64_t reserve, uint64_t host_reserve) {
  const auto host = ext::SampleHostMemory();
  const uint64_t available = ext::PinnableBytes(host);
  const auto decision = ChooseResidency(stream, weights, reserve, available,
                                        std::nullopt, host_reserve);
  if (stream == true || decision.residency == Residency::kResident)
    return decision;
  return ChooseResidency(stream, weights, reserve, available,
                         QueryGpuHeapRoom(host, available), host_reserve);
}

}  // namespace gufo::expert_stream
