#pragma once

/* Whether a mixture-of-experts model keeps its routed experts in memory or
 * streams them from its files (store.hpp), decided before its weights load. */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "src/ext/host_budget.hpp"
#include "src/runtime/hip/heap_placement.hpp"

namespace gufo::expert_stream {

/* The GPU heap hip::WeightAllocator takes weights from, and the pools behind
 * it. The amdgpu driver gives an integrated GPU's device memory out of VRAM
 * (what the BIOS reserves, which the host does not see) when VRAM is at least
 * as large as the GTT limit (since kernel 6.15), else out of GTT, which is host
 * memory. Zero: unknown. */
struct GpuHeapSample {
  uint64_t heap_free = 0;  // mem::MemGetInfo
  uint64_t vram_total = 0, vram_used = 0;
  uint64_t gtt_total = 0, gtt_used = 0;
};

/* Room for weights in the GPU heap where ext::HostAvailableBytes does not
 * describe it. */
struct GpuHeapRoom {
  uint64_t bytes = 0;
  /* It is host memory, not VRAM the host does not see. */
  bool host_memory = false;
  /* The memory cgroup's limit is left out of `bytes`, and whether the kernel
   * charges GPU memory to it is not measured yet. */
  bool limit_unproven = false;
};

/* Nullopt where the host's figure stands: shared memory without a cgroup
 * limit, or with one known to be charged for GPU memory. */
[[nodiscard]] inline std::optional<GpuHeapRoom> ChooseGpuHeapRoom(
    const GpuHeapSample& gpu, ext::HostMemorySample host) {
  if (gpu.gtt_total == 0)
    return std::nullopt;
  const auto left = [](uint64_t total, uint64_t used) {
    return total > used ? total - used : 0;
  };
  if (gpu.vram_total >= gpu.gtt_total)
    return GpuHeapRoom{
        std::min(gpu.heap_free, left(gpu.vram_total, gpu.vram_used))};
  if (host.cgroup_available == std::numeric_limits<uint64_t>::max() ||
      host.gtt_charged == true)
    return std::nullopt;
  const bool unproven = !host.gtt_charged.has_value();
  host.gtt_charged = false;
  // The sample's pools are those of the card with the most GTT.
  host.gtt_total = gpu.gtt_total;
  host.vram_total = gpu.vram_total;
  return GpuHeapRoom{
      .bytes = std::min({gpu.heap_free, left(gpu.gtt_total, gpu.gtt_used),
                         ext::SnapshotCeilingTerms(host, 0).host}),
      .host_memory = true,
      .limit_unproven = unproven};
}

enum class Residency { kResident, kStreamed, kRefused };

struct ResidencyDecision {
  Residency residency = Residency::kResident;
  /* What the whole model needs with its reserve, and the memory it was
   * compared with; zero when streaming was asked for. */
  uint64_t needed_bytes = 0;
  uint64_t available_bytes = 0;
  /* Only a cgroup limit that may not count GPU memory made it stream. */
  bool limit_unproven = false;
};

/* `stream`: --stream-experts, nullopt when not given. Given, true streams and
 * false keeps every expert in memory or refuses; otherwise a model that does
 * not fit streams. `weights` is all the model keeps resident, `reserve` what
 * it leaves for sessions, `host_available` ext::HostAvailableBytes (0:
 * unknown, which counts as room). Weights use the GPU heap only while it keeps
 * hip::kDispatchReserve free; past that they are managed host memory, and
 * `host_available` applies. `host_reserve`: what must stay free where the
 * weights take host memory, if more than `reserve`. */
[[nodiscard]] inline ResidencyDecision ChooseResidency(
    std::optional<bool> stream, uint64_t weights, uint64_t reserve,
    uint64_t host_available, std::optional<GpuHeapRoom> gpu,
    uint64_t host_reserve = 0) {
  if (stream == true)
    return {.residency = Residency::kStreamed};
  host_reserve = std::max(reserve, host_reserve);
  ResidencyDecision decision{.needed_bytes = weights + host_reserve,
                             .available_bytes = host_available};
  if (host_available == 0 || decision.needed_bytes <= host_available)
    return decision;
  decision.residency =
      stream.has_value() ? Residency::kRefused : Residency::kStreamed;
  if (!gpu)
    return decision;
  const uint64_t gpu_needed =
      weights + std::max(gpu->host_memory ? host_reserve : reserve,
                         hip::kDispatchReserve);
  const bool gpu_fits = gpu_needed <= gpu->bytes;
  if (gpu_fits && gpu->limit_unproven && !stream.has_value()) {
    decision.limit_unproven = true;
  } else if (gpu_fits || ((!gpu->limit_unproven || stream.has_value()) &&
                          gpu->bytes > decision.available_bytes)) {
    decision.needed_bytes = gpu_needed;
    decision.available_bytes = gpu->bytes;
    if (gpu_fits)
      decision.residency = Residency::kResident;
  }
  return decision;
}

/* ChooseResidency on this machine's memory now. */
[[nodiscard]] ResidencyDecision DecideResidency(std::optional<bool> stream,
                                                uint64_t weights,
                                                uint64_t reserve,
                                                uint64_t host_reserve = 0);

/* One sentence for the log of an automatic kStreamed, or the error of a
 * kRefused. */
[[nodiscard]] inline std::string DescribeResidency(
    const ResidencyDecision& decision) {
  std::string text = "the model needs " +
                     std::to_string(decision.needed_bytes >> 20) + " MiB and " +
                     std::to_string(decision.available_bytes >> 20) +
                     " MiB is available";
  if (decision.residency == Residency::kRefused)
    return text +
           ": --stream-experts=false keeps every expert in memory; free "
           "memory, or drop the option to stream them from the SSD";
  if (decision.limit_unproven)
    return text +
           " under the memory limit (cgroup), which may not count GPU memory: "
           "streaming routed experts; --stream-experts=false loads the whole "
           "model into GPU memory instead";
  return text +
         ": streaming routed experts; --stream-experts=false turns this off, "
         "but the model then loads only once it fits";
}

}  // namespace gufo::expert_stream
