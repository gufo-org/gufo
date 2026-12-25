#pragma once

#include <cstdint>
#include <optional>

namespace gufo::ext {

/// The GPU memory a model holds once it is ready to serve, as it computes it
/// from its files and options. Left out, because their size follows the free
/// memory and not the model: state pages made ahead of need, the RAM prompt
/// cache and the cache of streamed experts.
struct MemoryNeed {
  /// Weights on the device: the model's, its drafter's and its encoders'.
  std::uint64_t weight_bytes{};
  /// Scratch buffers that exist from the load on, the GPU runtime's own memory
  /// included.
  std::uint64_t buffer_bytes{};
  /// Session state that is allocated at the load.
  std::uint64_t state_bytes{};
  /// Pinned host buffers. They take memory like the rest, but the kernel does
  /// not count them as the process's GPU memory.
  std::uint64_t host_bytes{};
  /// Session state that is mapped only as conversations grow.
  std::uint64_t growth_bytes{};
  /// The largest difference between gpu_bytes() and the GPU memory held at
  /// ready that was measured for this model in this setup. Empty: never
  /// measured, so nothing may rely on the need. The model decides it in one
  /// place, which names the setups that were measured.
  std::optional<std::uint64_t> error_bytes{};

  /// What the kernel will count as this process's GPU memory at ready.
  [[nodiscard]] constexpr std::uint64_t gpu_bytes() const noexcept {
    return weight_bytes + buffer_bytes + state_bytes;
  }
  /// All the memory that is gone from the machine at ready.
  [[nodiscard]] constexpr std::uint64_t ready_bytes() const noexcept {
    return gpu_bytes() + host_bytes;
  }
};

/// Reports the need of the model that is being loaded. Call it once, after the
/// file headers are read and before the first allocation on the device. Only
/// information: no budget, load or request depends on it. A model that does
/// not call it loads the same.
void AnnounceNeed(const MemoryNeed& need) noexcept;

/// What the model of this process announced; empty when it did not.
[[nodiscard]] std::optional<MemoryNeed> AnnouncedNeed() noexcept;

}  // namespace gufo::ext
