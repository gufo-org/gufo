#pragma once

#include <cstdint>
#include <optional>

namespace gufo::ext {

/// The error of a need that is counted by the walk that allocates. An engine
/// uses it once a test keeps its count and its allocations equal and its
/// measured loads, the default setup included, lie within half of it. The
/// machine keeps 4 GiB free (mem::kDefaultHostReserveBytes), which covers the
/// errors of several servers that load at once.
inline constexpr std::uint64_t kCountedNeedErrorBytes = std::uint64_t{1} << 30;

/// The GPU memory a model holds once it is ready to serve, as it computes it
/// from its files and options. Left out, because their size follows the free
/// memory and not the model: state pages made ahead of need, the RAM prompt
/// cache, the cache of streamed experts and an n-gram table kept in RAM.
/// Adapters, which are registered after the load, are left out too.
struct MemoryNeed {
  /// Weights on the device: the model's, its drafter's and its encoders'.
  std::uint64_t weight_bytes{};
  /// The part of the need that is managed memory, because the device heap has
  /// no room for it: weights as announced, at ready also buffers and state. It
  /// takes memory like the rest, but the kernel does not count it as the
  /// process's GPU memory. 0: none.
  std::uint64_t managed_bytes{};
  /// Scratch buffers that exist from the load on, the GPU runtime's own memory
  /// included.
  std::uint64_t buffer_bytes{};
  /// Session state that is allocated at the load.
  std::uint64_t state_bytes{};
  /// Pinned host buffers. They take memory like the rest, but the kernel does
  /// not count them as the process's GPU memory.
  std::uint64_t host_bytes{};
  /// Buffers of the NPU driver, for an engine that runs on the NPU. The kernel
  /// counts them for the process as shared memory and not as GPU memory.
  std::uint64_t npu_bytes{};
  /// Session state that is mapped only as conversations grow.
  std::uint64_t growth_bytes{};
  /// For a model that loads on demand: the peak of a default request beside
  /// the ready part. A default request leaves every option at its default. The
  /// peak has the weights and buffers of the stage that holds most, and no
  /// memory that is only kept to save time and given back when it is short. A
  /// request with more or larger inputs may take more. Also what an engine on
  /// the NPU opens at the first request that needs it, at its largest. 0: a
  /// request takes no more than its buffers.
  std::uint64_t later_bytes{};
  /// How far gpu_bytes() and npu_bytes may be from the memory held at ready,
  /// and peak_bytes() from the most held in the first default request:
  /// kCountedNeedErrorBytes when the need qualifies for it. Empty: nothing may
  /// rely on the need.
  std::optional<std::uint64_t> error_bytes{};

  /// What the kernel will count as this process's GPU memory at ready.
  [[nodiscard]] constexpr std::uint64_t gpu_bytes() const noexcept {
    return weight_bytes + buffer_bytes + state_bytes - managed_bytes;
  }
  /// What the kernel will count at the peak of a default request.
  [[nodiscard]] constexpr std::uint64_t peak_bytes() const noexcept {
    return gpu_bytes() + later_bytes;
  }
  /// All the memory the need counts at ready, whether the kernel does or not.
  [[nodiscard]] constexpr std::uint64_t ready_bytes() const noexcept {
    return gpu_bytes() + managed_bytes + host_bytes + npu_bytes;
  }
};

/// Reports the need of the model that is being loaded. Call it once, after the
/// file headers are read and before the first allocation on the device. Only
/// information: no budget, load or request depends on it. A model that does
/// not call it loads the same.
void AnnounceNeed(const MemoryNeed& need) noexcept;

/// Corrects the announcement at ready to the managed memory the process has
/// really taken. An allocation that finds the device heap full falls back to
/// managed memory, which the model cannot know when it announces: another
/// server may take the heap in between. The whole need stays, but
/// its error is dropped, as such a load was not planned. The host calls it.
void CorrectManaged(std::uint64_t taken_bytes) noexcept;

/// What the model of this process announced; empty when it did not.
[[nodiscard]] std::optional<MemoryNeed> AnnouncedNeed() noexcept;

}  // namespace gufo::ext
