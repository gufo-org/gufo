#ifndef GUFO_MEM_RELEASABLE_HPP_
#define GUFO_MEM_RELEASABLE_HPP_

#include <atomic>
#include <cstdint>

namespace gufo::mem {

/// Memory of this process that a cache gives back when the host runs short,
/// and that StateLedger does not count: the prompt cache's pinned host pages
/// and the cached experts of a streamed model. Each owner adds what it
/// allocates and removes what it frees. Only a report: no budget reads it.
class ReleasableMemory {
public:
  [[nodiscard]] static ReleasableMemory& Process() noexcept {
    static ReleasableMemory memory;
    return memory;
  }
  void Add(std::uint64_t bytes) noexcept {
    bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }
  void Remove(std::uint64_t bytes) noexcept {
    bytes_.fetch_sub(bytes, std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t bytes() const noexcept {
    return bytes_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<std::uint64_t> bytes_{0};
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_RELEASABLE_HPP_
