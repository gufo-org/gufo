#pragma once

#include <cstdint>

#include "src/runtime/hip/heap_placement.hpp"

namespace gufo::expert_stream {

// A size class can grow to fill the pool its device pages come from.
struct PageBudget {
  std::uint64_t range_bytes = 0;
  bool dedicated = false;
};

[[nodiscard]] inline PageBudget PageBudgetForHeap(std::uint64_t host,
                                                  std::uint64_t heap,
                                                  std::uint64_t vram,
                                                  std::uint64_t gtt) {
  if (gtt && vram > gtt && heap == vram)
    return {vram, true};
  return {host, false};
}

[[nodiscard]] inline std::uint64_t CarveOutAvailable(std::uint64_t free) {
  return free > hip::kDispatchReserve ? free - hip::kDispatchReserve : 0;
}

}  // namespace gufo::expert_stream
