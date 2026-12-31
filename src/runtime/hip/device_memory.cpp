#include "src/runtime/hip/device_memory.hpp"

#include <cstddef>

#include "src/runtime/mem/ledger.hpp"

namespace gufo::mem {

hipError_t MemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
  const hipError_t status = hipMemGetInfo(free_bytes, total_bytes);
  if (status == hipSuccess)
    *free_bytes = static_cast<std::size_t>(LessOutstanding(*free_bytes));
  return status;
}

}  // namespace gufo::mem
