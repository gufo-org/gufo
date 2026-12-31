#ifndef GUFO_CORE_HIP_DEVICE_MEMORY_HPP_
#define GUFO_CORE_HIP_DEVICE_MEMORY_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::mem {

/// hipMemGetInfo, less the state sessions were promised but have not
/// mapped yet. Every capacity decision reads free memory through this, so
/// it sees what it saw when sessions allocated their whole context up front.
/// Logging the device's raw usage keeps hipMemGetInfo.
[[nodiscard]] hipError_t MemGetInfo(std::size_t* free_bytes,
                                    std::size_t* total_bytes);

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_DEVICE_MEMORY_HPP_
