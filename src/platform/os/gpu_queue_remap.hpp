#ifndef GUFO_CORE_PLATFORM_GPU_QUEUE_REMAP_HPP_
#define GUFO_CORE_PLATFORM_GPU_QUEUE_REMAP_HPP_

namespace gufo::platform {

/// GPU queue ids are per process and small; the driver refuses unknown ones.
inline constexpr int kGpuQueueIds = 64;

/// Makes the driver take one of this process's GPU queues off the hardware
/// and put it back, which restarts a compute queue that stopped with work
/// pending (seen on gfx1151 after an ordinary queue eviction; the driver
/// reports nothing). Running work is saved and resumed, as in any eviction.
/// A stream made with a compute-unit mask loses the mask.
/// False for an id that is not a queue of this process, and on Windows.
bool RemapGpuQueue(int id) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_GPU_QUEUE_REMAP_HPP_
