#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <array>
#include <cstdint>

#include "src/platform/os/gpu_queue_remap.hpp"

namespace gufo::platform {

bool RemapGpuQueue(int id) noexcept {
  const int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (fd < 0)
    return false;
  // Setting a queue's compute-unit mask unmaps and maps it; all ones leaves
  // every unit enabled.
  std::array<std::uint32_t, 2> mask{~0U, ~0U};
  kfd_ioctl_set_cu_mask_args args{};
  args.queue_id = static_cast<std::uint32_t>(id);
  args.num_cu_mask = 64;
  args.cu_mask_ptr = reinterpret_cast<std::uintptr_t>(mask.data());
  const bool remapped = ioctl(fd, AMDKFD_IOC_SET_CU_MASK, &args) == 0;
  close(fd);
  return remapped;
}

}  // namespace gufo::platform
