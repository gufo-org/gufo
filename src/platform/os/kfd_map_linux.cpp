#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>

#include "src/platform/os/kfd_map.hpp"

namespace gufo::platform {

int KfdMapRefusal(const char* device) noexcept {
  const int fd = open(device, O_RDWR | O_CLOEXEC);
  if (fd < 0)
    return 0;
  // The kernel asks the policy before the driver, and the driver has nothing
  // at offset 0 (ENODEV), so a permission error is the policy's.
  constexpr std::size_t bytes = 4096;
  void* data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  const int error = data == MAP_FAILED ? errno : 0;
  if (data != MAP_FAILED)
    munmap(data, bytes);
  close(fd);
  return error == EACCES || error == EPERM ? error : 0;
}

}  // namespace gufo::platform
