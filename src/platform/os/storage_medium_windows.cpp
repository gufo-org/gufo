#include "src/platform/os/storage_medium.hpp"

namespace gufo::platform {

// Windows exposes seek penalty through IOCTL_STORAGE_QUERY_PROPERTY, which
// needs the volume's physical disks; until a caller needs it, the medium is
// unknown and callers fall back to measuring.
FileStorage DescribeFileStorage(PlatformFile) noexcept {
  return {};
}

}  // namespace gufo::platform
