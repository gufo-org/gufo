#ifndef GUFO_PLATFORM_OS_KFD_MAP_HPP_
#define GUFO_PLATFORM_OS_KFD_MAP_HPP_

namespace gufo::platform {

/// The errno with which a security policy, such as SELinux's for containers,
/// refuses to map `device`; 0 when it does not, or when the device cannot be
/// opened. ROCm needs the mapping for every GPU queue, but lists the GPU
/// without it. Always 0 on Windows, which has no such device.
int KfdMapRefusal(const char* device = "/dev/kfd") noexcept;

}  // namespace gufo::platform

#endif  // GUFO_PLATFORM_OS_KFD_MAP_HPP_
