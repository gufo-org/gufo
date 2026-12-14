#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

#include "src/platform/os/storage_medium.hpp"

namespace gufo::platform {
namespace {

/// The file system type of a file with no block device of its own: its name
/// for the common ones, else its magic number, else `device`.
std::string FileSystemName(int fd, const std::string& device) {
  struct statfs info{};
  if (::fstatfs(fd, &info) != 0)
    return device;
  switch (static_cast<unsigned long>(info.f_type)) {
    case 0x2fc12fc1UL:
      return "zfs";
    case 0x9123683eUL:
      return "btrfs";
    case 0x6969UL:
      return "nfs";
    case 0xff534d42UL:
    case 0xfe534d42UL:
      return "smb";
    case 0x65735546UL:
      return "fuse";
    case 0x01021994UL:
      return "tmpfs";
    case 0x794c7630UL:
      return "overlayfs";
    default:
      break;
  }
  char magic[32];
  std::snprintf(magic, sizeof(magic), "fs:0x%lx",
                static_cast<unsigned long>(info.f_type));
  return magic;
}

}  // namespace

FileStorage DescribeFileStorage(PlatformFile file) noexcept {
  try {
    struct stat st{};
    if (::fstat(file, &st) != 0)
      return {};
    if (major(st.st_dev) != 0)
      return DescribeBlockDevice("/sys", major(st.st_dev), minor(st.st_dev));
    // btrfs, ZFS and network file systems give their files an anonymous
    // device with no queue (btrfs one per subvolume); the mount holding the
    // file names the device behind it, if any.
    const auto anonymous = std::to_string(major(st.st_dev)) + ":" +
                           std::to_string(minor(st.st_dev));
    std::error_code ec;
    const auto path = std::filesystem::read_symlink(
        "/proc/self/fd/" + std::to_string(file), ec);
    std::ifstream in("/proc/self/mountinfo");
    const std::string mountinfo((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
    const auto mount =
        FindMount(mountinfo, ec ? std::string{} : path.string(), anonymous);
    if (!mount.has_value())
      return {StorageMedium::kUnknown, FileSystemName(file, anonymous)};
    struct stat source{};
    if (!mount->source.starts_with("/") ||
        ::stat(mount->source.c_str(), &source) != 0 ||
        !S_ISBLK(source.st_mode)) {
      // A pool dataset ("tank/models"), a share or a FUSE source.
      return {StorageMedium::kUnknown,
              FileSystemName(file, anonymous) + ":" + mount->source};
    }
    return DescribeFileSystemDevices("/sys", major(source.st_rdev),
                                     minor(source.st_rdev));
  } catch (const std::exception&) {
    return {};
  }
}

}  // namespace gufo::platform
