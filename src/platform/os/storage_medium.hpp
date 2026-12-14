#ifndef GUFO_CORE_PLATFORM_STORAGE_MEDIUM_HPP_
#define GUFO_CORE_PLATFORM_STORAGE_MEDIUM_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "src/platform/os/mapped_file.hpp"

namespace gufo::platform {

/// What kind of device holds a file's data.
enum class StorageMedium {
  /// The OS does not say: no block device (ZFS, btrfs, network and FUSE
  /// file systems), no queue information, or an unsupported OS.
  kUnknown,
  /// Every backing device reports itself as non-rotational (SSD, NVMe).
  kSolidState,
  /// At least one backing device is a spinning disk.
  kRotational,
};

/// "unknown", "solid_state" or "rotational".
[[nodiscard]] std::string_view StorageMediumName(StorageMedium medium) noexcept;

/// The devices behind a file and what they are.
struct FileStorage {
  StorageMedium medium{StorageMedium::kUnknown};
  /// The backing block devices joined by '+' ("nvme0n1", "sda+sdb"), or
  /// what holds the file when no block device does ("zfs", "0:52").
  std::string device;
};

/// Classifies the storage holding `file`. Linux resolves the file's device
/// through /sys: a partition to its disk, a device-mapper, MD or LVM volume
/// to its slaves, recursively, and reads each disk's queue/rotational. Any
/// rotational disk makes the file rotational; all non-rotational make it
/// solid state. A file system without a block device of its own (btrfs) is
/// resolved through the mount holding the file and, for btrfs, every device
/// of the file system; ZFS pools, network and FUSE file systems stay
/// unknown. Windows returns kUnknown.
[[nodiscard]] FileStorage DescribeFileStorage(PlatformFile file) noexcept;

/// DescribeFileStorage for block device `major`:`minor` under a sysfs root
/// such as "/sys"; tests pass a fake tree. kUnknown when the device has no
/// /sys/dev/block entry or a disk lacks queue/rotational.
[[nodiscard]] FileStorage DescribeBlockDevice(
    const std::filesystem::path& sys_root, std::uint32_t major,
    std::uint32_t minor);

/// DescribeBlockDevice over every device of the btrfs file system that has
/// `major`:`minor` among its devices (`sys_root`/fs/btrfs/*/devices), or of
/// that device alone when no btrfs file system lists it.
[[nodiscard]] FileStorage DescribeFileSystemDevices(
    const std::filesystem::path& sys_root, std::uint32_t major,
    std::uint32_t minor);

/// One line of /proc/self/mountinfo.
struct MountEntry {
  std::string mount_point;
  std::string fs_type;
  /// The mount source: a device path ("/dev/mapper/root"), a dataset
  /// ("tank/models") or a share.
  std::string source;
};

/// The mount of `mountinfo` (/proc/self/mountinfo text) holding a file:
/// the last line whose device field equals `device` ("0:38", the file's
/// st_dev), which is exact for bind mounts and overmounts; failing that (a
/// btrfs subvolume reached without its own mount has its own st_dev), the
/// mount whose mount point is the longest prefix of absolute `path`, the
/// last such line on a tie. Octal escapes (\040) are decoded.
[[nodiscard]] std::optional<MountEntry> FindMount(std::string_view mountinfo,
                                                  std::string_view path,
                                                  std::string_view device = {});

/// Measured random-read latency of a file range.
struct ReadLatency {
  /// Median of the timed reads.
  std::chrono::microseconds median{};
  /// Timed reads, after one untimed read that wakes an idle device.
  std::size_t reads{0};
};

/// Times up to `reads` page-sized direct reads at pseudo-random pages of
/// [offset, offset + length), bypassing the OS cache (O_DIRECT on Linux,
/// FILE_FLAG_NO_BUFFERING on Windows), and stops early once `budget` has
/// passed with at least one timed read. Nullopt when the file system refuses
/// unbuffered reads (tmpfs) or a read fails: a cached figure would be
/// meaningless. ZFS before 2.3 accepts O_DIRECT but may still serve from its
/// ARC, so a warm pool can read fast.
[[nodiscard]] std::optional<ReadLatency> ProbeRandomReadLatency(
    PlatformFile file, std::uint64_t offset, std::uint64_t length,
    std::size_t reads, std::chrono::milliseconds budget) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_STORAGE_MEDIUM_HPP_
