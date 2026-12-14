#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/storage_medium.hpp"

namespace {

// Checks stay active under NDEBUG: several conditions carry the call under
// test.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::exit(1);
  }
}
#define CHECK(condition) Require((condition), #condition, __LINE__)

namespace fs = std::filesystem;
using gufo::platform::DescribeBlockDevice;
using gufo::platform::StorageMedium;

std::string Unique() {
  return std::to_string(std::random_device{}());
}

void WriteFile(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path) << text;
}

/// A fake /sys with the layout Linux uses: /sys/dev/block/M:m links to the
/// device directory, partitions nest in their disk, stacked volumes list
/// their members under slaves/.
class FakeSys {
public:
  explicit FakeSys(fs::path root) : root_(std::move(root)) {
    fs::remove_all(root_);
    fs::create_directories(root_ / "dev" / "block");
  }
  ~FakeSys() {
    std::error_code ec;
    fs::remove_all(root_, ec);
  }
  const fs::path& root() const { return root_; }

  /// A disk under devices/, with queue/rotational unless `rotational` < 0.
  fs::path Disk(const std::string& name, const std::string& id,
                int rotational) {
    const auto dir = root_ / "devices" / "pci0000:00" / name;
    fs::create_directories(dir);
    if (rotational >= 0)
      WriteFile(dir / "queue" / "rotational", std::to_string(rotational));
    Link(id, dir);
    return dir;
  }
  fs::path Partition(const fs::path& disk, const std::string& name,
                     const std::string& id) {
    const auto dir = disk / name;
    WriteFile(dir / "partition", "1");
    Link(id, dir);
    return dir;
  }
  /// A virtual volume (dm-N, mdN) over `members`; its own queue says
  /// rotational=0, as device-mapper reports, so only the members decide.
  fs::path Volume(const std::string& name, const std::string& id,
                  const std::vector<fs::path>& members) {
    const auto dir = root_ / "devices" / "virtual" / "block" / name;
    WriteFile(dir / "queue" / "rotational", "0");
    fs::create_directories(dir / "slaves");
    for (const auto& member : members)
      fs::create_directory_symlink(member, dir / "slaves" / member.filename());
    Link(id, dir);
    return dir;
  }

  /// A btrfs file system over `members`, as /sys/fs/btrfs/<uuid>/devices.
  void Btrfs(const std::string& uuid, const std::vector<fs::path>& members) {
    const auto dir = root_ / "fs" / "btrfs" / uuid / "devices";
    fs::create_directories(dir);
    for (const auto& member : members)
      fs::create_directory_symlink(member, dir / member.filename());
  }

private:
  void Link(const std::string& id, const fs::path& dir) {
    fs::create_directory_symlink(dir, root_ / "dev" / "block" / id);
  }
  fs::path root_;
};

void TestSysfsLayouts() {
  FakeSys sys(fs::temp_directory_path() / ("gufo_storage_medium_" + Unique()));
  const auto sda = sys.Disk("sda", "8:0", 1);
  const auto sda1 = sys.Partition(sda, "sda1", "8:1");
  const auto sda2 = sys.Partition(sda, "sda2", "8:2");
  const auto sdb = sys.Disk("sdb", "8:16", 1);
  const auto nvme = sys.Disk("nvme0n1", "259:0", 0);
  const auto nvme_p1 = sys.Partition(nvme, "nvme0n1p1", "259:1");
  sys.Disk("vda", "252:0", -1);

  // A plain disk and a partition on it.
  auto s = DescribeBlockDevice(sys.root(), 8, 0);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "sda");
  s = DescribeBlockDevice(sys.root(), 8, 1);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "sda");

  // NVMe, whole and partitioned.
  s = DescribeBlockDevice(sys.root(), 259, 0);
  CHECK(s.medium == StorageMedium::kSolidState && s.device == "nvme0n1");
  s = DescribeBlockDevice(sys.root(), 259, 1);
  CHECK(s.medium == StorageMedium::kSolidState && s.device == "nvme0n1");

  // Device-mapper over rotational partitions reports its disk once, and the
  // volume's own rotational=0 does not hide it.
  sys.Volume("dm-0", "253:0", {sda1, sda2});
  s = DescribeBlockDevice(sys.root(), 253, 0);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "sda");

  // LVM over an MD mirror of two spinning disks: two levels of slaves.
  const auto md0 = sys.Volume("md0", "9:0", {sdb, sda2});
  sys.Volume("dm-1", "253:1", {md0});
  s = DescribeBlockDevice(sys.root(), 253, 1);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "sda+sdb");

  // dm-crypt over NVMe stays solid state.
  const auto dm2 = sys.Volume("dm-2", "253:2", {nvme_p1});
  s = DescribeBlockDevice(sys.root(), 253, 2);
  CHECK(s.medium == StorageMedium::kSolidState && s.device == "nvme0n1");

  // A mix with one spinning disk is rotational: those reads are slow.
  sys.Volume("dm-3", "253:3", {nvme_p1, sdb});
  s = DescribeBlockDevice(sys.root(), 253, 3);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "nvme0n1+sdb");

  // btrfs over dm-crypt over NVMe: the mount names dm-2, a single-device
  // file system.
  sys.Btrfs("de905c56", {dm2});
  s = gufo::platform::DescribeFileSystemDevices(sys.root(), 253, 2);
  CHECK(s.medium == StorageMedium::kSolidState && s.device == "nvme0n1");
  // A two-device btrfs mounted by its flash member still reads the disk.
  sys.Btrfs("ec57ffa4", {nvme_p1, sdb});
  s = gufo::platform::DescribeFileSystemDevices(sys.root(), 259, 1);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "nvme0n1+sdb");
  // A device no btrfs lists is described alone.
  s = gufo::platform::DescribeFileSystemDevices(sys.root(), 8, 1);
  CHECK(s.medium == StorageMedium::kRotational && s.device == "sda");
  s = gufo::platform::DescribeFileSystemDevices(sys.root(), 7, 7);
  CHECK(s.medium == StorageMedium::kUnknown && s.device == "7:7");

  // No queue/rotational: unknown, named.
  s = DescribeBlockDevice(sys.root(), 252, 0);
  CHECK(s.medium == StorageMedium::kUnknown && s.device == "vda");
  // An anonymous device (ZFS, btrfs, NFS) has no /sys/dev/block entry.
  s = DescribeBlockDevice(sys.root(), 0, 52);
  CHECK(s.medium == StorageMedium::kUnknown && s.device == "0:52");
  // A missing tree is unknown, never an error.
  s = DescribeBlockDevice(sys.root() / "missing", 8, 0);
  CHECK(s.medium == StorageMedium::kUnknown);
}

void TestMounts() {
  using gufo::platform::FindMount;
  const std::string mountinfo =
      "45 1 0:38 /root / rw,noatime shared:1 - btrfs /dev/mapper/cryptroot "
      "rw,compress=zstd:3,ssd\n"
      "47 45 0:29 / /run rw,nosuid,nodev shared:2 - tmpfs tmpfs rw\n"
      "60 45 0:50 / /tank rw - zfs tank rw,xattr\n"
      "61 60 0:51 / /tank/models rw - zfs tank/models rw,xattr\n"
      "62 45 0:52 / /mnt/my\\040disk rw shared:9 master:3 - ext4 /dev/sdb1 rw\n"
      "63 45 0:53 / /models rw - nfs4 nas:/export rw\n"
      "broken line\n"
      "64 45 0:54 / /run/stacked rw - tmpfs first rw\n"
      "65 45 0:55 / /run/stacked rw - tmpfs second rw\n";
  auto m = FindMount(mountinfo, "/var/lib/gufo/models/x.gguf");
  CHECK(m && m->mount_point == "/" && m->fs_type == "btrfs" &&
        m->source == "/dev/mapper/cryptroot");
  m = FindMount(mountinfo, "/tank/models/q4/model.gguf");
  CHECK(m && m->fs_type == "zfs" && m->source == "tank/models");
  // A sibling sharing a prefix is not inside the mount.
  m = FindMount(mountinfo, "/tank/models2/model.gguf");
  CHECK(m && m->source == "tank");
  m = FindMount(mountinfo, "/mnt/my disk/model.gguf");
  CHECK(m && m->fs_type == "ext4" && m->source == "/dev/sdb1");
  m = FindMount(mountinfo, "/models/a");
  CHECK(m && m->fs_type == "nfs4" && m->source == "nas:/export");
  m = FindMount(mountinfo, "/run/stacked/a");
  CHECK(m && m->source == "second");
  CHECK(!FindMount(mountinfo, "relative/path").has_value());
  // The file's device names its mount exactly, even when the path would
  // pick another one (a bind mount) or no path is known.
  m = FindMount(mountinfo, "/tank/models/q4/model.gguf", "0:52");
  CHECK(m && m->fs_type == "ext4" && m->source == "/dev/sdb1");
  m = FindMount(mountinfo, "", "0:38");
  CHECK(m && m->source == "/dev/mapper/cryptroot");
  // An unlisted device (a btrfs subvolume without its own mount) falls back
  // to the path.
  m = FindMount(mountinfo, "/tank/models/a", "0:99");
  CHECK(m && m->source == "tank/models");
  // The longest mount point wins over a shorter one listed after it.
  m = FindMount(
      "70 1 0:60 / /data/deep rw - ext4 /dev/sdc1 rw\n"
      "71 1 0:61 / /data rw - ext4 /dev/sdd1 rw\n",
      "/data/deep/x");
  CHECK(m && m->source == "/dev/sdc1");
  CHECK(!FindMount("", "/a").has_value());
}

void TestNames() {
  CHECK(gufo::platform::StorageMediumName(StorageMedium::kRotational) ==
        "rotational");
  CHECK(gufo::platform::StorageMediumName(StorageMedium::kSolidState) ==
        "solid_state");
  CHECK(gufo::platform::StorageMediumName(StorageMedium::kUnknown) ==
        "unknown");
}

void TestProbe() {
  const auto path =
      fs::temp_directory_path() / ("gufo_storage_probe_" + Unique());
  {
    std::ofstream out(path, std::ios::binary);
    const std::string block(1 << 16, 'x');
    for (int i = 0; i < 16; ++i)
      out << block;
  }
  auto file = gufo::platform::OpenReadFile(path);
  CHECK(gufo::platform::FileValid(file));
  // Ranges without a whole page are refused before any read.
  CHECK(!gufo::platform::ProbeRandomReadLatency(file, 10, 100, 8,
                                                std::chrono::milliseconds(50))
             .has_value());
  CHECK(!gufo::platform::ProbeRandomReadLatency(file, 0, 1 << 20, 0,
                                                std::chrono::milliseconds(50))
             .has_value());
  // tmpfs refuses direct I/O: then there is no figure. Elsewhere the probe
  // stays within its read count.
  const auto probe = gufo::platform::ProbeRandomReadLatency(
      file, 100, (1 << 20) - 100, 8, std::chrono::milliseconds(200));
  if (probe.has_value()) {
    CHECK(probe->reads >= 1 && probe->reads <= 8);
  }
  // Reads past the end of the file fail, and a failed read gives no figure.
  CHECK(!gufo::platform::ProbeRandomReadLatency(file, std::uint64_t{1} << 30,
                                                1 << 20, 4,
                                                std::chrono::milliseconds(50))
             .has_value());
  // The real file classifies without failing, whatever holds it.
  const auto real = gufo::platform::DescribeFileStorage(file);
  std::printf(
      "temp file storage: %s on %s\n",
      std::string(gufo::platform::StorageMediumName(real.medium)).c_str(),
      real.device.c_str());
  gufo::platform::CloseFile(file);
  fs::remove(path);
}

}  // namespace

int main() {
  TestNames();
  TestMounts();
#if !defined(_WIN32)
  TestSysfsLayouts();
#endif
  TestProbe();
  std::puts("platform_storage_medium_test: OK");
  return 0;
}
