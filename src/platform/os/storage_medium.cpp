#include "src/platform/os/storage_medium.hpp"

#include <algorithm>
#include <fstream>
#include <memory>
#include <new>
#include <system_error>
#include <vector>

#include "src/platform/os/fs.hpp"

namespace gufo::platform {
namespace {

namespace fs = std::filesystem;

// Device-mapper stacks are a few levels deep; the bound stops a cyclic fake
// or corrupt tree.
constexpr int kMaxSlaveDepth = 8;
// Direct reads are aligned to this, which covers every logical block size
// Linux and Windows use.
constexpr std::size_t kProbePage = 4096;

struct Disks {
  std::vector<std::string> names;
  bool rotational{false};
  bool unknown{false};
};

/// The disks under sysfs block directory `dir`, a disk, partition or
/// stacked volume.
void CollectDisks(const fs::path& dir, int depth, Disks& out) {
  std::error_code ec;
  if (depth > kMaxSlaveDepth) {
    out.unknown = true;
    return;
  }
  const fs::path slaves = dir / "slaves";
  if (fs::is_directory(slaves, ec)) {
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(slaves, ec))
      found.push_back(entry.path());
    if (!found.empty()) {
      std::sort(found.begin(), found.end());
      for (const auto& slave : found) {
        const auto resolved = fs::canonical(slave, ec);
        if (ec) {
          out.unknown = true;
          continue;
        }
        CollectDisks(resolved, depth + 1, out);
      }
      return;
    }
  }
  // A partition's queue is its disk's, one directory up.
  if (fs::exists(dir / "partition", ec)) {
    CollectDisks(dir.parent_path(), depth + 1, out);
    return;
  }
  const auto name = dir.filename().string();
  if (std::find(out.names.begin(), out.names.end(), name) == out.names.end())
    out.names.push_back(name);
  std::ifstream rotational(dir / "queue" / "rotational");
  int value = -1;
  if (!(rotational >> value) || (value != 0 && value != 1)) {
    out.unknown = true;
    return;
  }
  out.rotational = out.rotational || value == 1;
}

}  // namespace

std::string_view StorageMediumName(StorageMedium medium) noexcept {
  switch (medium) {
    case StorageMedium::kSolidState:
      return "solid_state";
    case StorageMedium::kRotational:
      return "rotational";
    case StorageMedium::kUnknown:
      break;
  }
  return "unknown";
}

namespace {

/// Classifies the block devices at sysfs directories `dirs`, named `id`
/// when none resolves.
FileStorage DescribeDirs(const std::vector<fs::path>& dirs, std::string id) {
  FileStorage storage;
  storage.device = std::move(id);
  Disks disks;
  for (const auto& dir : dirs)
    CollectDisks(dir, 0, disks);
  if (disks.names.empty())
    return storage;
  storage.device.clear();
  for (const auto& name : disks.names) {
    if (!storage.device.empty())
      storage.device += '+';
    storage.device += name;
  }
  // A spinning disk anywhere in the stack slows the reads it serves, even
  // when another disk is unknown.
  storage.medium = disks.rotational ? StorageMedium::kRotational
                   : disks.unknown  ? StorageMedium::kUnknown
                                    : StorageMedium::kSolidState;
  return storage;
}

std::string DeviceId(std::uint32_t major, std::uint32_t minor) {
  return std::to_string(major) + ":" + std::to_string(minor);
}

}  // namespace

FileStorage DescribeBlockDevice(const std::filesystem::path& sys_root,
                                std::uint32_t major, std::uint32_t minor) {
  const auto id = DeviceId(major, minor);
  std::error_code ec;
  const auto dir = fs::canonical(sys_root / "dev" / "block" / id, ec);
  if (ec)
    return {StorageMedium::kUnknown, id};
  return DescribeDirs({dir}, id);
}

FileStorage DescribeFileSystemDevices(const std::filesystem::path& sys_root,
                                      std::uint32_t major,
                                      std::uint32_t minor) {
  const auto id = DeviceId(major, minor);
  std::error_code ec;
  const auto dir = fs::canonical(sys_root / "dev" / "block" / id, ec);
  if (ec)
    return {StorageMedium::kUnknown, id};
  const fs::path btrfs = sys_root / "fs" / "btrfs";
  if (fs::is_directory(btrfs, ec)) {
    for (const auto& file_system : fs::directory_iterator(btrfs, ec)) {
      const fs::path devices = file_system.path() / "devices";
      if (!fs::is_directory(devices, ec))
        continue;
      std::vector<fs::path> members;
      bool holds = false;
      for (const auto& member : fs::directory_iterator(devices, ec)) {
        const auto resolved = fs::canonical(member.path(), ec);
        if (ec)
          continue;
        holds = holds || resolved == dir;
        members.push_back(resolved);
      }
      if (holds) {
        std::sort(members.begin(), members.end());
        return DescribeDirs(members, id);
      }
    }
  }
  return DescribeDirs({dir}, id);
}

std::optional<MountEntry> FindMount(std::string_view mountinfo,
                                    std::string_view path,
                                    std::string_view device) {
  const auto unescape = [](std::string_view field) {
    std::string out;
    for (std::size_t i = 0; i < field.size(); ++i) {
      if (field[i] == '\\' && i + 3 < field.size() && field[i + 1] >= '0' &&
          field[i + 1] <= '3' && field[i + 2] >= '0' && field[i + 2] <= '7' &&
          field[i + 3] >= '0' && field[i + 3] <= '7') {
        out +=
            static_cast<char>((field[i + 1] - '0') * 64 +
                              (field[i + 2] - '0') * 8 + (field[i + 3] - '0'));
        i += 3;
      } else {
        out += field[i];
      }
    }
    return out;
  };
  const auto holds = [&](const std::string& mount) {
    if (mount == "/")
      return !path.empty() && path.front() == '/';
    return path.size() >= mount.size() &&
           path.substr(0, mount.size()) == mount &&
           (path.size() == mount.size() || path[mount.size()] == '/');
  };
  std::optional<MountEntry> best;
  std::optional<MountEntry> exact;
  while (!mountinfo.empty()) {
    const auto eol = mountinfo.find('\n');
    std::string_view line = mountinfo.substr(0, eol);
    mountinfo = eol == std::string_view::npos ? std::string_view{}
                                              : mountinfo.substr(eol + 1);
    std::vector<std::string_view> fields;
    for (std::size_t at = 0; at < line.size();) {
      const auto space = line.find(' ', at);
      const auto end = space == std::string_view::npos ? line.size() : space;
      if (end > at)
        fields.push_back(line.substr(at, end - at));
      at = end + 1;
    }
    // id parent major:minor root mount-point options [optional...] - type
    // source super-options
    const auto dash = std::find(fields.begin(), fields.end(), "-");
    if (fields.size() < 5 || dash == fields.end() ||
        dash - fields.begin() < 6 || fields.end() - dash < 3)
      continue;
    MountEntry entry{unescape(fields[4]), unescape(*(dash + 1)),
                     unescape(*(dash + 2))};
    if (!device.empty() && fields[2] == device) {
      exact = entry;
      continue;
    }
    if (!holds(entry.mount_point))
      continue;
    if (!best || entry.mount_point.size() >= best->mount_point.size())
      best = std::move(entry);
  }
  return exact ? exact : best;
}

std::optional<ReadLatency> ProbeRandomReadLatency(
    PlatformFile file, std::uint64_t offset, std::uint64_t length,
    std::size_t reads, std::chrono::milliseconds budget) noexcept {
  const std::uint64_t first = (offset + kProbePage - 1) / kProbePage;
  const std::uint64_t end = (offset + length) / kProbePage;
  if (reads == 0 || end <= first)
    return std::nullopt;
  const PlatformFile direct = ReopenUnbuffered(file);
  if (!FileValid(direct))
    return std::nullopt;
  struct Close {
    PlatformFile file;
    ~Close() { CloseFile(file); }
  } close{direct};
  struct Free {
    void operator()(void* p) const noexcept {
      ::operator delete(p, std::align_val_t{kProbePage});
    }
  };
  std::unique_ptr<void, Free> page(
      ::operator new(kProbePage, std::align_val_t{kProbePage}, std::nothrow));
  if (!page)
    return std::nullopt;
  // A fixed sequence keeps the probe repeatable for the same file.
  std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ offset ^ length;
  const auto next_page = [&] {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (first + z % (end - first)) * kProbePage;
  };
  const auto read_page = [&](std::uint64_t at) {
    std::error_code ec;
    for (;;) {
      const auto n = ReadAt(direct, at, page.get(), kProbePage, ec);
      if (n == 0 && ec == std::errc::interrupted)
        continue;
      return n == kProbePage;
    }
  };
  using Clock = std::chrono::steady_clock;
  // The first read pays an idle device's wake-up, which a stream of row
  // reads does not.
  if (!read_page(next_page()))
    return std::nullopt;
  std::vector<std::chrono::microseconds> samples;
  try {
    samples.reserve(reads);
  } catch (const std::bad_alloc&) {
    return std::nullopt;
  }
  const auto deadline = Clock::now() + budget;
  while (samples.size() < reads) {
    const auto at = next_page();
    const auto start = Clock::now();
    if (!read_page(at))
      return std::nullopt;
    const auto stop = Clock::now();
    samples.push_back(
        std::chrono::duration_cast<std::chrono::microseconds>(stop - start));
    if (stop >= deadline)
      break;
  }
  const auto mid =
      samples.begin() + static_cast<std::ptrdiff_t>(samples.size() / 2);
  std::nth_element(samples.begin(), mid, samples.end());
  return ReadLatency{.median = *mid, .reads = samples.size()};
}

}  // namespace gufo::platform
