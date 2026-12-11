#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/vfs.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/fs.hpp"

namespace gufo::platform {
namespace {

constexpr std::size_t kMaxTransfer = 0x7ffff000;  // Linux write() cap.

std::error_code Errno() noexcept {
  return {errno, std::generic_category()};
}

std::int64_t ToNs(const timespec& ts) noexcept {
  return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 +
         static_cast<std::int64_t>(ts.tv_nsec);
}

FileInfo FromStat(const struct stat& st) noexcept {
  return {static_cast<std::uint64_t>(st.st_dev),
          static_cast<std::uint64_t>(st.st_ino),
          static_cast<std::uint64_t>(st.st_size),
          ToNs(st.st_mtim),
          ToNs(st.st_ctim),
          S_ISREG(st.st_mode) != 0,
          static_cast<std::uint32_t>(st.st_nlink),
          static_cast<std::uint32_t>(st.st_uid),
          static_cast<std::uint32_t>(st.st_mode & 07777)};
}

int OpenFlags(FileMode mode) noexcept {
  switch (mode) {
    case FileMode::kRead:
      // O_NONBLOCK keeps a FIFO carrying a cache file's name from blocking
      // the open; regular files ignore it.
      return O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW;
    case FileMode::kCreateNew:
      return O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW;
    case FileMode::kOpenOrCreate:
      return O_RDWR | O_CREAT | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW;
  }
  return 0;
}

int DirectoryFlags() noexcept {
  return O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
}

int SyncLoop(int fd) noexcept {
  int result;
  do {
    result = fsync(fd);
  } while (result < 0 && errno == EINTR);
  return result;
}

}  // namespace

Directory::Directory(Directory&& other) noexcept
    : valid_(other.valid_), path_(std::move(other.path_)), fd_(other.fd_) {
  other.valid_ = false;
  other.fd_ = -1;
}

Directory& Directory::operator=(Directory&& other) noexcept {
  if (this != &other) {
    Close();
    valid_ = std::exchange(other.valid_, false);
    path_ = std::move(other.path_);
    fd_ = std::exchange(other.fd_, -1);
  }
  return *this;
}

Directory::~Directory() {
  Close();
}

void Directory::Close() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  valid_ = false;
}

bool Directory::Open(const std::filesystem::path& path,
                     std::error_code& ec) noexcept {
  ec.clear();
  Close();
  const int fd = ::open(path.c_str(), DirectoryFlags());
  if (fd < 0) {
    ec = Errno();
    return false;
  }
  valid_ = true;
  path_ = path;
  fd_ = fd;
  return true;
}

PlatformFile OpenAt(const Directory& dir, std::string_view name, FileMode mode,
                    std::error_code& ec) noexcept {
  ec.clear();
  const int fd = ::openat(dir.fd_, std::string(name).c_str(), OpenFlags(mode),
                          mode == FileMode::kRead ? 0 : 0600);
  if (fd < 0) {
    ec = Errno();
    return kInvalidFile;
  }
  return fd;
}

Directory OpenDirectoryAt(const Directory& dir, std::string_view name,
                          std::error_code& ec) noexcept {
  ec.clear();
  Directory result;
  const int fd = ::openat(dir.fd_, std::string(name).c_str(), DirectoryFlags());
  if (fd < 0) {
    ec = Errno();
    return result;
  }
  result.valid_ = true;
  result.path_ = dir.path_ / std::string(name);
  result.fd_ = fd;
  return result;
}

bool Stat(PlatformFile file, FileInfo* out, std::error_code& ec) noexcept {
  ec.clear();
  struct stat st{};
  if (::fstat(file, &st) != 0) {
    ec = Errno();
    return false;
  }
  *out = FromStat(st);
  return true;
}

bool StatAt(const Directory& dir, std::string_view name, bool follow_symlinks,
            FileInfo* out, std::error_code& ec) noexcept try {
  ec.clear();
  struct stat st{};
  const int flags = follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;
  if (::fstatat(dir.fd_, std::string(name).c_str(), &st, flags) != 0) {
    ec = Errno();
    return false;
  }
  *out = FromStat(st);
  return true;
} catch (const std::bad_alloc&) {
  ec = std::make_error_code(std::errc::not_enough_memory);
  return false;
}

RenameResult RenameNoReplace(const Directory& from_dir,
                             std::string_view from_name,
                             const Directory& to_dir, std::string_view to_name,
                             std::error_code& ec) noexcept {
  ec.clear();
  const int result = static_cast<int>(
      ::syscall(SYS_renameat2, from_dir.fd_, std::string(from_name).c_str(),
                to_dir.fd_, std::string(to_name).c_str(), RENAME_NOREPLACE));
  if (result == 0)
    return RenameResult::kRenamed;
  ec = Errno();
  return ec == std::errc::file_exists ? RenameResult::kTargetExists
                                      : RenameResult::kFailed;
}

bool Rename(const Directory& from_dir, std::string_view from_name,
            const Directory& to_dir, std::string_view to_name,
            std::error_code& ec) noexcept {
  ec.clear();
  if (::renameat(from_dir.fd_, std::string(from_name).c_str(), to_dir.fd_,
                 std::string(to_name).c_str()) != 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool Unlink(const Directory& dir, std::string_view name,
            std::error_code& ec) noexcept {
  ec.clear();
  if (::unlinkat(dir.fd_, std::string(name).c_str(), 0) != 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool MakeDirectory(const std::filesystem::path& path,
                   std::error_code& ec) noexcept {
  ec.clear();
  if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
    ec = Errno();
    return false;
  }
  return true;
}

bool MakeDirectoryAt(const Directory& dir, std::string_view name,
                     std::error_code& ec) noexcept {
  ec.clear();
  if (::mkdirat(dir.fd_, std::string(name).c_str(), 0700) != 0 &&
      errno != EEXIST) {
    ec = Errno();
    return false;
  }
  return true;
}

bool TryLockExclusive(PlatformFile file, std::error_code& ec) noexcept {
  ec.clear();
  if (::flock(file, LOCK_EX | LOCK_NB) != 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool SyncFile(PlatformFile file, std::error_code& ec) noexcept {
  ec.clear();
  if (SyncLoop(file) < 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool SyncDirectory(const Directory& dir, std::error_code& ec) noexcept {
  ec.clear();
  if (SyncLoop(dir.fd_) < 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool SyncFilesystem(const Directory& dir, std::error_code& ec) noexcept {
  ec.clear();
#ifdef __linux__
  // Only local filesystems whose syncfs commits like fsync and reports
  // writeback errors: FUSE, network and stacked ones (eCryptfs) may return
  // without flushing to stable storage. Others fsync each file.
  struct statfs info{};
  if (::fstatfs(dir.fd_, &info) != 0) {
    ec = Errno();
    return false;
  }
  switch (static_cast<std::uint32_t>(info.f_type)) {
    case 0x0000EF53u:  // ext2, ext3, ext4
    case 0x58465342u:  // XFS
    case 0x9123683Eu:  // Btrfs
    case 0xF2F52010u:  // F2FS
    case 0x01021994u:  // tmpfs
      break;
    default:
      ec = std::make_error_code(std::errc::function_not_supported);
      return false;
  }
  for (;;) {
    if (::syncfs(dir.fd_) == 0)
      return true;
    if (errno == EINTR)
      continue;
    ec = Errno();
    return false;
  }
#else
  (void)dir;
  ec = std::make_error_code(std::errc::function_not_supported);
  return false;
#endif
}

bool SyncAncestors(const Directory& dir, std::error_code& ec) noexcept {
  ec.clear();
  int ancestor = ::openat(dir.fd_, "..", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  for (;;) {
    if (ancestor < 0) {
      ec = Errno();
      return false;
    }
    const int synced = SyncLoop(ancestor);
    const int parent =
        ::openat(ancestor, "..", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    struct stat a{}, b{};
    const bool stat_ok =
        parent >= 0 && ::fstat(ancestor, &a) == 0 && ::fstat(parent, &b) == 0;
    const int parent_errno = errno;
    ::close(ancestor);
    if (synced < 0 || !stat_ok) {
      if (parent >= 0)
        ::close(parent);
      errno = parent_errno;
      ec = Errno();
      return false;
    }
    if (a.st_dev == b.st_dev && a.st_ino == b.st_ino) {
      ::close(parent);
      return true;
    }
    ancestor = parent;
  }
}

void Advise(PlatformFile file, AdviseHint hint, std::uint64_t offset,
            std::uint64_t length) noexcept {
  const auto max_offset =
      static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
  if (offset > max_offset)
    return;
  const auto clamped = std::min<std::uint64_t>(length, max_offset - offset);
  const int advice =
      hint == AdviseHint::kDontNeed ? POSIX_FADV_DONTNEED : POSIX_FADV_WILLNEED;
  (void)::posix_fadvise(file, static_cast<off_t>(offset),
                        static_cast<off_t>(clamped), advice);
}

namespace {
// One directory entry of a listing batch and its stat result.
struct ListedEntry {
  std::string name;
  struct stat st;
  int error;
};
// Entries held at once: bounds a listing's memory whatever the directory size.
constexpr std::size_t kListBatch = 16384;
// Below this a batch is stat'd inline: thread start-up would cost more.
constexpr std::size_t kParallelStatMin = 1024;
constexpr unsigned kMaxStatThreads = 8;

// Stats one batch across threads. Start() returns at once, so the caller can
// visit the previous batch meanwhile; Finish() helps and waits for the rest.
class BatchStat {
public:
  explicit BatchStat(int directory) : directory_(directory) {}
  ~BatchStat() { helpers_.clear(); }
  std::vector<ListedEntry>& Entries() noexcept { return batch_; }
  void Start() {
    next_.store(0, std::memory_order_relaxed);
    if (batch_.size() < kParallelStatMin)
      return;
    const auto wanted =
        std::min(kMaxStatThreads, std::thread::hardware_concurrency());
    try {
      for (unsigned i = 1; i < wanted; ++i)
        helpers_.emplace_back([this]() noexcept { Work(); });
    } catch (const std::system_error&) {
      // The caller's thread and any helper already started finish the batch.
    }
  }
  void Finish() {
    Work();
    helpers_.clear();
  }

private:
  void Work() noexcept {
    constexpr std::size_t kStride = 128;
    for (;;) {
      const auto begin = next_.fetch_add(kStride, std::memory_order_relaxed);
      if (begin >= batch_.size())
        return;
      const auto end = std::min(batch_.size(), begin + kStride);
      for (auto i = begin; i < end; ++i)
        if (::fstatat(directory_, batch_[i].name.c_str(), &batch_[i].st,
                      AT_SYMLINK_NOFOLLOW) != 0)
          batch_[i].error = errno;
    }
  }
  int directory_;
  std::vector<ListedEntry> batch_;
  std::atomic<std::size_t> next_{0};
  std::vector<std::jthread> helpers_;
};
}  // namespace

bool ListDirectory(
    const Directory& dir,
    const std::function<void(std::string_view, const FileInfo&)>& visit,
    std::error_code& ec) {
  ec.clear();
  const int copy = ::openat(dir.fd_, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (copy < 0) {
    ec = Errno();
    return false;
  }
  auto close_directory = [](DIR* d) { closedir(d); };
  const std::unique_ptr<DIR, decltype(close_directory)> stream(fdopendir(copy),
                                                               close_directory);
  if (!stream) {
    ::close(copy);
    ec = Errno();
    return false;
  }
  // One stat per entry dominates a large listing, so entries are read in
  // bounded batches and each batch is stat'd across threads while the caller's
  // thread visits the batch before it. The visitor still runs on that thread
  // alone, in directory order.
  BatchStat stats[2] = {BatchStat(dir.fd_), BatchStat(dir.fd_)};
  const auto visit_all = [&](std::vector<ListedEntry>& batch) {
    for (const auto& entry : batch) {
      if (entry.error != 0) {
        ec = std::error_code(entry.error, std::generic_category());
        return false;
      }
      visit(entry.name, FromStat(entry.st));
    }
    batch.clear();
    return true;
  };
  for (unsigned current = 0;; current ^= 1) {
    auto& batch = stats[current].Entries();
    while (batch.size() < kListBatch) {
      errno = 0;
      const auto* entry = readdir(stream.get());
      if (entry == nullptr) {
        if (errno != 0) {
          ec = Errno();
          return false;
        }
        break;
      }
      const std::string_view name(entry->d_name);
      if (name != "." && name != "..")
        batch.push_back({std::string(name), {}, 0});
    }
    const bool last = batch.size() < kListBatch;
    stats[current].Start();
    // The previous batch is complete: its Finish() ran last time round.
    if (!visit_all(stats[current ^ 1].Entries()))
      return false;
    stats[current].Finish();
    if (last)
      return visit_all(batch);
  }
}

std::filesystem::path UserCacheDirectory() noexcept {
  const char* base = std::getenv("XDG_CACHE_HOME");
  if (base != nullptr && *base != '\0')
    return base;
  const char* home = std::getenv("HOME");
  if (home == nullptr || *home == '\0')
    return {};
  return std::filesystem::path(home) / ".cache";
}

std::filesystem::path UserDataDirectory() noexcept {
  const char* base = std::getenv("XDG_DATA_HOME");
  if (base != nullptr && *base != '\0')
    return base;
  const char* home = std::getenv("HOME");
  if (home == nullptr || *home == '\0')
    return {};
  return std::filesystem::path(home) / ".local" / "share";
}

bool CloneFile(const std::filesystem::path& from,
               const std::filesystem::path& to, std::error_code& ec) noexcept {
  ec.clear();
#if defined(FICLONE)
  const int source = ::open(from.c_str(), O_RDONLY | O_CLOEXEC);
  if (source < 0) {
    ec = Errno();
    return false;
  }
  struct stat info{};
  if (::fstat(source, &info) != 0) {
    ec = Errno();
    ::close(source);
    return false;
  }
  const int target = ::open(to.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                            info.st_mode & 0777);
  if (target < 0) {
    ec = Errno();
    ::close(source);
    return false;
  }
  const bool cloned = ::ioctl(target, FICLONE, source) == 0;
  if (!cloned)
    ec = Errno();
  ::close(target);
  ::close(source);
  if (!cloned)
    ::unlink(to.c_str());
  return cloned;
#else
  (void)from;
  (void)to;
  ec = std::make_error_code(std::errc::operation_not_supported);
  return false;
#endif
}

std::size_t Write(PlatformFile file, const void* data, std::size_t bytes,
                  std::error_code& ec) noexcept {
  ec.clear();
  const auto n = ::write(file, data, std::min(bytes, kMaxTransfer));
  if (n < 0) {
    ec = Errno();
    return 0;
  }
  return static_cast<std::size_t>(n);
}

std::size_t Read(PlatformFile file, void* output, std::size_t bytes,
                 std::error_code& ec) noexcept {
  ec.clear();
  const auto n = ::read(file, output, std::min(bytes, kMaxTransfer));
  if (n < 0) {
    ec = Errno();
    return 0;
  }
  return static_cast<std::size_t>(n);
}

std::size_t ReadAt(PlatformFile file, std::uint64_t offset, void* output,
                   std::size_t bytes, std::error_code& ec) noexcept {
  ec.clear();
  const auto n = ::pread(file, output, std::min(bytes, kMaxTransfer),
                         static_cast<off_t>(offset));
  if (n < 0) {
    ec = Errno();
    return 0;
  }
  return static_cast<std::size_t>(n);
}

bool OwnerOnly(const FileInfo& info, std::uint32_t forbidden,
               std::uint32_t required) noexcept {
  return info.user_id == ::geteuid() && (info.permissions & forbidden) == 0 &&
         (info.permissions & required) == required;
}

PlatformFile OpenForAppend(const std::filesystem::path& path,
                           std::error_code& ec) noexcept {
  ec.clear();
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
                        S_IRUSR | S_IWUSR);
  if (fd < 0)
    ec = Errno();
  return fd;
}

std::uint64_t SeekToEnd(PlatformFile file, std::error_code& ec) noexcept {
  ec.clear();
  const off_t end = ::lseek(file, 0, SEEK_END);
  if (end < 0) {
    ec = Errno();
    return 0;
  }
  return static_cast<std::uint64_t>(end);
}

bool SeekTo(PlatformFile file, std::uint64_t offset,
            std::error_code& ec) noexcept {
  ec.clear();
  if (::lseek(file, static_cast<off_t>(offset), SEEK_SET) !=
      static_cast<off_t>(offset)) {
    ec = Errno();
    return false;
  }
  return true;
}

bool TouchAt(const Directory& dir, std::string_view name) noexcept {
  return ::utimensat(dir.fd_, std::string(name).c_str(), nullptr,
                     AT_SYMLINK_NOFOLLOW) == 0;
}

bool LockDirectoryShared(const Directory& dir) noexcept {
  while (::flock(dir.fd_, LOCK_SH) != 0) {
    if (errno != EINTR)
      return false;
  }
  return true;
}

bool TryLockDirectoryExclusive(const Directory& dir) noexcept {
  while (::flock(dir.fd_, LOCK_EX | LOCK_NB) != 0) {
    if (errno != EINTR)
      return false;
  }
  return true;
}

void UnlockDirectory(const Directory& dir) noexcept {
  while (::flock(dir.fd_, LOCK_UN) != 0 && errno == EINTR) {
  }
}

std::FILE* OpenMemoryWriteStream(void* buffer, std::size_t capacity) noexcept {
  return ::fmemopen(buffer, capacity, "wb");
}

bool FinishMemoryWriteStream(std::FILE* stream, void*, std::size_t) noexcept {
  return stream != nullptr && std::fclose(stream) == 0;
}

std::FILE* OpenMemoryReadStream(const void* buffer,
                                std::size_t bytes) noexcept {
  return ::fmemopen(const_cast<void*>(buffer), bytes, "rb");
}

bool Truncate(PlatformFile file, std::uint64_t bytes,
              std::error_code& ec) noexcept {
  ec.clear();
  if (::ftruncate(file, static_cast<off_t>(bytes)) != 0) {
    ec = Errno();
    return false;
  }
  return true;
}

bool RestrictToOwner(const std::filesystem::path& path) noexcept {
  return ::chmod(path.c_str(), 0700) == 0;
}

}  // namespace gufo::platform
