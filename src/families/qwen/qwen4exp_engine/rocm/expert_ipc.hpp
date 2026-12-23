#ifndef GUFO_QWEN4EXP_ROCM_EXPERT_IPC_HPP_
#define GUFO_QWEN4EXP_ROCM_EXPERT_IPC_HPP_

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace gufo::models::qwen4exp::rocm {

// Linux, same trusted user/build/device. One immutable publication per
// directory.
class ExpertIpc {
  // Same-build wire format. Fields: version, file identity and timestamp,
  // byte range (including tail), GGUF type, geometry and upload order.
  static constexpr std::uint64_t kManifestVersion = 1;
  using Key = std::array<std::uint64_t, 13>;
  struct Record {
    Key key;
    hipIpcMemHandle_t handle;
  };
  int dir = -1, file = -1;
  bool published = false;
  std::vector<void*> buffers;
  std::uint64_t total = 0;
  bool fail(const char* what) {
    std::fprintf(stderr, "expert_ipc error=%s index=%zu\n", what,
                 buffers.size());
    return false;
  }
  bool check(hipError_t e) {
    return e == hipSuccess || fail(hipGetErrorString(e));
  }

public:
  bool owner = false;
  ExpertIpc() = default;
  ExpertIpc(const ExpertIpc&) = delete;
  ExpertIpc& operator=(const ExpertIpc&) = delete;
  bool start(const char* path, bool exporting) {
    owner = exporting;
    dir = open(path, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    struct stat s{};
    if (dir < 0 || fstat(dir, &s) || s.st_uid != geteuid() || (s.st_mode & 077))
      return fail("need a private run directory");
    if (owner) {
      file =
          openat(dir, "pending", O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
      if (file < 0 || flock(file, LOCK_EX | LOCK_NB))
        return fail("need fresh directory");
    } else {
      if (flock(dir, LOCK_SH | LOCK_NB))
        return fail("owner stopping");
      file = openat(dir, "ready", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      // Only a live publisher holds the exclusive lock on this inode.
      if (file < 0 || fstat(file, &s) || !S_ISREG(s.st_mode) ||
          s.st_uid != geteuid() || (s.st_mode & 077) ||
          flock(file, LOCK_SH | LOCK_NB) == 0 || errno != EWOULDBLOCK)
        return fail("missing or stale owner");
    }
    return true;
  }
  bool bind(int fd, std::uint64_t offset, std::size_t bytes, std::uint64_t type,
            std::size_t cols, std::size_t rows, std::size_t experts,
            void** out) {
    struct stat s{};
    if (fstat(fd, &s) || !S_ISREG(s.st_mode))
      return fail("not file backed");
    const Key key{kManifestVersion,
                  s.st_dev,
                  s.st_ino,
                  std::uint64_t(s.st_size),
                  std::uint64_t(s.st_mtim.tv_sec),
                  std::uint64_t(s.st_mtim.tv_nsec),
                  offset,
                  bytes,
                  type,
                  cols,
                  rows,
                  experts,
                  buffers.size()};
    Record r{};
    if (owner) {
      if (!check(hipMalloc(out, bytes)))
        return false;
      buffers.push_back(*out);
      r.key = key;
      if (!check(hipIpcGetMemHandle(&r.handle, *out)))
        return false;
      if (write(file, &r, sizeof r) != sizeof r)
        return fail("manifest write");
    } else {
      if (read(file, &r, sizeof r) != sizeof r || r.key != key)
        return fail("tensor mismatch");
      if (!check(hipIpcOpenMemHandle(out, r.handle,
                                     hipIpcMemLazyEnablePeerAccess)))
        return false;
      buffers.push_back(*out);
    }
    total += bytes;
    return true;
  }
  // Called only after stager drain and successful device synchronization.
  bool finish() {
    if (buffers.empty())
      return fail("no shareable experts");
    if (owner) {
      if (linkat(dir, "pending", dir, "ready", 0))
        return fail("publish");
      published = true;
    } else {
      char c;
      if (read(file, &c, 1) != 0)
        return fail("manifest length");
    }
    std::fprintf(stderr, "event=expert_ipc role=%s tensors=%zu bytes=%llu\n",
                 owner ? "owner" : "reader", buffers.size(),
                 (unsigned long long)total);
    return true;
  }
  ~ExpertIpc() {
    // Withdraw the manifest before waiting for readers to release their maps.
    if (published) {
      unlinkat(dir, "ready", 0);
      while (flock(dir, LOCK_EX))
        if (errno != EINTR)
          std::abort();
    }
    if (!buffers.empty())
      (void)hipDeviceSynchronize();
    for (void* p : buffers) {
      if (owner)
        (void)hipFree(p);
      else if (!check(hipIpcCloseMemHandle(p)))
        std::abort();
    }
    if (file >= 0)
      close(file);
    if (dir >= 0)
      close(dir);
  }
};
}  // namespace gufo::models::qwen4exp::rocm
#endif
