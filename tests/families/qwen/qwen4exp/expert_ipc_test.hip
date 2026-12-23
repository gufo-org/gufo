// Linux HIP smoke test. Run with a fresh private directory (see model notes).
#include <sys/wait.h>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_ipc.hpp"

using gufo::models::qwen4exp::rocm::ExpertIpc;

namespace {
constexpr int kSize = 1 << 20;
constexpr int kCount = 3;

__global__ void CheckBytes(const unsigned char* p, int* result) {
  *result = p[0] == 42 && p[kSize - 1] == 42 && p[kSize] == 0;
}

bool Run(const char* exe, const char* dir, bool owner) {
  if (hipSetDevice(0) != hipSuccess)
    return false;
  const int fd = open(exe, O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return false;
  if (!owner) {
    ExpertIpc mismatch;
    void* unused = nullptr;
    if (!mismatch.start(dir, false) ||
        mismatch.bind(fd, 1, kSize + 4096, 2, 512, 2048, 256, &unused))
      return false;
  }
  ExpertIpc ipc;
  void* data = nullptr;
  if (!ipc.start(dir, owner) ||
      !ipc.bind(fd, 0, kSize + 4096, 2, 512, 2048, 256, &data))
    return false;
  close(fd);
  if (owner && (hipMemset(data, 42, kSize) != hipSuccess ||
                hipMemset(static_cast<unsigned char*>(data) + kSize, 0, 4096) !=
                    hipSuccess ||
                hipDeviceSynchronize() != hipSuccess))
    return false;
  if (!ipc.finish())
    return false;
  if (!owner) {
    int* result = nullptr;
    if (hipMalloc(&result, sizeof(int)) != hipSuccess)
      return false;
    CheckBytes<<<1, 1>>>(static_cast<unsigned char*>(data), result);
    int ok = 0;
    const auto status =
        hipMemcpy(&ok, result, sizeof(int), hipMemcpyDeviceToHost);
    return hipFree(result) == hipSuccess && status == hipSuccess && ok == 1;
  }
  for (int i = 0; i < kCount; ++i) {
    const auto pid = fork();
    if (pid < 0)
      return false;
    if (pid == 0) {
      execl(exe, exe, dir, "reader", nullptr);
      _exit(2);
    }
  }
  bool ok = true;
  for (int i = 0; i < kCount; ++i) {
    int status = 0;
    if (wait(&status) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      ok = false;
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3)
    return 2;
  return Run(argv[0], argv[1], argc == 2) ? 0 : 1;
}
