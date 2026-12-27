// The frames reach the GPU from memory HIP owns, never from the caller's
// pageable memory. Needs a GPU, but no model.
#include "src/models/qwen3_asr/hip/mel_upload.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>

namespace {

int g_uploads = 0;
// Uploads whose frames the caller has changed since.
std::atomic<std::intptr_t> g_changed = 0;
// A copy was held back for too long: its caller was waiting for it.
std::atomic<bool> g_waited = false;
constexpr std::chrono::seconds kLongestHold{2};

void Check(bool ok, const char* what) {
  if (ok)
    return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  std::exit(1);
}

bool IsHipMemory(const void* pointer) {
  hipMemoryType type{};
  return hipPointerGetAttribute(&type, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                const_cast<void*>(pointer)) == hipSuccess &&
         type != hipMemoryTypeUnregistered;
}

std::vector<float> Frames(std::size_t size, int first) {
  std::vector<float> values(size);
  for (std::size_t i = 0; i < size; ++i)
    values[i] = static_cast<float>(first + static_cast<int>(i % 4093));
  return values;
}

}  // namespace

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t,
                                            hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* destination,
                                            const void* source,
                                            std::size_t bytes,
                                            hipMemcpyKind kind,
                                            hipStream_t stream) {
  ++g_uploads;
  Check(IsHipMemory(source), "a copy reads memory HIP does not own");
  // Holds this copy back until the caller has changed its frames, then a little
  // longer, so that the next upload starts before it has run.
  const auto hold = [](void* upload) {
    const auto limit = std::chrono::steady_clock::now() + kLongestHold;
    while (g_changed < reinterpret_cast<std::intptr_t>(upload)) {
      if (std::chrono::steady_clock::now() > limit) {
        g_waited = true;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  Check(hipLaunchHostFunc(stream, hold,
                          reinterpret_cast<void*>(static_cast<std::intptr_t>(
                              g_uploads))) == hipSuccess,
        "host function");
  return __real_hipMemcpyAsync(destination, source, bytes, kind, stream);
}

int main() {
  constexpr std::size_t kSecond = std::size_t{128} * 100;
  constexpr std::size_t kLargest = 60 * kSecond;
  hipStream_t stream{};
  float* device{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess,
        "stream");
  Check(hipMalloc(&device, 2 * kLargest * sizeof(float)) == hipSuccess,
        "device");
  const auto probe = Frames(1, 0);
  Check(!IsHipMemory(probe.data()), "the check sees pageable memory");
  {
    gufo::models::qwen3_asr::hip::MelUpload upload;
    int first = 1;
    // Grows, shrinks, then grows again.
    for (const std::size_t seconds : {20, 60, 1, 60}) {
      const std::size_t size = seconds * kSecond;
      // The second upload starts while the copy of the first is still held
      // back, and the caller changes its frames as soon as Copy() returns.
      for (int part = 0; part < 2; ++part) {
        auto values = Frames(size, first + part * 1000);
        Check(
            upload.Copy(device + part * kLargest, values, stream) == hipSuccess,
            "upload");
        std::ranges::fill(values, -1.0F);
        ++g_changed;
      }
      Check(hipStreamSynchronize(stream) == hipSuccess, "synchronize");
      for (int part = 0; part < 2; ++part) {
        std::vector<float> seen(size);
        Check(hipMemcpy(seen.data(), device + part * kLargest,
                        size * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "read back");
        Check(seen == Frames(size, first + part * 1000),
              "the frames arrive unchanged");
      }
      first += 2000;
    }
  }
  Check(!g_waited, "Copy() returns before its copy has run");
  Check(g_uploads == 8, "one copy for each upload");
  Check(hipFree(device) == hipSuccess && hipStreamDestroy(stream) == hipSuccess,
        "release");
  std::puts("mel upload: ok");
  return 0;
}
