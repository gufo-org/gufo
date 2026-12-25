// The frames reach the GPU from memory HIP owns, never from the caller's
// pageable memory. Needs a GPU, but no model.
#include "src/models/qwen3_asr/hip/mel_upload.hpp"

#include <hip/hip_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>

namespace {

int g_uploads = 0;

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
  return __real_hipMemcpyAsync(destination, source, bytes, kind, stream);
}

int main() {
  constexpr std::size_t kSecond = std::size_t{128} * 100;
  constexpr std::size_t kLargest = 60 * kSecond;
  hipStream_t stream{};
  float* device{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess,
        "stream");
  Check(hipMalloc(&device, kLargest * sizeof(float)) == hipSuccess, "device");
  const auto probe = Frames(1, 0);
  Check(!IsHipMemory(probe.data()), "the check sees pageable memory");
  {
    gufo::models::qwen3_asr::hip::MelUpload upload;
    int first = 1;
    // Grows, shrinks, then grows again.
    for (const std::size_t seconds : {20, 60, 1, 60}) {
      const auto expected = Frames(seconds * kSecond, first);
      auto values = expected;
      // The copy is still queued when the caller changes its frames.
      Check(hipLaunchHostFunc(
                stream,
                [](void*) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(20));
                },
                nullptr) == hipSuccess,
            "host function");
      Check(upload.Copy(device, values, stream) == hipSuccess, "upload");
      std::ranges::fill(values, -1.0F);
      Check(hipStreamSynchronize(stream) == hipSuccess, "synchronize");
      std::vector<float> seen(expected.size());
      Check(hipMemcpy(seen.data(), device, seen.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "read back");
      Check(seen == expected, "the frames arrive unchanged");
      first += 1000;
    }
  }
  Check(g_uploads == 4, "one copy for each upload");
  Check(hipFree(device) == hipSuccess && hipStreamDestroy(stream) == hipSuccess,
        "release");
  std::puts("mel upload: ok");
  return 0;
}
