// Process-local submission/completion failures; never resets or loses the GPU.
// Also observes the stream graph captures begin on. Linked only into the
// model-local adapter test, not the model or serving library.
#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <atomic>

namespace {
std::atomic<bool> fail_next{false};
std::atomic<bool> fail_next_wait{false};
std::atomic<hipStream_t> last_capture{nullptr};
}  // namespace
void FailNextResetSubmission() {
  fail_next = true;
}
void FailNextTransferWait() {
  fail_next_wait = true;
}
hipStream_t LastCaptureStream() {
  return last_capture.load();
}

extern "C" hipError_t hipStreamBeginCapture(hipStream_t stream,
                                            hipStreamCaptureMode mode) {
  using Function = hipError_t (*)(hipStream_t, hipStreamCaptureMode);
  static const auto next =
      reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "hipStreamBeginCapture"));
  last_capture.store(stream);
  return next ? next(stream, mode) : hipErrorUnknown;
}

extern "C" hipError_t hipMemsetAsync(void* pointer, int value,
                                     std::size_t bytes, hipStream_t stream) {
  if (fail_next.exchange(false))
    return hipErrorInvalidValue;
  using Function = hipError_t (*)(void*, int, std::size_t, hipStream_t);
  static const auto next =
      reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "hipMemsetAsync"));
  return next ? next(pointer, value, bytes, stream) : hipErrorUnknown;
}

extern "C" hipError_t hipEventSynchronize(hipEvent_t event) {
  using Function = hipError_t (*)(hipEvent_t);
  static const auto next =
      reinterpret_cast<Function>(::dlsym(RTLD_NEXT, "hipEventSynchronize"));
  const auto result = next ? next(event) : hipErrorUnknown;
  // Drain the real copy before reporting an injected completion error.
  return fail_next_wait.exchange(false) ? hipErrorInvalidValue : result;
}
