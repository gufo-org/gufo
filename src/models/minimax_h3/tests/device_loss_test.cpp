// When the runner reports a lost GPU. The GPU is a fake whose calls answer what
// the test sets. Every generation fails, as there are no weights.
#include <hip/hip_runtime.h>

#include <gufo/ext/video.hpp>
#include <iostream>
#include <memory>
#include <string>

#include "src/models/minimax_h3/probe.hpp"

namespace {

int failures = 0;
hipError_t stream_answer = hipSuccess;
hipError_t allocation_answer = hipSuccess;
hipError_t copy_answer = hipSuccess;
int probes = 0;
std::byte storage[8];

void Expect(bool condition, const char* what) {
  if (condition)
    return;
  std::cerr << "FAILED: " << what << '\n';
  ++failures;
}

void Answer(hipError_t stream, hipError_t allocation, hipError_t copy) {
  stream_answer = stream;
  allocation_answer = allocation;
  copy_answer = copy;
}

std::unique_ptr<gufo::ext::VideoRunner> Runner() {
  return gufo::models::minimax_h3::CreateMinimaxH3Runner("/nonexistent");
}

bool LostAfterJob(gufo::ext::VideoRunner& runner) {
  std::string error;
  Expect(!runner.Generate({}, {}, nullptr, nullptr, nullptr, &error),
         "a generation without weights fails");
  Expect(!error.empty(), "a failed generation says why");
  return runner.DeviceLost();
}

}  // namespace

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned) {
  *stream = &storage;
  return stream_answer;
}
hipError_t hipStreamDestroy(hipStream_t) {
  return hipSuccess;
}
hipError_t hipMalloc(void** pointer, std::size_t) {
  *pointer = &storage;
  probes += allocation_answer == hipSuccess ? 1 : 0;
  return allocation_answer;
}
hipError_t hipFree(void*) {
  return hipSuccess;
}
hipError_t hipGetLastError() {
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind,
                          hipStream_t) {
  return copy_answer;
}
hipError_t hipStreamQuery(hipStream_t) {
  return hipSuccess;
}
const char* hipGetErrorString(hipError_t) {
  return "fake error";
}

int main() {
  {
    Answer(hipSuccess, hipSuccess, hipSuccess);
    const auto runner = Runner();
    Expect(!LostAfterJob(*runner), "a failed job on a good GPU is no loss");
  }
  {
    // The driver gives a lost GPU no memory, and says no more than that.
    Answer(hipSuccess, hipSuccess, hipSuccess);
    const auto runner = Runner();
    Answer(hipSuccess, hipErrorOutOfMemory, hipErrorUnknown);
    Expect(LostAfterJob(*runner), "a loss before the first job is found");
  }
  for (const auto full : {hipErrorOutOfMemory, hipErrorUnknown}) {
    Answer(hipSuccess, full, hipSuccess);
    const auto runner = Runner();
    Expect(!LostAfterJob(*runner), "a GPU without room is not lost");
    // The next job has room for the probe, and the one after loses the GPU.
    Answer(hipSuccess, hipSuccess, hipSuccess);
    const int before = probes;
    Expect(!LostAfterJob(*runner), "a GPU with room again is not lost");
    Expect(probes == before + 1, "a missing probe is built by the next job");
    Answer(hipSuccess, hipErrorOutOfMemory, hipErrorUnknown);
    Expect(LostAfterJob(*runner), "a loss after a full GPU is found");
  }
  // A GPU that refuses the probe with an error of a lost one.
  Answer(hipSuccess, hipErrorIllegalAddress, hipSuccess);
  Expect(LostAfterJob(*Runner()), "a loss that refuses the allocation");
  Answer(hipErrorIllegalAddress, hipSuccess, hipSuccess);
  Expect(LostAfterJob(*Runner()), "a loss that refuses the stream");
  return failures == 0 ? 0 : 1;
}
