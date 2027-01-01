// ds41_v41_read_on beside the null stream: its launch paces itself by matvecs
// that may sit behind it in the same hardware queue, and must not hold them up
// (#2763). GPU_MAX_HW_QUEUES=1 puts every stream on one queue.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ds41_v41.h"

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::abort();
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  // More than the launch reads ahead of the matvecs, which never come.
  constexpr std::size_t kBytes = 64u << 20;
  void* weights = nullptr;
  Check(hipMalloc(&weights, kBytes) == hipSuccess &&
            hipMemset(weights, 0, kBytes) == hipSuccess,
        "weights");
  constexpr std::size_t kValues = 5120;
  float* from = nullptr;
  uint16_t* to = nullptr;
  Check(hipMalloc(&from, kValues * sizeof(float)) == hipSuccess &&
            hipMemset(from, 0, kValues * sizeof(float)) == hipSuccess &&
            hipMalloc(&to, kValues * sizeof(uint16_t)) == hipSuccess,
        "values");
  hipEvent_t done = nullptr;
  Check(hipEventCreateWithFlags(&done, hipEventDisableTiming) == hipSuccess,
        "event");
  Check(hipDeviceSynchronize() == hipSuccess, "setup");

  ds41_v41_read_on_list list{};
  list.next[0].w = weights;
  list.next[0].bytes = kBytes;
  list.next[0].slots = 1;
  list.count = 1;
  // The launch alone gives up after 8 ms; this work takes well under one.
  constexpr double kHeldUpMs = 5;
  constexpr int kRounds = 40;
  std::vector<double> times;
  for (int round = 0; round <= kRounds; ++round) {
    const auto start = std::chrono::steady_clock::now();
    Check(ds41_v41_read_on(&list) == 0, "read on");
    Check(ds41_v41_to_half(from, to, kValues) == 0, "work on the null stream");
    Check(hipEventRecord(done, nullptr) == hipSuccess, "record");
    hipError_t state;
    while ((state = hipEventQuery(done)) == hipErrorNotReady) {
    }
    Check(state == hipSuccess, "wait");
    if (round > 0)  // the first one loads the kernels
      times.push_back(std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count());
    ds41_v41_read_on_finish();
  }
  std::ranges::sort(times);
  const double median = times[times.size() / 2];
  std::printf("null stream's work: median %.2f ms, longest %.2f ms\n", median,
              times.back());
  Check(median < kHeldUpMs, "the read-ahead launch held up the null stream");

  (void)hipEventDestroy(done);
  (void)hipFree(to);
  (void)hipFree(from);
  (void)hipFree(weights);
  return 0;
}
