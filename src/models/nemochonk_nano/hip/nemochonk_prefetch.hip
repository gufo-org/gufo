#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_prefetch.hpp"

namespace gufo::models::nemochonk::hipk {
namespace {

constexpr int kThreads = 256;
// Few blocks: they stream at about 190 GB/s when nothing else reads, and
// more of them slow the pass's own launches (3 and 6 measured slower).
constexpr int kBlocks = 4;
constexpr int kLoads = 8;  // of 16 bytes, in flight a thread
// Bounded handshake window (~4.4 ms on gfx1151): long enough for a second
// concurrent kernel to start, short enough to notice a shared queue quickly.
constexpr int kProbeSpins = 1 << 15;

__global__ __launch_bounds__(32) void ProbeWaitKernel(unsigned* words,
                                                      int spins) {
  if (threadIdx.x != 0 || words == nullptr || spins <= 0)
    return;
  __hip_atomic_store(words, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  for (int i = 0; i < spins; ++i) {
    if (__hip_atomic_load(words + 1, __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_AGENT) != 0u)
      return;
    __builtin_amdgcn_s_sleep(2);
  }
  __hip_atomic_store(words + 2, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ __launch_bounds__(32) void ProbeSignalKernel(unsigned* words,
                                                        int spins) {
  if (threadIdx.x != 0 || words == nullptr || spins <= 0)
    return;
  for (int i = 0; i < spins; ++i) {
    if (__hip_atomic_load(words, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) !=
        0u) {
      __hip_atomic_store(words + 1, 1u, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
      return;
    }
    __builtin_amdgcn_s_sleep(2);
  }
}

__global__ __launch_bounds__(kThreads) void PrefetchKernel(
    PrefetchRanges ranges, const unsigned* done, unsigned target,
    std::uint32_t* sink) {
  for (int i = 0; done != nullptr && i < (1 << 16); ++i) {
    if (static_cast<int>(__hip_atomic_load(done, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT) -
                         target) >= 0)
      break;
    __builtin_amdgcn_s_sleep(2);
  }
  constexpr std::size_t kStride = std::size_t{kBlocks} * kThreads;
  std::uint32_t acc = 0;
  for (int r = 0; r < ranges.n; ++r) {
    const auto* p = static_cast<const uint4*>(ranges.data[r]);
    const std::size_t n = ranges.bytes[r] / sizeof(uint4);
    std::size_t i = std::size_t{blockIdx.x} * kThreads + threadIdx.x;
    for (; i + (kLoads - 1) * kStride < n; i += kLoads * kStride) {
      uint4 v[kLoads];
#pragma unroll
      for (int k = 0; k < kLoads; ++k)
        v[k] = p[i + k * kStride];
#pragma unroll
      for (int k = 0; k < kLoads; ++k)
        acc ^= v[k].x ^ v[k].w;
    }
  }
  // Always null: a use of the loads that the compiler cannot drop.
  if (sink != nullptr)
    *sink = acc;
}

}  // namespace

void Prefetch(hipStream_t s, const PrefetchRanges& ranges, const unsigned* done,
              unsigned target) {
  if (ranges.n > 0)
    PrefetchKernel<<<kBlocks, kThreads, 0, s>>>(ranges, done, target, nullptr);
}

bool StreamsConcurrent(hipStream_t producer, hipStream_t consumer) {
  if (producer == nullptr || consumer == nullptr || producer == consumer)
    return false;
  unsigned* words = nullptr;
  if (hipMalloc(&words, 3 * sizeof(unsigned)) != hipSuccess)
    return false;
  struct Guard {
    unsigned* p;
    ~Guard() { (void)hipFree(p); }
  } guard{words};
  // Warm both kernels and streams so code-object loading or lazy queue
  // acquisition finishes before the handshake window starts.
  ProbeWaitKernel<<<1, 32, 0, consumer>>>(nullptr, 0);
  ProbeSignalKernel<<<1, 32, 0, producer>>>(nullptr, 0);
  if (hipMemsetAsync(words, 0, 3 * sizeof(unsigned), producer) != hipSuccess ||
      hipStreamSynchronize(consumer) != hipSuccess ||
      hipStreamSynchronize(producer) != hipSuccess)
    return false;
  // Keep both hipStreamQuery calls: on Linux the result with one hardware
  // queue depends on them. ROCm 10.1 leaves out the barrier between kernels of
  // different streams on a shared queue, and without the calls the check then
  // reports two such streams as concurrent.
  ProbeWaitKernel<<<1, 32, 0, consumer>>>(words, kProbeSpins);
  (void)hipStreamQuery(consumer);
  ProbeSignalKernel<<<1, 32, 0, producer>>>(words, kProbeSpins);
  (void)hipStreamQuery(producer);
  const hipError_t e1 = hipStreamSynchronize(producer);
  const hipError_t e2 = hipStreamSynchronize(consumer);
  if (e1 != hipSuccess || e2 != hipSuccess)
    return false;
  unsigned result[3]{};
  if (hipMemcpyAsync(result, words, sizeof(result), hipMemcpyDeviceToHost,
                     producer) != hipSuccess ||
      hipStreamSynchronize(producer) != hipSuccess)
    return false;
  return result[0] != 0u && result[1] != 0u && result[2] == 0u;
}

}  // namespace gufo::models::nemochonk::hipk
