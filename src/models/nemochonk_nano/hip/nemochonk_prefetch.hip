#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_prefetch.hpp"

namespace gufo::models::nemochonk::hipk {
namespace {

constexpr int kThreads = 256;
// Few blocks: they stream at about 190 GB/s when nothing else reads, and
// more of them slow the pass's own launches (3 and 6 measured slower).
constexpr int kBlocks = 4;
constexpr int kLoads = 8;  // of 16 bytes, in flight a thread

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

}  // namespace gufo::models::nemochonk::hipk
