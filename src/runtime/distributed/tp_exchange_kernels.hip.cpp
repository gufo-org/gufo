#include "src/runtime/distributed/tp_exchange_kernels.hpp"

#include <algorithm>

namespace gufo::distributed {
namespace {

constexpr unsigned kThreads = 256;

// Every thread's copies reach the system scope before its block is counted;
// the last block to finish publishes `value`, so the host that reads it also
// sees the whole partial. A failed communicator's window is left alone, and
// its block counter no longer matters.
__global__ void StagePartialKernel(const float* __restrict__ partial,
                                   float* __restrict__ send, std::size_t count,
                                   std::uint32_t* arrivals,
                                   std::uint64_t* ready,
                                   const std::uint64_t* arrived,
                                   std::uint64_t value, bool vectorized) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = __hip_atomic_load(arrived, __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
  }
  __syncthreads();
  if (failed) {
    return;
  }
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vectors = vectorized ? count / 4 : 0;
  for (std::size_t i = first; i < vectors; i += stride) {
    reinterpret_cast<float4*>(send)[i] =
        reinterpret_cast<const float4*>(partial)[i];
  }
  for (std::size_t i = vectors * 4 + first; i < count; i += stride) {
    send[i] = partial[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) +
                                  1 ==
                              gridDim.x) {
    __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

__global__ void WaitValueKernel(const std::uint64_t* flag, std::uint64_t value,
                                std::uint64_t ticks, std::uint32_t* timed_out) {
  const std::uint64_t start = wall_clock64();
  while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) <
         value) {
    if (wall_clock64() - start > ticks) {
      __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

__global__ void AddPeerPartialKernel(const float* __restrict__ peer,
                                     float* __restrict__ data,
                                     std::size_t count) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    data[i] += peer[i];
  }
}

// Copies in 2-byte units: every element size is a multiple.
__global__ void GatherColumnsKernel(const std::uint16_t* __restrict__ block0,
                                    const std::uint16_t* __restrict__ block1,
                                    std::uint16_t* __restrict__ out,
                                    std::size_t rows, std::size_t units0,
                                    std::size_t units1) {
  const std::size_t line = units0 + units1;
  const std::size_t count = rows * line;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const std::size_t row = i / line;
    const std::size_t unit = i - row * line;
    out[i] = unit < units0 ? block0[row * units0 + unit]
                           : block1[row * units1 + (unit - units0)];
  }
}

}  // namespace

void GatherColumns(const void* own, const void* peer, void* out,
                   std::size_t rows, std::size_t cols0, std::size_t cols1,
                   std::size_t element_bytes, std::uint32_t rank,
                   hipStream_t stream) {
  const std::size_t units = element_bytes / 2;
  const std::size_t count = rows * (cols0 + cols1) * units;
  if (count == 0) {
    return;
  }
  const auto* mine = static_cast<const std::uint16_t*>(own);
  const auto* theirs = static_cast<const std::uint16_t*>(peer);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (count + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(
      GatherColumnsKernel, dim3(blocks), dim3(kThreads), 0, stream,
      rank == 0 ? mine : theirs, rank == 0 ? theirs : mine,
      static_cast<std::uint16_t*>(out), rows, cols0 * units, cols1 * units);
}

void AddPeerPartial(const float* peer, float* data, std::size_t count,
                    hipStream_t stream) {
  if (count == 0) {
    return;
  }
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (count + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(AddPeerPartialKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, peer, data, count);
}

void StagePartial(const float* partial, float* send, std::size_t count,
                  std::uint32_t* arrivals, std::uint64_t* ready,
                  const std::uint64_t* arrived, std::uint64_t value,
                  hipStream_t stream) {
  const bool vectorized = ((reinterpret_cast<std::uintptr_t>(partial) |
                            reinterpret_cast<std::uintptr_t>(send)) &
                           15U) == 0;
  const std::size_t threads =
      std::max<std::size_t>(1, vectorized ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(StagePartialKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, partial, send, count, arrivals, ready, arrived,
                     value, vectorized);
}

void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream) {
  hipLaunchKernelGGL(WaitValueKernel, dim3(1), dim3(1), 0, stream, flag, value,
                     ticks, timed_out);
}

}  // namespace gufo::distributed
