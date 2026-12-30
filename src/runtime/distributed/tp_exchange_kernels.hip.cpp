#include "src/runtime/distributed/tp_exchange_kernels.hpp"

#include <algorithm>

namespace gufo::distributed {
namespace {

constexpr unsigned kThreads = 256;

__device__ __forceinline__ bool Failed(const std::uint64_t* arrived) {
  return __hip_atomic_load(arrived, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
}

__device__ __forceinline__ void SpinUntil(const std::uint64_t* flag,
                                          std::uint64_t value,
                                          std::uint64_t ticks,
                                          std::uint32_t* timed_out) {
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

// Publishes `value` once every block has staged its part: a thread's copies
// reach the system scope before its block is counted, so the host that reads
// `value` also sees the whole partial.
__device__ __forceinline__ void PublishStaged(std::uint32_t* arrivals,
                                              std::uint64_t* ready,
                                              std::uint64_t value) {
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

// A failed communicator's window is left alone, and its block counter no
// longer matters.
__global__ void StagePartialKernel(const float* __restrict__ partial,
                                   float* __restrict__ send, std::size_t count,
                                   std::uint32_t* arrivals,
                                   std::uint64_t* ready,
                                   const std::uint64_t* arrived,
                                   std::uint64_t value, bool vectorized) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = Failed(arrived);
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
  PublishStaged(arrivals, ready, value);
}

// `count` elements of rows of `cols`, from rows `from_line` apart to rows
// `to_line` apart.
template<typename T>
__device__ __forceinline__ void CopyColumns(const T* from, T* to,
                                            std::uint32_t count,
                                            std::uint32_t cols,
                                            std::uint32_t from_line,
                                            std::uint32_t to_line) {
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const std::uint32_t row = i / cols;
    const std::uint32_t column = i - row * cols;
    to[static_cast<std::size_t>(row) * to_line + column] =
        from[static_cast<std::size_t>(row) * from_line + column];
  }
}

template<typename T>
__global__ void StageColumnsKernel(
    const T* __restrict__ from, T* __restrict__ send, std::uint32_t count,
    std::uint32_t cols, std::uint32_t from_line, std::uint32_t* arrivals,
    std::uint64_t* ready, const std::uint64_t* arrived, std::uint64_t value) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = Failed(arrived);
  }
  __syncthreads();
  if (failed) {
    return;
  }
  CopyColumns(from, send, count, cols, from_line, cols);
  PublishStaged(arrivals, ready, value);
}

template<typename T>
__global__ void PlaceColumnsKernel(const T* __restrict__ from,
                                   T* __restrict__ to, std::uint32_t count,
                                   std::uint32_t cols, std::uint32_t to_line) {
  CopyColumns(from, to, count, cols, cols, to_line);
}

unsigned ElementBlocks(std::size_t count) {
  return static_cast<unsigned>(
      std::clamp<std::size_t>((count + kThreads - 1) / kThreads, 1, 1024));
}

// Calls `launch` with the element type that copies `cols` columns of 2-byte
// units between rows `line` units apart: 16-byte vectors when all is whole.
template<typename Launch>
void WithColumnType(const void* a, const void* b, std::size_t cols,
                    std::size_t line, const Launch& launch) {
  constexpr std::size_t kUnits = sizeof(float4) / 2;
  const auto address =
      reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
  if (cols % kUnits == 0 && line % kUnits == 0 &&
      address % sizeof(float4) == 0) {
    launch.template operator()<float4>(kUnits);
  } else {
    launch.template operator()<std::uint16_t>(1);
  }
}

__device__ __forceinline__ void CopySpans(const RowSpans& spans) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::uint32_t s = 0; s < spans.count; ++s) {
    const auto& span = spans.spans[s];
    for (std::size_t i = first; i < span.vectors; i += stride) {
      span.to[i] = span.from[i];
    }
  }
}

__global__ void StageRowsKernel(RowSpans spans, std::uint32_t* arrivals,
                                std::uint64_t* ready,
                                const std::uint64_t* arrived,
                                std::uint64_t value) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = Failed(arrived);
  }
  __syncthreads();
  if (failed) {
    return;
  }
  CopySpans(spans);
  PublishStaged(arrivals, ready, value);
}

__global__ void CopyRowsKernel(RowSpans spans) {
  CopySpans(spans);
}

unsigned SpanBlocks(const RowSpans& spans) {
  std::size_t vectors = 1;
  for (std::uint32_t s = 0; s < spans.count; ++s) {
    vectors = std::max(vectors, spans.spans[s].vectors);
  }
  return static_cast<unsigned>(
      std::min<std::size_t>(1024, (vectors + kThreads - 1) / kThreads));
}

__global__ void WaitValueKernel(const std::uint64_t* flag, std::uint64_t value,
                                std::uint64_t ticks, std::uint32_t* timed_out) {
  SpinUntil(flag, value, ticks, timed_out);
}

// StagePartial, WaitValue and GatherColumns in one launch, whose blocks all fit
// the device at once: each waits for the ones that still stage. The low half
// of `arrivals` counts the blocks that have staged, the high half those that
// have stored their rows; the last of these clears it.
constexpr unsigned kExchangeThreads = 1024;
__global__ void __launch_bounds__(kExchangeThreads)
    ExchangeColumnsKernel(ExchangeColumnsJob job) {
  constexpr std::uint32_t kStored = 1U << 16U;
  __shared__ bool failed;
  const std::uint32_t thread = threadIdx.x;
  const std::uint32_t blocks = gridDim.x;
  const std::uint32_t first = blockIdx.x * kExchangeThreads + thread;
  const std::uint32_t stride = blocks * kExchangeThreads;
  if (thread == 0) {
    failed = Failed(job.arrived);
  }
  __syncthreads();
  if (!failed) {
    for (std::uint32_t i = first; i < job.vectors; i += stride) {
      job.send[i] = job.own[i];
    }
    __threadfence_system();
    __syncthreads();
  }
  if (thread == 0) {
    // A communicator that failed stays so: the last block sees it too.
    const bool last = blocks == 1 || (__hip_atomic_fetch_add(
                                          job.arrivals, 1u, __ATOMIC_ACQ_REL,
                                          __HIP_MEMORY_SCOPE_SYSTEM) %
                                      kStored) == blocks - 1;
    if (last && !failed && (blocks == 1 || !Failed(job.arrived))) {
      __hip_atomic_store(job.ready, job.value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
    SpinUntil(job.arrived, job.value, job.wait_ticks, job.timed_out);
  }
  __syncthreads();
  // Every wave drops what its caches hold from before the peer's data landed.
  __threadfence_system();
  for (std::uint32_t b = 0; b < job.count; ++b) {
    const auto& block = job.blocks[b];
    const float4* columns0 =
        (job.rank == 0 ? job.own : job.peer) + block.offset0;
    const float4* columns1 =
        (job.rank == 0 ? job.peer : job.own) + block.offset1;
    const std::uint32_t line = block.cols0 + block.cols1;
    const std::uint32_t count = block.rows * line;
    for (std::uint32_t i = first; i < count; i += stride) {
      const std::uint32_t row = i / line;
      const std::uint32_t column = i - row * line;
      block.out[i] = column < block.cols0
                         ? columns0[row * block.cols0 + column]
                         : columns1[row * block.cols1 + (column - block.cols0)];
    }
  }
  if (blocks == 1 && job.done == nullptr) {
    return;
  }
  // Each wave completes its own stores: the barrier orders only the waves.
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  __syncthreads();
  if (thread != 0) {
    return;
  }
  if (blocks != 1) {
    if (__hip_atomic_fetch_add(job.arrivals, kStored, __ATOMIC_ACQ_REL,
                               __HIP_MEMORY_SCOPE_SYSTEM) /
            kStored !=
        blocks - 1) {
      return;
    }
    __hip_atomic_store(job.arrivals, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
  if (job.done != nullptr) {
    __hip_atomic_fetch_add(job.done, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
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
                                    std::size_t units1, std::size_t out_line) {
  const std::size_t line = units0 + units1;
  const std::size_t count = rows * line;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const std::size_t row = i / line;
    const std::size_t unit = i - row * line;
    out[row * out_line + unit] = unit < units0
                                     ? block0[row * units0 + unit]
                                     : block1[row * units1 + (unit - units0)];
  }
}

// The same join in 16-byte vectors, for blocks and rows that are whole ones.
__global__ void GatherColumnVectorsKernel(
    const float4* __restrict__ block0, const float4* __restrict__ block1,
    float4* __restrict__ out, std::uint32_t count, std::uint32_t cols0,
    std::uint32_t cols1, std::uint32_t out_line) {
  const std::uint32_t line = cols0 + cols1;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const std::uint32_t row = i / line;
    const std::uint32_t column = i - row * line;
    out[static_cast<std::size_t>(row) * out_line + column] =
        column < cols0 ? block0[row * cols0 + column]
                       : block1[row * cols1 + (column - cols0)];
  }
}

}  // namespace

void ExchangeColumns(const ExchangeColumnsJob& job, hipStream_t stream) {
  // 64 KiB, a token's largest exchange, take one block as long as two.
  constexpr std::uint32_t kBlockVectors = (64U << 10U) / sizeof(float4);
  hipLaunchKernelGGL(
      ExchangeColumnsKernel,
      dim3((std::max(job.vectors, 1U) + kBlockVectors - 1) / kBlockVectors),
      dim3(kExchangeThreads), 0, stream, job);
}

void GatherColumns(const void* own, const void* peer, void* out,
                   std::size_t rows, std::size_t cols0, std::size_t cols1,
                   std::size_t element_bytes, std::uint32_t rank,
                   hipStream_t stream, std::size_t out_stride) {
  const std::size_t units = element_bytes / 2;
  const std::size_t count = rows * (cols0 + cols1) * units;
  if (count == 0) {
    return;
  }
  if (own == nullptr) {
    const std::size_t cols = (rank == 0 ? cols1 : cols0) * units;
    const std::size_t line =
        (out_stride != 0 ? out_stride : cols0 + cols1) * units;
    void* const to =
        static_cast<std::uint16_t*>(out) + (rank == 0 ? cols0 * units : 0);
    if (cols != 0) {
      WithColumnType(peer, to, cols, line, [&]<typename T>(std::size_t unit) {
        hipLaunchKernelGGL(
            PlaceColumnsKernel<T>, dim3(ElementBlocks(rows * cols / unit)),
            dim3(kThreads), 0, stream, static_cast<const T*>(peer),
            static_cast<T*>(to), static_cast<std::uint32_t>(rows * cols / unit),
            static_cast<std::uint32_t>(cols / unit),
            static_cast<std::uint32_t>(line / unit));
      });
    }
    return;
  }
  const auto* mine = static_cast<const std::uint16_t*>(own);
  const auto* theirs = static_cast<const std::uint16_t*>(peer);
  // 2-byte units of a vector.
  constexpr std::size_t kUnits = sizeof(float4) / 2;
  const std::size_t line = out_stride != 0 ? out_stride : cols0 + cols1;
  const auto whole = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % sizeof(float4) == 0;
  };
  // The launch's last blocks step past `count` by up to a stride.
  if (cols0 * units % kUnits == 0 && cols1 * units % kUnits == 0 &&
      line * units % kUnits == 0 && line * units / kUnits <= UINT32_MAX &&
      count / kUnits <= UINT32_MAX - 1024 * kThreads && whole(own) &&
      whole(peer) && whole(out)) {
    const auto vectors = static_cast<std::uint32_t>(count / kUnits);
    const auto* own4 = static_cast<const float4*>(own);
    const auto* peer4 = static_cast<const float4*>(peer);
    hipLaunchKernelGGL(GatherColumnVectorsKernel,
                       dim3(std::min<std::uint32_t>(
                           1024, (vectors + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, stream, rank == 0 ? own4 : peer4,
                       rank == 0 ? peer4 : own4, static_cast<float4*>(out),
                       vectors,
                       static_cast<std::uint32_t>(cols0 * units / kUnits),
                       static_cast<std::uint32_t>(cols1 * units / kUnits),
                       static_cast<std::uint32_t>(line * units / kUnits));
    return;
  }
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (count + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(
      GatherColumnsKernel, dim3(blocks), dim3(kThreads), 0, stream,
      rank == 0 ? mine : theirs, rank == 0 ? theirs : mine,
      static_cast<std::uint16_t*>(out), rows, cols0 * units, cols1 * units,
      (out_stride != 0 ? out_stride : cols0 + cols1) * units);
}

void StageRows(const RowSpans& spans, std::uint32_t* arrivals,
               std::uint64_t* ready, const std::uint64_t* arrived,
               std::uint64_t value, hipStream_t stream) {
  hipLaunchKernelGGL(StageRowsKernel, dim3(SpanBlocks(spans)), dim3(kThreads),
                     0, stream, spans, arrivals, ready, arrived, value);
}

void CopyRows(const RowSpans& spans, hipStream_t stream) {
  hipLaunchKernelGGL(CopyRowsKernel, dim3(SpanBlocks(spans)), dim3(kThreads), 0,
                     stream, spans);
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

void StageColumns(const void* columns, float* send, std::size_t rows,
                  std::size_t cols, std::size_t stride,
                  std::size_t element_bytes, std::uint32_t* arrivals,
                  std::uint64_t* ready, const std::uint64_t* arrived,
                  std::uint64_t value, hipStream_t stream) {
  const std::size_t units = element_bytes / 2;
  WithColumnType(columns, send, cols * units, stride * units,
                 [&]<typename T>(std::size_t unit) {
                   const std::size_t width = cols * units / unit;
                   hipLaunchKernelGGL(
                       StageColumnsKernel<T>, dim3(ElementBlocks(rows * width)),
                       dim3(kThreads), 0, stream,
                       static_cast<const T*>(columns),
                       reinterpret_cast<T*>(send),
                       static_cast<std::uint32_t>(rows * width),
                       static_cast<std::uint32_t>(width),
                       static_cast<std::uint32_t>(stride * units / unit),
                       arrivals, ready, arrived, value);
                 });
}

void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream) {
  hipLaunchKernelGGL(WaitValueKernel, dim3(1), dim3(1), 0, stream, flag, value,
                     ticks, timed_out);
}

}  // namespace gufo::distributed
