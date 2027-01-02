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

// Waits until the exchange window to stage into is free: `arrived` has reached
// `after`, or the communicator has failed and ends every wait. Returns whether
// it has failed.
__device__ __forceinline__ bool WindowFailed(const std::uint64_t* arrived,
                                             std::uint64_t after) {
  while (__hip_atomic_load(arrived, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) < after) {
    __builtin_amdgcn_s_sleep(1);
  }
  return Failed(arrived);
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
                                   std::uint64_t value, std::uint64_t after,
                                   bool vectorized) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = WindowFailed(arrived, after);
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
__global__ void StageColumnsKernel(const T* __restrict__ from,
                                   T* __restrict__ send, std::uint32_t count,
                                   std::uint32_t cols, std::uint32_t from_line,
                                   std::uint32_t* arrivals,
                                   std::uint64_t* ready,
                                   const std::uint64_t* arrived,
                                   std::uint64_t value, std::uint64_t after) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = WindowFailed(arrived, after);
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
                                std::uint64_t value, std::uint64_t after) {
  __shared__ bool failed;
  if (threadIdx.x == 0) {
    failed = WindowFailed(arrived, after);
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

constexpr unsigned kExchangeThreads = 1024;

using MarkedVector = std::uint32_t __attribute__((ext_vector_type(4)));

// One of 2^24 - 2 NaNs in turn.
__device__ __forceinline__ std::uint32_t ExchangeMark(std::uint64_t value) {
  const auto n = static_cast<std::uint32_t>(value % 0xFFFFFEU) + 1;
  const std::uint32_t sign = n >> 23U;
  return sign << 31U | 0x7F800000U |
         ((n & 0x7FFFFFU) == 0 ? 0x7FFFFFU : n & 0x7FFFFFU);
}

// Stores up to three floats of a region, from its float `at`, in their rows.
__device__ __forceinline__ void PlaceFloats(const ExchangeColumnsJob& job,
                                            std::uint32_t at,
                                            const float (&floats)[3]) {
  for (std::uint32_t b = 0; b < job.count; ++b) {
    const auto& block = job.blocks[b];
    const bool second = job.rank == 0;  // the peer's columns are the second
    const std::uint32_t offset = 4 * (second ? block.offset1 : block.offset0);
    const std::uint32_t cols = 4 * (second ? block.cols1 : block.cols0);
    const std::uint32_t count = block.rows * cols;
    if (cols == 0 || at + 2 < offset || at >= offset + count) {
      continue;
    }
    const std::uint32_t line = 4 * (block.cols0 + block.cols1);
    float* const out =
        reinterpret_cast<float*>(block.out) + (second ? 4 * block.cols0 : 0);
    const std::uint32_t from = at < offset ? 0 : at - offset;
    const std::uint32_t skip = at < offset ? offset - at : 0;
    std::uint32_t row = from / cols, column = from - row * cols;
    for (std::uint32_t i = skip; i < 3 && row < block.rows; ++i) {
      out[static_cast<std::size_t>(row) * line + column] = floats[i];
      if (++column == cols) {
        column = 0;
        ++row;
      }
    }
  }
}

// Where a region's marked vector `m` lies in its message, for a wave whose
// vectors all lie in one frame.
__device__ __forceinline__ std::uint32_t LanePlace(const LaneFrames& lanes,
                                                   std::uint32_t m) {
  constexpr std::uint32_t kFrame = kWindowLengthAlign / sizeof(MarkedVector);
  static_assert(kFrame == 256);
  return lanes.Place(__builtin_amdgcn_readfirstlane(m / kFrame)) * kFrame +
         m % kFrame;
}

// The floats of a Vector of a summed row: `own` and the kExchangeAddRows rows
// from `add`, `stride` floats apart, in turn. All load before the first add.
template<typename Vector>
__device__ __forceinline__ Vector SumAt(const float* own, const float* add,
                                        std::uint32_t stride) {
#pragma clang fp reassociate(off)
  Vector sum = *reinterpret_cast<const Vector*>(own);
  Vector v[kExchangeAddRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kExchangeAddRows; ++r) {
    v[r] = *reinterpret_cast<const Vector*>(add + static_cast<std::size_t>(r) *
                                                      stride);
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kExchangeAddRows; ++r) {
    sum += v[r];
  }
  return sum;
}

// With kAdd, the region is a sum (ExchangeColumnsJob::add). Each thread adds
// the floats it sends, and again those it stores: a launch that only adds them
// for this one costs more.
template<bool kAdd>
__global__ void __launch_bounds__(kExchangeThreads)
    ExchangeColumnsKernel(ExchangeColumnsJob job) {
  constexpr std::uint32_t kStored = 1U << 16U;
  __shared__ bool failed;
  const std::uint32_t thread = threadIdx.x;
  const std::uint32_t blocks = gridDim.x;
  const std::uint32_t first = blockIdx.x * kExchangeThreads + thread;
  const std::uint32_t stride = blocks * kExchangeThreads;
  const std::uint32_t mark = ExchangeMark(job.value);
  const auto arrived = [&] {
    return __hip_atomic_load(job.arrived, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_SYSTEM);
  };
  // The flag comes from host memory: this rank's first rows load meanwhile.
  std::uint64_t seen = 0;
  if (thread == 0) {
    seen = __hip_atomic_load(job.arrived, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
  }
  const float* const own = reinterpret_cast<const float*>(job.own);
  const std::uint32_t own_cols =
      4 * (job.rank == 0 ? job.blocks[0].cols0 : job.blocks[0].cols1);
  // The peer reads only this rank's floats; a sum has nothing past them.
  const std::uint32_t floats =
      kAdd ? job.blocks[0].rows * own_cols : 4 * job.vectors;
  // The rows that join float `i` of the one block's row `row`.
  const auto added = [&](std::uint32_t row, std::uint32_t i) {
    return job.add +
           static_cast<std::size_t>(row) * kExchangeAddRows * own_cols + i;
  };
  const auto load = [&](std::uint32_t m) {
    const std::uint32_t at = 3 * m;
    if constexpr (kAdd) {
      const std::uint32_t row = at / own_cols, i = at - row * own_cols;
      if (i + 2 < own_cols) {
        return at < floats ? SumAt<float3>(own + at, added(row, i), own_cols)
                           : float3{0.0f, 0.0f, 0.0f};
      }
      // The vector goes on in the next row, or past the last.
      float out[3];
#pragma unroll
      for (std::uint32_t k = 0; k < 3; ++k) {
        const std::uint32_t to = at + k, r = to / own_cols;
        out[k] =
            to < floats
                ? SumAt<float>(own + to, added(r, to - r * own_cols), own_cols)
                : 0.0f;
      }
      return float3{out[0], out[1], out[2]};
    }
    return at + 2 < floats ? *reinterpret_cast<const float3*>(own + at)
           : at < floats
               ? float3{own[at], at + 1 < floats ? own[at + 1] : 0.0f, 0.0f}
               : float3{0.0f, 0.0f, 0.0f};
  };
  float3 v = load(first);
  if (thread == 0) {
    failed = seen < job.after ? WindowFailed(job.arrived, job.after)
                              : seen == kArrivedFailed;
  }
  __syncthreads();
  if (!failed) {
    for (std::uint32_t m = first; m * 3 < floats;) {
      const MarkedVector sent = {__float_as_uint(v.x), __float_as_uint(v.y),
                                 __float_as_uint(v.z), mark};
      reinterpret_cast<MarkedVector*>(job.send)[LanePlace(job.lanes, m)] = sent;
      m += stride;
      if (m * 3 < floats)
        v = load(m);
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
  }
  // This rank's columns, while the peer's are on the way.
  std::uint32_t theirs = 0;
  for (std::uint32_t b = 0; b < job.count; ++b) {
    const auto& block = job.blocks[b];
    const bool rank0 = job.rank == 0;
    const std::uint32_t cols = rank0 ? block.cols0 : block.cols1;
    const std::uint32_t line = block.cols0 + block.cols1;
    const float4* const own = job.own + (rank0 ? block.offset0 : block.offset1);
    for (std::uint32_t i = first; i < block.rows * cols; i += stride) {
      const std::uint32_t row = i / cols;
      const std::uint32_t column = i - row * cols;
      float4 mine;
      if constexpr (kAdd) {
        mine = SumAt<float4>(reinterpret_cast<const float*>(own + i),
                             added(row, 4 * column), own_cols);
      } else {
        mine = own[i];
      }
      block.out[row * line + (rank0 ? 0 : block.cols0) + column] = mine;
    }
    theirs = max(theirs, (rank0 ? block.offset1 : block.offset0) +
                             block.rows * (line - cols));
  }
  if (!job.early) {
    if (thread == 0) {
      SpinUntil(job.arrived, job.value, job.wait_ticks, job.timed_out);
    }
    __syncthreads();
    // Every wave drops what its caches hold from before the data landed.
    __threadfence_system();
  }
  const auto* const peer =
      reinterpret_cast<const volatile MarkedVector*>(job.peer);
  /* A vector once it holds the mark, or whatever it holds once the exchange is
   * over: at its end, a failure or a timeout. */
  const auto take = [&](std::uint32_t m) {
    m = LanePlace(job.lanes, m);
    std::uint64_t start = 0;
    for (std::uint32_t looks = 1;; ++looks) {
      const MarkedVector v = peer[m];
      if (v.w == mark) {
        return v;
      }
      if (looks % 8 == 0 && arrived() >= job.value) {
        const MarkedVector last = peer[m];
        return last;
      }
      if (looks % 4096 == 0) {
        const std::uint64_t now = wall_clock64();
        start = start == 0 ? now : start;
        if (now - start > job.wait_ticks) {
          __hip_atomic_store(job.timed_out, 1u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
          const MarkedVector last = peer[m];
          return last;
        }
      }
      __builtin_amdgcn_s_sleep(1);
    }
  };
  const std::uint32_t messages = (4 * theirs + 2) / 3;
  // Until the wave's first vector is there, one lane looks for it.
  if (thread % 32 == 0 && first < messages) {
    (void)take(first);
  }
  __asm__ volatile("" ::: "memory");
  for (std::uint32_t m = first; m < messages; m += stride) {
    const MarkedVector v = take(m);
    const float floats[3] = {__uint_as_float(v.x), __uint_as_float(v.y),
                             __uint_as_float(v.z)};
    PlaceFloats(job, 3 * m, floats);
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
  const auto vectors = static_cast<std::uint32_t>(
      MarkedBytes(std::max(job.vectors, 1U)) / sizeof(float4));
  const dim3 blocks((vectors + kBlockVectors - 1) / kBlockVectors);
  hipLaunchKernelGGL(job.add != nullptr ? ExchangeColumnsKernel<true>
                                        : ExchangeColumnsKernel<false>,
                     blocks, dim3(kExchangeThreads), 0, stream, job);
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
               std::uint64_t value, hipStream_t stream, std::uint64_t after) {
  hipLaunchKernelGGL(StageRowsKernel, dim3(SpanBlocks(spans)), dim3(kThreads),
                     0, stream, spans, arrivals, ready, arrived, value, after);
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
                  hipStream_t stream, std::uint64_t after) {
  const bool vectorized = ((reinterpret_cast<std::uintptr_t>(partial) |
                            reinterpret_cast<std::uintptr_t>(send)) &
                           15U) == 0;
  const std::size_t threads =
      std::max<std::size_t>(1, vectorized ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(StagePartialKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, partial, send, count, arrivals, ready, arrived,
                     value, after, vectorized);
}

void StageColumns(const void* columns, float* send, std::size_t rows,
                  std::size_t cols, std::size_t stride,
                  std::size_t element_bytes, std::uint32_t* arrivals,
                  std::uint64_t* ready, const std::uint64_t* arrived,
                  std::uint64_t value, hipStream_t stream,
                  std::uint64_t after) {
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
                       arrivals, ready, arrived, value, after);
                 });
}

void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream) {
  hipLaunchKernelGGL(WaitValueKernel, dim3(1), dim3(1), 0, stream, flag, value,
                     ticks, timed_out);
}

}  // namespace gufo::distributed
