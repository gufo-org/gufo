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

__global__ void WriteAbortFlagKernel(std::uint64_t* flag) {
  __hip_atomic_store(flag, kArrivedFailed, __ATOMIC_RELEASE,
                     __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void IpcBarrierKernel(std::uint64_t* __restrict__ peer_flag,
                                 const std::uint64_t* __restrict__ local_flag,
                                 std::uint64_t* __restrict__ d_seq,
                                 std::uint32_t* __restrict__ timed_out,
                                 std::uint64_t wait_ticks) {
  const std::uint64_t cur = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_SYSTEM);
  if (cur == kArrivedFailed) {
    return;
  }
  const std::uint64_t seq = *d_seq + 1ULL;
  *d_seq = seq;
  __threadfence_system();
  __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  const std::uint64_t start = wall_clock64();
  std::uint32_t polls = 0;
  for (;;) {
    const std::uint64_t got = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
    if (got >= seq) {
      break;
    }
    if (++polls > 256u) {
      __builtin_amdgcn_s_sleep(1);
    }
    if ((polls & 31u) == 0u && wall_clock64() - start > wait_ticks) {
      __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      break;
    }
  }
}

__global__ void SignalValueKernel(std::uint64_t* ready,
                                  const std::uint64_t* arrived,
                                  std::uint64_t value) {
  if (__hip_atomic_load(arrived, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) ==
      kArrivedFailed) {
    return;
  }
  __threadfence_system();
  __hip_atomic_store(ready, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void AddPeerPartialKernel(const float* __restrict__ peer,
                                     float* __restrict__ data,
                                     std::size_t count, bool vectorized) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vecs = vectorized ? count / 4 : 0;
  for (std::size_t i = first; i < vecs; i += stride) {
    float4 a = reinterpret_cast<const float4*>(data)[i];
    const float4 b = reinterpret_cast<const float4*>(peer)[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    reinterpret_cast<float4*>(data)[i] = a;
  }
  for (std::size_t i = vecs * 4 + first; i < count; i += stride) {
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

// Single-block register-resident fused IPC AllReduce for decode and
// speculative-verify vectors (<= 4 * 4 * kBlockThreads floats, 16-byte
// aligned). Advances `*d_seq` on GPU so it captures cleanly into HIP decode
// graphs with zero host interaction.
template<unsigned kBlockThreads>
__launch_bounds__(kBlockThreads) __global__ void FusedIpcAllReduceSmallKernel(
    float* __restrict__ data, float* __restrict__ peer_slots,
    const float* __restrict__ local_slots, std::size_t slot_stride_floats,
    std::uint32_t slot_mask, std::uint64_t* __restrict__ peer_flag,
    const std::uint64_t* __restrict__ local_flag,
    std::uint64_t* __restrict__ d_seq, std::uint32_t* __restrict__ timed_out,
    std::uint64_t wait_ticks, std::uint32_t vecs) {
  __shared__ std::uint64_t s_seq;
  __shared__ bool s_abort;
  if (threadIdx.x == 0) {
    const std::uint64_t cur = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
    if (cur == kArrivedFailed) {
      s_abort = true;
      s_seq = 0;
    } else {
      s_abort = false;
      const std::uint64_t next = *d_seq + 1ULL;
      *d_seq = next;
      s_seq = next;
    }
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  const std::uint64_t seq = s_seq;
  const std::size_t slot = static_cast<std::size_t>((seq - 1ULL) & slot_mask);
  float4* __restrict__ dst =
      reinterpret_cast<float4*>(peer_slots + slot * slot_stride_floats);
  const float4* __restrict__ src =
      reinterpret_cast<const float4*>(local_slots + slot * slot_stride_floats);
  float4* __restrict__ inout = reinterpret_cast<float4*>(data);

  float4 v0{}, v1{}, v2{}, v3{};
  const std::uint32_t i0 = threadIdx.x;
  const std::uint32_t i1 = threadIdx.x + kBlockThreads;
  const std::uint32_t i2 = threadIdx.x + 2 * kBlockThreads;
  const std::uint32_t i3 = threadIdx.x + 3 * kBlockThreads;
  if (i0 < vecs) {
    v0 = inout[i0];
    dst[i0] = v0;
  }
  if (i1 < vecs) {
    v1 = inout[i1];
    dst[i1] = v1;
  }
  if (i2 < vecs) {
    v2 = inout[i2];
    dst[i2] = v2;
  }
  if (i3 < vecs) {
    v3 = inout[i3];
    dst[i3] = v3;
  }
  __threadfence_system();
  __syncthreads();

  if (threadIdx.x == 0) {
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    const std::uint64_t start = wall_clock64();
    std::uint32_t polls = 0;
    for (;;) {
      const std::uint64_t got = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                                  __HIP_MEMORY_SCOPE_SYSTEM);
      if (got >= seq) {
        if (got == kArrivedFailed) {
          s_abort = true;
        }
        break;
      }
      if (++polls > 256u) {
        __builtin_amdgcn_s_sleep(1);
      }
      if ((polls & 31u) == 0u && wall_clock64() - start > wait_ticks) {
        __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        s_abort = true;
        break;
      }
    }
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  if (i0 < vecs) {
    const float4 p0 = src[i0];
    v0.x += p0.x;
    v0.y += p0.y;
    v0.z += p0.z;
    v0.w += p0.w;
    inout[i0] = v0;
  }
  if (i1 < vecs) {
    const float4 p1 = src[i1];
    v1.x += p1.x;
    v1.y += p1.y;
    v1.z += p1.z;
    v1.w += p1.w;
    inout[i1] = v1;
  }
  if (i2 < vecs) {
    const float4 p2 = src[i2];
    v2.x += p2.x;
    v2.y += p2.y;
    v2.z += p2.z;
    v2.w += p2.w;
    inout[i2] = v2;
  }
  if (i3 < vecs) {
    const float4 p3 = src[i3];
    v3.x += p3.x;
    v3.y += p3.y;
    v3.z += p3.z;
    v3.w += p3.w;
    inout[i3] = v3;
  }
}

// Multi-block graph-safe stage: copies `count` floats to
// `peer_slots[next_slot]`, then the last arriving block advances `*d_seq` and
// publishes `peer_flag`.
__global__ void IpcSeqStageKernel(
    const float* __restrict__ src, float* __restrict__ peer_slots,
    std::size_t slot_stride_floats, std::uint32_t slot_mask,
    std::uint32_t* __restrict__ arrivals, std::uint64_t* __restrict__ peer_flag,
    const std::uint64_t* __restrict__ local_flag,
    std::uint64_t* __restrict__ d_seq, std::size_t count, bool vectorized) {
  __shared__ std::uint64_t s_prev;
  __shared__ bool s_abort;
  if (threadIdx.x == 0) {
    s_abort = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
    s_prev = *d_seq;
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  const std::size_t slot = static_cast<std::size_t>(s_prev & slot_mask);
  float* __restrict__ dst = peer_slots + slot * slot_stride_floats;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vecs = vectorized ? count / 4 : 0;
  for (std::size_t i = first; i < vecs; i += stride) {
    reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
  }
  for (std::size_t i = vecs * 4 + first; i < count; i += stride) {
    dst[i] = src[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) +
                                  1u ==
                              gridDim.x) {
    __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    const std::uint64_t next = s_prev + 1ULL;
    __hip_atomic_store(d_seq, next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(peer_flag, next, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

__global__ void IpcSeqWaitKernel(const std::uint64_t* __restrict__ local_flag,
                                 const std::uint64_t* __restrict__ d_seq,
                                 std::uint64_t wait_ticks,
                                 std::uint32_t* __restrict__ timed_out) {
  const std::uint64_t seq = *d_seq;
  const std::uint64_t start = wall_clock64();
  std::uint32_t polls = 0;
  while (__hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
    if (++polls > 256u) {
      __builtin_amdgcn_s_sleep(1);
    }
    if ((polls & 31u) == 0u && wall_clock64() - start > wait_ticks) {
      __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      return;
    }
  }
}

__global__ void IpcSeqAddKernel(const float* __restrict__ local_slots,
                                std::size_t slot_stride_floats,
                                std::uint32_t slot_mask,
                                const std::uint64_t* __restrict__ local_flag,
                                const std::uint64_t* __restrict__ d_seq,
                                float* __restrict__ data, std::size_t count,
                                bool vectorized) {
  __shared__ std::size_t s_slot;
  __shared__ bool s_abort;
  if (threadIdx.x == 0) {
    s_abort = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
    s_slot = static_cast<std::size_t>((*d_seq - 1ULL) & slot_mask);
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  const float* __restrict__ src = local_slots + s_slot * slot_stride_floats;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vecs = vectorized ? count / 4 : 0;
  for (std::size_t i = first; i < vecs; i += stride) {
    float4 a = reinterpret_cast<const float4*>(data)[i];
    const float4 b = reinterpret_cast<const float4*>(src)[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    reinterpret_cast<float4*>(data)[i] = a;
  }
  for (std::size_t i = vecs * 4 + first; i < count; i += stride) {
    data[i] += src[i];
  }
}

__global__ void IpcSeqCopyKernel(const float* __restrict__ local_slots,
                                 std::size_t slot_stride_floats,
                                 std::uint32_t slot_mask,
                                 const std::uint64_t* __restrict__ local_flag,
                                 const std::uint64_t* __restrict__ d_seq,
                                 float* __restrict__ dst, std::size_t count,
                                 bool vectorized) {
  __shared__ std::size_t s_slot;
  __shared__ bool s_abort;
  if (threadIdx.x == 0) {
    s_abort = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
    s_slot = static_cast<std::size_t>((*d_seq - 1ULL) & slot_mask);
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  const float* __restrict__ src = local_slots + s_slot * slot_stride_floats;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vecs = vectorized ? count / 4 : 0;
  for (std::size_t i = first; i < vecs; i += stride) {
    reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
  }
  for (std::size_t i = vecs * 4 + first; i < count; i += stride) {
    dst[i] = src[i];
  }
}

__global__ void IpcSeqScatterRowsKernel(
    const float* __restrict__ own, const float* __restrict__ local_slots,
    std::size_t slot_stride_floats, std::uint32_t slot_mask,
    const std::uint64_t* __restrict__ local_flag,
    const std::uint64_t* __restrict__ d_seq, float* __restrict__ out,
    std::size_t rows, std::size_t half_cols, std::uint32_t rank) {
  __shared__ std::size_t s_slot;
  __shared__ bool s_abort;
  if (threadIdx.x == 0) {
    s_abort = __hip_atomic_load(local_flag, __ATOMIC_ACQUIRE,
                                __HIP_MEMORY_SCOPE_SYSTEM) == kArrivedFailed;
    s_slot = static_cast<std::size_t>((*d_seq - 1ULL) & slot_mask);
  }
  __syncthreads();
  if (s_abort) {
    return;
  }
  const float* __restrict__ peer = local_slots + s_slot * slot_stride_floats;
  const float* __restrict__ left = (rank == 0) ? own : peer;
  const float* __restrict__ right = (rank == 0) ? peer : own;
  const std::size_t half_vecs = half_cols / 4;
  const std::size_t total_vecs = rows * half_vecs;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total_vecs; i += stride) {
    const std::size_t r = i / half_vecs;
    const std::size_t c = i - r * half_vecs;
    float4* __restrict__ dst_row =
        reinterpret_cast<float4*>(out + r * (2 * half_cols));
    dst_row[c] = reinterpret_cast<const float4*>(left)[i];
    dst_row[half_vecs + c] = reinterpret_cast<const float4*>(right)[i];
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
  const bool vectorized = ((reinterpret_cast<std::uintptr_t>(peer) |
                            reinterpret_cast<std::uintptr_t>(data)) &
                           15U) == 0;
  const std::size_t threads =
      std::max<std::size_t>(1, vectorized ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(AddPeerPartialKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, peer, data, count, vectorized);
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

void SignalValue(std::uint64_t* ready, const std::uint64_t* arrived,
                 std::uint64_t value, hipStream_t stream) {
  hipLaunchKernelGGL(SignalValueKernel, dim3(1), dim3(1), 0, stream, ready,
                     arrived, value);
}

void WriteAbortFlag(std::uint64_t* flag, hipStream_t stream) {
  hipLaunchKernelGGL(WriteAbortFlagKernel, dim3(1), dim3(1), 0, stream, flag);
}

void IpcBarrier(std::uint64_t* peer_flag, const std::uint64_t* local_flag,
                std::uint64_t* d_seq, std::uint32_t* timed_out,
                std::uint64_t wait_ticks, hipStream_t stream) {
  hipLaunchKernelGGL(IpcBarrierKernel, dim3(1), dim3(1), 0, stream, peer_flag,
                     local_flag, d_seq, timed_out, wait_ticks);
}

void FusedIpcAllReduceF32(float* data, float* peer_slots,
                          const float* local_slots,
                          std::size_t slot_stride_floats,
                          std::uint32_t num_slots, std::uint64_t* peer_flag,
                          const std::uint64_t* local_flag, std::uint64_t* d_seq,
                          std::uint32_t* arrivals, std::uint32_t* timed_out,
                          std::uint64_t wait_ticks, std::size_t count,
                          hipStream_t stream) {
  if (count == 0) {
    return;
  }
  const std::uint32_t slot_mask = num_slots - 1u;
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(data) |
                           reinterpret_cast<std::uintptr_t>(peer_slots) |
                           reinterpret_cast<std::uintptr_t>(local_slots)) &
                          15U) == 0 &&
                         (slot_stride_floats % 4 == 0);
  if (aligned16 && count % 4 == 0 && count <= 4u * 4u * kThreads) {
    hipLaunchKernelGGL(FusedIpcAllReduceSmallKernel<kThreads>, dim3(1),
                       dim3(kThreads), 0, stream, data, peer_slots, local_slots,
                       slot_stride_floats, slot_mask, peer_flag, local_flag,
                       d_seq, timed_out, wait_ticks,
                       static_cast<std::uint32_t>(count / 4));
    return;
  }
  if (aligned16 && count % 4 == 0 && count <= 4u * 4u * 1024u) {
    hipLaunchKernelGGL(FusedIpcAllReduceSmallKernel<1024u>, dim3(1),
                       dim3(1024u), 0, stream, data, peer_slots, local_slots,
                       slot_stride_floats, slot_mask, peer_flag, local_flag,
                       d_seq, timed_out, wait_ticks,
                       static_cast<std::uint32_t>(count / 4));
    return;
  }
  const std::size_t threads =
      std::max<std::size_t>(1, aligned16 ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(128, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(IpcSeqStageKernel, dim3(blocks), dim3(kThreads), 0, stream,
                     data, peer_slots, slot_stride_floats, slot_mask, arrivals,
                     peer_flag, local_flag, d_seq, count, aligned16);
  hipLaunchKernelGGL(IpcSeqWaitKernel, dim3(1), dim3(1), 0, stream, local_flag,
                     d_seq, wait_ticks, timed_out);
  hipLaunchKernelGGL(IpcSeqAddKernel, dim3(blocks), dim3(kThreads), 0, stream,
                     local_slots, slot_stride_floats, slot_mask, local_flag,
                     d_seq, data, count, aligned16);
}

void IpcAllGatherF32(const float* local_src, float* peer_dst, float* peer_slots,
                     const float* local_slots, std::size_t slot_stride_floats,
                     std::uint32_t num_slots, std::uint64_t* peer_flag,
                     const std::uint64_t* local_flag, std::uint64_t* d_seq,
                     std::uint32_t* arrivals, std::uint32_t* timed_out,
                     std::uint64_t wait_ticks, std::size_t count,
                     hipStream_t stream) {
  if (count == 0) {
    return;
  }
  const std::uint32_t slot_mask = num_slots - 1u;
  const bool send_vec = ((reinterpret_cast<std::uintptr_t>(local_src) |
                          reinterpret_cast<std::uintptr_t>(peer_slots)) &
                         15U) == 0 &&
                        (slot_stride_floats % 4 == 0);
  const bool recv_vec = ((reinterpret_cast<std::uintptr_t>(peer_dst) |
                          reinterpret_cast<std::uintptr_t>(local_slots)) &
                         15U) == 0 &&
                        (slot_stride_floats % 4 == 0);
  const std::size_t threads =
      std::max<std::size_t>(1, send_vec ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(64, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(IpcSeqStageKernel, dim3(blocks), dim3(kThreads), 0, stream,
                     local_src, peer_slots, slot_stride_floats, slot_mask,
                     arrivals, peer_flag, local_flag, d_seq, count, send_vec);
  hipLaunchKernelGGL(IpcSeqWaitKernel, dim3(1), dim3(1), 0, stream, local_flag,
                     d_seq, wait_ticks, timed_out);
  hipLaunchKernelGGL(IpcSeqCopyKernel, dim3(blocks), dim3(kThreads), 0, stream,
                     local_slots, slot_stride_floats, slot_mask, local_flag,
                     d_seq, peer_dst, count, recv_vec);
}

void IpcAllGatherRowsF32(const float* local_packed, float* full_out,
                         float* peer_slots, const float* local_slots,
                         std::size_t slot_stride_floats,
                         std::uint32_t num_slots, std::uint64_t* peer_flag,
                         const std::uint64_t* local_flag, std::uint64_t* d_seq,
                         std::uint32_t* arrivals, std::uint32_t* timed_out,
                         std::uint64_t wait_ticks, std::size_t rows,
                         std::size_t half_cols, std::uint32_t rank,
                         hipStream_t stream) {
  const std::size_t count = rows * half_cols;
  if (count == 0) {
    return;
  }
  const std::uint32_t slot_mask = num_slots - 1u;
  const bool send_vec = ((reinterpret_cast<std::uintptr_t>(local_packed) |
                          reinterpret_cast<std::uintptr_t>(peer_slots)) &
                         15U) == 0 &&
                        (slot_stride_floats % 4 == 0);
  const std::size_t threads =
      std::max<std::size_t>(1, send_vec ? count / 4 : count);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(64, (threads + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(IpcSeqStageKernel, dim3(blocks), dim3(kThreads), 0, stream,
                     local_packed, peer_slots, slot_stride_floats, slot_mask,
                     arrivals, peer_flag, local_flag, d_seq, count, send_vec);
  hipLaunchKernelGGL(IpcSeqWaitKernel, dim3(1), dim3(1), 0, stream, local_flag,
                     d_seq, wait_ticks, timed_out);
  hipLaunchKernelGGL(IpcSeqScatterRowsKernel, dim3(blocks), dim3(kThreads), 0,
                     stream, local_packed, local_slots, slot_stride_floats,
                     slot_mask, local_flag, d_seq, full_out, rows, half_cols,
                     rank);
}

}  // namespace gufo::distributed
