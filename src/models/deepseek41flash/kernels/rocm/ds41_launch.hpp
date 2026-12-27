#ifndef DS41_LAUNCH_HPP_
#define DS41_LAUNCH_HPP_

/* Launches without the null stream's barrier, and the tickets that order a
 * kernel after one of them. */

#include <hip/hip_runtime.h>

#include <cstdint>
#include <tuple>

#include "ds41_v41.h"

/* A launch on the null stream that may start before the launches ahead of it
 * end; the next ordinary launch waits for this one too. */
template<typename... Params, typename... Args>
hipError_t ds41_launch_unordered(void (*kernel)(Params...), dim3 grid,
                                 dim3 block, Args... args) {
  static_assert(sizeof...(Params) == sizeof...(Args));
  std::tuple<Params...> values(static_cast<Params>(args)...);
  return std::apply(
      [&](auto&... value) {
        void* argv[] = {(void*)&value...};
        return hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grid,
                                  block, argv, 0, nullptr, nullptr, nullptr,
                                  hipExtAnyOrderLaunch);
      },
      values);
}

/* An unordered launch that adds `steps` to the ticket. Only a launch that went
 * through counts, so nothing waits for one that did not. */
template<typename... Params, typename... Args>
bool ds41_launch_ticket(ds41_v41_ticket* ticket, uint32_t steps,
                        void (*kernel)(Params...), dim3 grid, dim3 block,
                        Args... args) {
  if (ds41_launch_unordered(kernel, grid, block, args...) != hipSuccess)
    return false;
  ticket->count += steps;
  return true;
}

/* Counts one finished step, after everything this thread stored. */
__device__ __forceinline__ void ds41_ticket_post(uint32_t* done) {
  __hip_atomic_fetch_add(done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

/* Counts one step finished by the whole workgroup: each wave completes its own
 * stores before the barrier, which orders the waves but not their memory. */
__device__ __forceinline__ void ds41_ticket_post_group(uint32_t* done) {
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  __syncthreads();
  if (threadIdx.x == 0)
    ds41_ticket_post(done);
}

/* Holds the workgroup until `done` has counted `count` steps, whose stores it
 * then sees. A kernel may wait only on launches ahead of it in its own queue:
 * the queue places all their workgroups first, so they always finish. */
__device__ __forceinline__ void ds41_ticket_wait(const uint32_t* done,
                                                 uint32_t count) {
  if (threadIdx.x == 0)
    while ((int32_t)(__hip_atomic_load(done, __ATOMIC_ACQUIRE,
                                       __HIP_MEMORY_SCOPE_AGENT) -
                     count) < 0) {
    }
  __syncthreads();
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  /* The fence covers vector loads; kernels also read inputs by scalar ones. */
  __builtin_amdgcn_s_dcache_inv();
}

/* The meter ds41_v41_read_on paces itself by: the weight bytes that one-token
 * matvecs have started to read. Every workgroup of such a launch adds its
 * share, whether it has rows to compute or not. */
struct ds41_read_meter {
  uint64_t* started;
  uint32_t group_bytes;
};

/* The meter for a launch of `groups` workgroups that read `group_bytes` each,
 * which the host's count of launched bytes then includes. */
ds41_read_meter ds41_meter_launch(uint64_t groups, uint64_t group_bytes);
/* The device's count (null when it could not be allocated), and its value once
 * every launch so far has run. */
uint64_t* ds41_meter_started();
uint64_t ds41_meter_launched();

/* Counts this workgroup's share. */
__device__ __forceinline__ void ds41_meter_add(const ds41_read_meter& meter) {
  if (threadIdx.x == 0 && meter.started)
    __hip_atomic_fetch_add(meter.started, (uint64_t)meter.group_bytes,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

#endif  // DS41_LAUNCH_HPP_
