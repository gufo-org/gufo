// Waits inside a launch: a block that needs what other blocks of the same
// launch make polls a device counter they raise. A block may be missing for
// long (the driver can evict the queue and restore only part of its waves), so
// every such wait is bounded (WaitBound). Device code of the kernel units.
#pragma once

#include <hip/hip_runtime.h>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Waits (the whole wave, uniformly) until *word >= target.
template<int kSleep>
__device__ inline void WaitAtLeast(const unsigned* word, unsigned target,
                                   const WaitBound& bound) {
  for (unsigned i = 0; i < bound.rounds; ++i) {
    if (__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
        target)
      return;
    __builtin_amdgcn_s_sleep(kSleep);
  }
  // Released to the host and completed here, so that it is visible before the
  // launch's end is, even from the launch's last wave.
  __hip_atomic_store(bound.gave_up, 1u, __ATOMIC_RELEASE,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

}  // namespace gufo::models::nemochonk::hipk
