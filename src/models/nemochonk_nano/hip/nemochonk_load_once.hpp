#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// *p for a weight that a pass reads once: found in the last-level cache when
/// it is there (Prefetch), but not kept in it, so that a pass's weights do not
/// push out its activations, states and prefetched weights. The caller's lanes
/// should take whole cache lines at once. A launch whose blocks share weights
/// needs the cache: it loads them plainly.
template<class T>
__device__ __forceinline__ T LoadOnce(const T* p) {
  static_assert(sizeof(T) % 4 == 0);
  T v;
  if constexpr (sizeof(T) == 4) {
    const std::uint32_t w =
        __builtin_nontemporal_load(reinterpret_cast<const std::uint32_t*>(p));
    __builtin_memcpy(&v, &w, sizeof(T));
  } else {
    typedef std::uint32_t Words
        __attribute__((ext_vector_type(sizeof(T) / 4), may_alias));
    const Words w =
        __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
    __builtin_memcpy(&v, &w, sizeof(T));
  }
  return v;
}

}  // namespace gufo::models::nemochonk::hipk
