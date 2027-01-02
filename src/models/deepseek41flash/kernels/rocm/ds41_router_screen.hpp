#ifndef DS41_ROUTER_SCREEN_HPP_
#define DS41_ROUTER_SCREEN_HPP_

/* A router launch that reads only the rows of the experts that can still be
 * routed, and what it shares with the kernels that read the whole router. */

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

constexpr uint32_t kRouteMaxExperts = 512, kRouteMaxK = 16;

/* The order of the routes: the larger choice, then the lower expert. */
__device__ __forceinline__ bool route_better(float v, uint32_t a, float bv,
                                             uint32_t ba) {
  return v > bv || (v == bv && a < ba);
}

/* Shows the host that a token's ranked routes, in its own memory, are whole:
 * by the thread that wrote them. */
__device__ __forceinline__ void land_routes(uint32_t* landed) {
  if (landed)
    __hip_atomic_fetch_add(landed, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
}

/* Where a launch leaves each token's routes: ds41_v41_router_bf16_route. */
struct ds41_routes {
  float* logits;
  int32_t* ids;
  float* weights;
  uint32_t k;
  float scale;
  int32_t* ranked;
  uint32_t ranks;
  uint32_t* landed;
  int32_t* plan;
};

/* ds41_v41_router_bf16_route with a sketch. */
int ds41_router_screen_route(void* sketch, const uint16_t* w, const float* x,
                             const float* bias, uint32_t n_experts, uint32_t n,
                             const ds41_routes& to, hipStream_t stream,
                             ds41_v41_ticket* ticket,
                             const ds41_v41_ticket* after);

#endif  // DS41_ROUTER_SCREEN_HPP_
