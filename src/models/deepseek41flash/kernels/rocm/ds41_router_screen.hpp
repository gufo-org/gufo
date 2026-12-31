#ifndef DS41_ROUTER_SCREEN_HPP_
#define DS41_ROUTER_SCREEN_HPP_

/* A four-bit sketch of one layer's router. It bounds every expert's choice, so
 * that only the experts which can still be routed compute their logit from the
 * BF16 rows. */

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

namespace ds41_router_screen {

constexpr uint32_t kDim = 5120, kBlock = 32, kLanes = 32;
constexpr uint32_t kBlocks = kDim / kBlock;
constexpr uint32_t kSteps = kBlocks / kLanes;  // blocks of a lane
constexpr uint32_t kMaxExperts = 512;
constexpr uint32_t kMaxTokens = DS41_V41_ROUTER_SKETCH_TOKENS;

/* A row is a wave's: 8 bytes of scale codes for each lane, then kSteps times
 * 16 bytes of weight codes for each lane. The bounds of a launch follow the
 * rows. */
constexpr uint32_t kScaleBytes = kLanes * 8, kCodeBytes = 16;
constexpr uint32_t kRowBytes = kScaleBytes + kSteps * kLanes * kCodeBytes;

struct View {
  uint8_t* rows;
  float* upper;      // [token][expert]: the most its choice can be
  float* lower;      // [token][expert]: the least
  float* threshold;  // [token]: what a routed expert's choice reaches
  uint32_t* done;    // [token]: workgroups whose bounds are stored
  View() = default;
  __host__ __device__ View(void* sketch, uint32_t n_experts)
      : rows(static_cast<uint8_t*>(sketch)),
        upper(reinterpret_cast<float*>(rows + (uint64_t)n_experts * kRowBytes)),
        lower(upper + kMaxTokens * n_experts),
        threshold(lower + kMaxTokens * n_experts),
        done(reinterpret_cast<uint32_t*>(threshold + kMaxTokens)) {}
};

/* What selects the experts, before their bias. */
__device__ __forceinline__ float route_score(float logit) {
  return sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
}

/* Whether `row` can be among a token's experts: for a kernel behind the
 * bounds. A bound that is not a number rules nothing out. */
__device__ __forceinline__ bool contends(const View& v, uint32_t token,
                                         uint32_t row, uint32_t n_experts) {
  const float upper =
      __hip_atomic_load(v.upper + (uint64_t)token * n_experts + row,
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const float threshold = __hip_atomic_load(
      v.threshold + token, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  return !(upper < threshold);
}

}  // namespace ds41_router_screen

/* Bounds n tokens' choices for a router launch that routes `picks` experts
 * each, behind `after` when `ticket` is set, and posts a step a token. */
int ds41_router_screen_bounds(const ds41_router_screen::View& view,
                              const float* x, const float* bias,
                              uint32_t n_experts, uint32_t picks, uint32_t n,
                              hipStream_t stream, ds41_v41_ticket* ticket,
                              const ds41_v41_ticket* after);

#endif  // DS41_ROUTER_SCREEN_HPP_
