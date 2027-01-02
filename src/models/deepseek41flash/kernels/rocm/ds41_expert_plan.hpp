#ifndef DS41_EXPERT_PLAN_HPP_
#define DS41_EXPERT_PLAN_HPP_

/* The groups that the grouped expert kernels take their slots from. */

#include <hip/hip_runtime.h>

#include <cstdint>

#include "ds41_v41.h"

constexpr int kPlanCols = DS41_V41_EXPERT_PLAN_COLS;
constexpr int kPlanGroup = 2 + kPlanCols;
constexpr int kPlanSlots = DS41_V41_EXPERT_PLAN_SLOTS;
/* An expert id the ungrouped kernel skips: a grouped launch computes the slot.
 */
constexpr int32_t kSkipSlot = INT32_MIN;

/* Groups the slots of `ids` by expert, a slot a thread of a workgroup with at
 * least kPlanSlots. plan[0] is the group count; group g, at plan + 1 + g *
 * kPlanGroup, holds the expert id, the slot count and the slots in ascending
 * order. The `slots` ints after the groups repeat each slot's expert id when no
 * other slot shares it (or it is dropped) and hold kSkipSlot otherwise; the
 * `slots` ints after those are ds41_v41_plan_experts. */
__device__ __forceinline__ void ds41_plan_experts(const int32_t* ids,
                                                  uint32_t slots,
                                                  int32_t* plan) {
  constexpr uint32_t kFours = (kPlanSlots + 3) / 4;
  __shared__ int4 slot_ids[kFours];
  __shared__ int4 leads[kFours];  // whether a slot is its group's first
  const uint32_t s = threadIdx.x, fours = (slots + 3) / 4;
  const bool in = s < 4 * kFours;
  auto* const own_id = reinterpret_cast<int32_t*>(slot_ids) + s;
  if (in)
    *own_id = s < slots ? __hip_atomic_load(ids + s, __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_AGENT)
                        : INT32_MIN + 1;  // no slot's id
  __syncthreads();
  const int32_t id = in ? *own_id : 0;
  int32_t col = 0, count = 0, first = (int32_t)s;
  if (in) {
#pragma nounroll
    for (uint32_t o = 0; o < fours; o++) {
      const int4 v = slot_ids[o];
      const int32_t four[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; i++) {
        const uint32_t at = 4 * o + i;
        const bool same = four[i] == id;
        count += same;
        col += same && at < s;
        if (same && (int32_t)at < first)
          first = (int32_t)at;
      }
    }
    reinterpret_cast<int32_t*>(leads)[s] = s < slots && first == (int32_t)s;
  }
  __syncthreads();
  if (s >= slots)
    return;
  /* Groups are numbered by their first slot. */
  int32_t group = 0, groups = 0;
#pragma nounroll
  for (uint32_t o = 0; o < fours; o++) {
    const int4 v = leads[o];
    const int32_t four[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (uint32_t i = 0; i < 4; i++) {
      groups += four[i];
      group += (int32_t)(4 * o + i) < first ? four[i] : 0;
    }
  }
  int32_t* const g = plan + 1 + group * kPlanGroup;
  int32_t* const experts = plan + 1 + slots * (kPlanGroup + 1);
  if (first == (int32_t)s) {
    g[0] = id;
    g[1] = count;
    experts[group] = id;
  }
  if (col < kPlanCols)
    g[2 + col] = (int32_t)s;
  plan[1 + slots * kPlanGroup + s] = count == 1 || id < 0 ? id : kSkipSlot;
  if ((int32_t)s >= groups)
    experts[s] = -1;
  if (s == slots - 1)
    plan[0] = groups;
}

#endif  // DS41_EXPERT_PLAN_HPP_
