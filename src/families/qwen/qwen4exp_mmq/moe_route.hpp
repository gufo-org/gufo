#pragma once
// Routing layouts shared by the routed vector kernels (mmvq) and the
// executor's batched router (RouterBatch): the gate/up expert groups of a
// 9-128-token batch and the down projection's expert-ordered slot runs. Device
// code only; no ggml types.
#include <hip/hip_runtime.h>

#include <cstdint>

constexpr int kMoeGroupTokens = 8;     // tokens per gate/up expert group
constexpr int kMoeDownRun = 8;         // ranks per down projection run
constexpr int kMoeDownMaxSlots = 1024; // slots one run grouping covers

// One expert's independent inputs, in groups of eight. The anchor also
// identifies an inactive slot that must be zeroed.
struct MoeBatchGroup {
  int expert;
  int anchor;
  int token[kMoeGroupTokens];
  uint32_t slots[kMoeGroupTokens];
};

// One anchor (token * experts_used + j) of the gate/up expert grouping over
// the complete request batch. Each distinct token appears once; its mask
// retains duplicate output slots. Experts shared by 2..8 tokens append a
// multi-token group, experts one token uses append a single-token group.
// storage[0] and storage[1] count them and start at zero. The append order
// affects scheduling only: no two groups write the same output element.
__device__ inline void moe_batch_split_anchor(const int32_t* ids,
                                              int32_t* storage, int tokens,
                                              int experts_used, int anchor) {
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* multi_groups = reinterpret_cast<MoeBatchGroup*>(storage + 2);
  auto* single_groups = multi_groups + tokens * experts_used;
  if (expert < 0) {
    auto& group = multi_groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % kMoeGroupTokens != 0)
    return;
  MoeBatchGroup g;
  g.expert = expert;
  g.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < kMoeGroupTokens; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      g.token[count] = t;
      g.slots[count++] = mask;
    }
  }
  if (count == 1) {
    auto& group = single_groups[atomicAdd(storage + 1, 1)];
    group.expert = expert;
    group.anchor = anchor;
    group.token[0] = g.token[0];
    group.slots[0] = g.slots[0];
    return;
  }
  for (int i = count; i < kMoeGroupTokens; ++i) {
    g.token[i] = 0;
    g.slots[i] = 0;
  }
  multi_groups[atomicAdd(storage, 1)] = g;
}

// Run `rank`'s length in expert-ordered ids: a run starts every kMoeDownRun
// ranks of one expert and covers up to kMoeDownRun of them; 0 elsewhere.
__device__ inline int moe_down_run_length(const int32_t* sorted, int rank,
                                          int slots) {
  const int32_t expert = sorted[rank];
  int first = rank;
  while (first > 0 && sorted[first - 1] == expert)
    --first;
  if ((rank - first) % kMoeDownRun != 0)
    return 0;
  int length = 1;
  while (length < kMoeDownRun && rank + length < slots &&
         sorted[rank + length] == expert)
    ++length;
  return length;
}

// The down projection's slot order and runs from the router's ids, by one
// block of any multiple of 32 threads: sorted_ids[rank] / slot_of_rank[rank]
// as quantize_q8_1_by_expert ranks the slots (expert, then slot), and runs
// as group_moe_down_runs writes them (count, then rank | length << 16 in rank
// order). lds holds 2 * slots ints.
__device__ inline void moe_down_runs_block(const int32_t* __restrict__ ids,
                                           int32_t* __restrict__ sorted_ids,
                                           int32_t* __restrict__ slot_of_rank,
                                           int32_t* __restrict__ runs,
                                           int slots, int32_t* lds) {
  int32_t* sorted = lds;
  int32_t* length = lds + slots;
  for (int i = threadIdx.x; i < slots; i += blockDim.x) {
    const int32_t expert = ids[i];
    int rank = 0;
    for (int j = 0; j < slots; ++j) {
      const int32_t other = ids[j];
      rank += other < expert || (other == expert && j < i);
    }
    sorted[rank] = expert;
    sorted_ids[rank] = expert;
    slot_of_rank[rank] = i;
  }
  __syncthreads();
  for (int r = threadIdx.x; r < slots; r += blockDim.x)
    length[r] = moe_down_run_length(sorted, r, slots);
  __syncthreads();
  for (int r = threadIdx.x; r < slots; r += blockDim.x) {
    if (length[r] == 0)
      continue;
    int index = 0;
    for (int q = 0; q < r; ++q)
      index += length[q] != 0;
    runs[1 + index] = r | (length[r] << 16);
  }
  if (threadIdx.x == 0) {
    int count = 0;
    for (int q = 0; q < slots; ++q)
      count += length[q] != 0;
    runs[0] = count;
  }
}
