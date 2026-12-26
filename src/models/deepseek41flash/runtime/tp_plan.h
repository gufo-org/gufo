#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_

#include <cstdint>
#include <string>

/* The rows of each split weight that TP2 rank 0 computes; rank 1 computes
 * the rest. Every split is a contiguous row range of its tensor, so each
 * rank's output columns are those the whole tensor would give, and the
 * pair gathers them (never sums partials). A split keeps a kernel's choice
 * of path: halves stay multiples of 256 rows where the batched FP16 matrix
 * cores need it, hence the uneven shared expert and vocabulary. Every other
 * weight is whole on both ranks. */
struct ds41_tp_split {
  /* Attention heads per rank (q_b rows of 512 per head, and their sinks). */
  static constexpr uint32_t kHeads = 32;
  /* attn_output_a: the LoRA groups of rank 0's heads, 4 of 8 x 1024 rows. */
  static constexpr uint64_t kOutputARows = 4096;
  /* attn_output_b and both down projections: model-dim output rows. */
  static constexpr uint64_t kDimRows = 2560;
  /* Routed experts' gate and up: intermediate rows of each expert. */
  static constexpr uint64_t kRoutedRows = 1152;
  /* The shared expert's gate and up (2304 rows): 1152 + 1152, so both ranks'
   * decode GEMVs take the same time (the dense FP16 kernel runs a 128-row
   * last block for them in prefill). */
  static constexpr uint64_t kSharedRows = 1152;
  /* The output head: 129280 = 64768 + 64512 vocabulary rows, 256-aligned. */
  static constexpr uint64_t kVocabRows = 64768;
};

/* Rank `rank`'s first row and row count of a split with `rank0` rows of
 * `rows`. */
inline uint64_t ds41_tp_first(uint64_t rank0, uint32_t rank) {
  return rank == 0 ? 0 : rank0;
}
inline uint64_t ds41_tp_count(uint64_t rank0, uint64_t rows, uint32_t rank) {
  return rank == 0 ? rank0 : rows - rank0;
}

/* The free memory a rank offers the drafter, exchanged as these bytes. */
struct ds41_tp_rank_room {
  /* Beside its whole share of the target, its sessions and its scratch:
   * negative by what that share lacks, on a rank that must stream experts. */
  int64_t headroom = 0;
  /* Beside the same without the routed experts, which the drafter may push
   * out to the SSD: 0 on a rank told to keep them resident. */
  int64_t streamed = 0;
};

/* Where a TP2 pair runs the DSpark drafter. Both ranks hold half of every
 * target weight; the drafter is whole on one rank. The ranks exchange their
 * room, so both make the same choice from the same numbers. */
struct ds41_tp_drafter_placement {
  /* The rank that holds and runs the drafter; meaningless unless `fits`. */
  uint32_t rank = 0;
  /* The chosen rank holds the drafter, streaming experts to make room if it
   * may. When neither can, the pair does not start. */
  bool fits = false;
};

/* The rank with more headroom takes the drafter, rank 0 on a tie: the pair
 * waits for the rank that reads more experts, so the drafter goes where the
 * fewest are left out. The other rank takes it when that one cannot hold
 * `drafter_bytes`. */
inline ds41_tp_drafter_placement ds41_tp_place_drafter(
    const ds41_tp_rank_room& room0, const ds41_tp_rank_room& room1,
    uint64_t drafter_bytes) {
  const auto holds = [&](const ds41_tp_rank_room& room) {
    const int64_t most =
        room.headroom > room.streamed ? room.headroom : room.streamed;
    return most >= 0 && (uint64_t)most >= drafter_bytes;
  };
  ds41_tp_drafter_placement placement;
  placement.rank = room1.headroom > room0.headroom ? 1 : 0;
  placement.fits = holds(placement.rank == 0 ? room0 : room1);
  if (!placement.fits && holds(placement.rank == 0 ? room1 : room0)) {
    placement.rank = 1 - placement.rank;
    placement.fits = true;
  }
  return placement;
}

/* The placement as a log event's fields, for both ranks to log the same. */
inline std::string ds41_tp_drafter_event(const ds41_tp_drafter_placement& p,
                                         const ds41_tp_rank_room& room0,
                                         const ds41_tp_rank_room& room1,
                                         uint64_t drafter_bytes) {
  return "event=tp_drafter_placement drafter_rank=" +
         (p.fits ? std::to_string(p.rank) : std::string("none")) +
         " headroom_rank0=" + std::to_string(room0.headroom) +
         " headroom_rank1=" + std::to_string(room1.headroom) +
         " drafter_bytes=" + std::to_string(drafter_bytes);
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
