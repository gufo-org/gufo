#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_

#include <cstdint>
#include <string>

/* Where a TP2 pair runs the DSpark drafter. Both ranks hold half of every
 * target weight; the drafter is whole on one rank. Each rank measures its
 * headroom (free memory once its own share of the target, its sessions and
 * its scratch are planned) and the ranks exchange them, so both make the
 * same choice from the same two numbers. */
struct ds41_tp_drafter_placement {
  /* The rank that holds and runs the drafter; meaningless unless `fits`. */
  uint32_t rank = 0;
  /* The chosen rank's headroom holds the drafter. When neither does, the
   * pair decodes without it. */
  bool fits = false;
};

/* The rank with more headroom takes the drafter, rank 0 on a tie, provided
 * its headroom holds `drafter_bytes`. */
inline ds41_tp_drafter_placement ds41_tp_place_drafter(uint64_t headroom0,
                                                       uint64_t headroom1,
                                                       uint64_t drafter_bytes) {
  ds41_tp_drafter_placement placement;
  placement.rank = headroom1 > headroom0 ? 1 : 0;
  placement.fits =
      (placement.rank == 0 ? headroom0 : headroom1) >= drafter_bytes;
  return placement;
}

/* The placement as a log event's fields, for both ranks to log the same. */
inline std::string ds41_tp_drafter_event(const ds41_tp_drafter_placement& p,
                                         uint64_t headroom0, uint64_t headroom1,
                                         uint64_t drafter_bytes) {
  return "event=tp_drafter_placement drafter_rank=" +
         (p.fits ? std::to_string(p.rank) : std::string("none")) +
         " headroom_rank0=" + std::to_string(headroom0) +
         " headroom_rank1=" + std::to_string(headroom1) +
         " drafter_bytes=" + std::to_string(drafter_bytes);
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
