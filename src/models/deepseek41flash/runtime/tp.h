#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_

#include <cstdint>
#include <memory>
#include <string>

#include "gufo/ext/experimental/tp_communicator.hpp"
#include "tp_plan.h"

/* An engine that runs as one rank of a TP2 pair (ds41_engine_options::tp):
 * it holds rank `rank`'s rows of every split weight (ds41_tp_split, `rows`) and
 * the decoder gathers each split output from both ranks. */
struct ds41_tp {
  std::shared_ptr<gufo::distributed::TpCommunicator> communicator;
  uint32_t rank = 0;
  /* The split of the experts' rows, chosen while loading. */
  ds41_tp_rows rows;
  /* The rank that holds the shared expert's whole down projection, or -1. It
   * computes all of the expert's gate and up, and in a pass of several tokens
   * the other rank reads more of the routed experts than it does: it then runs
   * that projection ahead of the exchange of the SwiGLU rows, which takes the
   * other rank's output rows along in place of the shared SwiGLU rows. */
  int shared_down_rank = -1;
  /* Rank 0's columns of each token's Engram rows (ds41_tp_engram_columns). */
  uint32_t engram_columns = 0;
  /* The same in a pass of a few tokens (ds41_tp_engram_decode_columns). */
  uint32_t engram_decode_columns = 0;
  /* The rank that holds the pair's DSpark drafter
   * (ds41_tp_place_drafter), -1 without one. The other rank's sessions
   * verify the blocks it drafts. */
  int drafter_rank = -1;
  /* The first failure of a gather this evaluation, for its caller. */
  std::string error;
};

/* Restarts a GPU that stops while the holder waits for it; nothing without a
 * pair. */
inline gufo::distributed::GpuWait ds41_gpu_wait(const ds41_tp* tp) {
  return gufo::distributed::GpuWait(tp ? tp->communicator.get() : nullptr);
}

/* Rank `rank`'s first attention head. */
inline uint32_t ds41_tp_head0(const ds41_tp* tp) {
  return tp ? tp->rank * ds41_tp_split::kHeads : 0;
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_
