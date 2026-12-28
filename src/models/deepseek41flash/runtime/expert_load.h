#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_EXPERT_LOAD_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_EXPERT_LOAD_H_

#include <cstdint>
#include <functional>
#include <vector>

#include "tp_load.h"

struct ds41_model;
namespace gufo::distributed {
class TpCommunicator;
}

/* The rows that this process holds of every expert of one tensor. */
struct ds41_expert_matrix {
  ds41_load_rows rows;
  /* The values of an MXFP4 row, to pack the rows as DS41_V41_MXFP4_ROWS; 0
   * keeps them as in the file. Neighbours of one group are packed together
   * or not at all. */
  uint32_t k = 0;
  uint32_t group = 0;
  /* Out: false for a matrix that was to be packed and has a row that the type
   * does not hold. It is not loaded, and neither is its group. */
  bool loaded = false;
};

/* Loads the matrices into device memory, as the model ranges at their offsets.
 * With `peer`, whose rank must call this too, the ranks share the reading
 * (tp_load.h). Calls `allocated` once all their memory is, before the reads.
 * False on failure, which is reported. */
bool ds41_load_experts(const ds41_model* m,
                       std::vector<ds41_expert_matrix>* matrices,
                       gufo::distributed::TpCommunicator* peer,
                       const std::function<void()>& allocated);

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_EXPERT_LOAD_H_
