// Qwen3.8-Flash-Next's machine-specific defaults: what its passes cost on the
// machine they were measured on. They are the default of the machine costs
// file (src/families/qwen/qwen4exp_engine/dflash2_cost_file.hpp); a server
// reads its costs from that file. Nothing else belongs here.
#include "src/models/qwen38_flash_next/traits.hpp"

namespace gufo::models::qwen38_flash_next {

// incoai's DFlash2 drafter, gfx1151, Q4 target. Costs measured with HTTP
// decode at short context (2026-12-01): a verification pass over `rows` rows
// of `sessions` sessions, and the drafter's pass over the sessions' blocks. A
// session's one-row step is an ordinary decode; each further row adds the
// experts it routes to (fewer new ones as the union fills).
const qwen4exp::Dflash2CostTable& Dflash2DefaultCosts() noexcept {
  static constexpr qwen4exp::Dflash2CostTable kCosts{
      .one = {0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0},
      .base = {0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5},
      .slope = {4.8, 4.5, 4.15},
      .draft = 2.2,
      .draft_per_session = 0.6,
  };
  return kCosts;
}

}  // namespace gufo::models::qwen38_flash_next
