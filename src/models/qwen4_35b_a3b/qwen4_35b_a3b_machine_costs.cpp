// Qwen4-35B-A3B's machine-specific defaults: what its passes cost on the
// machine they were measured on. They are the default of the machine costs
// file (src/families/qwen/qwen4exp_engine/dflash2_cost_file.hpp); a server
// reads its costs from that file. Nothing else belongs here.
#include "src/models/qwen4_35b_a3b/traits.hpp"

namespace gufo::models::qwen4_35b_a3b {

// RadixArk's DFlash2 drafter (Q4_K_M), gfx1151, UD-Q4_K_XL target. Costs
// measured 2026-12-05 with HTTP decode at short context: 6 prompts x 256
// tokens at fixed widths 0..7, each twice (0..7, then 7..0), the client's
// decode window over the verification steps: 19.32, 22.26, 25.17, 27.90,
// 30.54, 32.99, 35.91 and 39.79 ms for 1..8 rows, against 17.52 ms per AR
// token: the drafter's pass takes 1.80 ms and each further row about 2.9 ms.
// Several sessions' passes were not measured on Qwen4: Flash-Next's, scaled
// by the one-row ratio (the drafter's by the drafter's).
const qwen4exp::Dflash2CostTable& Dflash2DefaultCosts() noexcept {
  static constexpr double kFromFlashNext = 17.52 / 31.6;
  static constexpr qwen4exp::Dflash2CostTable kCosts{
      .one = {0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99},
      .base = {0.0, 31.6 * kFromFlashNext, 46.8 * kFromFlashNext,
               53.4 * kFromFlashNext, 65.0 * kFromFlashNext,
               76.7 * kFromFlashNext, 85.6 * kFromFlashNext,
               94.5 * kFromFlashNext, 95.5 * kFromFlashNext},
      .slope = {4.8 * kFromFlashNext, 4.5 * kFromFlashNext,
                4.15 * kFromFlashNext},
      .draft = 1.80,
      .draft_per_session = 0.49,
  };
  return kCosts;
}

}  // namespace gufo::models::qwen4_35b_a3b
