// The rows of a prompt's passes.
#pragma once

#include <algorithm>
#include <cstddef>

namespace gufo::models::nemochonk {

/// Rows of a narrow pass: of a shared one with resident experts, and the most
/// of any with streamed ones.
inline constexpr int kNarrowPassRows = 4096;
/// Rows of a pass that ends its prompt, with resident experts: a prompt a
/// little over a narrow pass runs in one pass, not in one and a short, slow
/// rest (4,600 tokens of real text 2,790 -> 2,988 tok/s, 5,632 2,758 ->
/// 2,889).
inline constexpr int kLastPassRows = 5632;
/// Prompts up to this many tokens run in resident scratch: mapping the wide
/// one takes about 0.11 s, and wide passes are about 2% faster (even at
/// 12,288 tokens).
inline constexpr int kWideMinRows = 3 * kNarrowPassRows;

/// Rows of the next pass of a prompt with `remaining` tokens left, at most
/// `limit`: a wide pass only for more than kWideMinRows, more than
/// kNarrowPassRows of a shared pass (limit <= resident) only to end the
/// prompt. `resident`: rows of the resident scratch; `widest`: of any pass.
///
/// The pass has at least `cover` rows (<= remaining and limit). Serving plans
/// a step's in-pass captures on the whole prompt, then may end the step at a
/// later boundary; that shorter rest alone could take a narrower pass than the
/// one its captures were accepted for.
[[nodiscard]] constexpr std::size_t PlanPassRows(std::size_t remaining,
                                                 std::size_t limit,
                                                 std::size_t cover,
                                                 std::size_t resident,
                                                 std::size_t widest) {
  std::size_t rows = 0;
  if (remaining <= resident || limit < kNarrowPassRows || widest <= resident) {
    rows = std::min({remaining, limit, resident});
  } else if (limit <= resident) {
    rows = kNarrowPassRows;
  } else if (remaining > kWideMinRows) {
    rows = std::min({remaining, limit, widest});
  } else {  // equal passes of whole token tiles
    const std::size_t passes = (remaining + resident - 1) / resident;
    rows = (remaining + passes * 128 - 1) / (passes * 128) * 128;
  }
  if (rows < cover)
    rows = std::min({remaining, limit, cover <= resident ? resident : widest});
  return rows;
}

}  // namespace gufo::models::nemochonk
