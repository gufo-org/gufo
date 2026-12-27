// The rows of a prompt's passes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::models::nemochonk {

/// Rows of a narrow pass: the most of a shared one (another request could join
/// or decodes) with resident experts, and of any with streamed ones.
inline constexpr int kNarrowPassRows = 4096;
/// Rows of a pass that ends its prompt when no request can join, with resident
/// experts: a prompt a little over a narrow pass runs in one pass, not in one
/// and a short, slow rest (4,600 tokens of real text 2,790 -> 2,988 tok/s,
/// 5,632 2,758 -> 2,889). A shared pass stays narrow: an arrival waits for all
/// of it.
inline constexpr int kLastPassRows = 5632;
/// Prompts up to this many tokens run in resident scratch: mapping the wide
/// one takes about 0.11 s, and wide passes are about 2% faster (even at
/// 12,288 tokens).
inline constexpr int kWideMinRows = 3 * kNarrowPassRows;

/// Rows of the next pass of a prompt with `remaining` tokens left, at most
/// `limit`: a wide pass only for more than kWideMinRows. A limit within the
/// resident scratch, such as a shared pass's, is taken whole. `resident`: rows
/// of the resident scratch; `widest`: of any pass.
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
  if (remaining <= resident || limit <= resident || widest <= resident) {
    rows = std::min({remaining, limit, resident});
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

/// Widths of the wide scratch sets while the experts stream. A pass reads
/// nearly every uncached expert whatever its width, so a prompt runs in as few
/// passes as the memory its rows take from the expert cache is worth.
inline constexpr int kStreamedWideRows[] = {6144, 8192, 12288, 16384, 32768};

struct StreamedWidth {
  std::size_t rows;     // of its scratch
  std::uint64_t evict;  // expert cache bytes it needs given back
};

/// The share of the experts that `rows` tokens of a prompt route to, from 578
/// (0.46 of the uncached bytes a 4,096-row pass read) and 4,096 rows.
[[nodiscard]] inline double StreamedCoverage(std::size_t rows) {
  return 1.0 - std::exp(-static_cast<double>(rows) / 950.0);
}

/// Index into `widths` (ascending) of the scratch that reads the fewest expert
/// bytes over the `remaining` tokens in passes of at most `limit`, or -1 for
/// passes of `narrow` rows. An evicted expert is read by each pass and once
/// more later. Widths below `cover`, and those evicting more than `cached`,
/// are left out.
[[nodiscard]] inline int PlanStreamedWidth(
    std::size_t remaining, std::size_t limit, std::size_t cover,
    std::size_t narrow, std::span<const StreamedWidth> widths,
    std::uint64_t cached, std::uint64_t total) {
  const auto uncached = static_cast<double>(total - std::min(total, cached));
  const auto bytes = [&](std::size_t rows, double evicted) {
    const std::size_t width = std::min(rows, limit);
    double sum = evicted;
    for (std::size_t left = remaining; left > 0;) {
      const std::size_t n = std::min(left, width);
      sum += StreamedCoverage(n) * (uncached + evicted);
      left -= n;
    }
    return sum;
  };
  int best = -1;
  double least = cover > narrow ? HUGE_VAL : bytes(narrow, 0.0);
  for (std::size_t i = 0; i < widths.size(); ++i) {
    if (widths[i].rows < cover || widths[i].evict > cached)
      continue;
    const double b =
        bytes(widths[i].rows, static_cast<double>(widths[i].evict));
    if (b < least) {
      least = b;
      best = static_cast<int>(i);
    }
    if (widths[i].rows >= std::min(remaining, limit))
      break;  // wider ones only cost more
  }
  return best;
}

}  // namespace gufo::models::nemochonk
