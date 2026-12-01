// Adaptive DFlash2 verification width for Qwen3.8 Flash-Next (host only).
//
// A cycle proposes up to seven tokens in one drafter pass (a fixed cost, about
// a tenth of a decode step), then verifies the anchor plus the first W of
// them in one target pass whose cost grows with W. The width maximises the
// expected emitted tokens per cost: the drafter's probability of its top
// candidate at each position, mapped through an acceptance calibration that
// keeps learning from the outcomes, gives the chance that a prefix survives.
// The costs are a fixed table, never request timings, so a seeded sampled
// request replays the same widths (MtpLengthController's rule). None of this
// changes a greedy token: verification is exact. A sampled width must also
// leave the distribution exact: whether a draft is verified may depend only
// on what was known before it was drawn (the earlier drafts and its
// position's distribution). Choosing by the drawn token's own probability,
// or looking past a draft at later positions (whose distributions follow
// from it), favours the drafter's likely tokens (exact enumeration: up to 5%
// total variation on a three-token toy), so sampled widths stop at the first
// width that does not pay.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen38_flash_next {

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior. Tenths below 0.9, then bins by how close to 1.
class Dflash2Calibration {
public:
  static constexpr std::size_t kBins = 14;
  /// Priors measured on this drafter with every draft verified (8 chat
  /// prompts x 400 tokens and 4 three-turn conversations, greedy; the same
  /// prompts at the default sampling, seeds 100..400 and block verification,
  /// 3,363 cycles, smoothed to rise with the bin). Sampled positions are
  /// binned by their top candidate's probability; at the default top-p most
  /// of them are a single candidate (the last bin, 96% kept).
  explicit Dflash2Calibration(bool sampled = false)
      : Dflash2Calibration(
            sampled ? std::array<double, kBins>{0.26, 0.26, 0.38, 0.43, 0.47,
                                                0.49, 0.55, 0.60, 0.64, 0.68,
                                                0.69, 0.70, 0.80, 0.96}
                    : std::array<double, kBins>{0.10, 0.34, 0.19, 0.30, 0.39,
                                                0.50, 0.54, 0.62, 0.71, 0.85,
                                                0.89, 0.93, 0.96, 0.99}) {}
  explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p != p)  // NaN: the lowest bin
      p = 0.f;
    if (p < 0.9f)
      return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

/// Cycle costs in milliseconds (gfx1151, Q4 target), measured with HTTP
/// decode at short context (2026-12-01): a verification pass over `rows`
/// rows of `sessions` sessions, and the drafter's pass over the sessions'
/// blocks. A session's one-row step is an ordinary decode; each further row
/// adds the experts it routes to (fewer new ones as the union fills). Context
/// costs little (GDN layers and sparse attention): at 30K tokens one session's
/// pass takes about 1 ms more at any width, four sessions' a few ms. Fixed,
/// never request timings: a seeded sampled request replays the same widths.
struct Dflash2Costs {
  static constexpr int kMaxRows = 64;
  [[nodiscard]] static double Verify(int rows, std::uint32_t context = 0,
                                     int sessions = 1) {
    // one session: measured per width (1..8 rows)
    static constexpr std::array<double, 9> kOne{0.0,  31.6, 37.0, 41.7, 45.9,
                                                50.0, 53.5, 58.3, 63.0};
    // sessions x one row, then the per-row slope of a batch
    static constexpr std::array<double, 9> kBase{0.0,  31.6, 46.8, 53.4, 65.0,
                                                 76.7, 85.6, 94.5, 95.5};
    sessions = std::clamp(sessions, 1, 8);
    rows = std::max(rows, sessions);
    double ms;
    if (sessions == 1 && rows <= 8) {
      ms = kOne[rows];
    } else {
      const double slope = sessions <= 3 ? 4.8 : sessions == 4 ? 4.5 : 4.15;
      ms = kBase[sessions] + slope * (rows - sessions);
    }
    const double k = std::min<double>(context, 262144) / 4096.0;
    ms += k * (0.1 * sessions + 0.02 * (rows - sessions));
    return ms;
  }
  [[nodiscard]] static double Draft(int sessions) {
    return 2.2 + 0.6 * (std::max(sessions, 1) - 1);
  }
};

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// position's top-candidate probability: argmax over W of E[emitted] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W + 1). Without `lookahead` (sampled drafts) the first W
/// whose successor does not raise the rate ends the search, so draft W + 1
/// is kept or dropped by p[0..W] alone.
[[nodiscard]] inline int ChooseDflash2Width(const float* p, int n,
                                            const Dflash2Calibration& cal,
                                            std::uint32_t context,
                                            double draft_ms, bool lookahead) {
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate = 1 / (draft_ms + Dflash2Costs::Verify(1, context));
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate =
        expect / (draft_ms + Dflash2Costs::Verify(w + 1, context));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// Widths of a batched cycle (several sessions in one verification pass):
/// rows go one at a time to the session whose next draft is the most likely
/// to survive, and the row count that maximises E[emitted] / (draft +
/// Verify(rows)) is kept. `fixed_rows` rows of `fixed_sessions` other
/// sessions share the pass (each counted as one emitted token). Without
/// `lookahead` (a sampled session takes part) the first row that does not
/// raise the rate ends the search, as in ChooseDflash2Width.
inline void ChooseDflash2BatchWidths(int sessions, const float* const* p,
                                     const int* n,
                                     const Dflash2Calibration* const* cal,
                                     std::uint32_t context, double draft_ms,
                                     bool lookahead, int* w, int fixed_rows = 0,
                                     int fixed_sessions = 0) {
  const int all = sessions + fixed_sessions;
  std::array<double, 8> survive{};
  std::array<int, 8> at{};
  std::array<int, Dflash2Costs::kMaxRows + 1> order{};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = sessions + fixed_rows;
  double expect = sessions + fixed_rows;
  double best_rate =
      expect / (draft_ms + Dflash2Costs::Verify(rows, context, all));
  int best_rows = rows;
  while (rows < Dflash2Costs::kMaxRows) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i])
        continue;
      const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
      if (pick < 0 || g > gain) {
        pick = i;
        gain = g;
      }
    }
    if (pick < 0)
      break;
    survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
    ++at[pick];
    order[rows] = pick;
    ++rows;
    expect += gain;
    const double rate =
        expect / (draft_ms + Dflash2Costs::Verify(rows, context, all));
    if (rate > best_rate) {
      best_rate = rate;
      best_rows = rows;
    } else if (!lookahead) {
      break;
    }
  }
  for (int r = sessions + fixed_rows; r < best_rows; ++r)
    ++w[order[r]];
}

}  // namespace gufo::models::qwen38_flash_next
