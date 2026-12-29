// Adaptive DFlash2 verification width (host only).
//
// A cycle proposes up to seven tokens in one drafter pass (a fixed cost, about
// a tenth of a decode step), then verifies the anchor plus the first W of
// them in one target pass whose cost grows with W. The width maximises the
// expected emitted tokens per cost (ChooseDflash2Width), or the session's
// long-run rate (ChooseDflash2WidthAtRate; the model's choice,
// Dflash2PolicyTable::long_run_rate): the drafter's probability of its top
// candidate at each position, mapped through an acceptance calibration that
// keeps learning from the outcomes, gives the chance that a prefix survives
// (a sampled one's by the model's fit, if it has one: Dflash2SampledChances).
// The costs are the model's fixed table (ModelTraits::dflash2_policy), never
// request timings, so a seeded sampled request replays the same widths
// (MtpLengthController's rule). None of this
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
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior. Tenths below 0.9, then bins by how close to 1.
class Dflash2Calibration {
public:
  static constexpr std::size_t kBins = 14;
  /// The model's measured priors (Dflash2PolicyTable): greedy or sampled.
  /// Positions are binned by the drafter's probability of its best candidate
  /// (Dflash2::Request::top).
  Dflash2Calibration(const Dflash2PolicyTable& table, bool sampled)
      : Dflash2Calibration(sampled ? table.sampled_prior : table.greedy_prior) {
  }
  explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  /// The calibration of probabilities that are estimates of acceptance
  /// already (Dflash2SampledChances).
  [[nodiscard]] static const Dflash2Calibration& Given() {
    static const Dflash2Calibration given;
    return given;
  }
  [[nodiscard]] double Estimate(float p) const {
    if (given_)
      return p;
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
  Dflash2Calibration() : given_(true) {}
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
  bool given_ = false;
};

/// Each sampled draft's chance to be accepted if those before it are, by the
/// model's fit (Dflash2PolicyTable::sampled_fit): a logistic function of the
/// drafter's top probability and of how concentrated its proposal is after
/// the sampling controls. The target accepts by that proposal, which top-p may
/// leave with one candidate, sure or not. Nothing here depends on the draw.
inline void Dflash2SampledChances(const Dflash2::Request& rq,
                                  const std::array<double, 5>& fit,
                                  float* chance) {
  for (int j = 0; j < rq.n; ++j) {
    double sum = 0, squares = 0, largest = 0;
    for (const std::uint32_t m : rq.mass[j]) {
      const double c = m;
      sum += c;
      squares += c * c;
      largest = std::max(largest, c);
    }
    const double top = std::clamp<double>(rq.top[j], 1e-9, 1 - 1e-4);
    if (!(sum > 0) || top != top) {
      chance[j] = 0;
      continue;
    }
    const double x = fit[0] + fit[1] * std::log(top) +
                     fit[2] * std::log1p(-top) +
                     fit[3] * std::log(squares / (sum * sum)) +
                     fit[4] * std::log(largest / sum);
    chance[j] = static_cast<float>(1 / (1 + std::exp(-x)));
  }
}

/// An uninformed prior for a calibration of chain survival: each bin starts
/// at its own estimate.
[[nodiscard]] inline std::array<double, Dflash2Calibration::kBins>
Dflash2ChainPrior() {
  return {0.05, 0.15, 0.25,  0.35,  0.45,  0.55,  0.65,
          0.75, 0.85, 0.925, 0.965, 0.985, 0.994, 0.999};
}

/// Observed over estimated survival of recent chains, decaying quickly: a
/// correction for survival estimates whose accuracy depends on context.
class Dflash2ChainRatio {
public:
  [[nodiscard]] double Ratio() const {
    return std::min(observed_ / estimated_, 1.5);
  }
  void Observe(double estimate, bool survived) {
    observed_ = kDecay * observed_ + (survived ? 1.0 : 0.0);
    estimated_ = kDecay * estimated_ + estimate;
  }

private:
  static constexpr double kDecay = 0.8;
  double observed_{1.0}, estimated_{1.0};
};

/// Cycle costs in milliseconds: the model's table (Dflash2PolicyTable), a
/// verification pass over `rows` rows of `sessions` sessions and the
/// drafter's pass over the sessions' blocks. Context costs little (GDN layers
/// and sparse attention): at 30K tokens one session's pass takes about 1 ms
/// more at any width, four sessions' a few ms (Flash-Next's term, every
/// model's).
class Dflash2Costs {
public:
  static constexpr int kMaxRows = 64;
  explicit Dflash2Costs(const Dflash2PolicyTable& table) : t_(&table) {}
  /// Without `stepped` the table's step is spread over the rows, for a search
  /// that ends at the first row that does not pay.
  [[nodiscard]] double Verify(int rows, std::uint32_t context = 0,
                              int sessions = 1, bool stepped = true) const {
    sessions = std::clamp(sessions, 1, 8);
    rows = std::max(rows, sessions);
    double ms;
    if (sessions == 1 && rows <= 8) {
      ms = t_->one[rows];  // one session: measured per width
    } else {
      // sessions x one row, then the per-row slope of a batch
      const double slope = t_->slope[sessions <= 3 ? 0 : sessions == 4 ? 1 : 2];
      ms = t_->base[sessions] + slope * (rows - sessions) +
           t_->step * (stepped ? (rows - 1) / 8 - (sessions - 1) / 8
                               : (rows - sessions) / 8.0);
    }
    const double k = std::min<double>(context, 262144) / 4096.0;
    ms += k * (0.1 * sessions + 0.02 * (rows - sessions));
    return ms;
  }
  [[nodiscard]] double Draft(int sessions) const {
    return t_->draft + t_->draft_per_session * (std::max(sessions, 1) - 1);
  }
  /// Whether a session's width maximises its long-run rate.
  [[nodiscard]] bool long_run_rate() const { return t_->long_run_rate; }

private:
  const Dflash2PolicyTable* t_;
};

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// position's top-candidate probability: argmax over W of E[emitted] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W + 1). Without `lookahead` (sampled drafts) the first W
/// whose successor does not raise the rate ends the search, so draft W + 1
/// is kept or dropped by p[0..W] alone.
[[nodiscard]] inline int ChooseDflash2Width(const float* p, int n,
                                            const Dflash2Calibration& cal,
                                            const Dflash2Costs& costs,
                                            std::uint32_t context,
                                            double draft_ms, bool lookahead) {
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate = 1 / (draft_ms + costs.Verify(1, context));
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (draft_ms + costs.Verify(w + 1, context));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A running estimate of a session's long-run rate (emitted tokens per
/// modeled millisecond): an exponential average over its past cycles of their
/// emitted tokens over the cost table's price of the cycle. Never request
/// timings: a seeded sampled request replays the same widths.
class Dflash2Rate {
public:
  explicit Dflash2Rate(const Dflash2Costs& costs)
      : costs_(costs), rate_(2.0 / (costs.Draft(1) + costs.Verify(2))) {}
  [[nodiscard]] double rate() const { return rate_; }
  void Observe(std::uint32_t emitted, std::uint32_t verified,
               std::uint32_t context) {
    const double ms = costs_.Draft(1) +
                      costs_.Verify(1 + static_cast<int>(verified), context);
    rate_ += kAlpha * (static_cast<double>(emitted) / ms - rate_);
  }

private:
  static constexpr double kAlpha = 0.05;
  Dflash2Costs costs_;
  double rate_;
};

/// The number of drafts (0 .. n) to verify that maximises E[emitted] - rate x
/// cost, `rate` the session's long-run rate (Dflash2Rate): draft w pays when
/// the chance that it survives exceeds rate x its row's price. This
/// maximises the long-run rate (Dinkelbach's rule); ChooseDflash2Width's
/// per-cycle ratio verifies too much in weak cycles and too little in strong
/// ones. Without `lookahead` (sampled drafts) the first draft that does not
/// pay ends the search.
[[nodiscard]] inline int ChooseDflash2WidthAtRate(const float* p, int n,
                                                  const Dflash2Calibration& cal,
                                                  const Dflash2Costs& costs,
                                                  std::uint32_t context,
                                                  double rate, bool lookahead) {
  double survive = 1, gain = 0, best_gain = 0;
  int best = 0;
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    gain += survive -
            rate * (costs.Verify(w + 1, context) - costs.Verify(w, context));
    if (gain > best_gain) {
      best_gain = gain;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A session's width when it verifies alone (or as a sampled session of a
/// batch): the model's rule (Dflash2Costs::long_run_rate).
[[nodiscard]] inline int ChooseDflash2SessionWidth(
    const float* p, int n, const Dflash2Calibration& cal,
    const Dflash2Costs& costs, const Dflash2Rate& rate, std::uint32_t context,
    bool lookahead) {
  return costs.long_run_rate()
             ? ChooseDflash2WidthAtRate(p, n, cal, costs, context, rate.rate(),
                                        lookahead)
             : ChooseDflash2Width(p, n, cal, costs, context, costs.Draft(1),
                                  lookahead);
}

/// Widths of a batched cycle (several sessions in one verification pass):
/// rows go one at a time to the session whose next draft is the most likely
/// to survive, and the row count that maximises E[emitted] / (draft +
/// Verify(rows)) is kept. `fixed_rows` rows of `fixed_sessions` other
/// sessions share the pass (each counted as one emitted token). Without
/// `lookahead` (a sampled session takes part) the first row that does not
/// raise the rate ends the search, as in ChooseDflash2Width.
/// `copies[i]` (default 1) sessions share session i's history and drafts
/// (identical requests arriving together): each of its drafts takes that many
/// rows, so the copies keep one width and stay in lockstep.
inline void ChooseDflash2BatchWidths(
    int sessions, const float* const* p, const int* n,
    const Dflash2Calibration* const* cal, const Dflash2Costs& costs,
    std::uint32_t context, double draft_ms, bool lookahead, int* w,
    int fixed_rows = 0, int fixed_sessions = 0, const int* copies = nullptr) {
  const auto copy = [&](int i) { return copies ? copies[i] : 1; };
  int all = fixed_sessions;
  for (int i = 0; i < sessions; ++i)
    all += copy(i);
  std::array<double, 8> survive{};
  std::array<int, 8> at{};
  std::array<int, Dflash2Costs::kMaxRows + 1> order{};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = all - fixed_sessions + fixed_rows;
  double expect = rows;
  double best_rate =
      expect / (draft_ms + costs.Verify(rows, context, all, lookahead));
  int steps = 0, best_steps = 0;
  for (;;) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i] || rows + copy(i) > Dflash2Costs::kMaxRows)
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
    order[steps++] = pick;
    rows += copy(pick);
    expect += gain * copy(pick);
    const double rate =
        expect / (draft_ms + costs.Verify(rows, context, all, lookahead));
    if (rate > best_rate) {
      best_rate = rate;
      best_steps = steps;
    } else if (!lookahead) {
      break;
    }
  }
  for (int s = 0; s < best_steps; ++s)
    ++w[order[s]];
}

/// Groups `items` into classes of duplicates (`same(a, b)`), in order of
/// first appearance: slot[i] is item i's class, leader[k] the first member of
/// class k and copies[k] its size. Returns the number of classes.
template<typename Same>
int GroupDflash2Copies(int items, Same&& same, int* leader, int* slot,
                       int* copies) {
  int classes = 0;
  for (int i = 0; i < items; ++i) {
    int k = 0;
    while (k < classes && !same(leader[k], i))
      ++k;
    slot[i] = k;
    if (k < classes) {
      ++copies[k];
      continue;
    }
    leader[classes] = i;
    copies[classes++] = 1;
  }
  return classes;
}

/// Whether two proposals drafted the same block after the same anchor.
[[nodiscard]] inline bool SameDflash2Drafts(const Dflash2::Request& x,
                                            const Dflash2::Request& y) {
  return x.anchor == y.anchor && x.n == y.n &&
         std::equal(x.tokens.begin(), x.tokens.begin() + x.n,
                    y.tokens.begin()) &&
         std::equal(x.top.begin(), x.top.begin() + x.n, y.top.begin());
}

/// Fits a DFlash2 block to a grammar (tool calls, JSON): the target only
/// emits tokens the grammar admits, so a refused draft is a certain
/// rejection. `grammar` (Allows(token), Accept(token)) is in its state after
/// the anchor. Each position's proposal becomes the drafter's candidates the
/// grammar admits, renormalized; the block ends before a position that admits
/// none.
///
/// Greedy: a refused draft becomes the most likely admitted candidate, and
/// each draft's confidence is its share of the admitted mass (what the width
/// policy prices). The later drafts keep their picks; the target verifies
/// every one.
/// Sampled: a draft the grammar admits stays (its proposal is the admitted
/// mass, renormalized). A refused draft is redrawn from that proposal with an
/// independent uniform, and the block ends after it: the drafter chose the
/// later positions after the refused candidate. The draft then follows the
/// renormalized proposal exactly, and the block ends with probability equal
/// to the refused mass, whichever draft is drawn: widths stay a stopping
/// rule. A draft's top probability, which the width uses, is the
/// renormalized proposal's, known before the draw.
template<typename Grammar>
void FitDflash2Block(Dflash2::Request& rq, Grammar& grammar) {
  constexpr std::uint32_t kUnits = 1U << 24;
  for (int j = 0; j < rq.n; ++j) {
    const auto& ids = rq.ids[j];
    auto& mass = rq.mass[j];
    std::array<bool, Dflash2::kTopK> admitted{};
    std::uint64_t kept = 0;
    bool refused = false;
    int drawn = -1;
    // Most likely candidates first. Greedy only prices its drafts: once its
    // draft is admitted and the checked candidates hold 63/64 of the mass,
    // the rest count as admitted, unchecked and never drafted (a lazy grammar
    // that admits everything costs one check). A refused draft checks them
    // all: its replacement must be one the grammar admits.
    std::array<int, Dflash2::kTopK> order{};
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      order[c] = c;
      if (ids[c] == rq.tokens[j] && drawn < 0)
        drawn = c;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return mass[a] > mass[b]; });
    std::uint64_t checked = 0;
    bool drawn_checked = false;
    for (const int c : order) {
      if (mass[c] == 0)
        break;
      if (!rq.sampled && drawn_checked && checked >= kUnits - kUnits / 64) {
        admitted[c] = true;
      } else {
        admitted[c] = grammar.Allows(ids[c]);
        checked += mass[c];
        drawn_checked = drawn_checked || (c == drawn && admitted[c]);
      }
      if (admitted[c])
        kept += mass[c];
      else
        refused = true;
    }
    const bool drawn_admitted =
        drawn >= 0 ? admitted[drawn] ||
                         (mass[drawn] == 0 && grammar.Allows(rq.tokens[j]))
                   : grammar.Allows(rq.tokens[j]);
    if (!refused && drawn_admitted) {
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    if (kept == 0) {
      rq.n = j;
      return;
    }
    // the admitted mass as a proposal: the kernel's rule (floored shares,
    // the remainder to the best candidate)
    std::array<std::uint32_t, Dflash2::kTopK> share{};
    std::uint32_t total = 0;
    int best = -1;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      if (!admitted[c])
        continue;
      share[c] =
          static_cast<std::uint32_t>(std::uint64_t{mass[c]} * kUnits / kept);
      total += share[c];
      if (best < 0 || mass[c] > mass[best])
        best = c;
    }
    share[best] += kUnits - total;
    const float top =
        static_cast<float>(*std::max_element(share.begin(), share.end())) /
        static_cast<float>(kUnits);
    if (!rq.sampled) {
      const int pick = drawn_admitted && drawn >= 0 ? drawn : best;
      if (!drawn_admitted)
        rq.tokens[j] = ids[pick];
      rq.confidence[j] = rq.top[j] =
          static_cast<float>(share[pick]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    mass = share;
    rq.top[j] = top;
    if (drawn_admitted && drawn >= 0) {
      rq.confidence[j] =
          static_cast<float>(share[drawn]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    const std::uint32_t draw = std::min(
        static_cast<std::uint32_t>(rq.redraw[j] * static_cast<float>(kUnits)),
        kUnits - 1);
    std::uint32_t run = 0;
    int pick = best;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      run += share[c];
      if (draw < run) {
        pick = c;
        break;
      }
    }
    rq.tokens[j] = ids[pick];
    rq.confidence[j] =
        static_cast<float>(share[pick]) / static_cast<float>(kUnits);
    rq.n = j + 1;
    return;
  }
}

}  // namespace gufo::models::qwen4exp
