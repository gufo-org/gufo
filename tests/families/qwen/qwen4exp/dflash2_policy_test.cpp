// The DFlash2 width policy (dflash2_policy.hpp): calibration, cost tables,
// the long-run rate, and single and batched width choices.
#include "src/families/qwen/qwen4exp_engine/dflash2_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace qfn = gufo::models::qwen4exp;

namespace {
int g_fail = 0;
#define REQUIRE(c)                                                      \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                         \
    }                                                                   \
  } while (0)
}  // namespace

namespace {
// A grammar that admits, at each step (tokens accepted after the anchor), the
// listed tokens (an empty list admits every token).
struct StepGrammar {
  std::vector<std::vector<std::int32_t>> admits;
  std::size_t step = 0;
  mutable int checks = 0;
  [[nodiscard]] bool Allows(std::int32_t token) const {
    ++checks;
    if (step >= admits.size() || admits[step].empty())
      return true;
    for (const auto t : admits[step])
      if (t == token)
        return true;
    return false;
  }
  // a grammar refuses to accept a token it does not admit
  mutable bool violated = false;
  void Accept(std::int32_t token) {
    const int before = checks;
    violated = violated || !Allows(token);
    checks = before;
    ++step;
  }
};

// A block of n drafts: candidate c of position j is token 100 * j + c, with
// mass falling with c (sampled: summing to 2^24, the draft drawn by u).
qfn::Dflash2::Request Block(int n, bool sampled, float u = 0.5f) {
  constexpr std::uint32_t kUnits = 1U << 24;
  qfn::Dflash2::Request rq;
  rq.n = n;
  rq.sampled = sampled;
  rq.constrained = true;
  for (int j = 0; j < n; ++j) {
    std::uint32_t total = 0;
    for (int c = 0; c < qfn::Dflash2::kTopK; ++c) {
      rq.ids[j][c] = 100 * j + c;
      rq.mass[j][c] = c < 4 ? kUnits / (2U << c) : 0;
      total += rq.mass[j][c];
    }
    rq.mass[j][0] += kUnits - total;
    rq.u[j] = rq.redraw[j] = u;
    // the kernel's draw: the candidate whose mass interval holds u
    const auto draw =
        std::min(static_cast<std::uint32_t>(u * kUnits), kUnits - 1);
    std::uint32_t run = 0;
    int pick = 0;
    for (int c = 0; c < qfn::Dflash2::kTopK; ++c) {
      run += rq.mass[j][c];
      if (draw < run) {
        pick = c;
        break;
      }
    }
    rq.tokens[j] = rq.ids[j][sampled ? pick : 0];
    rq.top[j] = static_cast<float>(rq.mass[j][0]) / static_cast<float>(kUnits);
    rq.confidence[j] = static_cast<float>(rq.mass[j][sampled ? pick : 0]) /
                       static_cast<float>(kUnits);
  }
  return rq;
}
}  // namespace

// A model's table (ModelTraits::dflash2_policy): Flash-Next's.
constexpr qfn::Dflash2PolicyTable kTable{
    .one = {0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0},
    .base = {0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5},
    .slope = {4.8, 4.5, 4.15},
    .draft = 2.2,
    .draft_per_session = 0.6,
    .greedy_prior = {0.10, 0.34, 0.19, 0.30, 0.39, 0.50, 0.54, 0.62, 0.71, 0.85,
                     0.89, 0.93, 0.96, 0.99},
    .sampled_prior = {0.26, 0.26, 0.38, 0.43, 0.47, 0.49, 0.55, 0.60, 0.64,
                      0.68, 0.69, 0.70, 0.80, 0.96},
};

int main() {
  const qfn::Dflash2Costs costs(kTable);
  // costs grow with rows, sessions and context
  for (int s = 1; s <= 8; ++s)
    for (int r = s; r < qfn::Dflash2Costs::kMaxRows; ++r) {
      REQUIRE(costs.Verify(r + 1, 0, s) > costs.Verify(r, 0, s));
      REQUIRE(costs.Verify(r, 32768, s) > costs.Verify(r, 0, s));
    }
  REQUIRE(costs.Verify(1, 0, 1) < costs.Verify(2, 0, 2));
  REQUIRE(costs.Draft(8) > costs.Draft(1));
  REQUIRE(costs.Verify(3) == kTable.one[3]);
  REQUIRE(std::fabs(costs.Verify(10, 0, 2) - (46.8 + 4.8 * 8)) < 1e-9);

  // calibration: the prior, then the observations take over
  qfn::Dflash2Calibration cal(kTable, false);
  const double prior = cal.Estimate(0.995f);
  REQUIRE(prior > 0.9);
  for (int i = 0; i < 2000; ++i)
    cal.Observe(0.995f, i % 2 == 0);
  REQUIRE(std::fabs(cal.Estimate(0.995f) - 0.5) < 0.05);
  REQUIRE(std::fabs(cal.Estimate(std::nanf("")) - cal.Estimate(0.f)) < 1e-12);

  // chain survival: the prior trusts each estimate until outcomes disagree
  qfn::Dflash2Calibration chain(qfn::Dflash2ChainPrior());
  REQUIRE(std::fabs(chain.Estimate(0.55f) - 0.55) < 1e-9);
  REQUIRE(chain.Estimate(0.999f) > chain.Estimate(0.95f));
  for (int i = 0; i < 64; ++i)
    chain.Observe(0.55f, false);
  REQUIRE(chain.Estimate(0.55f) < 0.15);

  // guessed value ends: a few failures switch grammar rows off, and
  // successes restore them
  qfn::Dflash2ChainRatio ratio;
  REQUIRE(std::fabs(ratio.Ratio() - 1.0) < 1e-12);
  for (int i = 0; i < 6; ++i)
    ratio.Observe(0.6, false);
  REQUIRE(ratio.Ratio() < 0.25);
  for (int i = 0; i < 12; ++i)
    ratio.Observe(0.6, true);
  REQUIRE(ratio.Ratio() > 1.2 && ratio.Ratio() <= 1.5);

  // confident drafts are verified, hopeless ones are not
  qfn::Dflash2Calibration fresh(kTable, false);
  const float sure[7] = {0.999f, 0.999f, 0.999f, 0.999f,
                         0.999f, 0.999f, 0.999f};
  const float none[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
  const float mixed[7] = {0.999f, 0.999f, 0.05f, 0.999f,
                          0.999f, 0.999f, 0.999f};
  REQUIRE(qfn::ChooseDflash2Width(sure, 7, fresh, costs, 0, 3.0, true) == 7);
  REQUIRE(qfn::ChooseDflash2Width(none, 7, fresh, costs, 0, 3.0, true) == 0);
  const int w = qfn::ChooseDflash2Width(mixed, 7, fresh, costs, 0, 3.0, true);
  REQUIRE(w >= 2 && w < 7);
  REQUIRE(qfn::ChooseDflash2Width(sure, 3, fresh, costs, 0, 3.0, true) == 3);

  // the long-run-rate rule (one session's widths): the same choices at the
  // initial rate; a faster long-run rate verifies no more drafts
  qfn::Dflash2Rate rate(costs);
  const double r0 = rate.rate();
  REQUIRE(r0 > 0.0);
  const auto at_rate = [&](const float* q, int k, double r) {
    return qfn::ChooseDflash2WidthAtRate(q, k, fresh, costs, 0, r, true);
  };
  REQUIRE(at_rate(sure, 7, r0) == 7);
  REQUIRE(at_rate(none, 7, r0) == 0);
  const int wr = at_rate(mixed, 7, r0);
  REQUIRE(wr >= 2 && wr < 7);
  REQUIRE(at_rate(sure, 3, r0) == 3);
  const float fall[7] = {0.95f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
  for (int k = 0; k < 20; ++k) {
    const double slow = 0.01 * k, fast = slow + 0.01;
    REQUIRE(at_rate(fall, 7, fast) <= at_rate(fall, 7, slow));
  }
  REQUIRE(at_rate(fall, 7, 0.0) == 7);
  REQUIRE(at_rate(fall, 7, 10.0) == 0);
  // the rate follows the cycles' emitted tokens per modeled millisecond
  for (int i = 0; i < 400; ++i)
    rate.Observe(4, 3, 0);
  const double want = 4.0 / (costs.Draft(1) + costs.Verify(4, 0));
  REQUIRE(std::fabs(rate.rate() - want) < 1e-3 * want);
  // observing w = 0 cycles (1 token emitted, 0 drafts verified) pulls the
  // long-run rate down toward the AR cycle rate instead of keeping the
  // survivorship-biased w >= 1 rate
  {
    const double r_ar = 1.0 / (costs.Draft(1) + costs.Verify(1, 0));
    qfn::Dflash2Rate ar_rate(costs);
    for (int i = 0; i < 400; ++i)
      ar_rate.Observe(1, 0, 0);
    REQUIRE(std::fabs(ar_rate.rate() - r_ar) < 1e-3 * r_ar);

    qfn::Dflash2Rate mixed_rate(costs);
    for (int i = 0; i < 400; ++i) {
      mixed_rate.Observe(4, 3, 0);
      mixed_rate.Observe(1, 0, 0);
    }
    const double want_mixed = (r_ar + 0.95 * want) / 1.95;
    REQUIRE(std::fabs(mixed_rate.rate() - want_mixed) < 1e-3 * want_mixed);
    REQUIRE(mixed_rate.rate() < want);
  }
  // a session's width takes the model's rule
  {
    qfn::Dflash2PolicyTable by_rate = kTable;
    by_rate.long_run_rate = true;
    const qfn::Dflash2Costs rate_costs(by_rate);
    const qfn::Dflash2Rate fixed_rate(rate_costs);
    for (const float* q : {sure, none, mixed, fall}) {
      REQUIRE(
          qfn::ChooseDflash2SessionWidth(q, 7, fresh, costs, fixed_rate, 0,
                                         true) ==
          qfn::ChooseDflash2Width(q, 7, fresh, costs, 0, costs.Draft(1), true));
      REQUIRE(qfn::ChooseDflash2SessionWidth(q, 7, fresh, rate_costs,
                                             fixed_rate, 0, true) ==
              qfn::ChooseDflash2WidthAtRate(q, 7, fresh, rate_costs, 0,
                                            fixed_rate.rate(), true));
    }
  }

  // batched: rows go to the confident session first; nothing for hopeless
  // ones; the total stays within the table
  const float* p[3] = {sure, none, mixed};
  const int n[3] = {7, 7, 7};
  const qfn::Dflash2Calibration* c[3] = {&fresh, &fresh, &fresh};
  int widths[3] = {};
  qfn::ChooseDflash2BatchWidths(3, p, n, c, costs, 0, costs.Draft(3), true,
                                widths);
  REQUIRE(widths[0] >= widths[2]);
  REQUIRE(widths[1] == 0);
  REQUIRE(widths[0] > 0);
  int fixed[3] = {};
  qfn::ChooseDflash2BatchWidths(3, p, n, c, costs, 0, costs.Draft(3), true,
                                fixed, 20, 5);
  REQUIRE(fixed[0] <= widths[0]);
  // GroupDflash2Copies: classes in order of first appearance.
  {
    const int key[6] = {7, 3, 7, 7, 5, 3};
    int leader[6] = {}, slot[6] = {}, copies[6] = {};
    const int classes = qfn::GroupDflash2Copies(
        6, [&](int a, int b) { return key[a] == key[b]; }, leader, slot,
        copies);
    REQUIRE(classes == 3);
    REQUIRE(leader[0] == 0 && leader[1] == 1 && leader[2] == 4);
    REQUIRE(copies[0] == 3 && copies[1] == 2 && copies[2] == 1);
    REQUIRE(slot[2] == 0 && slot[3] == 0 && slot[5] == 1 && slot[4] == 2);
  }
  // Copies (#2170): one copy each plans as before; a planned session with k
  // copies pays k rows per draft, and the pass stays within the table.
  {
    const int ones[3] = {1, 1, 1};
    int same[3] = {};
    qfn::ChooseDflash2BatchWidths(3, p, n, c, costs, 0, costs.Draft(3), true,
                                  same, 0, 0, ones);
    REQUIRE(std::equal(same, same + 3, widths));
    for (const int k : {2, 4, 8}) {
      const int copies[1] = {k};
      int many[1] = {};
      qfn::ChooseDflash2BatchWidths(1, p, n, c, costs, 0, costs.Draft(k), true,
                                    many, 0, 0, copies);
      REQUIRE(many[0] > 0);
      REQUIRE(k * (1 + many[0]) <= qfn::Dflash2Costs::kMaxRows);
    }
    // Two copies of the confident session beside a mixed one: the copies'
    // rows count twice toward the table, never past it.
    const float* pc[2] = {sure, mixed};
    const int nc[2] = {7, 7};
    const qfn::Dflash2Calibration* cc2[2] = {&fresh, &fresh};
    const int copies[2] = {7, 1};
    int w[2] = {};
    qfn::ChooseDflash2BatchWidths(2, pc, nc, cc2, costs, 0, costs.Draft(8),
                                  true, w, 0, 0, copies);
    REQUIRE(7 * (1 + w[0]) + 1 + w[1] <= qfn::Dflash2Costs::kMaxRows);
  }

  // Sampled widths are stopping rules: draft W + 1 is dropped by p[0..W]
  // alone, so the probabilities after it never change the width (else the
  // kept drafts would depend on later draws and bias the sampled tokens).
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  qfn::Dflash2Calibration sampled(kTable, true);
  // often a single candidate, as at the default top-p
  const auto draw = [&] { return unit(rng) < 0.4f ? 1.f : unit(rng); };
  // A pass that splits its launches every eight rows costs more there; a
  // stopping rule sees the step spread over the rows.
  qfn::Dflash2PolicyTable split_table = kTable;
  split_table.step = 2.5;
  const qfn::Dflash2Costs split(split_table);
  const auto extra = [&](int rows, bool stepped) {
    return split.Verify(rows, 0, 2, stepped) - costs.Verify(rows, 0, 2);
  };
  REQUIRE(std::abs(extra(8, true)) < 1e-9);
  REQUIRE(std::abs(extra(9, true) - 2.5) < 1e-9);
  REQUIRE(std::abs(extra(10, false) - 2.5) < 1e-9);
  REQUIRE(split.Verify(8, 0, 1) == costs.Verify(8, 0, 1));
  for (int trial = 0; trial < 20000; ++trial) {
    float a[7], b[7];
    for (int i = 0; i < 7; ++i)
      a[i] = b[i] = draw();
    const int wa = qfn::ChooseDflash2Width(a, 7, sampled, costs, 0, 2.2, false);
    for (int i = wa + 1; i < 7; ++i)
      b[i] = draw();
    REQUIRE(qfn::ChooseDflash2Width(b, 7, sampled, costs, 0, 2.2, false) == wa);
    // and at a long-run rate
    float ar[7], br[7];
    for (int i = 0; i < 7; ++i)
      ar[i] = br[i] = draw();
    const int war =
        qfn::ChooseDflash2WidthAtRate(ar, 7, sampled, costs, 0, r0, false);
    for (int i = war + 1; i < 7; ++i)
      br[i] = draw();
    REQUIRE(qfn::ChooseDflash2WidthAtRate(br, 7, sampled, costs, 0, r0,
                                          false) == war);
    // batched: the same for every session's rows after its last kept one
    float a2[7], b2[7];
    for (int i = 0; i < 7; ++i)
      a2[i] = b2[i] = draw();
    const float* pa[2] = {a, a2};
    const float* pb[2] = {b, b2};
    const int nn[2] = {7, 7};
    const qfn::Dflash2Calibration* cc[2] = {&sampled, &sampled};
    int w1[2] = {}, w2[2] = {};
    qfn::ChooseDflash2BatchWidths(2, pa, nn, cc, split, 0, split.Draft(2),
                                  false, w1);
    for (int i = 0; i < 7; ++i)
      b[i] = i <= w1[0] ? a[i] : draw();
    for (int i = 0; i < 7; ++i)
      b2[i] = i <= w1[1] ? a2[i] : draw();
    qfn::ChooseDflash2BatchWidths(2, pb, nn, cc, split, 0, split.Draft(2),
                                  false, w2);
    REQUIRE(w2[0] == w1[0] && w2[1] == w1[1]);
  }

  // A sampled draft's fitted chance: the logistic function of its own
  // position's top probability and proposal, whatever was drawn.
  {
    const std::array<double, 5> fit{-0.4, 2.0, -0.6, 0.7, -2.8};
    auto rq = Block(4, true);
    float chance[7], again[7];
    qfn::Dflash2SampledChances(rq, fit, chance);
    for (int j = 0; j < rq.n; ++j) {
      double sum = 0, squares = 0, largest = 0;
      for (const auto m : rq.mass[j]) {
        sum += m;
        squares += static_cast<double>(m) * m;
        largest = std::max<double>(largest, m);
      }
      const double p = std::min<double>(rq.top[j], 1 - 1e-4);
      const double x = -0.4 + 2.0 * std::log(p) - 0.6 * std::log(1 - p) +
                       0.7 * std::log(squares / sum / sum) -
                       2.8 * std::log(largest / sum);
      REQUIRE(std::fabs(chance[j] - 1 / (1 + std::exp(-x))) < 1e-5);
      REQUIRE(qfn::Dflash2Calibration::Given().Estimate(chance[j]) ==
              chance[j]);
    }
    auto drawn = rq;
    for (int j = 0; j < rq.n; ++j) {
      drawn.tokens[j] = rq.ids[j][5];
      drawn.confidence[j] = 0.01f;
    }
    drawn.top[3] = 0.999f;
    qfn::Dflash2SampledChances(drawn, fit, again);
    REQUIRE(std::equal(chance, chance + 3, again));
    REQUIRE(again[3] > chance[3]);
    drawn.top[0] = std::nanf("");
    drawn.mass[1] = {};
    qfn::Dflash2SampledChances(drawn, fit, again);
    REQUIRE(again[0] == 0 && again[1] == 0 && again[2] == chance[2]);
  }

  // FitDflash2Block, greedy: an admitted block is unchanged; a refused draft
  // becomes the most likely admitted candidate, its confidence its share of
  // the admitted mass; later drafts stay; the block ends where no candidate
  // is admitted.
  {
    auto rq = Block(4, false);
    StepGrammar open;
    qfn::FitDflash2Block(rq, open);
    REQUIRE(!open.violated);
    REQUIRE(rq.n == 4 && rq.tokens[0] == 0 && rq.tokens[3] == 300);
    StepGrammar g{{{}, {102, 103}, {}, {999}}};
    rq = Block(4, false);
    qfn::FitDflash2Block(rq, g);
    REQUIRE(!g.violated);
    REQUIRE(rq.n == 3);
    REQUIRE(rq.tokens[0] == 0 && rq.tokens[1] == 102 && rq.tokens[2] == 200);
    // 2/16 of the mass out of the admitted 3/16
    REQUIRE(std::abs(rq.top[1] - 2.f / 3.f) < 1e-6f);
    // an admitted top candidate gains the refused candidates' mass
    StepGrammar keep{{{0, 1}}};
    rq = Block(1, false);
    qfn::FitDflash2Block(rq, keep);
    REQUIRE(!keep.violated);
    REQUIRE(rq.n == 1 && rq.tokens[0] == 0);
    REQUIRE(std::abs(rq.top[0] - 9.f / 13.f) < 1e-6f);
  }

  // FitDflash2Block, greedy, under a grammar that admits everything: a
  // confident draft costs one check (the rest of the mass counts as
  // admitted); sampled requests check every candidate with mass.
  {
    constexpr std::uint32_t kUnits = 1U << 24;
    for (const bool sampled : {false, true}) {
      auto rq = Block(7, sampled);
      for (int j = 0; j < 7; ++j) {
        rq.mass[j].fill(0);
        rq.mass[j][0] = kUnits - 3 * 1000;
        rq.mass[j][1] = rq.mass[j][2] = rq.mass[j][3] = 1000;
        rq.tokens[j] = rq.ids[j][0];
      }
      StepGrammar open;
      qfn::FitDflash2Block(rq, open);
      REQUIRE(!open.violated);
      REQUIRE(rq.n == 7);
      REQUIRE(open.checks == (sampled ? 7 * 4 : 7));
      // a refused confident draft: every candidate is checked, and the
      // replacement is one the grammar admits
      for (int j = 0; j < 7; ++j)
        rq.tokens[j] = rq.ids[j][0];
      rq.n = 7;
      StepGrammar tail{{{}, {103}}};
      qfn::FitDflash2Block(rq, tail);
      REQUIRE(!tail.violated);
      REQUIRE(rq.n >= 2 && rq.tokens[1] == 103);
    }
  }

  // FitDflash2Block, sampled: an admitted draft stays and the block goes on;
  // a refused one is redrawn from the admitted mass and ends the block. Over
  // both draws, the draft follows the renormalized proposal, and the block
  // ends with the refused mass's probability whichever draft is drawn.
  {
    constexpr std::uint32_t kUnits = 1U << 24;
    auto rq = Block(4, true);
    StepGrammar open;
    qfn::FitDflash2Block(rq, open);
    REQUIRE(!open.violated);
    REQUIRE(rq.n == 4);
    // position 1 admits 101..103: 7/16 of its mass; 4 : 2 : 1 renormalized
    const std::vector<std::vector<std::int32_t>> admits{{}, {101, 102, 103}};
    for (const float u : {0.f, 0.3f, 0.6f, 0.999f}) {
      rq = Block(4, true, u);
      StepGrammar g{admits};
      qfn::FitDflash2Block(rq, g);
      REQUIRE(!g.violated);
      std::uint64_t total = 0;
      for (int c = 0; c < qfn::Dflash2::kTopK; ++c) {
        total += rq.mass[1][c];
        if (rq.ids[1][c] < 101 || rq.ids[1][c] > 103)
          REQUIRE(rq.mass[1][c] == 0);
      }
      REQUIRE(total == kUnits);
      REQUIRE(rq.tokens[1] >= 101 && rq.tokens[1] <= 103);
      REQUIRE(std::abs(rq.top[1] - 4.f / 7.f) < 1e-6f);
    }
    constexpr int kGrid = 512;
    std::array<double, 3> drawn{}, ended{};
    for (int a = 0; a < kGrid; ++a)
      for (int b = 0; b < kGrid; ++b) {
        rq = Block(4, true, (a + 0.5f) / kGrid);
        rq.redraw[1] = (b + 0.5f) / kGrid;
        StepGrammar g{admits};
        qfn::FitDflash2Block(rq, g);
        REQUIRE(!g.violated);
        const int x = rq.tokens[1] - 101;
        drawn[x] += 1;
        ended[x] += rq.n == 2;
        REQUIRE(rq.n == 2 || rq.n == 4);
      }
    const double all = double(kGrid) * kGrid;
    const std::array<double, 3> want{4.0 / 7, 2.0 / 7, 1.0 / 7};
    for (int x = 0; x < 3; ++x) {
      REQUIRE(std::abs(drawn[x] / all - want[x]) < 2e-3);
      // the refused mass (positions 0 and 4..15 of block row 1): 9/16
      REQUIRE(std::abs(ended[x] / drawn[x] - 9.0 / 16) < 2e-3);
    }
    // no admitted mass: the block ends before it
    rq = Block(4, true);
    StepGrammar none{{{}, {}, {999}}};
    qfn::FitDflash2Block(rq, none);
    REQUIRE(!none.violated);
    REQUIRE(rq.n == 2);
  }

  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
