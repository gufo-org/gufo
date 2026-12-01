// The DFlash2 width policy (dflash2_policy.hpp): calibration, cost tables and
// single and batched width choices.
#include "src/models/qwen38_flash_next/dflash2_policy.hpp"

#include <cmath>
#include <cstdio>

namespace qfn = gufo::models::qwen38_flash_next;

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

int main() {
  // costs grow with rows, sessions and context
  for (int s = 1; s <= 8; ++s)
    for (int r = s; r < qfn::Dflash2Costs::kMaxRows; ++r) {
      REQUIRE(qfn::Dflash2Costs::Verify(r + 1, 0, s) >
              qfn::Dflash2Costs::Verify(r, 0, s));
      REQUIRE(qfn::Dflash2Costs::Verify(r, 32768, s) >
              qfn::Dflash2Costs::Verify(r, 0, s));
    }
  REQUIRE(qfn::Dflash2Costs::Verify(1, 0, 1) <
          qfn::Dflash2Costs::Verify(2, 0, 2));
  REQUIRE(qfn::Dflash2Costs::Draft(8) > qfn::Dflash2Costs::Draft(1));

  // calibration: the prior, then the observations take over
  qfn::Dflash2Calibration cal;
  const double prior = cal.Estimate(0.995f);
  REQUIRE(prior > 0.9);
  for (int i = 0; i < 2000; ++i)
    cal.Observe(0.995f, i % 2 == 0);
  REQUIRE(std::fabs(cal.Estimate(0.995f) - 0.5) < 0.05);
  REQUIRE(std::fabs(cal.Estimate(std::nanf("")) - cal.Estimate(0.f)) < 1e-12);

  // confident drafts are verified, hopeless ones are not
  qfn::Dflash2Calibration fresh;
  const float sure[7] = {0.999f, 0.999f, 0.999f, 0.999f,
                         0.999f, 0.999f, 0.999f};
  const float none[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
  const float mixed[7] = {0.999f, 0.999f, 0.05f, 0.999f,
                          0.999f, 0.999f, 0.999f};
  REQUIRE(qfn::ChooseDflash2Width(sure, 7, fresh, 0, 3.0) == 7);
  REQUIRE(qfn::ChooseDflash2Width(none, 7, fresh, 0, 3.0) == 0);
  const int w = qfn::ChooseDflash2Width(mixed, 7, fresh, 0, 3.0);
  REQUIRE(w >= 2 && w < 7);
  REQUIRE(qfn::ChooseDflash2Width(sure, 3, fresh, 0, 3.0) == 3);

  // batched: rows go to the confident session first; nothing for hopeless
  // ones; the total stays within the table
  const float* p[3] = {sure, none, mixed};
  const int n[3] = {7, 7, 7};
  const qfn::Dflash2Calibration* c[3] = {&fresh, &fresh, &fresh};
  int widths[3] = {};
  qfn::ChooseDflash2BatchWidths(3, p, n, c, 0, qfn::Dflash2Costs::Draft(3),
                                widths);
  REQUIRE(widths[0] >= widths[2]);
  REQUIRE(widths[1] == 0);
  REQUIRE(widths[0] > 0);
  int fixed[3] = {};
  qfn::ChooseDflash2BatchWidths(3, p, n, c, 0, qfn::Dflash2Costs::Draft(3),
                                fixed, 20, 5);
  REQUIRE(fixed[0] <= widths[0]);

  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
