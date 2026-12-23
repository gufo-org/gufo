#include <array>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/support/doctest.hpp"

namespace {
namespace q = gufo::models::qwen4exp;
using Batch = q::MtpBatchController;
using Probe = Batch::Probe;
const auto& kCosts = gufo::models::qwen4_35b_a3b::Traits().mtp_costs();

struct PricedPair {
  q::MtpLengthController a{kCosts, 7}, b{kCosts, 7};
  std::array<Batch::Row, 2> rows{{{&a, 7}, {&b, 7}}};
  Batch policy{kCosts};

  void Price(float ar) {
    for (int i = 0; i < 3; ++i)
      policy.Observe(2, 0, 0, ar);
    for (int i = 0; i < 3; ++i)
      policy.Observe(2, 0, 2, 35.0F);
    for (int i = 0; i < 14; ++i)
      policy.Observe(2, 0, 1, 20.0F);
  }

  PricedPair() {
    // At the next exploration, one draft beats two per expected token.
    for (int i = 0; i < 12; ++i) {
      a.Observe(7, 7);
      b.Observe(7, 7);
    }
    Price(50.0F);
  }
};

TEST_CASE_FIXTURE(PricedPair,
                  "A recurring mixed probe refreshes a stale price") {
  Probe probe;
  REQUIRE(policy.Choose(rows, 0, &probe) == 2);
  REQUIRE(probe == Probe::kStart);
  policy.Observe(2, 0, 2, 1000.0F, true, probe);
  CHECK(policy.Choose(rows, 0) == 1);
  REQUIRE(policy.Choose(rows, 0, &probe) == 2);
  CHECK(probe == Probe::kFollowUp);
  // Exclude the costly transition. The steady pass makes two drafts win.
  policy.Observe(2, 0, 2, 10.0F);
  CHECK(policy.Choose(rows, 0, &probe) == 2);
}

TEST_CASE_FIXTURE(PricedPair,
                  "Mixed holds respect budgets and explicit plans") {
  Probe probe;
  auto limited = rows;
  limited[1].budget = 1;
  CHECK(policy.Choose(limited, 0, &probe) == 1);
  CHECK(probe == Probe::kNone);
  auto supplied = policy;
  supplied.Observe(2, 0, 2, 1000.0F);
  CHECK(supplied.Choose(rows, 0, &probe) == 1);
  REQUIRE(policy.Choose(rows, 0, &probe) == 2);
  policy.Observe(2, 0, 2, 1000.0F, true, probe);
  CHECK(policy.Choose(limited, 0, &probe) == 1);
  policy.SkipCycle();
  CHECK(policy.Choose(rows, 0, &probe) == 1);
}

TEST_CASE_FIXTURE(PricedPair, "Short mixed runs can refresh a stale price") {
  // Interrupt a run when the next wider probe is due. Measure only
  // after re-establishing the occupancy and context bin.
  policy.SkipCycle();
  Probe probe;
  for (int i = 0; i < 2; ++i) {
    CHECK(policy.Choose(rows, 0, &probe) == 1);
    policy.Observe(2, 0, 1, 20.0F);
  }
  CHECK(policy.Choose(rows, 0, &probe) == 2);
  CHECK(probe == Probe::kStart);
}

TEST_CASE_FIXTURE(PricedPair,
                  "Alternating mixed pairs can complete a measurement") {
  // One draft narrowly beats AR until the first clean measurement.
  policy = Batch{kCosts};
  Price(10.5F);
  rows[0].budget = rows[1].budget = 2;
  for (unsigned target : {2U, 0U}) {
    CAPTURE(target);
    auto alternating = policy;
    if (!target)
      for (int i = 0; i < 14; ++i)
        alternating.Observe(2, 0, 1, 20.0F);
    // AB and CD each have a deferred single draft. Only the returning
    // AB can give a comparable time for the requested width.
    for (int i = 0; i < 3; ++i) {
      Probe probe;
      const auto width = alternating.Choose(rows, 0, &probe);
      CHECK(width == target);
      if (i == 2) {
        auto missed = alternating;
        missed.Observe(2, 0, width, 1000.0F, false, probe);
        Probe next;
        CHECK(missed.Choose(rows, 0, &next) == 1);
      }
      alternating.Observe(2, 0, width, i == 2 ? 6.0F : 1000.0F, i == 2, probe);
    }
    Probe next;
    CHECK(alternating.Choose(rows, 0, &next) == target);
  }
}

TEST_CASE_FIXTURE(PricedPair, "A shorter mixed budget cancels a stale hold") {
  // At near-perfect acceptance one draft just beats AR. Once both
  // lanes reject their first proposal, AR is cheaper within the new cap.
  policy = Batch{kCosts};
  Price(10.5F);
  Probe probe;
  rows[1].budget = 2;
  REQUIRE(policy.Choose(rows, 0, &probe) == 2);
  policy.Observe(2, 0, 2, 1000.0F, false, probe);
  a.Observe(0, 2);
  b.Observe(0, 2);
  rows[1].budget = 1;
  REQUIRE(policy.Choose(rows, 0) == 0);
  CHECK(policy.Choose(rows, 0, &probe) == 0);
}

}  // namespace
