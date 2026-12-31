#include <array>
#include <memory>
#include <span>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "tests/support/doctest.hpp"

namespace gufo::models::qwen4exp {
namespace {

using Row = std::span<const sampling::LogitCandidate>;

TEST_CASE("wide copy verification falls back at the reasoning budget limit") {
  auto budget = std::make_shared<sampling::ReasoningBudget>();
  budget->tokens = 7;
  budget->forced = {2, 3};
  sampling::SamplerState sampler(
      {.temperature = 1, .top_k = 20, .reasoning_budget = budget});
  std::array<std::int32_t, 15> drafts{};
  std::array<Row, 15> rows;
  std::vector<std::vector<sampling::LogitCandidate>> kept;
  const sampling::LogitCandidate candidate{1, 1.0F};
  rows.fill(Row(&candidate, 1));  // A reused output must not retain stale rows.
  const auto download = [&](std::size_t, auto piece, const auto& state, auto) {
    if (state.ForcedToken())
      return false;
    for (auto& row : piece)
      row = Row(&candidate, 1);
    return true;
  };
  REQUIRE(WideMtpCandidates(rows, sampler, drafts, kept, download));
  for (std::size_t i = 0; i < rows.size(); ++i)
    CHECK(rows[i].empty() == (i >= 7));
  CHECK_FALSE(sampler.ForcedToken().has_value());
}

TEST_CASE("wide copy verification propagates a failed candidate download") {
  sampling::SamplerState sampler({.temperature = 1, .top_k = 20});
  std::array<std::int32_t, 8> drafts{};
  std::array<Row, 8> rows{};
  std::vector<std::vector<sampling::LogitCandidate>> kept;
  const auto download = [](std::size_t first, auto, const auto&, auto) {
    return first == 0;
  };
  CHECK_FALSE(WideMtpCandidates(rows, sampler, drafts, kept, download));
}

}  // namespace
}  // namespace gufo::models::qwen4exp
