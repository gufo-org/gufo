#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_SCREENED_ROW_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_SCREENED_ROW_HPP_

#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace gufo::models::qwen4exp {

/// The widest top-k selection a screened output head serves.
inline constexpr std::uint32_t kMaxScreenTop = 64;

/// What the next selections read of a pass's logit rows
/// (rocm::Executor::Forward's `screen`).
struct ScreenPlan {
  struct Row {
    /// The largest logits read after the penalties, 1 to kMaxScreenTop.
    std::uint32_t top{1};
    /// How far below the best of them the row may stop before the `top`-th:
    /// a top-p or min-p selection drops what lies deeper.
    float span{std::numeric_limits<float>::infinity()};
    /// The only tokens read; null for every one.
    std::shared_ptr<const sampling::TokenBitmask> allowed;
  };
  std::vector<Row> rows;            ///< one per logit row
  std::vector<std::int32_t> quiet;  ///< tokens the selections may penalize
  /// The most a penalty lowers a quiet token's logit.
  float penalty{std::numeric_limits<float>::infinity()};
  /// A row's grammar mask is not cached yet: its row lists the largest
  /// logits of every token.
  bool unmasked{false};
};

/// The plan of the rows after each token of `chain`, which `sampler` has yet
/// to accept, or nullopt when its selections read more than a screened row
/// holds: log probabilities, no top-k or a wider one, or a penalty that can
/// raise a logit.
[[nodiscard]] std::optional<ScreenPlan> PlanScreen(
    const sampling::SamplerState& sampler, std::span<const std::int32_t> chain);

/// A logit row as a screened head returns it: every token of `allowed`
/// (null: of the vocabulary) whose logit is finite and at least `threshold`,
/// largest first (equal ones by token).
struct ScreenedRow {
  std::vector<sampling::LogitCandidate> entries;
  float threshold{-std::numeric_limits<float>::infinity()};
  std::shared_ptr<const sampling::TokenBitmask> allowed;
  /// Every such token is there; the row decides nothing otherwise.
  bool complete{false};
};

/// The distribution (top-k sampling) or token (greedy) that `sampler` selects
/// from the whole row, bit for bit, or nullopt when the screened row does not
/// decide it. A pending draw is the caller's.
[[nodiscard]] std::optional<sampling::SamplingDistribution>
ScreenedDistribution(const sampling::SamplerState& sampler,
                     const ScreenedRow& row);
[[nodiscard]] std::optional<sampling::TokenId> ScreenedArgmax(
    const sampling::SamplerState& sampler, const ScreenedRow& row);

}  // namespace gufo::models::qwen4exp

#endif
