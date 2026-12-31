#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_SAMPLING_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_SAMPLING_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::models::qwen4exp {

enum class DraftDecision { kAccept, kReject, kStop };

inline constexpr std::size_t kMtpCandidates = 64;

struct MtpCandidateLogits {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> logits{};
  std::size_t size{0};
};

struct MtpProposal {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
};

/// The head's probability of its best candidate among the retained ones,
/// before any sampling control. Top-p leaves many proposals a single token
/// of q = 1, which no longer tells a 0.95 head from a certain one.
inline float MtpHeadConfidence(const MtpCandidateLogits& candidates) noexcept {
  const auto logits = std::span(candidates.logits).first(candidates.size);
  if (logits.empty())
    return 0.0F;
  const float best = *std::max_element(logits.begin(), logits.end());
  float total = 0.0F;
  for (const float logit : logits)
    total += std::exp(logit - best);
  return 1.0F / total;
}

/// The proposal has bounded support; the target distribution stays complete.
/// Integer probability masses sum to 2^24, so the exported F32 q sums to
/// exactly one and is exactly the distribution used to draw the proposal.
inline MtpProposal SampleMtpProposal(const MtpCandidateLogits& candidates,
                                     const sampling::SamplerState& sampler,
                                     std::uint64_t* rng) {
  if (candidates.size == 0 || candidates.size > kMtpCandidates) {
    throw std::invalid_argument("invalid MTP candidate count");
  }
  const auto distribution =
      sampler.Distribution(std::span(candidates.logits).first(candidates.size),
                           std::span(candidates.ids).first(candidates.size));
  constexpr std::uint32_t units = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  MtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = candidates.ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * units));
    total += mass[i];
  }
  mass[0] += units - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * units);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] = static_cast<float>(mass[i]) / units;
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  return proposal;
}

struct MtpVerification {
  sampling::TokenId token;
  bool accepted;
};

/// The same FP64 target distribution drives AR draws, support, acceptance
/// and residual correction. Only proposal q uses the compact F32 masses.
template<typename Target>
inline MtpVerification VerifyMtpTarget(std::size_t vocab,
                                       const MtpProposal& proposal,
                                       sampling::SamplerState& sampler,
                                       Target&& distribution) {
  if (proposal.size == 0 || proposal.size > kMtpCandidates ||
      proposal.token >= vocab || !std::isfinite(proposal.probability) ||
      proposal.probability <= 0 || proposal.probability > 1)
    throw std::invalid_argument("invalid MTP proposal");
  double total = 0;
  double selected = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    if (proposal.ids[i] >= vocab || !std::isfinite(proposal.probabilities[i]) ||
        proposal.probabilities[i] < 0)
      throw std::invalid_argument("invalid MTP proposal mass");
    total += proposal.probabilities[i];
    if (proposal.ids[i] == proposal.token)
      selected += proposal.probabilities[i];
  }
  if (total != 1 || selected != proposal.probability)
    throw std::invalid_argument("MTP proposal masses do not match the draw");
  const auto target = distribution();
  if (sampler.Uniform() * proposal.probability <
      target.probability(proposal.token))
    return {proposal.token, true};
  return {target.SampleResidual(
              std::span(proposal.ids).first(proposal.size),
              std::span(proposal.probabilities).first(proposal.size),
              sampler.mutable_rng_state()),
          false};
}

inline MtpVerification VerifyMtpProposal(std::span<const float> logits,
                                         const MtpProposal& proposal,
                                         sampling::SamplerState& sampler) {
  return VerifyMtpTarget(logits.size(), proposal, sampler,
                         [&] { return sampler.Distribution(logits); });
}

inline MtpVerification VerifyMtpProposal(
    std::span<const sampling::LogitCandidate> candidates, std::size_t vocab,
    const MtpProposal& proposal, sampling::SamplerState& sampler) {
  return VerifyMtpTarget(vocab, proposal, sampler, [&] {
    return sampler.DistributionFromCandidates(candidates);
  });
}

/// The compact verifier transfers candidate logits from GPU to CPU for up
/// to seven draft tokens at a time. Save each chunk before reusing the buffer
/// and advance only a copy of the sampler.
template<class FetchCandidates>
bool WideMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::vector<std::vector<sampling::LogitCandidate>>& kept,
    FetchCandidates fetch_candidates) {
  auto tentative = sampler.WithoutConstraint();
  kept.resize(std::max(kept.size(), output.size()));
  for (std::size_t first = 0; first < output.size(); first += 7) {
    // If the reasoning budget runs out between chunks, verify the remaining
    // draft tokens using full logits.
    if (tentative.ForcedToken()) {
      for (auto& row : output.subspan(first))
        row = {};
      break;
    }
    const auto count = std::min<std::size_t>(7, output.size() - first);
    auto chunk = output.subspan(first, count);
    if (!fetch_candidates(first, chunk, tentative,
                          drafts.subspan(first, count)))
      return false;
    for (std::size_t i = 0; i < count; ++i) {
      auto& row = kept[first + i];
      row.assign(chunk[i].begin(), chunk[i].end());
      chunk[i] = row;
      tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
    }
  }
  return true;
}

struct BlockVerification {
  std::size_t accepted{0};  ///< leading proposals kept (tau)
  /// The correction after a partial block; absent when the whole block is
  /// kept (the next cycle then draws its token from the last row).
  std::optional<sampling::TokenId> residual;
};

namespace detail {

inline double ProposalMass(const MtpProposal& proposal,
                           sampling::TokenId token) noexcept {
  double mass = 0;
  for (std::size_t i = 0; i < proposal.size; ++i)
    if (proposal.ids[i] == token)
      mass += proposal.probabilities[i];
  return mass;
}

/// q's support, for full-vocabulary target rows: a token outside it has
/// exactly zero proposal mass, so the residual loops skip the linear
/// ProposalMass scan for nearly every entry without changing a value.
class ProposalSupport {
public:
  explicit ProposalSupport(const MtpProposal& proposal) noexcept
      : proposal_(&proposal), size_(proposal.size) {
    std::copy_n(proposal.ids.begin(), size_, ids_.begin());
    std::sort(ids_.begin(), ids_.begin() + size_);
  }

  [[nodiscard]] double Mass(sampling::TokenId token) const noexcept {
    return std::binary_search(ids_.begin(), ids_.begin() + size_, token)
               ? ProposalMass(*proposal_, token)
               : 0.0;
  }

private:
  const MtpProposal* proposal_;
  std::size_t size_;
  std::array<sampling::TokenId, kMtpCandidates> ids_{};
};

/// sum_x max(weight * p(x) - q(x), 0); x outside p's support adds nothing.
inline double ResidualMass(const sampling::SamplingDistribution& target,
                           const MtpProposal& proposal, double weight) {
  const ProposalSupport support(proposal);
  double sum = 0;
  for (const auto& entry : target.entries())
    sum += std::max(weight * entry.value - support.Mass(entry.token), 0.0);
  return sum;
}

}  // namespace detail

/// Block verification (Sun et al., "Block Verification Accelerates
/// Speculative Decoding", ICLR 2025, Algorithm 2). It decides the kept
/// prefix jointly over the block instead of stopping at the first token-wise
/// rejection: the output still follows the target distribution exactly, and
/// the expected kept length is never shorter than token-wise verification.
///
/// `target(i)` returns the target distribution for proposal i (the row after
/// the anchor and proposals [0, i)), or nullopt on failure. It is called in
/// increasing order and stops after the first proposal the target cannot
/// draw: no longer prefix can be kept, so later rows are never evaluated.
template<typename Target>
inline std::optional<BlockVerification> VerifyMtpBlock(
    std::size_t vocab, std::span<const MtpProposal> proposals,
    sampling::SamplerState& sampler, Target&& target) {
  constexpr std::size_t kMax = 64;
  const std::size_t gamma = proposals.size();
  if (gamma == 0 || gamma > kMax)
    throw std::invalid_argument("invalid MTP block length");
  std::array<std::optional<sampling::SamplingDistribution>, kMax> rows;
  std::array<double, kMax + 1> weight{};  // p_i, p_0 = 1
  weight[0] = 1;
  std::size_t tau = 0;
  std::size_t evaluated = 0;
  for (std::size_t i = 0; i < gamma; ++i) {
    const auto& proposal = proposals[i];
    if (proposal.size == 0 || proposal.size > kMtpCandidates ||
        proposal.token >= vocab || !std::isfinite(proposal.probability) ||
        proposal.probability <= 0 || proposal.probability > 1)
      throw std::invalid_argument("invalid MTP proposal");
    double total = 0;
    for (std::size_t c = 0; c < proposal.size; ++c) {
      if (proposal.ids[c] >= vocab ||
          !std::isfinite(proposal.probabilities[c]) ||
          proposal.probabilities[c] < 0)
        throw std::invalid_argument("invalid MTP proposal mass");
      total += proposal.probabilities[c];
    }
    if (total != 1 ||
        detail::ProposalMass(proposal, proposal.token) != proposal.probability)
      throw std::invalid_argument("MTP proposal masses do not match the draw");
    rows[i] = target(i);
    if (!rows[i])
      return std::nullopt;
    evaluated = i + 1;
    if (i > 0) {
      // h_i = S_i / (S_i + 1 - p_i) for the prefix of i proposals.
      const double s = detail::ResidualMass(*rows[i], proposal, weight[i]);
      const double den = s + (1 - weight[i]);
      const double h = den > 0 ? s / den : 1.0;
      if (sampler.Uniform() < h)
        tau = i;
    }
    weight[i + 1] = std::min(
        weight[i] * rows[i]->probability(proposal.token) / proposal.probability,
        1.0);
    if (!(weight[i + 1] > 0))
      break;  // every longer prefix has h = 0
  }
  if (evaluated == gamma && weight[gamma] > 0 &&
      sampler.Uniform() < weight[gamma])
    tau = gamma;
  BlockVerification result{.accepted = tau};
  if (tau == gamma)
    return result;
  // Residual max(p_tau * p - q, 0), normalized; p_tau > 0 for any kept tau.
  const auto& row = *rows[tau];
  const auto& proposal = proposals[tau];
  const double sum = detail::ResidualMass(row, proposal, weight[tau]);
  auto* rng = sampler.mutable_rng_state();
  if (!(sum > 0) || !std::isfinite(sum)) {
    result.residual = row.Sample(rng);
    return result;
  }
  double draw = sampling::Uniform(rng) * sum;
  std::optional<sampling::TokenId> last;
  const detail::ProposalSupport support(proposal);
  for (const auto& entry : row.entries()) {
    const double value =
        std::max(weight[tau] * entry.value - support.Mass(entry.token), 0.0);
    if (value <= 0)
      continue;
    last = entry.token;
    draw -= value;
    if (draw < 0) {
      result.residual = entry.token;
      return result;
    }
  }
  result.residual = last;
  return result;
}

/// The draft is deterministic, so an exact target sample decides acceptance.
/// A rejected draw is deferred to the next cycle: restore its RNG so that
/// stopping at this prefix consumes exactly the draws made by ordinary decode.
template<typename IsStop>
DraftDecision VerifyDraft(std::span<const float> logits, std::int32_t draft,
                          sampling::SamplerState& sampler, IsStop is_stop) {
  const auto rng = sampler.rng_state();
  const auto token = sampler.Sample(logits);
  if (is_stop(static_cast<std::int32_t>(token))) {
    return DraftDecision::kStop;
  }
  if (token != static_cast<sampling::TokenId>(draft)) {
    sampler.SetRngState(rng);
    return DraftDecision::kReject;
  }
  sampler.Accept(token);
  return DraftDecision::kAccept;
}

}  // namespace gufo::models::qwen4exp

#endif
