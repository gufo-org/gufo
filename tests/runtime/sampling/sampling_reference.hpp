// Frozen copy of the numeric C++ token sampler that the Rust crate
// (src/runtime/sampling/logit_sampler) replaced, as of 0.39.0, for
// sampling_parity_test. sampling_reference.cpp holds the code of
// src/runtime/sampling/sampling.cpp and sampling_reference_row.{hpp,cpp} that
// of sampling_logit_row.{hpp,cpp}. SamplerState's request state (history,
// penalty counts, grammar state, reasoning budget, RNG) did not move, so the
// members that used it here take it as arguments; SamplingDistribution's
// constructors return their entries. RowWorkers' thread split is left out:
// every weight was computed by the same code whichever thread ran it.
// Also simplified, because the code stayed in C++ and is unchanged:
// - DistributionConstrainedTopK takes an `Allows` predicate; the switch to
//   the whole grammar mask after 512 queries (which changes no answer) is the
//   test's grammar query, not frozen here.
// - BuildDistribution covers the unconstrained path only; with a constraint
//   or reasoning budget it ran the SamplerState dispatch.
//
// The Rust sampler must match this copy bit for bit. An intentional numeric
// change re-freezes or retires these files, with evidence in its PR.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "src/runtime/sampling/sampling.hpp"

namespace gufo::sampling::reference {

using sampling::LogitCandidate;
using sampling::Probability;
using sampling::SamplingConfig;
using sampling::TokenId;
using sampling::TokenLogprob;
using sampling::TokenLogprobs;
using sampling::TokenPenalty;

/// Whether the grammar admits a token in the current state.
using Allows = std::function<bool(TokenId)>;

[[nodiscard]] std::uint64_t NextRandom(std::uint64_t* state);
[[nodiscard]] double Uniform(std::uint64_t* state);

[[nodiscard]] std::optional<TokenLogprobs> CollectLogprobs(
    std::span<const float> logits, TokenId selected,
    std::optional<std::uint32_t> count);

/// SamplingDistribution(entries): validated, normalized, sorted.
[[nodiscard]] std::vector<Probability> Normalize(
    std::vector<Probability> entries);
/// SamplingDistribution(entries, total): divided by total, zeros dropped.
[[nodiscard]] std::vector<Probability> NormalizeTotal(
    std::vector<Probability> entries, double total);
[[nodiscard]] TokenId Sample(std::span<const Probability> entries,
                             std::uint64_t* rng_state);
[[nodiscard]] TokenId SampleResidual(
    std::span<const Probability> entries,
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities, std::uint64_t* rng_state);

/// The unconstrained BuildDistribution and its DistributionWithPenalties.
[[nodiscard]] std::vector<Probability> BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens,
    std::span<const TokenId> generated_tokens);
[[nodiscard]] std::vector<Probability> DistributionWithPenalties(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties);

// SamplerState's numeric members.
[[nodiscard]] TokenId SampleGreedy(std::span<const float> logits,
                                   const SamplingConfig& config,
                                   std::span<const TokenPenalty> penalties);
[[nodiscard]] TokenId SampleConstrainedGreedy(
    std::span<const float> logits, std::span<const std::uint8_t> mask,
    const SamplingConfig& config, std::span<const TokenPenalty> penalties);
[[nodiscard]] TokenId SampleLinearRow(std::span<const float> logits,
                                      const SamplingConfig& config,
                                      std::span<const TokenPenalty> penalties,
                                      std::uint64_t* rng_state);
[[nodiscard]] std::vector<Probability> LinearDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties);
/// PrepareSelected, then SelectedDistribution.
[[nodiscard]] std::vector<Probability> SelectedDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties);
[[nodiscard]] std::vector<Probability> DistributionFromCandidates(
    std::span<const LogitCandidate> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties);
/// TryDistributionFromCandidates past its forced, temperature, top-k and
/// unconstrained checks.
[[nodiscard]] std::optional<std::vector<Probability>> ConstrainedCandidates(
    std::span<const LogitCandidate> logits, std::size_t unpenalized_count,
    std::size_t vocabulary, const Allows& allows, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties);
/// DistributionConstrainedTopK past its validation.
[[nodiscard]] std::vector<Probability> DistributionConstrainedTopK(
    std::span<const float> logits, const Allows& allows,
    const SamplingConfig& config, std::span<const TokenPenalty> penalties);
/// ConstrainedLogits past its size check.
[[nodiscard]] std::vector<float> ConstrainedLogits(
    std::span<const float> logits, std::span<const TokenId> ids,
    std::span<const std::uint8_t> mask);

}  // namespace gufo::sampling::reference
