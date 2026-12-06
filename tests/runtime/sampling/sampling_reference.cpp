// Frozen copy of the numeric code of src/runtime/sampling/sampling.cpp as of
// 0.39.0; see sampling_reference.hpp for what changed in the copy.
#include "tests/runtime/sampling/sampling_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "tests/runtime/sampling/sampling_reference_row.hpp"

namespace gufo::sampling::reference {
namespace {

struct Candidate {
  TokenId token;
  double logit;
};

[[nodiscard]] bool IsBetterCandidate(const Candidate& left,
                                     const Candidate& right) noexcept {
  if (left.logit == right.logit) {
    return left.token < right.token;
  }
  return left.logit > right.logit;
}

[[nodiscard]] std::size_t MinimumKept(const SamplingConfig& config,
                                      std::size_t size) {
  return std::min(size, std::max<std::size_t>(config.min_keep, 1));
}

void SortCandidates(std::vector<Candidate>* candidates) {
  std::ranges::sort(*candidates, IsBetterCandidate);
}

[[nodiscard]] std::vector<double> SoftmaxWeights(
    std::span<const Candidate> candidates, double temperature) {
  if (candidates.empty()) {
    throw std::runtime_error("sampling filters removed every token");
  }
  const double maximum = candidates.front().logit;
  std::vector<double> weights;
  weights.reserve(candidates.size());
  double sum = 0.0;
  for (const auto& candidate : candidates) {
    const double weight = std::exp((candidate.logit - maximum) / temperature);
    weights.push_back(weight);
    sum += weight;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::runtime_error("logit softmax normalization failed");
  }
  for (double& weight : weights) {
    weight /= sum;
  }
  return weights;
}

void ApplyPenalties(std::vector<Candidate>* candidates,
                    const SamplingConfig& config,
                    std::span<const TokenPenalty> penalties) {
  if (penalties.empty())
    return;
  for (auto& candidate : *candidates) {
    const auto found = std::ranges::lower_bound(penalties, candidate.token, {},
                                                &TokenPenalty::token);
    if (found != penalties.end() && found->token == candidate.token)
      candidate.logit = Penalize(candidate.logit, config, *found);
  }
}

void ApplyTopK(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.top_k <= 0) {
    SortCandidates(candidates);
    return;
  }
  const auto configured = static_cast<std::size_t>(config.top_k);
  const std::size_t keep =
      std::min(candidates->size(),
               std::max(configured, MinimumKept(config, candidates->size())));
  if (keep < candidates->size()) {
    std::partial_sort(candidates->begin(),
                      candidates->begin() + static_cast<std::ptrdiff_t>(keep),
                      candidates->end(), IsBetterCandidate);
  } else {
    SortCandidates(candidates);
  }
  candidates->resize(keep);
}

void ApplyTopP(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.top_p >= 1.0F || candidates->size() <= 1) {
    return;
  }
  const auto probabilities =
      SoftmaxWeights(*candidates, static_cast<double>(config.temperature));
  const std::size_t minimum = MinimumKept(config, candidates->size());
  double cumulative = 0.0;
  std::size_t keep = 0;
  while (keep < candidates->size()) {
    cumulative += probabilities[keep];
    ++keep;
    if (keep >= minimum && cumulative >= static_cast<double>(config.top_p)) {
      break;
    }
  }
  candidates->resize(keep);
}

void ApplyMinP(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.min_p <= 0.0F || candidates->size() <= 1) {
    return;
  }
  const double threshold = static_cast<double>(config.temperature) *
                           std::log(static_cast<double>(config.min_p));
  const double maximum = candidates->front().logit;
  std::size_t keep = 0;
  while (keep < candidates->size() &&
         candidates->at(keep).logit - maximum >= threshold) {
    ++keep;
  }
  keep = std::max(keep, MinimumKept(config, candidates->size()));
  candidates->resize(std::min(keep, candidates->size()));
}

/// Leading candidates whose softmax mass first reaches `target`, at least
/// `minimum`; all of them when it never does.
[[nodiscard]] std::size_t TopPKeep(std::span<const Probability> sorted,
                                   double temperature, std::size_t minimum,
                                   double target) {
  const double maximum = sorted.front().value;
  double cumulative = 0.0;
  std::size_t keep = 0;
  while (keep < sorted.size()) {
    cumulative += std::exp((sorted[keep].value - maximum) / temperature);
    ++keep;
    if (keep >= minimum && cumulative >= target)
      break;
  }
  return keep;
}

// Returns how many leading candidates the top-p filter keeps: the shortest
// prefix whose softmax mass reaches top_p times the full-vocabulary sum. On
// return the first `keep` entries of `scratch` are those candidates in order.
[[nodiscard]] std::size_t SelectTopP(const LogitRow& row,
                                     const SamplingConfig& config,
                                     std::vector<Probability>* scratch) {
  const double top_p = static_cast<double>(config.top_p);
  const double temperature = config.temperature;
  const std::size_t vocabulary = row.size();
  const auto keep_for = [&](double low,
                            double high) -> std::optional<std::size_t> {
    constexpr std::size_t kInitialCandidates = 64;
    std::size_t limit = std::min(
        vocabulary, std::max(kInitialCandidates,
                             std::max<std::size_t>(config.min_keep, 1)));
    for (;;) {
      row.Collect(limit, scratch, /*sorted=*/false);
      auto& candidates = *scratch;
      if (candidates.size() <= 1)
        return candidates.size();
      const std::size_t minimum = MinimumKept(config, candidates.size());
      double maximum = 0.0;
      double cumulative = 0.0;
      double last = 1.0;
      std::size_t keep_low = 0;
      std::size_t keep_high = 0;
      std::size_t sorted = 0;
      while (sorted < candidates.size() && keep_high == 0) {
        const std::size_t chunk_end =
            std::min(candidates.size(), std::max<std::size_t>(sorted * 2, 64));
        const auto first = candidates.begin();
        if (chunk_end < candidates.size())
          std::nth_element(first + static_cast<std::ptrdiff_t>(sorted),
                           first + static_cast<std::ptrdiff_t>(chunk_end),
                           candidates.end(), IsBetterProbability);
        std::sort(first + static_cast<std::ptrdiff_t>(sorted),
                  first + static_cast<std::ptrdiff_t>(chunk_end),
                  IsBetterProbability);
        if (sorted == 0)
          maximum = candidates.front().value;
        for (std::size_t i = sorted; i < chunk_end && keep_high == 0; ++i) {
          last = std::exp((candidates[i].value - maximum) / temperature);
          cumulative += last;
          if (i + 1 < minimum)
            continue;
          if (keep_low == 0 && cumulative >= top_p * low)
            keep_low = i + 1;
          if (cumulative >= top_p * high)
            keep_high = i + 1;
        }
        sorted = chunk_end;
      }
      if (keep_high != 0)
        return keep_low == keep_high ? std::optional(keep_high) : std::nullopt;
      if (candidates.size() < limit || limit >= vocabulary)
        return keep_low == 0 ? std::optional(candidates.size()) : std::nullopt;
      const double more = (top_p * high - cumulative) / last;
      limit = std::min(
          vocabulary,
          std::max(limit * 8,
                   limit + static_cast<std::size_t>(std::min(
                               more, static_cast<double>(vocabulary)))));
    }
  };
  if (const auto approximate = row.ApproxSoftmaxSum()) {
    if (const auto keep = keep_for(approximate->low, approximate->high))
      return *keep;
  }
  const double sum = row.ExactSoftmaxSum();
  return *keep_for(sum, sum);
}

[[nodiscard]] double AdjustedLogit(const SamplingConfig& config,
                                   std::span<const TokenPenalty> penalties,
                                   TokenId token, float logit) noexcept {
  const auto found =
      std::ranges::lower_bound(penalties, token, {}, &TokenPenalty::token);
  return found == penalties.end() || found->token != token
             ? static_cast<double>(logit)
             : Penalize(logit, config, *found);
}

void FilterSelected(std::vector<Probability>& candidates,
                    const SamplingConfig& config,
                    std::optional<std::size_t> top_p_keep = std::nullopt) {
  std::size_t keep = candidates.size();
  const std::size_t minimum = MinimumKept(config, candidates.size());
  if (config.top_p < 1.0F && keep > 1) {
    if (!top_p_keep) {
      const double maximum = candidates.front().value;
      double sum = 0.0;
      for (const auto& candidate : candidates)
        sum += std::exp((candidate.value - maximum) / config.temperature);
      top_p_keep = TopPKeep(candidates, config.temperature, minimum,
                            static_cast<double>(config.top_p) * sum);
    }
    keep = *top_p_keep;
  }
  if (config.min_p > 0.0F && keep > 1) {
    const double threshold = candidates.front().value +
                             static_cast<double>(config.temperature) *
                                 std::log(static_cast<double>(config.min_p));
    std::size_t min_p_keep = 0;
    while (min_p_keep < keep && candidates[min_p_keep].value >= threshold) {
      ++min_p_keep;
    }
    keep = std::min(keep, std::max(min_p_keep, minimum));
  }
  candidates.resize(keep);
}

[[nodiscard]] std::vector<Probability> SelectedEntries(
    std::vector<Probability> candidates, const SamplingConfig& config) {
  const double maximum = candidates.front().value;
  double total = 0;
  for (auto& candidate : candidates) {
    candidate.value =
        std::exp((candidate.value - maximum) / config.temperature);
    total += candidate.value;
  }
  return NormalizeTotal(std::move(candidates), total);
}

}  // namespace

std::optional<TokenLogprobs> CollectLogprobs(
    std::span<const float> logits, TokenId selected,
    std::optional<std::uint32_t> count) {
  if (!count)
    return std::nullopt;
  if (*count > 20 || selected >= logits.size())
    throw std::invalid_argument("invalid logprob selection");
  double maximum = -std::numeric_limits<double>::infinity();
  for (const float value : logits) {
    if (std::isnan(value) || value == INFINITY)
      throw std::runtime_error("non-finite target logits");
    maximum = std::max(maximum, static_cast<double>(value));
  }
  if (!std::isfinite(maximum))
    throw std::runtime_error("target logits contain no finite values");
  double sum = 0;
  for (const float value : logits)
    sum += std::exp(static_cast<double>(value) - maximum);
  const double log_sum = std::log(sum);
  const auto entry = [&](TokenId token) {
    return TokenLogprob{
        token, (static_cast<double>(logits[token]) - maximum) - log_sum};
  };
  TokenLogprobs result{.selected = entry(selected)};
  if (*count) {
    std::vector<TokenId> ids(logits.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
      ids[i] = static_cast<TokenId>(i);
    const auto size = std::min<std::size_t>(*count, ids.size());
    std::partial_sort(
        ids.begin(), ids.begin() + size, ids.end(), [&](TokenId a, TokenId b) {
          return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
    result.top.reserve(size);
    for (std::size_t i = 0; i < size; ++i)
      result.top.push_back(entry(ids[i]));
  }
  return result;
}

double Penalize(double logit, const SamplingConfig& config,
                const TokenPenalty& penalty) {
  if (penalty.repeated && config.repeat_penalty != 1.0F) {
    logit = logit <= 0 ? logit * config.repeat_penalty
                       : logit / config.repeat_penalty;
  }
  logit -=
      static_cast<double>(config.frequency_penalty) * penalty.generated_count;
  if (penalty.generated_count != 0)
    logit -= config.presence_penalty;
  return logit;
}

std::vector<Probability> Normalize(std::vector<Probability> entries) {
  if (entries.empty()) {
    throw std::invalid_argument("sampling distribution cannot be empty");
  }
  std::unordered_set<TokenId> tokens;
  double sum = 0.0;
  for (const auto& entry : entries) {
    if (!std::isfinite(entry.value) || entry.value < 0.0 ||
        !tokens.insert(entry.token).second) {
      throw std::invalid_argument("sampling distribution is malformed");
    }
    sum += entry.value;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::invalid_argument("sampling distribution has no probability");
  }
  for (auto& entry : entries) {
    entry.value /= sum;
  }
  std::erase_if(entries, [](const auto& entry) { return entry.value == 0; });
  std::ranges::sort(entries,
                    [](const Probability& left, const Probability& right) {
                      if (left.value == right.value) {
                        return left.token < right.token;
                      }
                      return left.value > right.value;
                    });
  return entries;
}

std::vector<Probability> NormalizeTotal(std::vector<Probability> entries,
                                        double total) {
  if (!(total > 0) || !std::isfinite(total))
    throw std::runtime_error("logit softmax normalization failed");
  for (auto& entry : entries)
    entry.value /= total;
  std::erase_if(entries, [](const auto& entry) { return entry.value == 0; });
  return entries;
}

TokenId Sample(std::span<const Probability> entries, std::uint64_t* rng_state) {
  if (entries.empty()) {
    throw std::logic_error("sampling distribution is empty");
  }
  if (entries.size() == 1) {
    return entries.front().token;
  }
  double sample = Uniform(rng_state);
  for (const auto& entry : entries) {
    sample -= entry.value;
    if (sample < 0.0) {
      return entry.token;
    }
  }
  return entries.back().token;
}

TokenId SampleResidual(std::span<const Probability> entries,
                       std::span<const TokenId> candidate_ids,
                       std::span<const float> candidate_probabilities,
                       std::uint64_t* rng_state) {
  if (candidate_ids.size() != candidate_probabilities.size()) {
    throw std::invalid_argument("sparse probability row is malformed");
  }
  std::unordered_map<TokenId, double> draft;
  for (std::size_t index = 0; index < candidate_ids.size(); ++index) {
    const float probability_value = candidate_probabilities[index];
    if (!std::isfinite(probability_value) || probability_value < 0.0F) {
      throw std::invalid_argument(
          "sparse probability row contains an invalid value");
    }
    draft[candidate_ids[index]] += static_cast<double>(probability_value);
  }

  std::vector<Probability> residual;
  residual.reserve(entries.size());
  double sum = 0.0;
  for (const auto& entry : entries) {
    const auto found = draft.find(entry.token);
    const double q = found == draft.end() ? 0.0 : found->second;
    const double value = std::max(entry.value - q, 0.0);
    if (value > 0.0) {
      residual.push_back({.token = entry.token, .value = value});
      sum += value;
    }
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    return Sample(entries, rng_state);
  }
  return Sample(NormalizeTotal(std::move(residual), sum), rng_state);
}

std::vector<Probability> DistributionWithPenalties(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  config.Validate();
  if (logits.empty()) {
    throw std::invalid_argument("cannot sample an empty logit distribution");
  }
  if (logits.size() >
      static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
    throw std::invalid_argument("logit distribution exceeds token ID range");
  }

  std::vector<Candidate> candidates;
  candidates.reserve(logits.size());
  for (std::size_t index = 0; index < logits.size(); ++index) {
    if (std::isfinite(logits[index])) {
      candidates.push_back({
          .token = static_cast<TokenId>(index),
          .logit = static_cast<double>(logits[index]),
      });
    }
  }
  if (candidates.empty()) {
    throw std::runtime_error("logit distribution contains no finite values");
  }

  ApplyPenalties(&candidates, config, penalties);
  ApplyTopK(&candidates, config);
  if (config.temperature == 0.0F) {
    return Normalize({{.token = candidates.front().token, .value = 1.0}});
  }
  ApplyTopP(&candidates, config);
  ApplyMinP(&candidates, config);
  const auto probabilities =
      SoftmaxWeights(candidates, static_cast<double>(config.temperature));
  std::vector<Probability> entries;
  entries.reserve(candidates.size());
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    entries.push_back(
        {.token = candidates[index].token, .value = probabilities[index]});
  }
  return Normalize(std::move(entries));
}

std::vector<Probability> BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens,
    std::span<const TokenId> generated_tokens) {
  std::unordered_map<TokenId, TokenPenalty> counts;
  if (config.frequency_penalty != 0 || config.presence_penalty != 0) {
    for (const auto token : generated_tokens) {
      auto& p = counts[token];
      p.token = token;
      ++p.generated_count;
    }
  }
  if (config.repeat_penalty != 1 && config.repeat_last_n != 0) {
    const auto tail = generated_tokens.last(
        std::min(generated_tokens.size(), config.repeat_last_n));
    const auto prompt_tail = prompt_tokens.last(
        std::min(prompt_tokens.size(), config.repeat_last_n - tail.size()));
    for (auto sequence : {prompt_tail, tail}) {
      for (const auto token : sequence) {
        auto& p = counts[token];
        p.token = token;
        p.repeated = 1;
      }
    }
  }
  std::vector<TokenPenalty> penalties;
  for (const auto& [token, penalty] : counts)
    penalties.push_back(penalty);
  std::ranges::sort(penalties, {}, &TokenPenalty::token);
  return DistributionWithPenalties(logits, config, penalties);
}

TokenId SampleGreedy(std::span<const float> logits,
                     const SamplingConfig& config,
                     std::span<const TokenPenalty> penalties) {
  double best_logit = -std::numeric_limits<double>::infinity();
  TokenId best_token = 0;
  bool found = false;
  auto penalty = penalties.begin();
  for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
    const std::size_t end = std::min(begin + kSkipBlock, logits.size());
    while (penalty != penalties.end() && penalty->token < begin)
      ++penalty;
    if (found && (penalty == penalties.end() || penalty->token >= end) &&
        static_cast<double>(BlockMaximum(logits.subspan(begin, end - begin))) <=
            best_logit)
      continue;
    for (std::size_t index = begin; index < end; ++index) {
      if (!std::isfinite(logits[index])) {
        continue;
      }
      while (penalty != penalties.end() && penalty->token < index)
        ++penalty;
      const double adjusted =
          penalty != penalties.end() && penalty->token == index
              ? Penalize(logits[index], config, *penalty)
              : static_cast<double>(logits[index]);
      if (!std::isfinite(adjusted)) {
        throw std::runtime_error(
            "sampling penalties produced a non-finite logit");
      }
      if (!found || adjusted > best_logit) {
        best_logit = adjusted;
        best_token = static_cast<TokenId>(index);
        found = true;
      }
    }
  }
  if (!found) {
    throw std::runtime_error("logit distribution contains no finite values");
  }
  return best_token;
}

TokenId SampleConstrainedGreedy(std::span<const float> logits,
                                std::span<const std::uint8_t> mask,
                                const SamplingConfig& config,
                                std::span<const TokenPenalty> penalties) {
  double best_logit = -std::numeric_limits<double>::infinity();
  TokenId best_token = 0;
  bool found = false;
  auto penalty = penalties.begin();
  for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
    const std::size_t end = std::min(begin + kSkipBlock, logits.size());
    while (penalty != penalties.end() && penalty->token < begin)
      ++penalty;
    if (found && (penalty == penalties.end() || penalty->token >= end) &&
        static_cast<double>(BlockMaximum(logits.subspan(begin, end - begin))) <=
            best_logit)
      continue;
    for (std::size_t index = begin; index < end; ++index) {
      if (!mask[index] || !std::isfinite(logits[index]))
        continue;
      while (penalty != penalties.end() && penalty->token < index)
        ++penalty;
      const double value = penalty != penalties.end() && penalty->token == index
                               ? Penalize(logits[index], config, *penalty)
                               : static_cast<double>(logits[index]);
      if (!std::isfinite(value))
        throw std::runtime_error(
            "sampling penalties produced a non-finite logit");
      if (!found || value > best_logit) {
        best_logit = value;
        best_token = static_cast<TokenId>(index);
        found = true;
      }
    }
  }
  if (!found)
    throw std::runtime_error("logit distribution contains no finite values");
  return best_token;
}

TokenId SampleLinearRow(std::span<const float> logits,
                        const SamplingConfig& config,
                        std::span<const TokenPenalty> penalties,
                        std::uint64_t* rng_state) {
  constexpr double kSkipped = -std::numeric_limits<double>::infinity();
  const float temperature = config.temperature;
  const float min_p = config.min_p;
  const bool penalized = !penalties.empty();
  std::vector<double> buffer(logits.size());
  const std::size_t size = logits.size();
  double* const weight = buffer.data();
  double maximum = -std::numeric_limits<double>::infinity();
  std::size_t finite = 0;
  if (penalized) {
    for (std::size_t i = 0; i < size; ++i) {
      if (!std::isfinite(logits[i])) {
        weight[i] = kSkipped;
        continue;
      }
      const double value =
          AdjustedLogit(config, penalties, static_cast<TokenId>(i), logits[i]);
      if (!std::isfinite(value))
        throw std::runtime_error(
            "sampling penalties produced a non-finite logit");
      maximum = std::max(maximum, value);
      weight[i] = value;
      ++finite;
    }
  } else {
    constexpr std::size_t kChains = 8;
    float best[kChains];
    std::size_t count[kChains] = {};
    std::ranges::fill(best, -std::numeric_limits<float>::infinity());
    const auto entry = [&](std::size_t i, std::size_t chain) {
      const float logit = logits[i];
      const bool ok = std::abs(logit) <= std::numeric_limits<float>::max();
      const float value = ok ? logit : -std::numeric_limits<float>::infinity();
      best[chain] = value > best[chain] ? value : best[chain];
      count[chain] += ok;
    };
    std::size_t i = 0;
    for (; i + kChains <= size; i += kChains)
      for (std::size_t chain = 0; chain < kChains; ++chain)
        entry(i + chain, chain);
    for (; i < size; ++i)
      entry(i, 0);
    for (std::size_t chain = 0; chain < kChains; ++chain) {
      maximum = std::max(maximum, static_cast<double>(best[chain]));
      finite += count[chain];
    }
  }
  if (finite == 0)
    throw std::runtime_error("logit distribution contains no finite values");
  const double threshold =
      min_p > 0 ? maximum + static_cast<double>(temperature) *
                                std::log(static_cast<double>(min_p))
                : -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < size; ++i) {
    const double value =
        penalized ? weight[i]
        : std::abs(logits[i]) <= std::numeric_limits<float>::max()
            ? static_cast<double>(logits[i])
            : kSkipped;
    weight[i] =
        value >= threshold ? std::exp((value - maximum) / temperature) : 0;
  }
  double total = 0;
  for (std::size_t i = 0; i < size; ++i)
    total += weight[i];
  if (!(total > 0) || !std::isfinite(total))
    throw std::runtime_error("logit softmax normalization failed");
  std::size_t first = size, second = size;
  for (std::size_t i = 0; i < size; ++i) {
    if (weight[i] / total == 0)
      continue;
    if (first == size) {
      first = i;
    } else {
      second = i;
      break;
    }
  }
  if (first == size)
    throw std::logic_error("sampling distribution is empty");
  if (second == size)
    return static_cast<TokenId>(first);
  double sample = Uniform(rng_state);
  std::size_t last = first;
  for (std::size_t i = first; i < size; ++i) {
    const double value = weight[i] / total;
    if (value == 0)
      continue;
    sample -= value;
    if (sample < 0.0)
      return static_cast<TokenId>(i);
    last = i;
  }
  return static_cast<TokenId>(last);
}

std::vector<Probability> LinearDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  std::vector<Probability> candidates;
  candidates.reserve(logits.size());
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i]))
      continue;
    const double value =
        penalties.empty() ? static_cast<double>(logits[i])
                          : AdjustedLogit(config, penalties,
                                          static_cast<TokenId>(i), logits[i]);
    if (!std::isfinite(value))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    maximum = std::max(maximum, value);
    candidates.push_back({static_cast<TokenId>(i), value});
  }
  if (candidates.empty())
    throw std::runtime_error("logit distribution contains no finite values");
  const double threshold =
      config.min_p > 0
          ? maximum + static_cast<double>(config.temperature) *
                          std::log(static_cast<double>(config.min_p))
          : -std::numeric_limits<double>::infinity();
  double total = 0;
  for (auto& candidate : candidates) {
    candidate.value =
        candidate.value >= threshold
            ? std::exp((candidate.value - maximum) / config.temperature)
            : 0;
    total += candidate.value;
  }
  return NormalizeTotal(std::move(candidates), total);
}

std::vector<Probability> SelectedDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  LogitRowScratch scratch;
  std::vector<Probability> candidates;
  const LogitRow row(logits, config, penalties, &scratch);
  const std::size_t minimum_keep = std::max<std::size_t>(config.min_keep, 1);
  std::optional<std::size_t> top_p_keep;
  if (config.top_k > 0) {
    row.Collect(
        std::min(logits.size(),
                 std::max<std::size_t>(static_cast<std::size_t>(config.top_k),
                                       minimum_keep)),
        &candidates);
  } else if (config.top_p < 1.0F && logits.size() > 1024) {
    top_p_keep = SelectTopP(row, config, &candidates);
  } else {
    row.Collect(logits.size(), &candidates);
  }
  FilterSelected(candidates, config, top_p_keep);
  return SelectedEntries(std::move(candidates), config);
}

std::vector<Probability> DistributionFromCandidates(
    std::span<const LogitCandidate> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  std::vector<Probability> candidates;
  candidates.reserve(logits.size());
  for (const auto& candidate : logits) {
    if (!std::isfinite(candidate.value))
      continue;
    const double adjusted =
        AdjustedLogit(config, penalties, candidate.token, candidate.value);
    if (!std::isfinite(adjusted))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    candidates.push_back({candidate.token, adjusted});
  }
  if (candidates.empty())
    throw std::runtime_error("logit distribution contains no finite values");
  const auto keep =
      std::min(candidates.size(),
               std::max<std::size_t>(
                   config.top_k, std::max<std::size_t>(config.min_keep, 1)));
  std::partial_sort(candidates.begin(), candidates.begin() + keep,
                    candidates.end(), IsBetterProbability);
  candidates.resize(keep);
  FilterSelected(candidates, config);
  return SelectedEntries(std::move(candidates), config);
}

std::optional<std::vector<Probability>> ConstrainedCandidates(
    std::span<const LogitCandidate> logits, std::size_t unpenalized_count,
    std::size_t vocabulary, const Allows& allows, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  const std::size_t keep =
      std::max<std::size_t>(static_cast<std::size_t>(config.top_k),
                            std::max<std::size_t>(config.min_keep, 1));
  bool saw_empty = false;
  double floor_logit = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < unpenalized_count; ++i) {
    if (logits[i].token == UINT32_MAX || !std::isfinite(logits[i].value)) {
      saw_empty = true;
      break;
    }
    floor_logit = std::min(floor_logit, static_cast<double>(logits[i].value));
  }
  if (saw_empty)
    floor_logit = -std::numeric_limits<double>::infinity();
  std::vector<Probability> candidates;
  candidates.reserve(std::min<std::size_t>(logits.size(), 128));
  for (const auto& c : logits) {
    if (c.token == UINT32_MAX || !std::isfinite(c.value))
      continue;
    if (c.token >= vocabulary)
      throw std::invalid_argument("invalid compact token ID");
    const double adjusted =
        penalties.empty() ? static_cast<double>(c.value)
                          : AdjustedLogit(config, penalties, c.token, c.value);
    if (!saw_empty && std::isfinite(adjusted) && adjusted <= floor_logit)
      continue;
    if (!allows(c.token))
      continue;
    if (!std::isfinite(adjusted))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    candidates.push_back({c.token, adjusted});
  }
  if (candidates.empty() || (!saw_empty && candidates.size() < keep))
    return std::nullopt;
  const auto final_keep = std::min(candidates.size(), keep);
  std::partial_sort(
      candidates.begin(),
      candidates.begin() + static_cast<std::ptrdiff_t>(final_keep),
      candidates.end(), IsBetterProbability);
  candidates.resize(final_keep);
  FilterSelected(candidates, config);
  return SelectedEntries(std::move(candidates), config);
}

std::vector<Probability> DistributionConstrainedTopK(
    std::span<const float> logits, const Allows& allows,
    const SamplingConfig& config, std::span<const TokenPenalty> penalties) {
  const std::size_t limit = std::min(
      logits.size(),
      std::max<std::size_t>(static_cast<std::size_t>(config.top_k),
                            std::max<std::size_t>(config.min_keep, 1)));
  std::vector<Probability> heap;
  heap.reserve(limit);
  auto penalty = penalties.begin();
  for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
    const std::size_t end = std::min(begin + kSkipBlock, logits.size());
    while (penalty != penalties.end() && penalty->token < begin)
      ++penalty;
    if (heap.size() == limit &&
        (penalty == penalties.end() || penalty->token >= end)) {
      const float maximum = BlockMaximum(logits.subspan(begin, end - begin));
      if (static_cast<double>(maximum) <= heap.front().value)
        continue;
    }
    for (std::size_t index = begin; index < end; ++index) {
      if (!std::isfinite(logits[index]))
        continue;
      while (penalty != penalties.end() && penalty->token < index)
        ++penalty;
      const double adjusted =
          penalty != penalties.end() && penalty->token == index
              ? Penalize(logits[index], config, *penalty)
              : static_cast<double>(logits[index]);
      const auto token = static_cast<TokenId>(index);
      if (heap.size() == limit && std::isfinite(adjusted) &&
          !IsBetterProbability({token, adjusted}, heap.front()))
        continue;
      if (!allows(token))
        continue;
      if (!std::isfinite(adjusted))
        throw std::runtime_error(
            "sampling penalties produced a non-finite logit");
      const auto worse = [](const Probability& a, const Probability& b) {
        return IsBetterProbability(a, b);
      };
      if (heap.size() < limit) {
        heap.push_back({token, adjusted});
        if (heap.size() == limit)
          std::make_heap(heap.begin(), heap.end(), worse);
      } else {
        std::pop_heap(heap.begin(), heap.end(), worse);
        heap.back() = {token, adjusted};
        std::push_heap(heap.begin(), heap.end(), worse);
      }
    }
  }
  if (heap.empty())
    throw std::runtime_error("logit distribution contains no finite values");
  std::sort(heap.begin(), heap.end(), IsBetterProbability);
  FilterSelected(heap, config);
  return SelectedEntries(std::move(heap), config);
}

std::vector<float> ConstrainedLogits(std::span<const float> logits,
                                     std::span<const TokenId> ids,
                                     std::span<const std::uint8_t> mask) {
  std::vector<float> masked(logits.begin(), logits.end());
  for (std::size_t i = 0; i < masked.size(); ++i) {
    const auto token = ids.empty() ? i : ids[i];
    if (token >= mask.size())
      throw std::invalid_argument("invalid compact token ID");
    if (!mask[token])
      masked[i] = -std::numeric_limits<float>::infinity();
  }
  return masked;
}

std::uint64_t NextRandom(std::uint64_t* state) {
  if (state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  std::uint64_t value = *state;
  if (value == 0) {
    value = UINT64_C(0x9e3779b97f4a7c15);
  }
  value ^= value >> 12U;
  value ^= value << 25U;
  value ^= value >> 27U;
  *state = value;
  return value * UINT64_C(0x2545f4914f6cdd1d);
}

double Uniform(std::uint64_t* state) {
  const std::uint64_t value = NextRandom(state);
  return static_cast<double>(value >> 11U) * 0x1.0p-53;
}

}  // namespace gufo::sampling::reference
