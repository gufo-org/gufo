// Differential test of the Rust token sampler (src/runtime/sampling/
// logit_sampler) against a frozen copy of the C++ it replaced
// (sampling_reference.hpp): a seeded grid of logit rows, deterministic
// mutations, configurations and seeds runs through the public sampling API
// and through the reference, and every token, probability bit pattern, RNG
// state, exception type and message must match.
//
// The reference's numeric functions are frozen; the SamplerState dispatch
// that picks one of them (Distribution, Sample, CompactDistribution,
// TryFromCandidates below) is rewritten here over the live SamplerState's
// public state, following the replaced C++ branch for branch, because that
// request state stayed in C++.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/runtime/sampling/sampling_reference.hpp"

namespace {

namespace live = gufo::sampling;
namespace ref = gufo::sampling::reference;
using live::ConstraintVocabulary;
using live::JsonConstraint;
using live::LogitCandidate;
using live::Probability;
using live::SamplerState;
using live::SamplingConfig;
using live::TokenConstraint;
using live::TokenId;
using live::TokenPenalty;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

std::uint64_t seed_state = 0x243F6A8885A308D3ULL;
std::uint64_t Next() {
  seed_state ^= seed_state << 13;
  seed_state ^= seed_state >> 7;
  seed_state ^= seed_state << 17;
  return seed_state;
}
double Unit() {
  return static_cast<double>(Next() >> 11) * 0x1.0p-53;
}
std::size_t Below(std::size_t n) {
  return static_cast<std::size_t>(Next() % n);
}

std::size_t compared = 0;

// --- Outcomes: a value's exact bits, or the exception it threw. ----------

std::string Hex(std::uint64_t value) {
  char text[24];
  std::snprintf(text, sizeof(text), "%016llx",
                static_cast<unsigned long long>(value));
  return text;
}

std::string Bits(double value) {
  return Hex(std::bit_cast<std::uint64_t>(value));
}

std::string Text(std::span<const Probability> entries) {
  std::string text = "n=" + std::to_string(entries.size());
  for (const auto& entry : entries)
    text += " " + std::to_string(entry.token) + ":" + Bits(entry.value);
  return text;
}

std::string Text(const live::SamplingDistribution& distribution) {
  return Text(distribution.entries());
}

std::string Text(const std::vector<Probability>& entries) {
  return Text(std::span<const Probability>(entries));
}

std::string Text(TokenId token) {
  return "token " + std::to_string(token);
}

std::string Text(const std::optional<live::TokenLogprobs>& logprobs) {
  if (!logprobs)
    return "none";
  std::string text = std::to_string(logprobs->selected.token) + ":" +
                     Bits(logprobs->selected.logprob);
  for (const auto& entry : logprobs->top)
    text += " " + std::to_string(entry.token) + ":" + Bits(entry.logprob);
  return text;
}

template<typename F>
std::string Outcome(F&& body) {
  try {
    return std::forward<F>(body)();
  } catch (const std::invalid_argument& error) {
    return std::string("invalid_argument: ") + error.what();
  } catch (const std::out_of_range& error) {
    return std::string("out_of_range: ") + error.what();
  } catch (const std::logic_error& error) {
    return std::string("logic_error: ") + error.what();
  } catch (const std::overflow_error& error) {
    return std::string("overflow_error: ") + error.what();
  } catch (const std::runtime_error& error) {
    return std::string("runtime_error: ") + error.what();
  } catch (const std::bad_alloc&) {
    return "bad_alloc";
  }
}

template<typename Live, typename Reference>
void Same(const char* what, Live&& actual, Reference&& expected) {
  const std::string want = Outcome(std::forward<Reference>(expected));
  const std::string got = Outcome(std::forward<Live>(actual));
  ++compared;
  if (got != want) {
    std::fprintf(stderr, "FAILED: %s differs from the C++ reference\n", what);
    std::fprintf(stderr, "  reference: %.400s\n  rust:      %.400s\n",
                 want.c_str(), got.c_str());
    std::exit(1);
  }
}

// --- The frozen SamplerState dispatch over the live request state. -------

std::vector<std::uint8_t> Mask(const SamplerState& state, std::size_t size) {
  std::vector<std::uint8_t> mask(size);
  for (std::size_t token = 0; token < size; ++token)
    mask[token] = state.AllowsToken(static_cast<TokenId>(token)) ? 1 : 0;
  return mask;
}

std::vector<Probability> Single(TokenId token) {
  return ref::NormalizeTotal({{token, 1.0}}, 1.0);
}

std::vector<Probability> UnconstrainedDistribution(
    const SamplingConfig& config, std::span<const TokenPenalty> penalties,
    std::span<const float> logits) {
  config.Validate();
  if (logits.empty() || logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  if (config.temperature == 0)
    return Single(ref::SampleGreedy(logits, config, penalties));
  const bool needs_floor = config.min_p > 0 && config.min_keep > 1;
  if (config.top_k == 0 && config.top_p == 1 && !needs_floor)
    return ref::LinearDistribution(logits, config, penalties);
  return ref::SelectedDistribution(logits, config, penalties);
}

std::vector<Probability> Distribution(const SamplerState& state,
                                      std::span<const float> logits) {
  const auto& config = state.config();
  const auto penalties = state.penalties();
  if (config.constraint) {
    const std::size_t vocabulary = config.constraint->vocabulary->size();
    if (config.temperature == 0.0F) {
      config.Validate();
      const auto mask = Mask(state, vocabulary);
      if (logits.size() != mask.size())
        throw std::invalid_argument(
            "JSON constraint vocabulary differs from logits");
      return Single(
          ref::SampleConstrainedGreedy(logits, mask, config, penalties));
    }
    if (config.top_k > 0) {
      config.Validate();
      if (logits.empty() || logits.size() > std::numeric_limits<TokenId>::max())
        throw std::invalid_argument("invalid sampling vocabulary size");
      if (logits.size() != vocabulary)
        throw std::invalid_argument(
            "JSON constraint vocabulary differs from logits");
      return ref::DistributionConstrainedTopK(
          logits, [&](TokenId token) { return state.AllowsToken(token); },
          config, penalties);
    }
  }
  if (state.NeedsConstraintMask()) {
    const auto mask = Mask(state, config.constraint->vocabulary->size());
    if (logits.size() != mask.size())
      throw std::invalid_argument(
          "JSON constraint vocabulary differs from logits");
    const auto masked = ref::ConstrainedLogits(logits, {}, mask);
    return UnconstrainedDistribution(config, penalties, masked);
  }
  return UnconstrainedDistribution(config, penalties, logits);
}

TokenId Sample(const SamplerState& state, std::span<const float> logits,
               std::uint64_t* rng) {
  const auto& config = state.config();
  config.Validate();
  if (logits.empty())
    throw std::invalid_argument("cannot sample an empty logit distribution");
  if (config.constraint) {
    const auto distribution = Distribution(state, logits);
    return config.temperature == 0 ? distribution.front().token
                                   : ref::Sample(distribution, rng);
  }
  if (config.temperature == 0.0F)
    return ref::SampleGreedy(logits, config, state.penalties());
  const bool needs_floor = config.min_p > 0 && config.min_keep > 1;
  if (config.top_k == 0 && config.top_p == 1 && !needs_floor)
    return ref::SampleLinearRow(logits, config, state.penalties(), rng);
  return ref::Sample(Distribution(state, logits), rng);
}

std::vector<Probability> CompactDistribution(const SamplerState& state,
                                             std::span<const float> logits,
                                             std::span<const TokenId> ids) {
  if (state.NeedsConstraintMask()) {
    const auto mask =
        Mask(state, state.config().constraint->vocabulary->size());
    if (ids.size() != logits.size())
      throw std::invalid_argument(
          "JSON constraint vocabulary differs from logits");
    const auto masked = ref::ConstrainedLogits(logits, ids, mask);
    auto unconstrained = state.WithoutConstraint();
    return CompactDistribution(unconstrained, masked, ids);
  }
  if (logits.size() != ids.size())
    throw std::invalid_argument("compact logits and token IDs differ in size");
  std::vector<TokenPenalty> penalties;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    for (const auto& penalty : state.penalties()) {
      if (penalty.token == ids[i]) {
        auto remapped = penalty;
        remapped.token = static_cast<TokenId>(i);
        penalties.push_back(remapped);
      }
    }
  }
  return ref::DistributionWithPenalties(logits, state.config(), penalties);
}

std::vector<Probability> FromCandidates(const SamplerState& state,
                                        std::span<const LogitCandidate> c) {
  const auto& config = state.config();
  config.Validate();
  if (config.temperature <= 0 || config.top_k <= 0 ||
      state.NeedsConstraintMask())
    throw std::invalid_argument("compact target requires unconstrained top-k");
  return ref::DistributionFromCandidates(c, config, state.penalties());
}

std::optional<std::vector<Probability>> TryFromCandidates(
    const SamplerState& state, std::span<const LogitCandidate> c,
    std::size_t unpenalized_count) {
  const auto& config = state.config();
  config.Validate();
  if (config.temperature <= 0.0F || config.top_k <= 0)
    return std::nullopt;
  if (!config.constraint)
    return FromCandidates(state, c);
  if (unpenalized_count == 0 || c.size() < unpenalized_count)
    return std::nullopt;
  return ref::ConstrainedCandidates(
      c, unpenalized_count, config.constraint->vocabulary->size(),
      [&](TokenId token) { return state.AllowsToken(token); }, config,
      state.penalties());
}

std::string Text(const std::optional<std::vector<Probability>>& entries) {
  return entries ? Text(*entries) : "none";
}

std::string Text(const std::optional<live::SamplingDistribution>& d) {
  return d ? Text(*d) : "none";
}

// --- The grid. -----------------------------------------------------------

std::vector<float> Row(std::size_t vocab, int kind) {
  std::vector<float> row(vocab);
  for (auto& value : row) {
    switch (kind) {
      case 0:
        value = static_cast<float>((Unit() - 0.5) * 10.0);
        break;
      case 1:
        value = static_cast<float>(std::floor(Unit() * 8.0) / 4.0);
        break;
      case 2:
        value = 0.0F;
        break;
      case 3:
        value = static_cast<float>((Unit() - 0.5) * 1e30);
        break;
      case 4:
        value = static_cast<float>((Unit() - 0.5) * 1e-6);
        break;
      default:
        value = static_cast<float>((Unit() - 0.5) * 6.0);
        break;
    }
  }
  if (kind == 0 || kind == 5)
    for (int i = 0; i < 40; ++i)
      row[Below(vocab)] += static_cast<float>(6.0 + Unit() * 8.0);
  if (kind == 6) {
    for (auto& value : row)
      if (Below(3) == 0)
        value = -kInf;
    for (int i = 0; i < 5; ++i)
      row[Below(vocab)] = kNan;
    row[Below(vocab)] = -0.0F;
  }
  if (kind == 7) {
    row[Below(vocab)] = kInf;
    row[Below(vocab)] = kNan;
  }
  return row;
}

/// A deterministic mutation between steps: a new maximum, a tie with the
/// maximum, a signed zero, or a non-finite value.
void Mutate(std::vector<float>& row) {
  const std::size_t at = Below(row.size());
  float maximum = -kInf;
  for (const float value : row)
    maximum = value > maximum ? value : maximum;
  switch (Below(6)) {
    case 0:
      row[at] = std::isfinite(maximum) ? maximum : 1.0F;
      break;
    case 1:
      row[at] = std::isfinite(maximum) ? maximum + 1.0F : 2.0F;
      break;
    case 2:
      row[at] = -0.0F;
      break;
    case 3:
      row[at] = -kInf;
      break;
    case 4:
      row[at] = kNan;
      break;
    default:
      break;
  }
}

SamplingConfig RandomConfig() {
  SamplingConfig config;
  const float temperatures[] = {0.0F, 0.0F, 0.3F,  0.7F,
                                1.0F, 1.5F, 1e-5F, 2e4F};
  config.temperature = temperatures[Below(8)];
  const std::int32_t top_ks[] = {0, 0, 1, 5, 40, 200};
  config.top_k = top_ks[Below(6)];
  const float top_ps[] = {1.0F, 1.0F, 0.0F, 0.5F, 0.9F, 0.95F, 0.999F};
  config.top_p = top_ps[Below(7)];
  const float min_ps[] = {0.0F, 0.0F, 0.05F, 0.3F, 1.0F};
  config.min_p = min_ps[Below(5)];
  const std::size_t keeps[] = {0, 0, 1, 3, 100};
  config.min_keep = keeps[Below(5)];
  config.seed = static_cast<std::int64_t>(Below(1000));
  switch (Below(5)) {
    case 0:
      config.repeat_penalty = 1.1F;
      config.presence_penalty = 0.5F;
      config.frequency_penalty = 0.5F;
      break;
    case 1:
      config.repeat_penalty = 0.8F;
      break;
    case 2:
      config.frequency_penalty = -1.5F;
      break;
    default:
      break;
  }
  if (Below(4) == 0)
    config.repeat_last_n = 0;
  if (Below(3) == 0)
    config.logprobs = static_cast<std::uint32_t>(Below(21));
  return config;
}

void Draft(std::size_t vocab, std::vector<TokenId>* ids,
           std::vector<float>* probabilities) {
  for (int i = 0; i < 6; ++i) {
    ids->push_back(static_cast<TokenId>(Below(vocab)));
    probabilities->push_back(static_cast<float>(Unit() * 0.4));
  }
  // One token drafted three times with widely spread values, in either
  // order: its sum depends on the order of the additions.
  const auto repeated = static_cast<TokenId>(Below(vocab));
  const float spread[] = {0.3F, 1e-9F, 1e-9F};
  const bool reversed = Below(2) == 0;
  for (int i = 0; i < 3; ++i) {
    ids->push_back(repeated);
    probabilities->push_back(spread[reversed ? 2 - i : i]);
  }
  if (Below(10) == 0)
    (*probabilities)[0] = -1.0F;
  if (Below(10) == 0)
    probabilities->pop_back();
}

/// Steps one request: compares every API on the live state, then accepts
/// the sampled token.
void Step(SamplerState& state, std::vector<float>& row) {
  const std::size_t vocab = row.size();
  Same(
      "Distribution", [&] { return Text(state.Distribution(row)); },
      [&] { return Text(Distribution(state, row)); });
  std::uint64_t rng = state.rng_state();
  const std::string expected = Outcome([&] {
    const auto token = Sample(state, row, &rng);
    return Text(token) + " " + Hex(rng);
  });
  std::optional<TokenId> sampled;
  Same(
      "Sample",
      [&] {
        sampled = state.Sample(row);
        return Text(*sampled) + " " + Hex(state.rng_state());
      },
      [&] { return expected; });
  if (sampled && state.config().logprobs) {
    Same(
        "CollectLogprobs",
        [&] {
          return Text(
              live::CollectLogprobs(row, *sampled, state.config().logprobs));
        },
        [&] {
          return Text(
              ref::CollectLogprobs(row, *sampled, state.config().logprobs));
        });
  }
  std::vector<TokenId> ids;
  std::vector<float> probabilities;
  Draft(vocab, &ids, &probabilities);
  Same(
      "SampleResidual",
      [&] {
        auto copy = state;
        const auto token = copy.SampleResidual(row, ids, probabilities);
        return Text(token) + " " + Hex(copy.rng_state());
      },
      [&] {
        std::uint64_t r = state.rng_state();
        const auto token = ref::SampleResidual(Distribution(state, row), ids,
                                               probabilities, &r);
        return Text(token) + " " + Hex(r);
      });
  std::vector<float> compact;
  std::vector<TokenId> compact_ids;
  const std::size_t wanted = 1 + Below(50);
  for (std::size_t i = 0; i < wanted && i < vocab; ++i) {
    const auto id = static_cast<TokenId>(Below(vocab));
    if (std::ranges::find(compact_ids, id) != compact_ids.end())
      continue;
    compact_ids.push_back(id);
    compact.push_back(row[id]);
  }
  Same(
      "Distribution(token_ids)",
      [&] { return Text(state.Distribution(compact, compact_ids)); },
      [&] { return Text(CompactDistribution(state, compact, compact_ids)); });
  std::vector<LogitCandidate> candidates;
  for (std::size_t i = 0; i < compact.size(); ++i)
    candidates.push_back({compact_ids[i], compact[i]});
  if (!state.config().constraint) {
    Same(
        "DistributionFromCandidates",
        [&] { return Text(state.DistributionFromCandidates(candidates)); },
        [&] { return Text(FromCandidates(state, candidates)); });
    Same(
        "TryDistributionFromCandidates",
        [&] {
          return Text(state.TryDistributionFromCandidates(candidates,
                                                          candidates.size()));
        },
        [&] {
          return Text(TryFromCandidates(state, candidates, candidates.size()));
        });
  }
  if (sampled)
    state.Accept(*sampled);
  Mutate(row);
}

void Unconstrained(std::size_t vocab, int kind,
                   const SamplingConfig& config = RandomConfig()) {
  auto row = Row(vocab, kind);
  std::vector<TokenId> prompt(Below(80));
  for (auto& token : prompt)
    token = static_cast<TokenId>(Below(vocab));
  SamplerState state(config, prompt);
  const int steps = vocab > 50000 ? 2 : 4;
  for (int step = 0; step < steps; ++step)
    Step(state, row);
  const std::vector<TokenId> generated(state.history().begin(),
                                       state.history().end());
  Same(
      "BuildDistribution",
      [&] {
        return Text(live::BuildDistribution(row, config, prompt, generated));
      },
      [&] {
        return Text(ref::BuildDistribution(row, config, prompt, generated));
      });
}

void FreeFunctions(std::size_t vocab) {
  const auto row = Row(vocab, static_cast<int>(Below(8)));
  const float temperature =
      Below(3) == 0 ? 0.0F : static_cast<float>(0.1 + Unit() * 2);
  const std::uint64_t seed = Next();
  Same(
      "SampleLogits",
      [&] {
        std::uint64_t rng = seed;
        const auto token = live::SampleLogits(row, temperature, &rng);
        return Text(token) + " " + Hex(rng);
      },
      [&] {
        SamplingConfig config;
        config.temperature = temperature;
        config.seed = 0;
        const SamplerState sampler(config);
        std::uint64_t rng = seed;
        const auto token = Sample(sampler, row, &rng);
        return Text(token) + " " + Hex(rng);
      });
  SamplingConfig plain;
  plain.temperature = temperature;
  std::vector<TokenId> ids;
  std::vector<float> probabilities;
  Draft(vocab, &ids, &probabilities);
  Same(
      "SampleResidual(free)",
      [&] {
        std::uint64_t rng = seed;
        const auto token =
            live::SampleResidual(row, temperature, ids, probabilities, &rng);
        return Text(token) + " " + Hex(rng);
      },
      [&] {
        std::uint64_t rng = seed;
        const auto token =
            ref::SampleResidual(ref::BuildDistribution(row, plain, {}, {}), ids,
                                probabilities, &rng);
        return Text(token) + " " + Hex(rng);
      });
  const auto selected = static_cast<TokenId>(Below(vocab + 1));
  const auto count = static_cast<std::uint32_t>(Below(22));
  Same(
      "CollectLogprobs(free)",
      [&] { return Text(live::CollectLogprobs(row, selected, count)); },
      [&] { return Text(ref::CollectLogprobs(row, selected, count)); });
  // SamplingDistribution's public constructor, Sample and SampleResidual.
  std::vector<Probability> entries;
  const std::size_t n = Below(6);
  for (std::size_t i = 0; i < n; ++i)
    entries.push_back({static_cast<TokenId>(Below(8)), Below(7) == 0 ? -1.0
                                                       : Below(5) == 0
                                                           ? 0.0
                                                           : Unit() * 3});
  const std::uint64_t draw = Below(4) == 0 ? 0 : Next();
  const std::vector<TokenId> draft_ids{
      entries.empty() ? TokenId{0} : entries[0].token, 3, 3};
  const std::vector<float> draft{0.3F, 0.2F, 0.1F};
  Same(
      "SamplingDistribution",
      [&] {
        const live::SamplingDistribution d(entries);
        std::uint64_t r = draw;
        const auto first = d.Sample(&r);
        const auto second = d.SampleResidual(draft_ids, draft, &r);
        return Text(d) + " " + Text(first) + " " + Text(second) + " " + Hex(r);
      },
      [&] {
        const auto d = ref::Normalize(entries);
        std::uint64_t r = draw;
        const auto first = ref::Sample(d, &r);
        const auto second = ref::SampleResidual(d, draft_ids, draft, &r);
        return Text(d) + " " + Text(first) + " " + Text(second) + " " + Hex(r);
      });
  Same(
      "SamplingDistribution(no rng)",
      [&] {
        const live::SamplingDistribution d(entries);
        return Text(d.Sample(nullptr));
      },
      [&] { return Text(ref::Sample(ref::Normalize(entries), nullptr)); });
  Same(
      "NextRandom/Uniform",
      [&] {
        std::uint64_t s = draw;
        const auto a = live::NextRandom(&s);
        const auto u = live::Uniform(&s);
        return Hex(a) + " " + Bits(u) + " " + Hex(s);
      },
      [&] {
        std::uint64_t s = draw;
        const auto a = ref::NextRandom(&s);
        const auto u = ref::Uniform(&s);
        return Hex(a) + " " + Bits(u) + " " + Hex(s);
      });
}

void Constrained(int trial) {
  static const std::vector<std::string> fragments{
      "{",     "}", "\"x\"", ":",        "1",       "2",       "true",
      "false", ",", " ",     "\"",       "a",       "{\"x\":", "null",
      "[",     "]", "prose", "</think>", "thinking"};
  const std::size_t vocab = 64 + Below(1500);
  std::vector<std::string> pieces(vocab);
  for (std::size_t i = 0; i + 1 < vocab; ++i)
    pieces[i] = fragments[Below(fragments.size())];
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar =
      trial % 2 == 0 ? JsonConstraint::Object()
                     : JsonConstraint::WithReasoning(JsonConstraint::Object());
  binding->vocabulary =
      std::make_shared<ConstraintVocabulary>(vocab, [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i + 1 == vocab};
      });
  SamplingConfig config = RandomConfig();
  config.logprobs.reset();
  config.constraint = binding;
  auto row = Row(vocab, static_cast<int>(Below(7)));
  std::vector<TokenId> prompt(Below(40));
  for (auto& token : prompt)
    token = static_cast<TokenId>(Below(vocab));
  SamplerState state(config, prompt);
  for (int step = 0; step < 3; ++step) {
    if (Below(2) == 0)
      static_cast<void>(state.NeedsConstraintMask());
    Step(state, row);
    // The GPU candidate layout: the 64 best unpenalized logits, then every
    // penalized token with its raw logit.
    std::vector<bool> penalized(vocab, false);
    for (const auto& penalty : state.penalties())
      penalized[penalty.token] = true;
    std::vector<LogitCandidate> pool;
    for (TokenId t = 0; t < vocab; ++t)
      if (!penalized[t])
        pool.push_back({t, std::isfinite(row[t]) ? row[t] : -kInf});
    std::stable_sort(pool.begin(), pool.end(),
                     [](auto a, auto b) { return a.value > b.value; });
    std::vector<LogitCandidate> candidates;
    for (std::size_t i = 0; i < 64; ++i)
      candidates.push_back(i < pool.size() && std::isfinite(pool[i].value)
                               ? pool[i]
                               : LogitCandidate{UINT32_MAX, -kInf});
    for (const auto& penalty : state.penalties())
      candidates.push_back({penalty.token, row[penalty.token]});
    Same(
        "TryDistributionFromCandidates(grammar)",
        [&] {
          return Text(state.TryDistributionFromCandidates(candidates, 64));
        },
        [&] { return Text(TryFromCandidates(state, candidates, 64)); });
  }
}

/// The worker-thread whole-row paths at full vocabulary, deterministically:
/// every temperature, min-p and penalty combination.
void WholeRows() {
  for (const float temperature : {0.7F, 1.0F}) {
    for (const float min_p : {0.0F, 0.05F}) {
      for (const bool penalties : {false, true}) {
        SamplingConfig config;
        config.temperature = temperature;
        config.min_p = min_p;
        config.seed = 7;
        if (penalties) {
          config.repeat_penalty = 1.1F;
          config.presence_penalty = 0.5F;
          config.frequency_penalty = 0.5F;
        }
        Unconstrained(151936, 0, config);
      }
    }
  }
}

/// Temperatures at the edges of the approximate softmax-sum range.
void TemperatureEdges() {
  for (const float temperature :
       {1e-4F, std::nextafter(1e-4F, 0.0F), 1e4F,
        std::nextafter(1e4F, std::numeric_limits<float>::infinity())}) {
    for (const float top_p : {0.5F, 0.95F}) {
      for (int kind = 0; kind < 8; ++kind) {
        SamplingConfig config;
        config.temperature = temperature;
        config.top_p = top_p;
        config.seed = 3;
        Unconstrained(5000, kind, config);
      }
    }
  }
}

// Allocation failures injected while the grammar or an output callback runs
// inside Rust must reach the caller as the original exception.
struct InjectedFailure : std::bad_alloc {
  [[nodiscard]] const char* what() const noexcept override {
    return "injected allocation failure";
  }
};
std::atomic<std::size_t> fail_countdown{0};
std::atomic<std::size_t> allocations{0};
std::atomic<bool> counting{false};
std::atomic<std::size_t> failed_size{0};

std::shared_ptr<TokenConstraint> ObjectConstraint(std::size_t vocab) {
  static const std::vector<std::string> fragments{
      "{", "}", "\"x\"", ":", "1", " ", "\"", "a", "{\"x\":", "null", ","};
  std::vector<std::string> pieces(vocab);
  for (std::size_t i = 0; i + 1 < vocab; ++i)
    pieces[i] = fragments[Below(fragments.size())];
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary =
      std::make_shared<ConstraintVocabulary>(vocab, [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i + 1 == vocab};
      });
  return binding;
}

/// Counts the allocations of a clean `call` (the sampler call alone), then
/// reruns it with the n-th failing, for n spread over all of them and for
/// each of the last eight. Every failure must surface as the injected
/// exception, a run past the last allocation must equal `clean`, and the
/// last allocation must be the output callback's (EntrySink::Append
/// inserting the `entries` results, which runs after every grammar query).
template<typename Call>
void Injected(const char* what, const std::string& clean, std::size_t entries,
              Call&& call) {
  const auto run = [&](std::size_t n) -> std::optional<std::string> {
    failed_size = 0;
    fail_countdown = n;
    try {
      auto result = call();
      fail_countdown = 0;
      return Text(result);
    } catch (const InjectedFailure&) {
      fail_countdown = 0;
      return std::nullopt;
    } catch (const std::exception& error) {
      fail_countdown = 0;
      std::fprintf(stderr, "FAILED: %s turned an allocation failure into %s\n",
                   what, error.what());
      std::exit(1);
    }
  };
  allocations = 0;
  counting = true;
  static_cast<void>(call());
  counting = false;
  const std::size_t total = allocations;
  std::vector<std::size_t> points;
  for (std::size_t trial = 0; trial < 24; ++trial)
    points.push_back(1 + trial * total / 24);
  for (std::size_t back = 0; back < 8 && back < total; ++back)
    points.push_back(total - back);
  for (const std::size_t n : points) {
    if (run(n)) {
      std::fprintf(stderr, "FAILED: %s ignored allocation failure %zu of %zu\n",
                   what, n, total);
      std::exit(1);
    }
    if (n == total && failed_size != entries * sizeof(Probability)) {
      std::fprintf(stderr,
                   "FAILED: %s: the last allocation (%zu bytes) is not the "
                   "output callback's\n",
                   what, failed_size.load());
      std::exit(1);
    }
  }
  if (run(total + 1) != clean) {
    std::fprintf(stderr, "FAILED: %s differs after injected failures\n", what);
    std::exit(1);
  }
  ++compared;
}

void GrammarFailures() {
  constexpr std::size_t kVocab = 3000;
  const auto constraint = ObjectConstraint(kVocab);
  const auto row = Row(kVocab, 0);
  // A fresh state has no cached mask: top-k 200 queries the grammar token
  // by token and switches to the whole mask after 512 queries.
  SamplingConfig wide;
  wide.temperature = 0.7F;
  wide.top_k = 200;
  wide.seed = 5;
  wide.constraint = constraint;
  const SamplerState state(wide);
  Same(
      "Distribution(lazy grammar)",
      [&] { return Text(state.Distribution(row)); },
      [&] { return Text(Distribution(state, row)); });
  const auto expected = Distribution(state, row);
  Injected("Distribution(lazy grammar)", Text(expected), expected.size(),
           [&] { return state.Distribution(row); });
  // The GPU candidate layout: the 64 best logits; top-k 5 proves the
  // full-row top-k from them.
  SamplingConfig narrow = wide;
  narrow.top_k = 5;
  const SamplerState proven(narrow);
  std::vector<LogitCandidate> pool;
  for (TokenId t = 0; t < kVocab; ++t)
    pool.push_back({t, row[t]});
  std::stable_sort(pool.begin(), pool.end(),
                   [](auto a, auto b) { return a.value > b.value; });
  const std::vector<LogitCandidate> candidates(pool.begin(), pool.begin() + 64);
  const auto clean = TryFromCandidates(proven, candidates, 64);
  if (!clean) {
    std::fprintf(stderr, "FAILED: the grammar candidate case is not proven\n");
    std::exit(1);
  }
  Same(
      "TryDistributionFromCandidates(lazy grammar)",
      [&] {
        return Text(proven.TryDistributionFromCandidates(candidates, 64));
      },
      [&] { return Text(clean); });
  Injected("TryDistributionFromCandidates(lazy grammar)", Text(*clean),
           clean->size(), [&] {
             auto result = proven.TryDistributionFromCandidates(candidates, 64);
             return std::move(result).value();
           });
}

/// Out-of-vocabulary compact IDs under a grammar: masking a compact row and
/// the grammar candidate path both reject them.
void CompactTokens() {
  constexpr std::size_t kVocab = 500;
  SamplingConfig config;
  config.temperature = 0.7F;
  config.top_k = 5;
  config.seed = 9;
  config.constraint = ObjectConstraint(kVocab);
  const SamplerState state(config);
  const auto row = Row(kVocab, 0);
  const std::vector<TokenId> ids{3, 7, kVocab + 3, 11};
  const std::vector<float> compact{row[3], row[7], 1.0F, row[11]};
  const std::string rejected = "invalid_argument: invalid compact token ID";
  if (Outcome([&] { return Text(state.Distribution(compact, ids)); }) !=
          rejected ||
      Outcome([&] {
        return Text(state.TryDistributionFromCandidates(
            std::vector<LogitCandidate>{{1, 1.0F}, {kVocab + 1, 0.5F}}, 1));
      }) != rejected) {
    std::fprintf(stderr, "FAILED: out-of-vocabulary IDs were not rejected\n");
    std::exit(1);
  }
  Same(
      "Distribution(token_ids, out of vocabulary)",
      [&] { return Text(state.Distribution(compact, ids)); },
      [&] { return Text(CompactDistribution(state, compact, ids)); });
  std::vector<LogitCandidate> candidates;
  for (TokenId t = 0; t < 64; ++t)
    candidates.push_back({t, row[t]});
  candidates.push_back({kVocab + 1, 0.5F});
  Same(
      "TryDistributionFromCandidates(out of vocabulary)",
      [&] { return Text(state.TryDistributionFromCandidates(candidates, 64)); },
      [&] { return Text(TryFromCandidates(state, candidates, 64)); });
}

/// Two threads sample whole rows at the same time. Each pass runs on the
/// worker pool or, when the other thread holds it (or the machine has too
/// few cores for workers), alone; which one depends on timing, and both
/// must match the reference either way.
void ConcurrentWholeRows() {
  SamplingConfig config;
  config.temperature = 0.9F;
  config.seed = 11;
  const auto first = Row(151936, 0);
  const auto second = Row(151936, 5);
  std::string expected[2];
  for (int side = 0; side < 2; ++side) {
    SamplerState state(config);
    std::uint64_t rng = state.rng_state();
    const auto& row = side == 0 ? first : second;
    for (int step = 0; step < 8; ++step) {
      const auto token = Sample(state, row, &rng);
      expected[side] += Text(token) + " " + Hex(rng) + "\n";
    }
  }
  std::string got[2];
  const auto run = [&](int side) {
    SamplerState state(config);
    const auto& row = side == 0 ? first : second;
    for (int step = 0; step < 8; ++step) {
      const auto token = state.Sample(row);
      got[side] += Text(token) + " " + Hex(state.rng_state()) + "\n";
    }
  };
  std::thread other(run, 1);
  run(0);
  other.join();
  for (int side = 0; side < 2; ++side)
    Same(
        "Sample(concurrent whole rows)", [&] { return got[side]; },
        [&] { return expected[side]; });
}

}  // namespace

int main() {
  const std::size_t vocabs[] = {1,   2,    7,    63,   64,   65,
                                129, 1000, 1024, 1025, 3000, 5000};
  for (int i = 0; i < 1500; ++i)
    Unconstrained(vocabs[Below(std::size(vocabs))], static_cast<int>(Below(8)));
  for (int i = 0; i < 24; ++i)
    Unconstrained(40000 + Below(3) * 55968, static_cast<int>(Below(8)));
  for (int i = 0; i < 600; ++i)
    FreeFunctions(vocabs[Below(std::size(vocabs))]);
  for (int i = 0; i < 200; ++i)
    Constrained(i);
  WholeRows();
  TemperatureEdges();
  GrammarFailures();
  CompactTokens();
  ConcurrentWholeRows();
  std::printf("sampling parity: %zu comparisons\n", compared);
  return 0;
}

// Counts allocations down to an injected failure; see GrammarFailures.
// Not inlined, so GCC does not pair a call with a mismatched delete.
[[gnu::noinline]] void* operator new(std::size_t size) {
  if (counting)
    ++allocations;
  if (fail_countdown != 0 && --fail_countdown == 0) {
    failed_size = size;
    throw InjectedFailure();
  }
  if (void* memory = std::malloc(size == 0 ? 1 : size))
    return memory;
  throw std::bad_alloc();
}

[[gnu::noinline]] void operator delete(void* memory) noexcept {
  std::free(memory);
}

[[gnu::noinline]] void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}
