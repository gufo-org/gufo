// The Rust token sampler (src/runtime/sampling/logit_sampler) through the
// public sampling API, with recorded bit patterns: a seeded grid of logit
// rows, deterministic mutations, configurations and seeds, plus whole rows,
// temperature edges, grammar allocation failures and concurrent rows. Each
// API's outcomes (every token, probability bit pattern, RNG state,
// exception type and message) fold, in order, into a count and a 64-bit
// FNV-1a digest per API, which must equal one table in
// sampling_parity_expected.inc for this platform. The digests were recorded
// when every outcome matched the frozen copy of the C++ sampler the Rust one
// replaced, before that copy was retired.
//
// --record prints the counts and digests to pin instead of checking them;
// --dump FILE writes every outcome, so that two builds can be diffed to find
// the first one that changed.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace {

namespace live = gufo::sampling;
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

// Each API's count of outcomes and their digest, in order.
struct Digest {
  std::size_t count = 0;
  std::uint64_t hash = 0xcbf29ce484222325ULL;
};
std::map<std::string, Digest> digests;
std::ofstream dump;

void Fold(const char* what, const std::string& outcome) {
  auto& digest = digests[what];
  ++digest.count;
  for (const char c : outcome) {
    digest.hash ^= static_cast<unsigned char>(c);
    digest.hash *= 0x100000001b3ULL;
  }
  // A separator, so that outcomes cannot run together.
  digest.hash ^= 0xFF;
  digest.hash *= 0x100000001b3ULL;
  ++compared;
  if (dump.is_open())
    dump << what << '\t' << outcome << '\n';
}

template<typename Live>
void Pin(const char* what, Live&& actual) {
  Fold(what, Outcome(std::forward<Live>(actual)));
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
  Pin("Distribution", [&] { return Text(state.Distribution(row)); });
  std::optional<TokenId> sampled;
  Pin("Sample", [&] {
    sampled = state.Sample(row);
    return Text(*sampled) + " " + Hex(state.rng_state());
  });
  if (sampled && state.config().logprobs) {
    Pin("CollectLogprobs", [&] {
      return Text(
          live::CollectLogprobs(row, *sampled, state.config().logprobs));
    });
  }
  std::vector<TokenId> ids;
  std::vector<float> probabilities;
  Draft(vocab, &ids, &probabilities);
  Pin("SampleResidual", [&] {
    auto copy = state;
    const auto token = copy.SampleResidual(row, ids, probabilities);
    return Text(token) + " " + Hex(copy.rng_state());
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
  Pin("Distribution(token_ids)",
      [&] { return Text(state.Distribution(compact, compact_ids)); });
  std::vector<LogitCandidate> candidates;
  for (std::size_t i = 0; i < compact.size(); ++i)
    candidates.push_back({compact_ids[i], compact[i]});
  if (!state.config().constraint) {
    Pin("DistributionFromCandidates",
        [&] { return Text(state.DistributionFromCandidates(candidates)); });
    Pin("TryDistributionFromCandidates", [&] {
      return Text(
          state.TryDistributionFromCandidates(candidates, candidates.size()));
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
  Pin("BuildDistribution", [&] {
    return Text(live::BuildDistribution(row, config, prompt, generated));
  });
}

void FreeFunctions(std::size_t vocab) {
  const auto row = Row(vocab, static_cast<int>(Below(8)));
  const float temperature =
      Below(3) == 0 ? 0.0F : static_cast<float>(0.1 + Unit() * 2);
  const std::uint64_t seed = Next();
  Pin("SampleLogits", [&] {
    std::uint64_t rng = seed;
    const auto token = live::SampleLogits(row, temperature, &rng);
    return Text(token) + " " + Hex(rng);
  });
  SamplingConfig plain;
  plain.temperature = temperature;
  std::vector<TokenId> ids;
  std::vector<float> probabilities;
  Draft(vocab, &ids, &probabilities);
  Pin("SampleResidual(free)", [&] {
    std::uint64_t rng = seed;
    const auto token =
        live::SampleResidual(row, temperature, ids, probabilities, &rng);
    return Text(token) + " " + Hex(rng);
  });
  const auto selected = static_cast<TokenId>(Below(vocab + 1));
  const auto count = static_cast<std::uint32_t>(Below(22));
  Pin("CollectLogprobs(free)",
      [&] { return Text(live::CollectLogprobs(row, selected, count)); });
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
  Pin("SamplingDistribution", [&] {
    const live::SamplingDistribution d(entries);
    std::uint64_t r = draw;
    const auto first = d.Sample(&r);
    const auto second = d.SampleResidual(draft_ids, draft, &r);
    return Text(d) + " " + Text(first) + " " + Text(second) + " " + Hex(r);
  });
  Pin("SamplingDistribution(no rng)", [&] {
    const live::SamplingDistribution d(entries);
    return Text(d.Sample(nullptr));
  });
  Pin("NextRandom/Uniform", [&] {
    std::uint64_t s = draw;
    const auto a = live::NextRandom(&s);
    const auto u = live::Uniform(&s);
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
    Pin("TryDistributionFromCandidates(grammar)", [&] {
      return Text(state.TryDistributionFromCandidates(candidates, 64));
    });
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
  Pin("Distribution(lazy grammar)",
      [&] { return Text(state.Distribution(row)); });
  const auto expected = state.Distribution(row);
  Injected("Distribution(lazy grammar)", Text(expected),
           expected.entries().size(), [&] { return state.Distribution(row); });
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
  const auto clean = proven.TryDistributionFromCandidates(candidates, 64);
  if (!clean) {
    std::fprintf(stderr, "FAILED: the grammar candidate case is not proven\n");
    std::exit(1);
  }
  Pin("TryDistributionFromCandidates(lazy grammar)", [&] {
    return Text(proven.TryDistributionFromCandidates(candidates, 64));
  });
  Injected("TryDistributionFromCandidates(lazy grammar)", Text(*clean),
           clean->entries().size(), [&] {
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
  Pin("Distribution(token_ids, out of vocabulary)",
      [&] { return Text(state.Distribution(compact, ids)); });
  std::vector<LogitCandidate> candidates;
  for (TokenId t = 0; t < 64; ++t)
    candidates.push_back({t, row[t]});
  candidates.push_back({kVocab + 1, 0.5F});
  Pin("TryDistributionFromCandidates(out of vocabulary)", [&] {
    return Text(state.TryDistributionFromCandidates(candidates, 64));
  });
}

/// Two threads sample whole rows at the same time. Each pass runs on the
/// worker pool or, when the other thread holds it (or the machine has too
/// few cores for workers), alone; which one depends on timing, and both
/// must give the recorded outcomes either way.
void ConcurrentWholeRows() {
  SamplingConfig config;
  config.temperature = 0.9F;
  config.seed = 11;
  const auto first = Row(151936, 0);
  const auto second = Row(151936, 5);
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
    Pin("Sample(concurrent whole rows)", [&] { return got[side]; });
}

// One recorded API's outcome count and digest.
using Recorded = std::tuple<const char*, std::size_t, std::uint64_t>;
// The digests with one implementation of exp and log.
struct RecordedTable {
  const char* name;
  std::span<const Recorded> digests;
};

// The tables for this platform's C runtime, which CMake selects: exp and log
// differ between glibc and the MSVC CRT, and glibc picks an FMA or a baseline
// implementation from the CPU's features.
#include "sampling_parity_expected.inc"

// The digests that differ from a table, one line each.
std::vector<std::string> Mismatches(const RecordedTable& table) {
  std::vector<std::string> lines;
  std::map<std::string, Digest> expected;
  for (const auto& [what, count, hash] : table.digests)
    expected[what] = {count, hash};
  char line[512];
  for (const auto& [what, digest] : digests) {
    const auto found = expected.find(what);
    if (found != expected.end() && found->second.count == digest.count &&
        found->second.hash == digest.hash)
      continue;
    std::snprintf(line, sizeof(line),
                  "FAILED: %s: %zu outcomes with digest %016llx, expected "
                  "%zu with %016llx",
                  what.c_str(), digest.count,
                  static_cast<unsigned long long>(digest.hash),
                  found == expected.end() ? 0 : found->second.count,
                  static_cast<unsigned long long>(
                      found == expected.end() ? 0 : found->second.hash));
    lines.emplace_back(line);
  }
  for (const auto& [what, digest] : expected)
    if (!digests.contains(what))
      lines.push_back("FAILED: " + what + ": no outcomes");
  return lines;
}

}  // namespace

int main(int argc, char** argv) {
  const bool record = argc > 1 && std::string_view(argv[1]) == "--record";
  if (argc > 2 && std::string_view(argv[1]) == "--dump")
    dump.open(argv[2], std::ios::binary);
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
  dump.close();
  if (record) {
    for (const auto& [what, digest] : digests)
      std::printf("    {\"%s\", %zu, 0x%016llxULL},\n", what.c_str(),
                  digest.count, static_cast<unsigned long long>(digest.hash));
    return 0;
  }
  // The outcomes must match one table entirely; on failure, report against
  // the closest one.
  const RecordedTable* closest = nullptr;
  std::vector<std::string> failures;
  for (const auto& table : kTables) {
    auto lines = Mismatches(table);
    if (lines.empty()) {
      std::printf("sampling parity: %zu outcomes (%s)\n", compared, table.name);
      return 0;
    }
    if (closest == nullptr || lines.size() < failures.size()) {
      closest = &table;
      failures = std::move(lines);
    }
  }
  std::fprintf(stderr, "Closest recorded table: %s\n", closest->name);
  for (const auto& line : failures)
    std::fprintf(stderr, "%s\n", line.c_str());
  std::fprintf(stderr,
               "Diff the --dump output of this build and of one that passes "
               "to find the first changed outcome.\n");
  return 1;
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

// std::stable_sort allocates with this one; the pair below must free it.
[[gnu::noinline]] void* operator new(std::size_t size,
                                     const std::nothrow_t&) noexcept {
  return std::malloc(size == 0 ? 1 : size);
}

[[gnu::noinline]] void operator delete(void* memory) noexcept {
  std::free(memory);
}

[[gnu::noinline]] void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}
