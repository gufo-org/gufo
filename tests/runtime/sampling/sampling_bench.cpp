// Times SamplerState over synthetic full-vocabulary logit rows.
//
//   sampling_bench [--tokens N] [--reps R] [--vocab V] [--case NAME]
//
// --case runs only the named case; an unknown name or flag exits with 2.
// Prints one line per case: the median and minimum nanoseconds per token and
// a checksum of the sampled tokens, of each distribution's size and first
// probabilities' bits (distribution, build, candidates and grammar cases)
// and of the top logprobs (logprobs case). grammar-* cases sample under a
// small JSON-object grammar without accepting tokens, so every token sees
// the same grammar state; grammar-sparse-* allows one token in 997, like a
// structured-output state mid-object, so top-k queries the grammar past the
// lazy limit and reads the whole mask. The checksum is a cheap parity signal
// for an A/B run of two builds, not a proof: the rows come from
// std::normal_distribution, so checksums compare only between builds with
// the same toolchain and standard library. sampling_parity_test is the
// parity check.

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace {

using gufo::sampling::BuildDistribution;
using gufo::sampling::CollectLogprobs;
using gufo::sampling::ConstraintVocabulary;
using gufo::sampling::JsonConstraint;
using gufo::sampling::LogitCandidate;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::TokenConstraint;
using gufo::sampling::TokenId;

// Logit rows shaped like a language model's: a long Gaussian tail and a few
// dozen plausible tokens well above it.
std::vector<std::vector<float>> Rows(std::size_t vocab, std::size_t count) {
  std::mt19937_64 rng(1234);
  std::normal_distribution<float> tail(0.0F, 2.5F);
  std::uniform_int_distribution<std::size_t> pick(0, vocab - 1);
  std::uniform_real_distribution<float> lift(6.0F, 14.0F);
  std::vector<std::vector<float>> rows(count, std::vector<float>(vocab));
  for (auto& row : rows) {
    for (auto& value : row)
      value = tail(rng);
    for (int i = 0; i < 40; ++i)
      row[pick(rng)] += lift(rng);
  }
  return rows;
}

// The entry point a case times per token.
enum class Mode {
  kSample,        // SamplerState::Sample
  kDistribution,  // SamplerState::Distribution, then a draw
  kBuild,         // BuildDistribution, then a draw
  kCandidates,    // SamplerState::DistributionFromCandidates, then a draw
  kLogprobs,      // SamplerState::Sample, then CollectLogprobs(20)
  kResidual,      // SamplerState::SampleResidual against a fixed draft
  // Under the grammar (Case::grammar), whose state never advances:
  kGrammarSample,   // SamplerState::Sample (greedy: the masked argmax)
  kGrammarFresh,    // Distribution of a state with no cached mask: top-k
                    // queries the grammar token by token, then its mask.
                    // Timing includes copying that state each token.
  kGrammarCompact,  // Distribution(logits, token_ids): the masked shortlist
  kGrammarTry,      // TryDistributionFromCandidates over the shortlist
};

struct Case {
  const char* name;
  SamplingConfig config;
  Mode mode{Mode::kSample};
  bool sparse{false};  // the sparse grammar (grammar modes only)
};

std::vector<Case> Cases() {
  std::vector<Case> cases;
  auto add = [&](const char* name, auto set, Mode mode = Mode::kSample,
                 bool sparse = false) {
    SamplingConfig config;
    config.seed = 42;
    set(config);
    cases.push_back({name, config, mode, sparse});
  };
  add("greedy", [](SamplingConfig&) {});
  add("greedy-penalties", [](SamplingConfig& c) {
    c.repeat_penalty = 1.1F;
    c.presence_penalty = 0.5F;
    c.frequency_penalty = 0.5F;
  });
  add("temp0.7-topk20-topp0.95", [](SamplingConfig& c) {
    c.temperature = 0.7F;
    c.top_k = 20;
    c.top_p = 0.95F;
  });
  add("temp1-topp0.95-minp0.05", [](SamplingConfig& c) {
    c.temperature = 1.0F;
    c.top_p = 0.95F;
    c.min_p = 0.05F;
  });
  add("temp0.8-full", [](SamplingConfig& c) { c.temperature = 0.8F; });
  add("temp0.7-topk40-penalties", [](SamplingConfig& c) {
    c.temperature = 0.7F;
    c.top_k = 40;
    c.repeat_penalty = 1.1F;
    c.presence_penalty = 0.5F;
  });
  add(
      "distribution-temp0.7-topk20",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kDistribution);
  add(
      "distribution-temp0.8-full",
      [](SamplingConfig& c) { c.temperature = 0.8F; }, Mode::kDistribution);
  add(
      "distribution-temp0.8-minp0.05",
      [](SamplingConfig& c) {
        c.temperature = 0.8F;
        c.min_p = 0.05F;
      },
      Mode::kDistribution);
  add(
      "build-temp0.7-topk20",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kBuild);
  add(
      "build-temp1-minp0.05",
      [](SamplingConfig& c) {
        c.temperature = 1.0F;
        c.min_p = 0.05F;
      },
      Mode::kBuild);
  add(
      "candidates-temp0.7-topk20",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kCandidates);
  add("logprobs20-greedy", [](SamplingConfig&) {}, Mode::kLogprobs);
  add(
      "residual-temp0.7-topk20",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kResidual);
  add("grammar-greedy", [](SamplingConfig&) {}, Mode::kGrammarSample);
  add(
      "grammar-topk20-cached",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kGrammarSample);
  add(
      "grammar-topk20-fresh",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kGrammarFresh);
  add(
      "grammar-sparse-topk20-fresh",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kGrammarFresh, true);
  add(
      "grammar-compact-topk20",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 20;
      },
      Mode::kGrammarCompact);
  add(
      "grammar-try-topk5",
      [](SamplingConfig& c) {
        c.temperature = 0.7F;
        c.top_k = 5;
      },
      Mode::kGrammarTry);
  return cases;
}

bool UsesGrammar(Mode mode) {
  return mode == Mode::kGrammarSample || mode == Mode::kGrammarFresh ||
         mode == Mode::kGrammarCompact || mode == Mode::kGrammarTry;
}

// A JSON-object grammar over a vocabulary of short JSON pieces; the last
// token stops. The sparse vocabulary opens the object only at every 997th
// token and closes it everywhere else, which the grammar rejects.
std::shared_ptr<const TokenConstraint> Grammar(std::size_t vocab, bool sparse) {
  static const char* const kPieces[] = {"{",  "}", "\"x\"",   ":",    "1", " ",
                                        "\"", "a", "{\"x\":", "null", ","};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      static_cast<std::uint32_t>(vocab), [&](std::uint32_t i) {
        const char* piece =
            sparse ? (i % 997 == 0 ? "{" : "}")
                   : kPieces[(i * 2654435761U) % std::size(kPieces)];
        return ConstraintVocabulary::Piece{piece, i + 1 == vocab};
      });
  return binding;
}

std::uint64_t Mix(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 0x100000001b3ULL;
}

/// Mixes a distribution's size and its first entries into the checksum,
/// then draws a token from it.
TokenId Draw(const gufo::sampling::SamplingDistribution& distribution,
             SamplerState& state, std::uint64_t* hash) {
  const auto entries = distribution.entries();
  *hash = Mix(*hash, entries.size());
  for (std::size_t i = 0; i < entries.size() && i < 4; ++i) {
    *hash = Mix(*hash, entries[i].token);
    *hash = Mix(*hash, std::bit_cast<std::uint64_t>(entries[i].value));
  }
  return distribution.Sample(state.mutable_rng_state());
}

[[noreturn]] void Usage() {
  std::fprintf(
      stderr,
      "usage: sampling_bench [--tokens N] [--reps R] [--vocab V] "
      "[--case NAME]\n"
      "  N and R are positive; V is at least 4 and fits a token ID.\n");
  std::exit(2);
}

std::size_t Number(
    const char* text, std::size_t minimum,
    std::size_t maximum = std::numeric_limits<std::size_t>::max()) {
  if (*text < '0' || *text > '9')  // no sign or space
    Usage();
  errno = 0;
  char* end = nullptr;
  const auto value = std::strtoull(text, &end, 10);
  if (errno == ERANGE || *end != '\0' || value < minimum || value > maximum)
    Usage();
  return static_cast<std::size_t>(value);
}

// Each row's 256 largest logits, best first: a complete candidate union for
// top-k 20.
std::vector<std::vector<LogitCandidate>> Candidates(
    const std::vector<std::vector<float>>& rows) {
  std::vector<std::vector<LogitCandidate>> all;
  for (const auto& row : rows) {
    std::vector<TokenId> ids(row.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
      ids[i] = static_cast<TokenId>(i);
    const std::size_t count = std::min<std::size_t>(256, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + count, ids.end(),
                      [&](TokenId a, TokenId b) {
                        return row[a] == row[b] ? a < b : row[a] > row[b];
                      });
    std::vector<LogitCandidate> candidates;
    for (std::size_t i = 0; i < count; ++i)
      candidates.push_back({ids[i], row[ids[i]]});
    all.push_back(std::move(candidates));
  }
  return all;
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t tokens = 256;
  std::size_t reps = 15;
  std::size_t vocab = 151936;
  const char* only = nullptr;
  if (argc % 2 == 0)
    Usage();
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--tokens")
      tokens = Number(argv[i + 1], 1);
    else if (flag == "--reps")
      reps = Number(argv[i + 1], 1);
    else if (flag == "--vocab")
      vocab = Number(argv[i + 1], 4, std::numeric_limits<TokenId>::max());
    else if (flag == "--case")
      only = argv[i + 1];
    else
      Usage();
  }
  if (only != nullptr && std::ranges::none_of(Cases(), [&](const Case& entry) {
        return std::strcmp(only, entry.name) == 0;
      }))
    Usage();
  const auto rows = Rows(vocab, 16);
  const auto candidates = Candidates(rows);
  std::vector<TokenId> prompt(64);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<TokenId>((i * 7919) % vocab);

  // The shortlists as compact rows: their IDs and logits.
  std::vector<std::vector<TokenId>> shortlist_ids(rows.size());
  std::vector<std::vector<float>> shortlist_logits(rows.size());
  for (std::size_t r = 0; r < rows.size(); ++r) {
    for (const auto& candidate : candidates[r]) {
      shortlist_ids[r].push_back(candidate.token);
      shortlist_logits[r].push_back(candidate.value);
    }
  }
  std::shared_ptr<const TokenConstraint> grammars[2];

  std::printf("vocab=%zu tokens=%zu reps=%zu\n", vocab, tokens, reps);
  for (const auto& listed : Cases()) {
    if (only != nullptr && std::strcmp(only, listed.name) != 0)
      continue;
    Case entry = listed;
    if (UsesGrammar(entry.mode)) {
      auto& grammar = grammars[entry.sparse ? 1 : 0];
      if (!grammar)
        grammar = Grammar(vocab, entry.sparse);
      entry.config.constraint = grammar;
    }
    std::vector<double> samples;
    std::uint64_t checksum = 0;
    for (std::size_t rep = 0; rep < reps + 1; ++rep) {
      SamplerState state(entry.config, prompt);
      // A copy before any mask is cached, for kGrammarFresh.
      const SamplerState fresh_state = state;
      if (entry.mode == Mode::kGrammarSample)
        static_cast<void>(state.NeedsConstraintMask());
      std::vector<TokenId> generated;
      generated.reserve(tokens);
      std::uint64_t hash = 0xcbf29ce484222325ULL;
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t t = 0; t < tokens; ++t) {
        const std::span<const float> row = rows[t % rows.size()];
        const auto& shortlist = candidates[t % rows.size()];
        const std::span<const LogitCandidate> top64(
            shortlist.data(), std::min<std::size_t>(64, shortlist.size()));
        TokenId token = 0;
        switch (entry.mode) {
          case Mode::kSample:
            token = state.Sample(row);
            break;
          case Mode::kDistribution:
            token = Draw(state.Distribution(row), state, &hash);
            break;
          case Mode::kBuild:
            token =
                Draw(BuildDistribution(row, entry.config, prompt, generated),
                     state, &hash);
            break;
          case Mode::kCandidates:
            token =
                Draw(state.DistributionFromCandidates(shortlist), state, &hash);
            break;
          case Mode::kLogprobs: {
            token = state.Sample(row);
            const auto logprobs = CollectLogprobs(row, token, 20);
            for (const auto& top : logprobs->top) {
              hash = Mix(hash, top.token);
              hash = Mix(hash, std::bit_cast<std::uint64_t>(top.logprob));
            }
            break;
          }
          case Mode::kGrammarSample:
            token = state.Sample(row);
            break;
          case Mode::kGrammarFresh: {
            const SamplerState fresh = fresh_state;
            token = Draw(fresh.Distribution(row), state, &hash);
            break;
          }
          case Mode::kGrammarCompact: {
            const auto r = t % rows.size();
            const auto index =
                Draw(state.Distribution(shortlist_logits[r], shortlist_ids[r]),
                     state, &hash);
            token = shortlist_ids[r][index];
            break;
          }
          case Mode::kGrammarTry: {
            const auto distribution =
                state.TryDistributionFromCandidates(top64, top64.size());
            token = distribution ? Draw(*distribution, state, &hash)
                                 : static_cast<TokenId>(vocab);
            break;
          }
          case Mode::kResidual: {
            const TokenId draft[] = {shortlist[0].token, shortlist[1].token,
                                     shortlist[2].token, shortlist[3].token};
            const float probabilities[] = {0.4F, 0.3F, 0.2F, 0.1F};
            token = state.SampleResidual(row, draft, probabilities);
            break;
          }
        }
        if (!UsesGrammar(entry.mode))
          state.Accept(token);
        generated.push_back(token);
        hash = Mix(hash, token);
      }
      const auto end = std::chrono::steady_clock::now();
      checksum = hash;
      // The first repetition warms caches and allocations.
      if (rep > 0)
        samples.push_back(
            std::chrono::duration<double, std::nano>(end - start).count() /
            static_cast<double>(tokens));
    }
    std::sort(samples.begin(), samples.end());
    std::printf("%-30s median_ns=%10.0f min_ns=%10.0f checksum=%016llx\n",
                entry.name, samples[samples.size() / 2], samples.front(),
                static_cast<unsigned long long>(checksum));
  }
  return 0;
}
