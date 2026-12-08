#include "src/runtime/sampling/sampling.hpp"

#include <gufo/logit_sampler.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"

// The numeric work runs in the Rust crate in logit_sampler/ (see
// include/gufo/logit_sampler.h); this file keeps the request state: history,
// penalty counts, the grammar, the reasoning budget and the RNG state.

namespace gufo::sampling {
namespace {

// The C structs mirror the C++ value types, so spans cross as they are.
static_assert(sizeof(TokenPenalty) == sizeof(GufoSamplingPenalty) &&
              offsetof(TokenPenalty, token) ==
                  offsetof(GufoSamplingPenalty, token) &&
              offsetof(TokenPenalty, generated_count) ==
                  offsetof(GufoSamplingPenalty, generated_count) &&
              offsetof(TokenPenalty, repeated) ==
                  offsetof(GufoSamplingPenalty, repeated));
static_assert(sizeof(Probability) == sizeof(GufoSamplingProbability) &&
              offsetof(Probability, token) ==
                  offsetof(GufoSamplingProbability, token) &&
              offsetof(Probability, value) ==
                  offsetof(GufoSamplingProbability, value));
static_assert(sizeof(TokenLogprob) == sizeof(GufoSamplingLogprob) &&
              offsetof(TokenLogprob, token) ==
                  offsetof(GufoSamplingLogprob, token) &&
              offsetof(TokenLogprob, logprob) ==
                  offsetof(GufoSamplingLogprob, logprob));
static_assert(sizeof(LogitCandidate) == sizeof(GufoSamplingCandidate) &&
              offsetof(LogitCandidate, token) ==
                  offsetof(GufoSamplingCandidate, token) &&
              offsetof(LogitCandidate, value) ==
                  offsetof(GufoSamplingCandidate, value));

[[nodiscard]] GufoSamplingConfig RowConfig(const SamplingConfig& config,
                                           float temperature) {
  return {
      .temperature = temperature,
      .top_k = config.top_k,
      .top_p = config.top_p,
      .min_p = config.min_p,
      .min_keep = config.min_keep,
      .repeat_penalty = config.repeat_penalty,
      .frequency_penalty = config.frequency_penalty,
      .presence_penalty = config.presence_penalty,
  };
}

[[nodiscard]] const GufoSamplingPenalty* Penalties(
    std::span<const TokenPenalty> penalties) {
  return reinterpret_cast<const GufoSamplingPenalty*>(penalties.data());
}

[[nodiscard]] const GufoSamplingProbability* Entries(
    std::span<const Probability> entries) {
  return reinterpret_cast<const GufoSamplingProbability*>(entries.data());
}

[[nodiscard]] GufoSamplingProbability* Entries(std::span<Probability> entries) {
  return reinterpret_cast<GufoSamplingProbability*>(entries.data());
}

/// Throws the public API's exception type and message for each failure.
void Check(GufoSamplingStatus status) {
  switch (status) {
    case GUFO_SAMPLING_OK:
      return;
    case GUFO_SAMPLING_NO_FINITE_LOGITS:
      throw std::runtime_error("logit distribution contains no finite values");
    case GUFO_SAMPLING_NON_FINITE_PENALTY:
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    case GUFO_SAMPLING_SOFTMAX_FAILED:
      throw std::runtime_error("logit softmax normalization failed");
    case GUFO_SAMPLING_EMPTY_DISTRIBUTION:
      throw std::logic_error("sampling distribution is empty");
    case GUFO_SAMPLING_FILTERS_REMOVED_EVERY:
      throw std::runtime_error("sampling filters removed every token");
    case GUFO_SAMPLING_EMPTY_INPUT:
      throw std::invalid_argument("sampling distribution cannot be empty");
    case GUFO_SAMPLING_MALFORMED:
      throw std::invalid_argument("sampling distribution is malformed");
    case GUFO_SAMPLING_NO_PROBABILITY:
      throw std::invalid_argument("sampling distribution has no probability");
    case GUFO_SAMPLING_SPARSE_MALFORMED:
      throw std::invalid_argument("sparse probability row is malformed");
    case GUFO_SAMPLING_SPARSE_INVALID:
      throw std::invalid_argument(
          "sparse probability row contains an invalid value");
    case GUFO_SAMPLING_TARGET_NON_FINITE:
      throw std::runtime_error("non-finite target logits");
    case GUFO_SAMPLING_TARGET_NO_FINITE:
      throw std::runtime_error("target logits contain no finite values");
    case GUFO_SAMPLING_LOGPROB_SELECTION:
      throw std::invalid_argument("invalid logprob selection");
    case GUFO_SAMPLING_COMPACT_TOKEN:
      throw std::invalid_argument("invalid compact token ID");
    case GUFO_SAMPLING_OUT_OF_MEMORY:
      throw std::bad_alloc();
    case GUFO_SAMPLING_MISSING_RNG:
      throw std::invalid_argument("sampling requires RNG state");
    case GUFO_SAMPLING_INTERNAL:
      break;
  }
  throw std::logic_error("token sampler internal failure");
}

/// A caller's entry vector as a C output. An exception from appending is
/// recorded and rethrown by Finish after Rust returns.
struct EntrySink {
  explicit EntrySink(std::vector<Probability>* target) : entries(target) {}
  EntrySink(const EntrySink&) = delete;
  EntrySink& operator=(const EntrySink&) = delete;

  [[nodiscard]] const GufoSamplingOutput* get() const { return &output; }

  /// Rethrows a grammar query's failure (`query`), then an append failure,
  /// then the call's status.
  void Finish(GufoSamplingStatus status,
              const core::ffi::CallbackFailure* query = nullptr) const {
    if (query != nullptr)
      query->Rethrow();
    failure.Rethrow();
    Check(status);
  }

  static bool Append(void* context, const GufoSamplingProbability* entries,
                     std::size_t len) noexcept {
    return core::ffi::Call<EntrySink>(context, false, [&](EntrySink& sink) {
      const auto* first = reinterpret_cast<const Probability*>(entries);
      sink.entries->insert(sink.entries->end(), first, first + len);
      return true;
    });
  }

  std::vector<Probability>* entries;
  core::ffi::CallbackFailure failure;
  GufoSamplingOutput output{.context = this, .append = Append};
};

/// The grammar queried token by token; after `lazy_limit` queries (0 for
/// never) the sampler builds the state's whole mask through `BuildMask` and
/// reads it directly.
struct GrammarQuery {
  const TokenConstraint& constraint;
  const JsonConstraint::State& state;
  std::size_t lazy_limit;
  std::shared_ptr<const std::vector<std::uint8_t>> mask{};
  core::ffi::CallbackFailure failure{};

  static bool Allows(void* context, std::uint32_t token) noexcept {
    return core::ffi::Call<GrammarQuery>(
        context, false, [&](GrammarQuery& query) {
          return query.constraint.vocabulary->Allows(*query.constraint.grammar,
                                                     query.state, token);
        });
  }

  static bool BuildMask(void* context, const std::uint8_t** data,
                        std::size_t* len) noexcept {
    return core::ffi::Call<GrammarQuery>(
        context, false, [&](GrammarQuery& query) {
          query.mask = query.constraint.Allowed(query.state);
          *data = query.mask->data();
          *len = query.mask->size();
          return true;
        });
  }
};

/// `mask` when there is one, else the grammar through `query`.
[[nodiscard]] GufoSamplingAllowed Allowed(const std::vector<std::uint8_t>* mask,
                                          GrammarQuery* query) {
  if (mask != nullptr)
    return {.mask = mask->data(),
            .mask_len = mask->size(),
            .context = nullptr,
            .allows = nullptr,
            .lazy_limit = 0,
            .build_mask = nullptr};
  return {.mask = nullptr,
          .mask_len = 0,
          .context = query,
          .allows = GrammarQuery::Allows,
          .lazy_limit = query->lazy_limit,
          .build_mask = GrammarQuery::BuildMask};
}

[[nodiscard]] bool IsBetterProbability(const Probability& left,
                                       const Probability& right) noexcept {
  if (left.value == right.value) {
    return left.token < right.token;
  }
  return left.value > right.value;
}

[[nodiscard]] std::uint64_t InitialRngState(std::int64_t seed) {
  if (seed >= 0) {
    return static_cast<std::uint64_t>(seed);
  }
  std::random_device random_device;
  return (static_cast<std::uint64_t>(random_device()) << 32U) ^
         static_cast<std::uint64_t>(random_device());
}

}  // namespace

std::optional<TokenLogprobs> CollectLogprobs(
    std::span<const float> logits, TokenId selected,
    std::optional<std::uint32_t> count) {
  if (!count)
    return std::nullopt;
  if (*count > 20 || selected >= logits.size())
    throw std::invalid_argument("invalid logprob selection");
  if (logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  GufoSamplingLogprob chosen{};
  GufoSamplingLogprob top[20]{};
  std::size_t top_len = 0;
  Check(gufo_sampling_logprobs(logits.data(), logits.size(), selected, *count,
                               &chosen, top, &top_len));
  TokenLogprobs result{.selected = {chosen.token, chosen.logprob}, .top = {}};
  result.top.reserve(top_len);
  for (std::size_t i = 0; i < top_len; ++i)
    result.top.push_back({top[i].token, top[i].logprob});
  return result;
}

void SamplingConfig::Validate() const {
  if (logprobs && *logprobs > 20)
    throw std::invalid_argument("logprobs must be between 0 and 20");
  if (constraint && (!constraint->grammar || !constraint->vocabulary ||
                     constraint->vocabulary->size() == 0))
    throw std::invalid_argument("sampling constraint is incomplete");
  if (reasoning_budget &&
      reasoning_budget->tokens != ReasoningBudget::kUnlimitedTokens &&
      reasoning_budget->forced.empty())
    throw std::invalid_argument("reasoning budget has no forced end");
  if (!std::isfinite(temperature) || temperature < 0.0F) {
    throw std::invalid_argument(
        "sampling temperature must be finite and nonnegative");
  }
  if (thinking_temperature &&
      (!std::isfinite(*thinking_temperature) || *thinking_temperature < 0.0F)) {
    throw std::invalid_argument(
        "sampling thinking_temperature must be finite and nonnegative");
  }
  if (top_k < 0) {
    throw std::invalid_argument("sampling top-k must be nonnegative");
  }
  if (!std::isfinite(top_p) || top_p < 0.0F || top_p > 1.0F) {
    throw std::invalid_argument("sampling top-p must be in [0, 1]");
  }
  if (!std::isfinite(min_p) || min_p < 0.0F || min_p > 1.0F) {
    throw std::invalid_argument("sampling min-p must be in [0, 1]");
  }
  if (seed < -1) {
    throw std::invalid_argument("sampling seed must be -1 or nonnegative");
  }
  if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.0F) {
    throw std::invalid_argument(
        "sampling repeat penalty must be finite and positive");
  }
  if (!std::isfinite(frequency_penalty)) {
    throw std::invalid_argument("sampling frequency penalty must be finite");
  }
  if (!std::isfinite(presence_penalty)) {
    throw std::invalid_argument("sampling presence penalty must be finite");
  }
}

bool SamplingConfig::penalties_enabled() const noexcept {
  return repeat_penalty != 1.0F || frequency_penalty != 0.0F ||
         presence_penalty != 0.0F;
}

bool SamplingConfig::uses_random_sampling() const noexcept {
  const bool stochastic = temperature > 0.0F || (thinking_temperature &&
                                                 *thinking_temperature > 0.0F);
  return stochastic && (top_k != 1 || min_keep > 1);
}

bool SamplingConfig::can_use_unmodified_argmax() const noexcept {
  return !constraint && !reasoning_budget && temperature == 0.0F &&
         (!thinking_temperature || *thinking_temperature == 0.0F) &&
         !penalties_enabled();
}

bool SamplerState::CanSelectArgmax(TokenId token,
                                   bool penalties_applied) const {
  if (const auto forced = ForcedToken())
    return !pending_sample_ && token == *forced;
  if (pending_sample_ || EffectiveTemperature() != 0.0F ||
      (!penalties_applied && config_.penalties_enabled()))
    return false;
  if (!config_.constraint)
    return true;
  if (token >= config_.constraint->vocabulary->size())
    throw std::out_of_range("target argmax exceeds the constraint vocabulary");
  // Keep full masks for closed JSON outputs: subsequent sampled requests
  // reuse them. Tool/prose grammars can reuse an already legal target argmax.
  return !config_.constraint->grammar->stop_only_when_complete_ &&
         config_.constraint->vocabulary->Allows(*config_.constraint->grammar,
                                                constraint_state_, token);
}

SamplingDistribution::SamplingDistribution(std::vector<Probability> entries)
    : entries_(std::move(entries)) {
  std::size_t kept = 0;
  Check(gufo_sampling_normalize(Entries(std::span(entries_)), entries_.size(),
                                &kept));
  entries_.resize(kept);
}

SamplingDistribution::SamplingDistribution(std::vector<Probability> entries,
                                           double total)
    : entries_(std::move(entries)) {
  std::size_t kept = 0;
  Check(gufo_sampling_normalize_total(Entries(std::span(entries_)),
                                      entries_.size(), total, &kept));
  entries_.resize(kept);
}

std::span<const Probability> SamplingDistribution::entries() const noexcept {
  return entries_;
}

TokenId SamplingDistribution::best_token() const {
  if (entries_.empty()) {
    throw std::logic_error("sampling distribution is empty");
  }
  return std::ranges::max_element(entries_,
                                  [](const auto& a, const auto& b) {
                                    return IsBetterProbability(b, a);
                                  })
      ->token;
}

double SamplingDistribution::probability(TokenId token) const noexcept {
  for (const auto& entry : entries_) {
    if (entry.token == token) {
      return entry.value;
    }
  }
  return 0.0;
}

TokenId SamplingDistribution::Sample(std::uint64_t* rng_state) const {
  TokenId token = 0;
  Check(gufo_sampling_sample(Entries(std::span(entries_)), entries_.size(),
                             rng_state, &token));
  return token;
}

TokenId SamplingDistribution::SampleResidual(
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities,
    std::uint64_t* rng_state) const {
  TokenId token = 0;
  Check(gufo_sampling_sample_residual(
      Entries(std::span(entries_)), entries_.size(), candidate_ids.data(),
      candidate_ids.size(), candidate_probabilities.data(),
      candidate_probabilities.size(), rng_state, &token));
  return token;
}

static SamplingDistribution DistributionWithPenalties(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties, float temperature) {
  config.Validate();
  if (logits.empty()) {
    throw std::invalid_argument("cannot sample an empty logit distribution");
  }
  if (logits.size() >
      static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
    throw std::invalid_argument("logit distribution exceeds token ID range");
  }
  const auto row_config = RowConfig(config, temperature);
  std::vector<Probability> entries;
  EntrySink sink(&entries);
  sink.Finish(gufo_sampling_build_distribution(
      &row_config, logits.data(), logits.size(), Penalties(penalties),
      penalties.size(), sink.get()));
  return SamplingDistribution(std::move(entries));
}

SamplingDistribution BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens,
    std::span<const TokenId> generated_tokens) {
  if (config.constraint || config.reasoning_budget) {
    SamplerState sampler(config, prompt_tokens);
    sampler.Accept(generated_tokens);
    return sampler.Distribution(logits);
  }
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
  return DistributionWithPenalties(logits, config, penalties,
                                   config.temperature);
}

SamplerState::SamplerState(SamplingConfig config,
                           std::span<const TokenId> initial_history)
    : config_(config),
      history_(initial_history.begin(), initial_history.end()),
      rng_state_(InitialRngState(config.seed)) {
  config_.Validate();
  if (config_.constraint)
    constraint_state_ = config_.constraint->grammar->Start();
  StartReasoning();
  TrimHistory();
  RebuildPenaltyCounts();
}

SamplerState SamplerState::WithoutConstraint() const {
  auto copy = *this;
  copy.config_.constraint.reset();
  copy.constraint_state_.clear();
  copy.constraint_mask_.reset();
  copy.grammar_style_ = {};
  return copy;
}

bool SamplerState::NeedsConstraintMask() const {
  // Executors that sample on the GPU fall back to Sample/Distribution here,
  // which return the forced reasoning end.
  if (ForcedToken())
    return true;
  if (!config_.constraint)
    return false;
  if (!constraint_mask_) {
    constraint_mask_ = config_.constraint->Allowed(constraint_state_);
    constraint_restricts_ = std::ranges::any_of(
        *constraint_mask_, [](auto value) { return value == 0; });
  }
  return constraint_restricts_;
}

bool SamplerState::AllowsToken(TokenId token) const {
  if (const auto forced = ForcedToken())
    return token == *forced;
  if (!config_.constraint)
    return true;
  if (constraint_mask_)
    return token < constraint_mask_->size() && (*constraint_mask_)[token] != 0;
  return token < config_.constraint->vocabulary->size() &&
         config_.constraint->vocabulary->Allows(*config_.constraint->grammar,
                                                constraint_state_, token);
}

std::shared_ptr<const TokenBitmask> SamplerState::CachedConstraintBitmask()
    const {
  if (!config_.constraint || ForcedToken())
    return nullptr;
  return config_.constraint->LookupCachedBitmask(constraint_state_);
}

namespace {
constexpr std::uint16_t kStyleInString = 1U << 0;
constexpr std::uint16_t kStyleEscaped = 1U << 1;
constexpr std::uint16_t kStyleWsNewline = 1U << 2;
constexpr std::uint16_t kStyleOpenSeen = 1U << 3;
constexpr std::uint16_t kStyleOpenNewline = 1U << 4;
constexpr std::uint16_t kStyleColonSeen = 1U << 5;
constexpr std::uint16_t kStyleColonSpace = 1U << 6;
constexpr std::uint16_t kStyleCommaSeen = 1U << 7;
constexpr std::uint16_t kStyleCommaNewline = 1U << 8;
}  // namespace

void SamplerState::ObserveGrammarBytes(std::string_view bytes) noexcept {
  auto& s = grammar_style_;
  for (const char c : bytes) {
    if (s.flags & kStyleInString) {
      if (s.flags & kStyleEscaped) {
        s.flags &= ~kStyleEscaped;
      } else if (c == '\\') {
        s.flags |= kStyleEscaped;
      } else if (c == '"') {
        s.flags &= ~kStyleInString;
        s.last_byte = '"';
      }
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      s.last_byte = c;
      if (s.ws_anchor != '\0') {
        if (c == '\n') {
          s.flags |= kStyleWsNewline;
          s.ws_indent = 0;
        } else if (c == ' ' || c == '\t') {
          if (s.ws_indent < 32)
            ++s.ws_indent;
        }
      }
      continue;
    }
    if (s.ws_anchor != '\0') {
      const bool ws_nl = (s.flags & kStyleWsNewline) != 0;
      if ((s.ws_anchor == '{' || s.ws_anchor == '[') && c != '}' && c != ']') {
        s.flags |= kStyleOpenSeen;
        if (ws_nl) {
          s.flags |= kStyleOpenNewline;
          if (s.brace_depth > 0) {
            const auto step = static_cast<std::uint8_t>(
                s.ws_indent / static_cast<unsigned>(s.brace_depth));
            if (step > 0)
              s.indent_step = step;
          }
        } else {
          s.flags &= ~kStyleOpenNewline;
          s.open_indent = s.ws_indent;
        }
      } else if (s.ws_anchor == ':') {
        s.flags |= kStyleColonSeen;
        if (!ws_nl && s.ws_indent > 0)
          s.flags |= kStyleColonSpace;
        else
          s.flags &= ~kStyleColonSpace;
      } else if (s.ws_anchor == ',') {
        s.flags |= kStyleCommaSeen;
        if (ws_nl)
          s.flags |= kStyleCommaNewline;
        else
          s.flags &= ~kStyleCommaNewline;
        s.comma_indent = s.ws_indent;
      }
      s.ws_anchor = '\0';
      s.ws_indent = 0;
      s.flags &= ~kStyleWsNewline;
    }
    if (c == '"') {
      s.flags |= kStyleInString;
      s.flags &= ~kStyleEscaped;
    } else if (c == '{' || c == '[') {
      if (s.brace_depth < 64)
        ++s.brace_depth;
      s.ws_anchor = c;
      s.ws_indent = 0;
      s.flags &= ~kStyleWsNewline;
    } else if (c == '}' || c == ']') {
      if (s.brace_depth > 0)
        --s.brace_depth;
    } else if (c == ':' || c == ',') {
      s.ws_anchor = c;
      s.ws_indent = 0;
      s.flags &= ~kStyleWsNewline;
    }
    s.last_byte = c;
  }
}

JsonConstraint::WhitespaceStyle SamplerState::CurrentWhitespaceStyle() const {
  const auto& s = grammar_style_;
  JsonConstraint::WhitespaceStyle style;
  if (s.flags & kStyleOpenSeen) {
    style.has_open = true;
    style.has_close = true;
    if (s.flags & kStyleOpenNewline) {
      const auto depth_spaces = static_cast<std::size_t>(s.indent_step) *
                                static_cast<std::size_t>(s.brace_depth);
      style.after_open.push_back('\n');
      style.after_open.append(std::min<std::size_t>(depth_spaces, 32), ' ');
      const auto close_spaces =
          static_cast<std::size_t>(s.indent_step) *
          static_cast<std::size_t>(s.brace_depth > 0 ? s.brace_depth - 1 : 0);
      style.before_close.push_back('\n');
      style.before_close.append(std::min<std::size_t>(close_spaces, 32), ' ');
    } else if (s.open_indent > 0) {
      style.after_open.assign(std::min<std::size_t>(s.open_indent, 4), ' ');
      style.before_close.assign(std::min<std::size_t>(s.open_indent, 4), ' ');
    }
  }
  if (s.flags & kStyleColonSeen) {
    style.has_colon = true;
    if (s.flags & kStyleColonSpace)
      style.after_colon = " ";
  }
  if (s.flags & kStyleCommaSeen) {
    style.has_comma = true;
    if (s.flags & kStyleCommaNewline) {
      style.after_comma.push_back('\n');
      style.after_comma.append(std::min<std::size_t>(s.comma_indent, 32), ' ');
    } else if (s.comma_indent > 0) {
      style.after_comma.assign(std::min<std::size_t>(s.comma_indent, 4), ' ');
    }
  }
  return style;
}

std::vector<TokenId> SamplerState::DraftGrammarTokens(
    std::size_t max_tokens) const {
  if (!config_.constraint || ForcedToken() || max_tokens == 0)
    return {};
  const auto style = CurrentWhitespaceStyle();
  const auto max_bytes = std::min<std::size_t>(max_tokens * 16, 256);
  const std::string forced = config_.constraint->grammar->ForcedPrefix(
      constraint_state_, max_bytes, &style, grammar_style_.last_byte);
  if (forced.empty())
    return {};
  return config_.constraint->vocabulary->TokenizeForcedPrefix(
      *config_.constraint->grammar, constraint_state_, forced, max_tokens);
}

std::vector<float> SamplerState::ConstrainedLogits(
    std::span<const float> logits, std::span<const TokenId> ids) const {
  const auto mask = config_.constraint->Allowed(constraint_state_);
  if ((!ids.empty() && ids.size() != logits.size()) ||
      (ids.empty() && logits.size() != mask->size()))
    throw std::invalid_argument(
        "JSON constraint vocabulary differs from logits");
  if (logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  std::vector<float> masked(logits.begin(), logits.end());
  Check(gufo_sampling_mask_logits(masked.data(), masked.size(), ids.data(),
                                  ids.size(), mask->data(), mask->size()));
  return masked;
}

const SamplingConfig& SamplerState::config() const noexcept {
  return config_;
}

std::span<const TokenId> SamplerState::history() const noexcept {
  return history_;
}

std::uint64_t SamplerState::rng_state() const noexcept {
  return rng_state_;
}

std::uint64_t* SamplerState::mutable_rng_state() noexcept {
  return &rng_state_;
}

void SamplerState::SetRngState(std::uint64_t state) noexcept {
  rng_state_ = state;
  pending_sample_.reset();
}

void SamplerState::CopyDrawStateFrom(const SamplerState& other) noexcept {
  rng_state_ = other.rng_state_;
  pending_sample_ = other.pending_sample_;
}

void SamplerState::ResetHistory(std::span<const TokenId> tokens) {
  if (config_.constraint)
    constraint_state_ = config_.constraint->grammar->Start();
  constraint_mask_.reset();
  grammar_style_ = {};
  pending_sample_.reset();
  StartReasoning();
  penalty_counts_.clear();
  history_.assign(tokens.begin(), tokens.end());
  TrimHistory();
  RebuildPenaltyCounts();
}

void SamplerState::Accept(TokenId token) {
  Accept(std::span<const TokenId>(&token, 1));
}

std::optional<TokenId> SamplerState::ForcedToken() const noexcept {
  if (reasoning_phase_ == ReasoningPhase::kForcing)
    return config_.reasoning_budget->forced[reasoning_forced_];
  return std::nullopt;
}

bool SamplerState::InReasoningPhase() const noexcept {
  return reasoning_phase_ == ReasoningPhase::kCounting ||
         reasoning_phase_ == ReasoningPhase::kWaitingUtf8 ||
         reasoning_phase_ == ReasoningPhase::kForcing;
}

float SamplerState::EffectiveTemperature() const noexcept {
  if (config_.thinking_temperature && InReasoningPhase())
    return *config_.thinking_temperature;
  return config_.temperature;
}

bool SamplerState::UsesRandomSampling() const noexcept {
  return EffectiveTemperature() > 0.0F &&
         (config_.top_k != 1 || config_.min_keep > 1);
}

bool SamplerState::HasPendingTemperatureChange() const noexcept {
  return config_.thinking_temperature.has_value() &&
         *config_.thinking_temperature != config_.temperature &&
         reasoning_phase_ != ReasoningPhase::kOff;
}

void SamplerState::StartReasoning() {
  reasoning_phase_ = ReasoningPhase::kOff;
  const auto& budget = config_.reasoning_budget;
  if (!budget)
    return;
  if (budget->opener) {
    reasoning_phase_ = ReasoningPhase::kWaitingOpen;
    return;
  }
  OpenReasoning();
  for (const auto token : budget->prompt)
    AdvanceReasoning(token);
}

void SamplerState::OpenReasoning() {
  const auto& budget = *config_.reasoning_budget;
  reasoning_remaining_ = budget.tokens;
  reasoning_forced_ = 0;
  reasoning_phase_ =
      budget.tokens == 0 ? ReasoningPhase::kForcing : ReasoningPhase::kCounting;
}

// Mirrors llama.cpp common_reasoning_budget_accept: the forcing phase advances
// one forced token per accepted token, and a spent budget waits for a token
// that completes its UTF-8 character.
void SamplerState::AdvanceReasoning(TokenId token) {
  const auto& budget = *config_.reasoning_budget;
  switch (reasoning_phase_) {
    case ReasoningPhase::kOff:
      return;
    case ReasoningPhase::kWaitingOpen:
      if (token == *budget.opener)
        OpenReasoning();
      else if (!budget.blank || token >= budget.blank->size() ||
               !(*budget.blank)[token])
        reasoning_phase_ = ReasoningPhase::kOff;
      return;
    case ReasoningPhase::kForcing:
      if (++reasoning_forced_ >= budget.forced.size())
        reasoning_phase_ = ReasoningPhase::kOff;
      return;
    case ReasoningPhase::kCounting:
    case ReasoningPhase::kWaitingUtf8:
      break;
  }
  if (std::ranges::find(budget.ends, token) != budget.ends.end()) {
    reasoning_phase_ = ReasoningPhase::kOff;
    return;
  }
  if (budget.tokens == ReasoningBudget::kUnlimitedTokens)
    return;
  const bool complete = !budget.partial_utf8 ||
                        token >= budget.partial_utf8->size() ||
                        !(*budget.partial_utf8)[token];
  if (reasoning_phase_ == ReasoningPhase::kCounting &&
      --reasoning_remaining_ != 0)
    return;
  if (complete) {
    reasoning_phase_ = ReasoningPhase::kForcing;
    reasoning_forced_ = 0;
  } else {
    reasoning_phase_ = ReasoningPhase::kWaitingUtf8;
  }
}

void SamplerState::Accept(std::span<const TokenId> tokens) {
  auto next = constraint_state_;
  for (const auto token : tokens) {
    if (config_.constraint) {
      const bool was_reasoning = config_.constraint->grammar->InReasoning(next);
      next = config_.constraint->vocabulary->Accept(
          *config_.constraint->grammar, next, token);
      if (!was_reasoning && !config_.constraint->grammar->InReasoning(next))
        ObserveGrammarBytes(config_.constraint->vocabulary->PieceText(token));
    }
    if (reasoning_phase_ == ReasoningPhase::kOff)
      continue;
    AdvanceReasoning(token);
    // A grammar also ends reasoning on a close spelled as text or a call
    // header; the budget must not force its end into the answer after that.
    if (config_.constraint && !config_.constraint->grammar->InReasoning(next))
      reasoning_phase_ = ReasoningPhase::kOff;
  }
  if (next != constraint_state_) {
    constraint_state_ = std::move(next);
    constraint_mask_.reset();
  }
  if (config_.frequency_penalty != 0 || config_.presence_penalty != 0) {
    for (const auto token : tokens) {
      auto found = std::ranges::lower_bound(penalty_counts_, token, {},
                                            &TokenPenalty::token);
      if (found == penalty_counts_.end() || found->token != token)
        found = penalty_counts_.insert(found, TokenPenalty{.token = token});
      if (found->generated_count == std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("generated token count overflow");
      ++found->generated_count;
    }
  }
  if (config_.repeat_last_n != 0) {
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    TrimHistory();
  }
  RebuildPenaltyCounts();
}

SamplingDistribution SamplerState::Distribution(
    std::span<const float> logits) const {
  if (const auto forced = ForcedToken()) {
    if (*forced >= logits.size())
      throw std::invalid_argument("forced token exceeds vocabulary");
    return SamplingDistribution({{*forced, 1.0}}, 1.0);
  }
  const float temperature = EffectiveTemperature();
  if (config_.constraint) {
    if (temperature == 0.0F) {
      config_.Validate();
      return SamplingDistribution({{SampleConstrainedGreedy(logits), 1.0}},
                                  1.0);
    }
    if (config_.top_k > 0)
      return DistributionConstrainedTopK(logits);
  }
  if (NeedsConstraintMask()) {
    if (temperature == 0.0F) {
      config_.Validate();
      return SamplingDistribution({{SampleConstrainedGreedy(logits), 1.0}},
                                  1.0);
    }
    const auto masked = ConstrainedLogits(logits);
    return WithoutConstraint().Distribution(masked);
  }
  config_.Validate();
  if (logits.empty() || logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  if (temperature == 0.0F)
    return SamplingDistribution({{SampleGreedy(logits), 1.0}}, 1.0);
  const bool needs_floor = config_.min_p > 0 && config_.min_keep > 1;
  if (config_.top_k == 0 && config_.top_p == 1 && !needs_floor)
    return LinearDistribution(logits);
  const auto row_config = RowConfig(config_, temperature);
  SamplingDistribution distribution;
  EntrySink sink(&distribution.entries_);
  sink.Finish(gufo_sampling_selected_distribution(
      &row_config, logits.data(), logits.size(), Penalties(penalty_counts_),
      penalty_counts_.size(), sink.get()));
  return distribution;
}

SamplingDistribution SamplerState::DistributionFromCandidates(
    std::span<const LogitCandidate> logits) const {
  config_.Validate();
  const float temperature = EffectiveTemperature();
  if (temperature <= 0.0F || config_.top_k <= 0 || NeedsConstraintMask())
    throw std::invalid_argument("compact target requires unconstrained top-k");
  const auto row_config = RowConfig(config_, temperature);
  SamplingDistribution distribution;
  EntrySink sink(&distribution.entries_);
  sink.Finish(gufo_sampling_candidate_distribution(
      &row_config,
      reinterpret_cast<const GufoSamplingCandidate*>(logits.data()),
      logits.size(), Penalties(penalty_counts_), penalty_counts_.size(),
      sink.get()));
  return distribution;
}

std::optional<SamplingDistribution> SamplerState::TryDistributionFromCandidates(
    std::span<const LogitCandidate> logits,
    std::size_t unpenalized_count) const {
  config_.Validate();
  if (const auto forced = ForcedToken()) {
    return SamplingDistribution({{*forced, 1.0}}, 1.0);
  }
  const float temperature = EffectiveTemperature();
  if (temperature <= 0.0F || config_.top_k <= 0)
    return std::nullopt;
  if (!config_.constraint)
    return DistributionFromCandidates(logits);
  if (unpenalized_count == 0 || logits.size() < unpenalized_count)
    return std::nullopt;
  GrammarQuery query{.constraint = *config_.constraint,
                     .state = constraint_state_,
                     .lazy_limit = 0};
  const auto allowed = Allowed(constraint_mask_.get(), &query);
  const auto row_config = RowConfig(config_, temperature);
  SamplingDistribution distribution;
  EntrySink sink(&distribution.entries_);
  bool proven = false;
  const auto status = gufo_sampling_constrained_candidate_distribution(
      &row_config,
      reinterpret_cast<const GufoSamplingCandidate*>(logits.data()),
      logits.size(), unpenalized_count, config_.constraint->vocabulary->size(),
      Penalties(penalty_counts_), penalty_counts_.size(), &allowed, &proven,
      sink.get());
  sink.Finish(status, &query.failure);
  if (!proven)
    return std::nullopt;
  return distribution;
}

SamplingDistribution SamplerState::DistributionConstrainedTopK(
    std::span<const float> logits) const {
  config_.Validate();
  if (logits.empty() || logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  if (logits.size() != config_.constraint->vocabulary->size())
    throw std::invalid_argument(
        "JSON constraint vocabulary differs from logits");
  // Without a cached mask, query the grammar per candidate token and build
  // the whole mask after 512 queries.
  GrammarQuery query{.constraint = *config_.constraint,
                     .state = constraint_state_,
                     .lazy_limit = 512};
  const auto allowed = Allowed(constraint_mask_.get(), &query);
  const auto row_config = RowConfig(config_, EffectiveTemperature());
  SamplingDistribution distribution;
  EntrySink sink(&distribution.entries_);
  const auto status = gufo_sampling_constrained_top_k(
      &row_config, logits.data(), logits.size(), Penalties(penalty_counts_),
      penalty_counts_.size(), &allowed, sink.get());
  sink.Finish(status, &query.failure);
  return distribution;
}

SamplingDistribution SamplerState::Distribution(
    std::span<const float> logits, std::span<const TokenId> token_ids) const {
  if (const auto forced = ForcedToken()) {
    const auto found = std::ranges::find(token_ids, *forced);
    if (found != token_ids.end())
      return SamplingDistribution(
          {{static_cast<TokenId>(found - token_ids.begin()), 1.0}}, 1.0);
    // An MTP draft shortlist may miss the forced end. The proposal then
    // follows the shortlist, and the target's forced distribution rejects it
    // and emits the end as its correction.
    auto unforced = *this;
    unforced.reasoning_phase_ = ReasoningPhase::kOff;
    return unforced.Distribution(logits, token_ids);
  }
  if (NeedsConstraintMask()) {
    const auto masked = ConstrainedLogits(logits, token_ids);
    return WithoutConstraint().Distribution(masked, token_ids);
  }
  if (logits.size() != token_ids.size())
    throw std::invalid_argument("compact logits and token IDs differ in size");
  std::vector<TokenPenalty> penalties;
  penalties.reserve(token_ids.size());
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    const auto found = std::ranges::lower_bound(penalty_counts_, token_ids[i],
                                                {}, &TokenPenalty::token);
    if (found != penalty_counts_.end() && found->token == token_ids[i]) {
      auto penalty = *found;
      penalty.token = static_cast<TokenId>(i);
      penalties.push_back(penalty);
    }
  }
  return DistributionWithPenalties(logits, config_, penalties,
                                   EffectiveTemperature());
}

void SamplerState::DeferSample(TokenId token) {
  if (pending_sample_) {
    throw std::logic_error("a sampled token is already pending");
  }
  pending_sample_ = token;
}

TokenId SamplerState::Sample(std::span<const float> logits) {
  config_.Validate();
  if (logits.empty()) {
    throw std::invalid_argument("cannot sample an empty logit distribution");
  }
  if (logits.size() >
      static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
    throw std::invalid_argument("logit distribution exceeds token ID range");
  }
  if (const auto forced = ForcedToken()) {
    if (*forced >= logits.size())
      throw std::invalid_argument("forced token exceeds vocabulary");
    pending_sample_.reset();
    return *forced;
  }
  if (pending_sample_) {
    if (*pending_sample_ >= logits.size()) {
      throw std::invalid_argument("pending sample exceeds vocabulary");
    }
    const auto token = *pending_sample_;
    if (config_.constraint &&
        !config_.constraint->Allowed(constraint_state_)->at(token))
      throw std::runtime_error("pending sample violates JSON constraint");
    pending_sample_.reset();
    return token;
  }
  const float temperature = EffectiveTemperature();
  if (config_.constraint) {
    const auto distribution = Distribution(logits);
    return temperature == 0.0F ? distribution.best_token()
                               : distribution.Sample(&rng_state_);
  }
  if (temperature == 0.0F) {
    return SampleGreedy(logits);
  }
  // Distribution()'s linear case (the whole row, temperature and min-p
  // only), drawn without materializing the distribution.
  const bool needs_floor = config_.min_p > 0 && config_.min_keep > 1;
  if (config_.top_k == 0 && config_.top_p == 1 && !needs_floor) {
    const auto row_config = RowConfig(config_, temperature);
    TokenId token = 0;
    Check(gufo_sampling_sample_row(
        &row_config, logits.data(), logits.size(), Penalties(penalty_counts_),
        penalty_counts_.size(), &rng_state_, &token));
    return token;
  }
  return Distribution(logits).Sample(&rng_state_);
}

TokenId SamplerState::SampleResidual(
    std::span<const float> target_logits,
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities) {
  return Distribution(target_logits)
      .SampleResidual(candidate_ids, candidate_probabilities, &rng_state_);
}

double SamplerState::Uniform() {
  return gufo::sampling::Uniform(&rng_state_);
}

void SamplerState::TrimHistory() {
  if (config_.repeat_last_n == 0) {
    history_.clear();
    return;
  }
  if (history_.size() > config_.repeat_last_n) {
    history_.erase(
        history_.begin(),
        history_.end() - static_cast<std::ptrdiff_t>(config_.repeat_last_n));
  }
}

void SamplerState::RebuildPenaltyCounts() {
  if (!config_.penalties_enabled())
    return;
  for (auto& penalty : penalty_counts_)
    penalty.repeated = 0;
  if (config_.repeat_penalty != 1) {
    for (const auto token : history_) {
      auto found = std::ranges::lower_bound(penalty_counts_, token, {},
                                            &TokenPenalty::token);
      if (found == penalty_counts_.end() || found->token != token)
        found = penalty_counts_.insert(found, TokenPenalty{.token = token});
      found->repeated = 1;
    }
  }
  std::erase_if(penalty_counts_, [](const auto& p) {
    return p.generated_count == 0 && p.repeated == 0;
  });
}

TokenId SamplerState::SampleGreedy(std::span<const float> logits) const {
  const auto row_config = RowConfig(config_, EffectiveTemperature());
  TokenId token = 0;
  Check(gufo_sampling_greedy(&row_config, logits.data(), logits.size(),
                             Penalties(penalty_counts_), penalty_counts_.size(),
                             nullptr, 0, &token));
  return token;
}

TokenId SamplerState::SampleConstrainedGreedy(
    std::span<const float> logits) const {
  const auto mask = config_.constraint->Allowed(constraint_state_);
  if (logits.size() != mask->size())
    throw std::invalid_argument(
        "JSON constraint vocabulary differs from logits");
  // The mask is read directly: greedy constraints need neither a copied
  // vocabulary of masked logits nor a cloned sampler/history.
  const auto row_config = RowConfig(config_, EffectiveTemperature());
  TokenId token = 0;
  Check(gufo_sampling_greedy(&row_config, logits.data(), logits.size(),
                             Penalties(penalty_counts_), penalty_counts_.size(),
                             mask->data(), mask->size(), &token));
  return token;
}

SamplingDistribution SamplerState::LinearDistribution(
    std::span<const float> logits) const {
  const auto row_config = RowConfig(config_, EffectiveTemperature());
  std::vector<Probability> weights;
  weights.reserve(logits.size());
  double total = 0;
  EntrySink sink(&weights);
  sink.Finish(gufo_sampling_linear_weights(
      &row_config, logits.data(), logits.size(), Penalties(penalty_counts_),
      penalty_counts_.size(), sink.get(), &total));
  return SamplingDistribution(std::move(weights), total);
}

std::uint64_t NextRandom(std::uint64_t* state) {
  if (state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  return gufo_sampling_next_random(state);
}

double Uniform(std::uint64_t* state) {
  if (state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  return gufo_sampling_uniform(state);
}

TokenId SampleLogits(std::span<const float> logits, float temperature,
                     std::uint64_t* rng_state) {
  if (temperature > 0.0F && rng_state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  SamplingConfig config;
  config.temperature = temperature;
  config.seed = 0;
  SamplerState sampler(config);
  if (rng_state != nullptr) {
    sampler.SetRngState(*rng_state);
  }
  const TokenId token = sampler.Sample(logits);
  if (rng_state != nullptr) {
    *rng_state = sampler.rng_state();
  }
  return token;
}

double TokenProbability(std::span<const float> logits, float temperature,
                        TokenId token) {
  if (token >= logits.size()) {
    throw std::out_of_range("sampled token exceeds target vocabulary");
  }
  SamplingConfig config;
  config.temperature = temperature;
  return BuildDistribution(logits, config).probability(token);
}

TokenId SampleResidual(std::span<const float> target_logits, float temperature,
                       std::span<const TokenId> candidate_ids,
                       std::span<const float> candidate_probabilities,
                       std::uint64_t* rng_state) {
  SamplingConfig config;
  config.temperature = temperature;
  return BuildDistribution(target_logits, config)
      .SampleResidual(candidate_ids, candidate_probabilities, rng_state);
}

}  // namespace gufo::sampling
