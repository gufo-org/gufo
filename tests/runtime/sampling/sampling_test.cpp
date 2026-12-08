#include "src/runtime/sampling/sampling.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "tests/runtime/constraint/typed_tagged_syntax.hpp"

namespace {

using gufo::sampling::ConstraintVocabulary;
using gufo::sampling::JsonConstraint;
using gufo::sampling::ReasoningBudget;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::TokenConstraint;
using gufo::sampling::TokenId;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

// Greedy logits whose argmax is `winner`; token 3 stands for `</think>`.
std::vector<float> Logits(TokenId winner) {
  std::vector<float> logits(8, 0.0F);
  logits[winner] = 5.0F;
  return logits;
}

std::shared_ptr<const ReasoningBudget> Budget(
    std::size_t tokens, std::vector<TokenId> forced = {3},
    std::vector<TokenId> prompt = {}) {
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = tokens;
  budget->forced = std::move(forced);
  budget->ends = {3};
  budget->prompt = std::move(prompt);
  return budget;
}

void TestReasoningBudgetForcesTheEnd() {
  SamplingConfig config;
  config.reasoning_budget = Budget(2);
  SamplerState sampler(config);
  Expect(!config.can_use_unmodified_argmax(),
         "a budget keeps requests off the unmodified argmax path");
  Expect(!sampler.ForcedToken() && sampler.CanSelectArgmax(1) &&
             !sampler.NeedsConstraintMask(),
         "the budget does not restrict reasoning before it is spent");
  sampler.Accept(sampler.Sample(Logits(1)));
  sampler.Accept(sampler.Sample(Logits(2)));
  Expect(sampler.ForcedToken() == TokenId{3},
         "two reasoning tokens exhaust a budget of two");
  Expect(sampler.NeedsConstraintMask(),
         "GPU sampling paths defer the forced end to the host sampler");
  Expect(!sampler.CanSelectArgmax(1) && sampler.CanSelectArgmax(3),
         "only the reasoning end is a selectable argmax");
  Expect(sampler.Sample(Logits(1)) == 3 &&
             sampler.Distribution(Logits(1)).best_token() == 3,
         "sampling and distributions return the forced end");
  const std::vector<TokenId> ids{5, 3, 1};
  const std::vector<float> compact{1.0F, 0.0F, 2.0F};
  Expect(sampler.Distribution(compact, ids).best_token() == 1,
         "compact distributions index the forced end among their IDs");
  // An MTP draft shortlist may not contain the forced end. Its proposal then
  // follows the shortlist; target verification rejects it and emits the end.
  const std::vector<TokenId> shortlist{5, 4, 1};
  Expect(sampler.Distribution(compact, shortlist).best_token() == 2,
         "a shortlist without the forced end keeps its own distribution");
  auto copy = sampler;
  copy.Accept(3);
  Expect(!copy.ForcedToken() && !copy.NeedsConstraintMask() &&
             sampler.ForcedToken(),
         "copies advance independently, as speculative verification needs");
  Expect(copy.Sample(Logits(6)) == 6, "the answer is sampled normally");
  copy.ResetHistory({});
  Expect(!copy.ForcedToken(), "a restart resets the reasoning budget");
}

void TestReasoningBudgetWaitsForOpener() {
  auto budget = std::make_shared<ReasoningBudget>(*Budget(2));
  budget->opener = 9;
  budget->blank = std::make_shared<std::vector<bool>>(
      std::vector<bool>{false, true, false});
  SamplingConfig config;
  config.reasoning_budget = budget;
  SamplerState opened(config);
  opened.Accept(1);
  opened.Accept(9);
  Expect(!opened.ForcedToken(), "the opener itself spends no budget");
  opened.Accept(2);
  opened.Accept(2);
  Expect(opened.ForcedToken() == TokenId{3},
         "a self-opened block spends the budget");

  SamplerState text(config);
  text.Accept(2);
  text.Accept(9);
  text.Accept(2);
  text.Accept(2);
  Expect(!text.ForcedToken(), "an opener after text does not start a budget");

  SamplerState closed(config);
  closed.Accept(9);
  closed.Accept(3);
  closed.Accept(2);
  closed.Accept(2);
  Expect(!closed.ForcedToken(), "a closed block ends a self-opened budget");

  auto zero = std::make_shared<ReasoningBudget>(*budget);
  zero->tokens = 0;
  config.reasoning_budget = zero;
  SamplerState immediate(config);
  Expect(!immediate.ForcedToken(), "no budget is spent before the opener");
  immediate.Accept(9);
  Expect(immediate.ForcedToken() == TokenId{3},
         "a zero budget forces after the opener");

  SamplerState copied(immediate);
  Expect(copied.ForcedToken() == TokenId{3}, "a copy keeps the opened budget");
  copied.ResetHistory({});
  Expect(!copied.ForcedToken(), "a reset waits for the opener again");
}

void TestEarlyEndAndNoBudget() {
  SamplingConfig config;
  config.reasoning_budget = Budget(4);
  SamplerState sampler(config);
  sampler.Accept(std::vector<TokenId>{1, 3, 1, 1, 1, 1});
  Expect(!sampler.ForcedToken(),
         "a reasoning end within the budget closes the phase for good");
  SamplerState unlimited(SamplingConfig{});
  unlimited.Accept(std::vector<TokenId>(100, 1));
  Expect(!unlimited.ForcedToken(), "requests without a budget are unchanged");
  config.reasoning_budget = Budget(0);
  Expect(SamplerState(config).ForcedToken() == TokenId{3},
         "a zero budget closes reasoning immediately");
}

// Qwen as llama.cpp runs it: the prompt ends with "<think>\n", the forced end
// is "\n</think>" (tokens 4, 3) and token 7 (a tool call) also ends reasoning.
void TestReasoningBudgetMatchesLlamaCpp() {
  SamplingConfig config;
  for (const std::size_t tokens : {1U, 2U, 4U}) {
    config.reasoning_budget = Budget(tokens, {4, 3}, {4});
    SamplerState sampler(config);
    std::vector<TokenId> emitted;
    for (int step = 0; step < 8; ++step) {
      const auto token = sampler.Sample(Logits(1));
      sampler.Accept(token);
      emitted.push_back(token);
    }
    std::vector<TokenId> expected(tokens - 1, 1);
    expected.insert(expected.end(), {4, 3});
    expected.resize(8, 1);
    Expect(emitted == expected,
           "the prompt newline counts and the newline end is forced");
  }
  config.reasoning_budget = Budget(0, {4, 3}, {4});
  SamplerState zero(config);
  Expect(zero.ForcedToken() == TokenId{3},
         "a zero budget's prompt newline stands for the forced newline");
  zero.Accept(3);
  Expect(!zero.ForcedToken(), "the forced end completes reasoning");

  auto ending = std::make_shared<ReasoningBudget>(*Budget(2, {4, 3}));
  ending->ends.push_back(7);
  config.reasoning_budget = ending;
  SamplerState tool(config);
  tool.Accept(7);
  tool.Accept(std::vector<TokenId>(4, 1));
  Expect(!tool.ForcedToken(), "a tool call ends reasoning before the budget");

  // Token 5 ends inside a UTF-8 character and token 6 completes it.
  auto utf8 = std::make_shared<ReasoningBudget>(*Budget(2));
  utf8->partial_utf8 = std::make_shared<std::vector<bool>>(
      std::vector<bool>{false, false, false, false, false, true, false, false});
  config.reasoning_budget = utf8;
  SamplerState split(config);
  split.Accept(std::vector<TokenId>{1, 5, 5});
  Expect(!split.ForcedToken(), "a spent budget waits for a whole character");
  split.Accept(6);
  Expect(split.ForcedToken() == TokenId{3},
         "the end is forced after the character completes");
}

void TestReasoningBudgetKeepsLiteralAnswer() {
  SamplingConfig config;
  config.reasoning_budget = Budget(2, {4, 3}, {4});
  for (const bool natural_end : {false, true}) {
    SamplerState sampler(config);
    if (natural_end) {
      sampler.Accept(3);
    } else {
      sampler.Accept(std::vector<TokenId>{1, 4, 3});
    }
    // Token 0 stands for a literal <think> inside answer/tool data. Gufo's
    // framing recognizes reasoning markup only in the initial phase.
    sampler.Accept(std::vector<TokenId>{6, 0, 1, 2, 1, 2, 1, 2});
    Expect(!sampler.ForcedToken() && sampler.Sample(Logits(6)) == 6,
           "literal answer tokens must not restart a completed budget");
  }

  const std::vector<TokenId> thinking{1};
  Expect(gufo::sampling::BuildDistribution(Logits(1), config, {}, thinking)
                 .best_token() == 4,
         "distribution construction enforces an exhausted reasoning budget");
  const std::vector<TokenId> answer{1, 4, 3, 6, 0, 1, 2};
  Expect(gufo::sampling::BuildDistribution(Logits(1), config, {}, answer)
                 .best_token() == 1,
         "distribution construction preserves literal answer content");
}

// With a tool or format grammar, the forced end must be a legal grammar step
// and the answer after it stays constrained.
void TestReasoningBudgetWithGrammar() {
  const std::vector<std::string> pieces{
      "thinking", "</think>", "{\"x\":", "true}", "prose", ""};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::WithReasoning(JsonConstraint::Object());
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 5};
      });
  SamplingConfig config;
  config.constraint = binding;
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = 1;
  budget->forced = {1};
  budget->ends = {1};
  config.reasoning_budget = budget;
  SamplerState sampler(config);
  sampler.Accept(sampler.Sample(std::vector<float>{5, 0, 0, 0, 0, 0}));
  const auto forced = sampler.Sample(std::vector<float>{5, 0, 0, 0, 4, 0});
  Expect(forced == 1, "the grammar request also closes at its budget");
  sampler.Accept(forced);
  Expect(!sampler.ForcedToken() &&
             sampler.Sample(std::vector<float>{5, 0, 1, 0, 4, 0}) == 2,
         "after the forced end the answer still follows the grammar");
}

// The grammar decides when reasoning ends: the close spelled as ordinary
// text, or a native call header, ends it before the budget runs out, and the
// budget must not force its close into the answer afterwards.
void TestReasoningBudgetFollowsGrammarEnd() {
  const auto generate = [](std::shared_ptr<const JsonConstraint> grammar,
                           const std::vector<std::string>& pieces,
                           std::size_t tokens,
                           const std::vector<TokenId>& reasoning,
                           const std::vector<TokenId>& preferred) {
    auto binding = std::make_shared<TokenConstraint>();
    binding->grammar = std::move(grammar);
    binding->vocabulary = std::make_shared<ConstraintVocabulary>(
        pieces.size(), [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{pieces[i], pieces[i].empty()};
        });
    SamplingConfig config;
    config.constraint = binding;
    auto budget = std::make_shared<ReasoningBudget>();
    budget->tokens = tokens;
    budget->forced = {1};
    budget->ends = {1};
    config.reasoning_budget = budget;
    SamplerState sampler(config);
    std::string text;
    try {
      sampler.Accept(reasoning);
      for (const auto token : reasoning)
        text += pieces[token];
      for (const auto token : preferred) {
        std::vector<float> logits(pieces.size(), 0.0F);
        logits[token] = 5.0F;
        const auto sampled = sampler.Sample(logits);
        sampler.Accept(sampled);
        text += pieces[sampled];
      }
    } catch (const std::exception& error) {
      text += std::string("[") + error.what() + "]";
    }
    return text;
  };

  const auto json = JsonConstraint::WithReasoning(JsonConstraint::Object());
  const std::vector<std::string> pieces{"thinking", "</think>", "</", "think>",
                                        "{\"x\":",  "true}",    ""};
  const auto spelled = generate(json, pieces, 4, {0, 2, 3, 4}, {5, 6});
  Expect(spelled == "thinking</think>{\"x\":true}",
         "a close spelled as text ends the budget too, got " + spelled);
  const auto spent = generate(json, pieces, 4, {0, 0, 0, 2}, {4, 4, 5, 6});
  Expect(spent == "thinkingthinkingthinking</</think>{\"x\":true}",
         "a partial close still reasons and the budget forces the end, got " +
             spent);

  const auto arguments = JsonConstraint::ToolParameters(
      gufo::json::parse(R"({"type":"object",
        "properties":{"value":{"type":"string","const":"42"}},
        "required":["value"],"additionalProperties":false})"),
      true, gufo::sampling::test::TypedTaggedBlockSyntax());
  const auto tools = JsonConstraint::WithReasoning(JsonConstraint::WithTools(
      nullptr, {{"record", arguments}}, true, false,
      gufo::sampling::test::TypedTaggedBlockSyntax()));
  const std::vector<std::string> native{
      "thinking", "</think>",
      "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n",
      "<｜DSML｜parameter name=\"value\" string=\"true\">42"
      "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
      ""};
  const auto called = generate(tools, native, 2, {0, 2}, {3, 4});
  Expect(called == native[0] + native[2] + native[3],
         "a native call header ends the budget too, got " + called);
}

void TestCompactTargetContract() {
  using gufo::sampling::LogitCandidate;
  const std::vector<float> logits{0.0F, 0.75F, -1.0F, 0.75F, 3.0F, 0.1F};
  // Deliberately unordered IDs. A frequency penalty can promote a token
  // whose raw logit is far below the original top-k.
  const std::vector<LogitCandidate> candidates{
      {4, 3.0F}, {2, -1.0F}, {3, 0.75F}, {1, 0.75F}};
  SamplingConfig config{.temperature = 0.7F,
                        .top_k = 2,
                        .top_p = 0.8F,
                        .frequency_penalty = -5.0F};
  SamplerState state(config);
  state.Accept(2);
  const auto expected = state.Distribution(logits);
  const auto actual = state.DistributionFromCandidates(candidates);
  Expect(expected.entries().size() == actual.entries().size(),
         "compact target retains full top-k support");
  for (std::size_t i = 0; i < expected.entries().size(); ++i)
    Expect(expected.entries()[i].token == actual.entries()[i].token &&
               std::bit_cast<std::uint64_t>(expected.entries()[i].value) ==
                   std::bit_cast<std::uint64_t>(actual.entries()[i].value),
           "compact target retains exact FP64 probabilities");
  for (unsigned mode = 0; mode < 3; ++mode) {
    auto unsupported = config;
    if (mode == 0)
      unsupported.temperature = 0;
    else if (mode == 1)
      unsupported.top_k = 0;
    else
      unsupported.reasoning_budget = Budget(0);
    bool refused = false;
    try {
      (void)SamplerState(unsupported).DistributionFromCandidates(candidates);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "compact target refuses unsupported selection semantics");
  }
}

// The top-p filter over a large vocabulary must equal the definition: sort the
// finite penalized logits, find the shortest prefix whose softmax mass reaches
// top_p times the index-order sum over every token, and normalize that prefix.
// The rows cover a wide nucleus, a penalized maximum and non-finite logits.
void TestTopPOverLargeVocabularyMatchesDefinition() {
  constexpr std::size_t kVocabulary = 5000;
  std::uint64_t lcg = 0x9e3779b97f4a7c15ULL;
  const auto uniform = [&] {
    lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>(lcg >> 40) / static_cast<float>(1U << 24);
  };
  for (const std::size_t nucleus : {std::size_t{3}, std::size_t{900}}) {
    std::vector<float> logits(kVocabulary);
    for (auto& logit : logits)
      logit = 6.0F * uniform() - 3.0F;
    for (std::size_t i = 0; i < nucleus; ++i)
      logits[(i * 7919 + 13) % kVocabulary] = 8.0F + 0.5F * uniform();
    logits[17] = std::nanf("");
    logits[18] = INFINITY;
    logits[19] = -INFINITY;
    for (const float temperature : {0.8F, 1.0F}) {
      SamplingConfig config;
      config.temperature = temperature;
      config.top_p = 0.9F;
      config.frequency_penalty = 0.37F;
      SamplerState state(config);
      const TokenId strongest = static_cast<TokenId>(
          std::max_element(logits.begin() + 20, logits.end()) - logits.begin());
      state.Accept(strongest);
      state.Accept(strongest);
      const auto actual = state.Distribution(logits);

      std::vector<gufo::sampling::Probability> sorted;
      for (std::size_t i = 0; i < kVocabulary; ++i) {
        if (!std::isfinite(logits[i]))
          continue;
        double value = logits[i];
        if (i == strongest)
          value -= static_cast<double>(config.frequency_penalty) * 2;
        sorted.push_back({static_cast<TokenId>(i), value});
      }
      std::ranges::sort(sorted, [](const auto& a, const auto& b) {
        return a.value == b.value ? a.token < b.token : a.value > b.value;
      });
      const double maximum = sorted.front().value;
      std::vector<double> terms;
      for (const auto& entry : sorted)
        terms.push_back(std::exp((entry.value - maximum) / temperature));
      double sum = 0;
      for (std::size_t i = 0; i < kVocabulary; ++i) {
        if (!std::isfinite(logits[i]))
          continue;
        const double value =
            i == strongest
                ? logits[i] - static_cast<double>(config.frequency_penalty) * 2
                : logits[i];
        sum += std::exp((value - maximum) / temperature);
      }
      const double target = static_cast<double>(config.top_p) * sum;
      double cumulative = 0;
      std::size_t keep = 0;
      while (keep < terms.size()) {
        cumulative += terms[keep++];
        if (cumulative >= target)
          break;
      }
      double total = 0;
      for (std::size_t i = 0; i < keep; ++i)
        total += terms[i];
      const auto entries = actual.entries();
      Expect(entries.size() == keep, "top-p keeps the defined prefix");
      for (std::size_t i = 0; i < keep; ++i)
        Expect(entries[i].token == sorted[i].token &&
                   std::bit_cast<std::uint64_t>(entries[i].value) ==
                       std::bit_cast<std::uint64_t>(terms[i] / total),
               "top-p probabilities are bit-exact");
    }
  }
}

}  // namespace

void TestRawLogprobs() {
  using gufo::sampling::CollectLogprobs;
  const std::vector<float> logits{1000, 999, 998, -1000};
  const auto result = CollectLogprobs(logits, 3, 2);
  const double denominator = std::log(1.0 + std::exp(-1.0) + std::exp(-2.0));
  Expect(std::abs(result->selected.logprob - (-2000.0 - denominator)) < 1e-12,
         "stable log-softmax retains very unlikely selected tokens");
  Expect(result->top.size() == 2 && result->top[0].token == 0 &&
             result->top[1].token == 1,
         "alternatives come from the complete raw vocabulary");
  Expect(!CollectLogprobs({}, 999, std::nullopt),
         "disabled collection does no work");
  Expect(CollectLogprobs(logits, 0, 0)->top.empty(),
         "zero requests selected token only");
  const auto tied = CollectLogprobs(std::vector<float>{0, 0, 0}, 2, 20);
  Expect(tied->top.size() == 3 && tied->top[0].token == 0 &&
             std::abs(tied->selected.logprob + std::log(3.0)) < 1e-12,
         "ties have deterministic token order and exact normalization");
  const auto twenty = CollectLogprobs(std::vector<float>(32, 0), 31, 20);
  Expect(twenty->top.size() == 20 && twenty->top.back().token == 19 &&
             twenty->selected.token == 31,
         "twenty alternatives retain an independently selected token");
  const std::vector<std::string> pieces{"prose", "{", "}", ""};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 3};
      });
  SamplingConfig constrained;
  constrained.constraint = binding;
  constrained.logprobs = 2;
  SamplerState grammar(constrained);
  const auto selected = grammar.Sample(logits);
  const auto raw = CollectLogprobs(logits, selected, constrained.logprobs);
  Expect(selected == 1 && raw->top[0].token == 0 &&
             std::abs(raw->selected.logprob + 1 + denominator) < 1e-12,
         "grammar masks change selection but not raw probabilities");
  for (const float temperature : {0.F, 0.7F}) {
    SamplingConfig config;
    config.temperature = temperature;
    config.top_k = 2;
    config.presence_penalty = 0.5;
    config.seed = 42;
    SamplerState plain(config);
    config.logprobs = 2;
    SamplerState observed(config);
    for (int i = 0; i < 16; ++i) {
      const auto a = plain.Sample(logits), b = observed.Sample(logits);
      const auto probabilities = CollectLogprobs(logits, b, config.logprobs);
      Expect(a == b && plain.rng_state() == observed.rng_state(),
             "observation preserves selection and RNG");
      Expect(std::abs(probabilities->top[0].logprob + denominator) < 1e-12,
             "raw logprobs ignore temperature, truncation and penalties");
      plain.Accept(a);
      observed.Accept(b);
    }
  }
  for (const auto invalid :
       {std::vector<float>{INFINITY}, std::vector<float>{NAN},
        std::vector<float>{-INFINITY}}) {
    bool failed = false;
    try {
      (void)CollectLogprobs(invalid, 0, 0);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    Expect(failed, "invalid raw distributions fail explicitly");
  }
}

// The constrained top-k fast path and the compact-candidate path must equal
// masking the full row and sampling it without the constraint.
void TestConstrainedTopKMatchesMaskedRow() {
  using gufo::sampling::LogitCandidate;
  std::uint64_t rng = 0x1234567;
  const auto next = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  const std::vector<std::string> fragments{
      "{",     "}", "\"x\"", ":",        "1",       "2",       "true",
      "false", ",", " ",     "\"",       "a",       "{\"x\":", "null",
      "[",     "]", "prose", "</think>", "thinking"};
  std::size_t compared = 0, compact = 0;
  for (int trial = 0; trial < 600; ++trial) {
    const std::size_t vocab = 64 + next() % 3000;
    std::vector<std::string> pieces(vocab);
    for (std::size_t i = 0; i + 1 < vocab; ++i)
      pieces[i] = fragments[next() % fragments.size()];
    auto binding = std::make_shared<TokenConstraint>();
    binding->grammar =
        trial % 2 == 0
            ? JsonConstraint::Object()
            : JsonConstraint::WithReasoning(JsonConstraint::Object());
    binding->vocabulary =
        std::make_shared<ConstraintVocabulary>(vocab, [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{pieces[i], i + 1 == vocab};
        });
    SamplingConfig config;
    config.temperature = 0.2F + static_cast<float>(next() % 100) / 100.0F;
    config.top_k = static_cast<std::int32_t>(1 + next() % 80);
    if (next() % 2)
      config.top_p = 0.5F + static_cast<float>(next() % 50) / 100.0F;
    if (next() % 3 == 0)
      config.min_p = static_cast<float>(next() % 20) / 100.0F;
    config.min_keep = next() % 4;
    if (next() % 2)
      config.presence_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 2)
      config.frequency_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 3 == 0)
      config.repeat_penalty = 1.0F + static_cast<float>(next() % 5) / 10.0F;
    config.constraint = binding;
    std::vector<TokenId> prompt(next() % 40);
    for (auto& token : prompt)
      token = static_cast<TokenId>(next() % vocab);
    SamplerState sampler(config, prompt);
    // Walk a few grammar steps through allowed tokens.
    const std::size_t steps = next() % 6;
    for (std::size_t step = 0; step < steps; ++step) {
      std::vector<TokenId> allowed;
      for (TokenId t = 0; t < vocab; ++t)
        if (sampler.AllowsToken(t))
          allowed.push_back(t);
      if (allowed.empty())
        break;
      sampler.Accept(allowed[next() % allowed.size()]);
    }
    std::vector<float> logits(vocab);
    const bool ties = next() % 2;
    for (auto& v : logits)
      v = ties ? static_cast<float>(next() % 16) / 4.0F - 2.0F
               : static_cast<float>(
                     static_cast<double>(next() % 100000) / 10000.0 - 5.0);
    if (next() % 4 == 0)
      logits[next() % vocab] = -std::numeric_limits<float>::infinity();
    std::vector<float> masked(logits);
    bool any = false;
    for (TokenId t = 0; t < vocab; ++t) {
      if (!sampler.AllowsToken(t))
        masked[t] = -std::numeric_limits<float>::infinity();
      else
        any = any || std::isfinite(masked[t]);
    }
    if (!any || sampler.ForcedToken())
      continue;
    const auto expected = sampler.WithoutConstraint().Distribution(masked);
    const auto same = [&](const gufo::sampling::SamplingDistribution& actual,
                          std::string_view what) {
      Expect(expected.entries().size() == actual.entries().size(), what);
      for (std::size_t i = 0; i < expected.entries().size(); ++i)
        Expect(expected.entries()[i].token == actual.entries()[i].token &&
                   std::bit_cast<std::uint64_t>(expected.entries()[i].value) ==
                       std::bit_cast<std::uint64_t>(actual.entries()[i].value),
               what);
    };
    same(sampler.Distribution(logits), "constrained top-k equals masked row");
    ++compared;
    // GPU candidate layout: the top 64 unpenalized logits (optionally only
    // allowed ones), then every penalized token with its raw logit.
    std::vector<bool> penalized(vocab, false);
    for (const auto& penalty : sampler.penalties())
      penalized[penalty.token] = true;
    const bool gpu_mask = next() % 2;
    std::vector<LogitCandidate> pool;
    for (TokenId t = 0; t < vocab; ++t)
      if (!penalized[t] && (!gpu_mask || sampler.AllowsToken(t)))
        pool.push_back({t, std::isfinite(logits[t])
                               ? logits[t]
                               : -std::numeric_limits<float>::infinity()});
    std::stable_sort(pool.begin(), pool.end(),
                     [](auto a, auto b) { return a.value > b.value; });
    std::vector<LogitCandidate> candidates;
    for (std::size_t i = 0; i < 64; ++i)
      candidates.push_back(
          i < pool.size() && std::isfinite(pool[i].value)
              ? pool[i]
              : LogitCandidate{UINT32_MAX,
                               -std::numeric_limits<float>::infinity()});
    for (const auto& penalty : sampler.penalties())
      candidates.push_back({penalty.token, logits[penalty.token]});
    if (const auto actual =
            sampler.TryDistributionFromCandidates(candidates, 64)) {
      same(*actual, "constrained compact candidates equal masked row");
      ++compact;
    }
  }
  std::cout << "constrained fuzz: " << compared << " rows, " << compact
            << " compact\n";
  Expect(compared > 300 && compact > 50, "fuzz covered both paths");
}

// Greedy sampling under a grammar equals the unconstrained greedy argmax of
// the masked row (same penalties, lowest token ID on ties), including rows
// long enough for skipped blocks and grammars that mask only a few tokens.
void TestConstrainedGreedyMatchesMaskedRow() {
  std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
  const auto next = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  const std::vector<std::string> fragments{
      "{",     "}", "\"x\"",       ":",          "1", "true",
      ",",     " ", "a",           "prose",      "<", "tool",
      "_call", ">", "<tool_call>", "<tool_call", "\n"};
  std::size_t compared = 0, penalized = 0;
  for (int trial = 0; trial < 120; ++trial) {
    const std::size_t vocab =
        trial % 10 == 0 ? 150000 + next() % 2000 : 64 + next() % 6000;
    std::vector<std::string> pieces(vocab);
    for (std::size_t i = 0; i + 1 < vocab; ++i)
      pieces[i] = fragments[next() % fragments.size()];
    auto binding = std::make_shared<TokenConstraint>();
    binding->grammar =
        trial % 2 == 0
            ? JsonConstraint::WithoutTools(JsonConstraint::ToolFormat::kQwen)
            : JsonConstraint::Object();
    binding->vocabulary =
        std::make_shared<ConstraintVocabulary>(vocab, [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{pieces[i], i + 1 == vocab};
        });
    SamplingConfig plain;
    if (next() % 3 != 0)
      plain.presence_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 2)
      plain.frequency_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 3 == 0)
      plain.repeat_penalty = 1.0F + static_cast<float>(next() % 5) / 10.0F;
    auto config = plain;
    config.constraint = binding;
    std::vector<TokenId> prompt(next() % 200);
    for (auto& token : prompt)
      token = static_cast<TokenId>(next() % vocab);
    SamplerState sampler(config, prompt), reference(plain, prompt);
    for (int step = 0; step < 4; ++step) {
      std::vector<float> logits(vocab);
      const bool ties = next() % 2;
      for (auto& v : logits)
        v = ties ? static_cast<float>(next() % 16) / 4.0F - 2.0F
                 : static_cast<float>(
                       static_cast<double>(next() % 100000) / 10000.0 - 5.0);
      if (next() % 2)  // the best raw logit is often a masked token
        for (TokenId t = 0; t < vocab; ++t)
          if (!sampler.AllowsToken(t))
            logits[t] = 50.0F;
      std::vector<float> masked(logits);
      bool any = false;
      for (TokenId t = 0; t < vocab; ++t) {
        if (!sampler.AllowsToken(t))
          masked[t] = -std::numeric_limits<float>::infinity();
        else
          any = true;
      }
      if (!any || sampler.ForcedToken())
        break;
      const TokenId expected = reference.Sample(masked);
      const TokenId token = sampler.Sample(logits);
      Expect(token == expected,
             "constrained greedy differs from the masked argmax");
      ++compared;
      penalized += !sampler.penalties().empty();
      sampler.Accept(token);
      reference.Accept(token);
    }
  }
  std::cout << "constrained greedy: " << compared << " rows\n";
  Expect(compared > 200 && penalized > 100, "constrained greedy not covered");
}

// Sample() draws the whole-row (temperature and min-p only) case without
// building the distribution: token and RNG state must equal
// Distribution(logits).Sample() for every row, including rows with one
// surviving token (no draw), masked entries, penalties and rows long enough
// for the threaded pass.
void TestLinearSampleMatchesDistribution() {
  std::uint64_t rng = 0x243F6A8885A308D3ULL;
  const auto next = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  std::size_t draws = 0, single = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const std::size_t vocab = trial % 8 == 0   ? 200058
                              : trial % 8 == 1 ? 16384 + next() % 40000
                                               : 2 + next() % 5000;
    SamplingConfig config;
    config.temperature = 0.1F + static_cast<float>(next() % 200) / 100.0F;
    if (next() % 3 == 0)
      config.min_p = static_cast<float>(1 + next() % 30) / 100.0F;
    config.min_keep = next() % 2;
    if (next() % 3 == 0)
      config.presence_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 3 == 0)
      config.frequency_penalty = static_cast<float>(next() % 41) / 10.0F - 2.0F;
    if (next() % 4 == 0)
      config.repeat_penalty = 1.0F + static_cast<float>(next() % 5) / 10.0F;
    config.seed = static_cast<std::int64_t>(next() % 100000);
    std::vector<TokenId> prompt(next() % 60);
    for (auto& token : prompt)
      token = static_cast<TokenId>(next() % vocab);
    std::vector<float> logits(vocab);
    const int shape = static_cast<int>(next() % 4);
    for (auto& v : logits)
      v = shape == 0
              ? static_cast<float>(next() % 16) / 4.0F - 2.0F
              : static_cast<float>(
                    static_cast<double>(next() % 600000) / 10000.0 - 30.0);
    if (shape == 2)  // one token far above the rest
      logits[next() % vocab] = 2000.0F;
    if (shape == 3)
      for (std::size_t i = 0; i < vocab; i += 1 + next() % 7)
        logits[i] = -std::numeric_limits<float>::infinity();
    logits[next() % vocab] = 1.0F;  // at least one finite entry
    SamplerState fast(config, prompt), reference(config, prompt);
    for (int step = 0; step < 3; ++step) {
      const auto before = reference.rng_state();
      const TokenId expected =
          reference.Distribution(logits).Sample(reference.mutable_rng_state());
      const TokenId token = fast.Sample(logits);
      Expect(token == expected, "linear sample differs from its distribution");
      Expect(fast.rng_state() == reference.rng_state(),
             "linear sample advanced the RNG differently");
      (reference.rng_state() == before ? single : draws) += 1;
      fast.Accept(token);
      reference.Accept(expected);
    }
  }
  Expect(draws > 600 && single > 30, "linear sample cases not covered");
}

void TestDraftGrammarTokensStylesAndGuards() {
  const auto schema = gufo::json::parse(R"({
    "type": "object",
    "properties": {
      "act": {"type": "string", "enum": ["schedule", "decline"]},
      "note": {"type": "string"},
      "urgent": {"type": "boolean"}
    },
    "required": ["act", "note", "urgent"],
    "additionalProperties": false
  })");
  const auto grammar = JsonConstraint::Compile(schema, true);
  const std::vector<ConstraintVocabulary::Piece> pieces = {
      {"", true},            // 0: stop
      {"{\"", false},        // 1
      {"{\n", false},        // 2
      {"  \"", false},       // 3
      {"act", false},        // 4
      {"\":\"", false},      // 5
      {"\": \"", false},     // 6
      {"s", false},          // 7
      {"chedule", false},    // 8
      {"\",\"", false},      // 9
      {"\",\n  \"", false},  // 10
      {"note", false},       // 11
      {"2:30, ok", false},   // 12 (string with ':' and ',' inside!)
      {"urgent", false},     // 13
      {"\":", false},        // 14
      {"\": ", false},       // 15
      {"true", false},       // 16
      {"}", false},          // 17
      {"\n}", false},        // 18
      {"\"", false},         // 19
      {":", false},          // 20
      {",", false},          // 21
  };
  auto vocab = std::make_shared<ConstraintVocabulary>(
      static_cast<std::uint32_t>(pieces.size()),
      [&](std::uint32_t id) { return pieces[id]; });
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = grammar;
  constraint->vocabulary = vocab;

  // 1. Compact JSON auto-learns compact separators and ignores ':' / ',' inside
  // strings.
  SamplingConfig config;
  config.constraint = constraint;
  SamplerState compact(config);
  compact.Accept(1);  // {"
  Expect(compact.DraftGrammarTokens(8) == (std::vector<TokenId>{4, 14}),
         "before colon style is seen, bridges act\":");
  compact.Accept(4);  // act
  compact.Accept(5);  // ":"
  compact.Accept(7);  // s
  Expect(compact.DraftGrammarTokens(8) == (std::vector<TokenId>{8, 9, 11, 5}),
         "compact style drafts chedule\",\"note\":\"");
  compact.Accept(8);
  compact.Accept(9);
  compact.Accept(11);
  compact.Accept(5);
  compact.Accept(12);  // "2:30, ok" inside string must NOT corrupt style!
  compact.Accept(19);  // closing "
  Expect(
      compact.DraftGrammarTokens(8) == (std::vector<TokenId>{21, 19, 13, 14}),
      "compact style stays intact after string containing ': ' and ', '");

  // 2. Pretty 2-space JSON auto-learns "\n  " and ": ".
  SamplerState pretty(config);
  pretty.Accept(2);  // {\n
  pretty.Accept(3);  //   "
  pretty.Accept(4);  // act
  pretty.Accept(6);  // ": "
  pretty.Accept(7);  // s
  Expect(pretty.DraftGrammarTokens(8) == (std::vector<TokenId>{8, 10, 11, 6}),
         "pretty style drafts chedule\",\\n  \"note\": \"");
  pretty.Accept(8);
  pretty.Accept(10);
  pretty.Accept(11);
  pretty.Accept(6);
  pretty.Accept(12);  // 2:30, ok
  pretty.Accept(19);  // "
  // Verify closing brace on pretty style after all required fields:
  SamplerState pretty_close(config);
  for (TokenId t :
       {TokenId{2}, TokenId{3}, TokenId{4}, TokenId{6}, TokenId{7}, TokenId{8},
        TokenId{10}, TokenId{11}, TokenId{6}, TokenId{12}, TokenId{10},
        TokenId{13}, TokenId{15}, TokenId{16}}) {
    pretty_close.Accept(t);
  }
  Expect(pretty_close.DraftGrammarTokens(8) == (std::vector<TokenId>{18}),
         "pretty style drafts \\n} at end of object");

  // 3. Guards: WithoutConstraint, ResetHistory, and ForcedToken().
  Expect(compact.WithoutConstraint().DraftGrammarTokens(8).empty(),
         "WithoutConstraint returns no grammar drafts");
  compact.ResetHistory({});
  Expect(compact.DraftGrammarTokens(8).empty() ||
             compact.AllowsToken(compact.DraftGrammarTokens(8).front()),
         "ResetHistory clears observed style and resets grammar state");
  SamplingConfig forcing = config;
  forcing.reasoning_budget = Budget(0, {0});
  SamplerState forced_sampler(forcing);
  Expect(forced_sampler.ForcedToken().has_value() &&
             forced_sampler.DraftGrammarTokens(8).empty(),
         "ForcedToken suppresses grammar drafting");
}

void TestThinkingTemperaturePhaseSwitch() {
  using gufo::sampling::LogitCandidate;
  // Validation rejects negative and non-finite thinking_temperature.
  for (const float bad : {-0.01F, std::nanf(""), INFINITY, -INFINITY}) {
    SamplingConfig invalid;
    invalid.temperature = 0.6F;
    invalid.thinking_temperature = bad;
    bool threw = false;
    try {
      invalid.Validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw, "invalid thinking_temperature must throw");
  }

  const std::vector<float> logits{0.1F, 2.0F, 1.5F, 0.8F, -0.5F};
  const std::vector<LogitCandidate> candidates{
      {1, 2.0F}, {2, 1.5F}, {3, 0.8F}, {0, 0.1F}};
  const std::vector<TokenId> shortlist_ids{1, 2, 3};
  const std::vector<float> shortlist_logits{2.0F, 1.5F, 0.8F};

  auto check_dist_equal = [&](const gufo::sampling::SamplingDistribution& a,
                              const gufo::sampling::SamplingDistribution& b,
                              const char* msg) {
    Expect(a.entries().size() == b.entries().size(), msg);
    for (std::size_t i = 0; i < a.entries().size(); ++i) {
      Expect(a.entries()[i].token == b.entries()[i].token &&
                 std::bit_cast<std::uint64_t>(a.entries()[i].value) ==
                     std::bit_cast<std::uint64_t>(b.entries()[i].value),
             msg);
    }
  };

  // Unlimited reasoning phase: stays at thinking_temperature until </think>
  // (4).
  auto unlimited = std::make_shared<ReasoningBudget>();
  unlimited->tokens = ReasoningBudget::kUnlimitedTokens;
  unlimited->ends = {4};
  {
    SamplingConfig cfg;
    cfg.temperature = 0.4F;
    cfg.thinking_temperature = 1.2F;
    cfg.top_k = 3;
    cfg.reasoning_budget = unlimited;
    SamplerState state(cfg);

    SamplingConfig ref_think_cfg{.temperature = 1.2F, .top_k = 3};
    SamplingConfig ref_ans_cfg{.temperature = 0.4F, .top_k = 3};
    const auto ref_think = SamplerState(ref_think_cfg).Distribution(logits);
    const auto ref_ans = SamplerState(ref_ans_cfg).Distribution(logits);

    Expect(state.InReasoningPhase(), "prompt-opened reasoning starts active");
    Expect(state.EffectiveTemperature() == 1.2F,
           "thinking phase uses thinking_temperature");
    Expect(state.HasPendingTemperatureChange(),
           "pending switch true while inside thinking");
    Expect(!state.ForcedToken().has_value(),
           "unlimited reasoning budget never forces end");
    check_dist_equal(state.Distribution(logits), ref_think,
                     "full distribution uses thinking_temperature");
    check_dist_equal(
        state.DistributionFromCandidates(candidates), ref_think,
        "compact candidate distribution uses thinking_temperature");
    check_dist_equal(state.Distribution(shortlist_logits, shortlist_ids),
                     SamplerState(ref_think_cfg)
                         .Distribution(shortlist_logits, shortlist_ids),
                     "shortlist distribution uses thinking_temperature");

    // Non-end tokens keep thinking_temperature indefinitely without forcing.
    for (int i = 0; i < 10; ++i) {
      state.Accept(1);
      Expect(state.InReasoningPhase() && !state.ForcedToken().has_value() &&
                 state.EffectiveTemperature() == 1.2F,
             "unlimited reasoning stays active until end token");
    }

    // WithoutConstraint preserves reasoning phase and thinking_temperature.
    auto draft = state.WithoutConstraint();
    Expect(draft.EffectiveTemperature() == 1.2F,
           "WithoutConstraint keeps thinking_temperature");

    // Accepting </think> (4) switches immediately to answer temperature.
    state.Accept(4);
    Expect(!state.InReasoningPhase(), "end token leaves reasoning phase");
    Expect(state.EffectiveTemperature() == 0.4F,
           "answer phase switches to temperature");
    Expect(!state.HasPendingTemperatureChange(),
           "no pending switch after reasoning closes");
    check_dist_equal(state.Distribution(logits), ref_ans,
                     "full distribution uses answer temperature after end");
    check_dist_equal(state.DistributionFromCandidates(candidates), ref_ans,
                     "compact distribution uses answer temperature after end");
    check_dist_equal(
        state.Distribution(shortlist_logits, shortlist_ids),
        SamplerState(ref_ans_cfg).Distribution(shortlist_logits, shortlist_ids),
        "shortlist distribution uses answer temperature after end");
  }

  // Stochastic thinking (0.9) -> greedy answer (0.0).
  {
    SamplingConfig cfg;
    cfg.temperature = 0.0F;
    cfg.thinking_temperature = 0.9F;
    cfg.top_k = 3;
    cfg.reasoning_budget = unlimited;
    SamplerState state(cfg);
    Expect(state.UsesRandomSampling(), "stochastic thinking uses RNG");
    Expect(!state.CanSelectArgmax(1),
           "cannot select argmax while thinking_temperature > 0");
    state.Accept(4);
    Expect(!state.UsesRandomSampling(), "greedy answer disables RNG");
    Expect(state.CanSelectArgmax(1), "answer phase permits greedy argmax");
    Expect(!state.TryDistributionFromCandidates(candidates, 4).has_value(),
           "greedy answer declines compact stochastic candidate distribution");
    Expect(state.Sample(logits) == 1, "greedy answer returns argmax");
  }

  // Greedy thinking (0.0) -> stochastic answer (0.9).
  {
    SamplingConfig cfg;
    cfg.temperature = 0.9F;
    cfg.thinking_temperature = 0.0F;
    cfg.reasoning_budget = unlimited;
    SamplerState state(cfg);
    Expect(!state.UsesRandomSampling(), "greedy thinking disables RNG");
    Expect(state.CanSelectArgmax(1), "greedy thinking permits argmax");
    Expect(state.Sample(logits) == 1, "greedy thinking selects argmax");
    state.Accept(4);
    Expect(state.UsesRandomSampling(), "answer phase enables RNG");
    Expect(!state.CanSelectArgmax(1), "stochastic answer forbids argmax");
    Expect(state.EffectiveTemperature() == 0.9F,
           "answer phase uses temperature 0.9");
  }

  // Opener (kAuto) mode: uses temperature until <think> (3), then switches.
  {
    auto auto_budget = std::make_shared<ReasoningBudget>();
    auto_budget->tokens = ReasoningBudget::kUnlimitedTokens;
    auto_budget->opener = 3;
    auto_budget->ends = {4};
    SamplingConfig cfg;
    cfg.temperature = 0.5F;
    cfg.thinking_temperature = 1.1F;
    cfg.reasoning_budget = auto_budget;
    SamplerState opened(cfg);
    Expect(!opened.InReasoningPhase() && opened.EffectiveTemperature() == 0.5F,
           "kWaitingOpen uses answer temperature before opener");
    opened.Accept(3);
    Expect(opened.InReasoningPhase() && opened.EffectiveTemperature() == 1.1F,
           "accepting opener enters thinking_temperature");
    opened.Accept(4);
    Expect(!opened.InReasoningPhase() && opened.EffectiveTemperature() == 0.5F,
           "accepting closer returns to answer temperature");

    SamplerState skipped(cfg);
    skipped.Accept(1);
    Expect(
        !skipped.InReasoningPhase() && !skipped.HasPendingTemperatureChange(),
        "non-blank non-opener closes reasoning permanently");
  }

  // Combined finite reasoning budget + thinking_temperature.
  {
    SamplingConfig cfg;
    cfg.temperature = 0.3F;
    cfg.thinking_temperature = 1.0F;
    cfg.reasoning_budget = Budget(2);
    SamplerState state(cfg);
    Expect(state.EffectiveTemperature() == 1.0F, "starts at thinking temp");
    state.Accept(1);
    Expect(state.EffectiveTemperature() == 1.0F, "still thinking after 1 tok");
    state.Accept(2);
    Expect(state.ForcedToken() == TokenId{3}, "budget forces </think>");
    state.Accept(3);
    Expect(!state.InReasoningPhase() && state.EffectiveTemperature() == 0.3F,
           "switches to answer temp after forced </think>");
  }
}

int main() {
  TestLinearSampleMatchesDistribution();
  TestConstrainedTopKMatchesMaskedRow();
  TestConstrainedGreedyMatchesMaskedRow();
  TestRawLogprobs();
  TestReasoningBudgetForcesTheEnd();
  TestReasoningBudgetWaitsForOpener();
  TestEarlyEndAndNoBudget();
  TestReasoningBudgetMatchesLlamaCpp();
  TestReasoningBudgetKeepsLiteralAnswer();
  TestReasoningBudgetWithGrammar();
  TestReasoningBudgetFollowsGrammarEnd();
  TestThinkingTemperaturePhaseSwitch();
  TestCompactTargetContract();
  TestTopPOverLargeVocabularyMatchesDefinition();
  TestDraftGrammarTokensStylesAndGuards();
  std::cout << "sampling_test passed\n";
  return 0;
}
