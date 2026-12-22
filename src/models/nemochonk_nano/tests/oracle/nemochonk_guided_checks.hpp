// Guided selection checks of nemochonk_nano_spec_check: a chat request with a
// tool grammar (reasoning, free text, call name, arguments, completion),
// rendered by the model's template and bound as the server binds it. For
// each rule (greedy, the default sampler for two seeds, and one of them with
// a screen too narrow to prove any token) one-token
// decoding on screened rows must emit the tokens of the whole-row rule on
// the host (greedy: SamplerState::Sample, the masked argmax), and MTP chains,
// verification trees and batched verification the tokens of one-token
// decoding.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

namespace gufo::models::nemochonk::guided_checks {

namespace nt = ::nemochonk::text;
namespace sp = ::gufo::sampling;

/// The rendered prompt and the grammar (none without a tool) of a request.
struct ToolRequest {
  std::unique_ptr<nt::Tokenizer> tok;
  std::shared_ptr<const sp::ConstraintVocabulary> vocabulary;
  std::vector<std::int32_t> prompt;
  std::shared_ptr<const sp::TokenConstraint> constraint;
};

inline std::string PieceOf(const nt::Tokenizer& tok, std::uint32_t id) {
  const auto bytes = tok.TokenBytes(id);
  if (!bytes.empty() && bytes.front() == '[')
    return std::string(nt::dialect::StreamSpelling(bytes));
  return std::string(bytes);
}

/// Renders a user message, with one required tool (or none, "").
inline void SetRequest(ToolRequest& r, const std::string& message,
                       const std::string& tool_name, const std::string& schema,
                       ReasoningEffort effort) {
  ext::ChatRequest request({ext::ChatMessage(ext::ChatRole::kUser, message)});
  request.reasoning.effort = effort;
  r.constraint.reset();
  if (!tool_name.empty()) {
    ext::ChatTool tool;
    tool.name = tool_name;
    tool.description = "Calls " + tool_name;
    tool.parameters_json = schema;
    tool.definition_json = R"({"type":"function","function":{"name":")" +
                           tool_name + R"(","description":")" +
                           tool.description + R"(","parameters":)" + schema +
                           "}}";
    const auto dialect = nt::dialect::MakeToolDialect();
    std::vector<sp::JsonConstraint::Tool> tools;
    tools.emplace_back(tool.name, sp::JsonConstraint::ToolParameters(
                                      json::parse(tool.parameters_json), false,
                                      *dialect.syntax));
    auto grammar = sp::JsonConstraint::WithTools(nullptr, std::move(tools),
                                                 false, true, *dialect.syntax);
    grammar = sp::JsonConstraint::WithReasoning(
        grammar, nt::dialect::kThinkClose, nt::dialect::kThinkOpen);
    auto binding = std::make_shared<sp::TokenConstraint>();
    binding->grammar = std::move(grammar);
    binding->vocabulary = r.vocabulary;
    r.constraint = std::move(binding);
    request.tools = {std::move(tool)};
  }
  const auto rendered = nt::gufo_adapter::Render(request);
  nt::PromptTokens pt;
  std::string err;
  if (!nt::Tokenize(*r.tok, rendered, {}, &pt, &err))
    throw std::runtime_error("prompt: " + err);
  r.prompt.assign(pt.ids.begin(), pt.ids.end());
}

inline ToolRequest MakeToolRequest(const std::string& model) {
  ToolRequest out;
  std::string err;
  out.tok = nt::Tokenizer::CreateFromGguf(model, &err);
  if (!out.tok)
    throw std::runtime_error("tokenizer: " + err);
  out.vocabulary = std::make_shared<const sp::ConstraintVocabulary>(
      static_cast<std::uint32_t>(out.tok->VocabSize()), [&](std::uint32_t id) {
        const bool stop = out.tok->IsStop(id);
        return sp::ConstraintVocabulary::Piece{
            stop ? std::string{} : PieceOf(*out.tok, id), stop};
      });
  SetRequest(
      out,
      "First say in one sentence what you will do, then create a high "
      "priority ticket for a login page crash on Safari, with 3 reproduction "
      "steps.",
      "create_ticket",
      R"({"type":"object","properties":{"title":{"type":"string"},)"
      R"("priority":{"type":"string","enum":["low","medium","high"]},)"
      R"("steps":{"type":"array","items":{"type":"object","properties":{)"
      R"("description":{"type":"string"},"expected_result":{"type":"string"},)"
      R"("is_blocking":{"type":"boolean"}},"required":["description",)"
      R"("expected_result","is_blocking"]}}},)"
      R"("required":["title","priority","steps"]})",
      ReasoningEffort::kLow);
  return out;
}

/// One rule's request: its sampler at the start and the guided rule.
struct Case {
  std::string name;
  sp::SamplerState sampler;
  Guided rule;
};

inline Case MakeCase(const ToolRequest& r, std::string name, float t,
                     std::int64_t seed) {
  sp::SamplingConfig c;
  c.temperature = t;
  c.min_p = t > 0.0F ? 0.005F : 0.0F;
  c.top_k = 0;
  c.top_p = 1.0F;
  c.seed = seed;
  c.constraint = r.constraint;
  sp::SamplerState s(c);
  const auto vocab = static_cast<std::uint32_t>(r.tok->VocabSize());
  std::optional<CoupledSampling> coupled;
  if (t > 0.0F)
    coupled = MakeCoupledSampling(s.rng_state(), t, c.min_p, vocab);
  return {std::move(name), std::move(s), MakeGuided(coupled, vocab)};
}

struct Out {
  std::vector<std::int32_t> tokens;
  double seconds{0};
  std::size_t steps{0};
};

inline std::unique_ptr<Session> Prefilled(Engine& e, const ToolRequest& r) {
  auto s = e.NewSession();
  e.Prefill(*s, r.prompt, true);
  (void)hipStreamSynchronize(e.stream());
  return s;
}

/// One token a step until the stop token or `gen`. `whole`: whole rows and
/// the rule on the host; otherwise the runner's SelectRow and Advance.
inline Out OneToken(Engine& e, const ToolRequest& r, const Case& k,
                    CoupledPicker& pk, std::size_t gen, bool whole) {
  Out out;
  auto s = Prefilled(e, r);
  auto state = k.sampler;
  std::vector<float> host(r.tok->VocabSize());
  const auto t0 = std::chrono::steady_clock::now();
  while (out.tokens.size() < gen) {
    std::int32_t t = 0;
    if (whole) {
      (void)hipMemcpyAsync(host.data(), s->logits(), host.size() * 4,
                           hipMemcpyDeviceToHost, e.stream());
      (void)hipStreamSynchronize(e.stream());
      if (k.rule.coupled) {
        (void)state.NeedsConstraintMask();
        t = GuidedPickRow(
            k.rule, host, static_cast<std::uint32_t>(s->position()),
            [&](std::int32_t id) {
              return state.AllowsToken(static_cast<sp::TokenId>(id));
            });
      } else {
        t = static_cast<std::int32_t>(state.Sample(host));
      }
    } else {
      t = GuidedSelect(e, *s, pk, k.rule, state);
    }
    out.tokens.push_back(t);
    ++out.steps;
    if (r.tok->IsStop(static_cast<std::uint32_t>(t)))
      break;
    state.Accept(static_cast<sp::TokenId>(t));
    const std::int32_t one[1] = {t};
    e.Decode(*s, one, nullptr,
             whole ? std::nullopt : std::optional<float>(k.rule.screen));
  }
  (void)hipStreamSynchronize(e.stream());
  out.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  return out;
}

/// A session decoding speculatively, as the runner's DecodeStep does: the
/// next token is selected (from the frontier when the last verification did
/// not prove it) or left by the last step.
struct Lane {
  std::unique_ptr<Session> s;
  sp::SamplerState state;
  std::int32_t next{kGuidedUnresolved};
  std::vector<std::int32_t> tokens;
  bool done{false};
};

inline Lane MakeLane(Engine& e, const ToolRequest& r, const Case& k) {
  return {Prefilled(e, r), k.sampler, kGuidedUnresolved, {}, false};
}

/// Emits `t`; false at the lane's end.
inline bool Emit(const ToolRequest& r, Lane& l, std::int32_t t,
                 std::size_t gen) {
  l.tokens.push_back(t);
  if (r.tok->IsStop(static_cast<std::uint32_t>(t)) || l.tokens.size() >= gen)
    l.done = true;
  else
    l.state.Accept(static_cast<sp::TokenId>(t));
  return !l.done;
}

/// The step's first token, emitted. False at the end.
inline bool Anchor(Engine& e, const ToolRequest& r, const Case& k, Lane& l,
                   CoupledPicker& pk, std::size_t gen, std::int32_t& t) {
  t = l.next != kGuidedUnresolved ? l.next
                                  : GuidedSelect(e, *l.s, pk, k.rule, l.state);
  l.next = kGuidedUnresolved;
  return Emit(r, l, t, gen);
}

/// Guided MTP drafts after `t`, gated as the runner gates them.
inline std::vector<std::int32_t> Drafts(Engine& e, const ToolRequest& r,
                                        const Case& k, Lane& l, std::int32_t t,
                                        int depth) {
  std::vector<std::int32_t> rows{t};
  auto state = l.state;
  const auto pos0 = static_cast<std::uint32_t>(l.s->position());
  for (int d = 0; d < depth; ++d) {
    std::int32_t ids[kCoupledDraftTop];
    float lg[kCoupledDraftTop];
    e.MtpDraftTop(*l.s, rows.back(), d, kCoupledDraftTop, ids, lg);
    const auto pick =
        GuidedDraftPick(k.rule, ids, lg, kCoupledDraftTop,
                        pos0 + 1 + static_cast<std::uint32_t>(d), state);
    if (pick.best < 0)
      break;
    rows.push_back(pick.best);
    if (pick.p_best < Engine::kDraftGate ||
        r.tok->IsStop(static_cast<std::uint32_t>(pick.best)))
      break;
    state.Accept(static_cast<sp::TokenId>(pick.best));
  }
  return rows;
}

/// The lane's predictions of its rows verified from `pos0`: emits the accepted
/// drafts, leaves the next token, and returns the rows to keep.
inline int Take(Engine& e, const ToolRequest& r, const Case& k, Lane& l,
                CoupledPicker& pk, const float* logits,
                std::span<const std::int32_t> rows, std::size_t pos0,
                std::size_t gen) {
  std::uint32_t pos[Engine::kMaxVerifyRows];
  for (std::size_t i = 0; i < rows.size(); ++i)
    pos[i] = static_cast<std::uint32_t>(pos0 + 1 + i);
  auto state = l.state;
  std::size_t accepted = 0;
  const auto best = GuidedPredict(
      e.stream(), pk, k.rule, logits, rows, 0, pos, state,
      [&](std::int32_t t) {
        return r.tok->IsStop(static_cast<std::uint32_t>(t));
      },
      &accepted);
  for (std::size_t i = 0; i < accepted && !l.done; ++i)
    (void)Emit(r, l, best[i], gen);
  l.next = best[accepted];
  return static_cast<int>(accepted) + 1;
}

/// MTP chains of up to `depth` drafts, or the runner's verification trees.
inline Out Speculative(Engine& e, const ToolRequest& r, const Case& k,
                       CoupledPicker& pk, float* vl, std::size_t gen, int depth,
                       bool tree) {
  Out out;
  auto l = MakeLane(e, r, k);
  const auto t0 = std::chrono::steady_clock::now();
  std::int32_t t = 0;
  while (!l.done && Anchor(e, r, k, l, pk, gen, t)) {
    ++out.steps;
    if (!tree) {
      const auto rows = Drafts(e, r, k, l, t, depth);
      const std::size_t pos0 = l.s->position();
      e.Verify(*l.s, rows, vl, k.rule.screen);
      const int keep = Take(e, r, k, l, pk, vl, rows, pos0, gen);
      e.Accept(*l.s, keep);
      e.SetFrontierLogits(
          *l.s, vl + static_cast<std::size_t>(keep - 1) * Config::kVocab, true);
      (void)hipStreamSynchronize(e.stream());
      continue;
    }
    const GuidedDrafting guide{k.rule, l.state, r.tok.get()};
    auto state = l.state;
    const auto stop = [&](std::int32_t id) {
      return r.tok->IsStop(static_cast<std::uint32_t>(id));
    };
    const auto step = RunNemoChonkTreeStep(
        e, *l.s, t, vl, k.rule.coupled ? &*k.rule.coupled : nullptr, &guide,
        Engine::kMaxVerifyRows, k.rule.screen, [](std::size_t) {},
        [&](const float* logits, std::span<const std::int32_t> rows, int mode,
            const std::uint32_t* pos) {
          std::size_t accepted = 0;
          return GuidedPredict(e.stream(), pk, k.rule, logits, rows, mode, pos,
                               state, stop, &accepted);
        },
        stop);
    e.SetFrontierLogits(
        *l.s, vl + static_cast<std::size_t>(step.accept_row) * Config::kVocab,
        true);
    (void)hipStreamSynchronize(e.stream());
    for (std::size_t i = 0; i + 1 < step.emitted.size() && !l.done; ++i)
      (void)Emit(r, l, step.emitted[i], gen);
    l.next = step.emitted.back();
  }
  out.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  out.tokens = std::move(l.tokens);
  return out;
}

/// Every case at once: chains verified by VerifyBatch.
inline std::vector<Out> Batched(Engine& e, const ToolRequest& r,
                                const std::vector<Case>& cases,
                                CoupledPicker& pk, float* vl, std::size_t gen) {
  std::vector<Lane> lanes;
  for (const auto& k : cases)
    lanes.push_back(MakeLane(e, r, k));
  for (;;) {
    std::vector<std::size_t> live;
    std::vector<std::vector<std::int32_t>> rows;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      std::int32_t t = 0;
      if (lanes[i].done || !Anchor(e, r, cases[i], lanes[i], pk, gen, t))
        continue;
      live.push_back(i);
      rows.push_back(Drafts(e, r, cases[i], lanes[i], t, 2));
    }
    if (live.empty())
      break;
    std::vector<Session*> sessions;
    std::vector<std::span<const std::int32_t>> spans;
    std::vector<std::size_t> pos0;
    float screen = 0.0F;
    std::size_t total = 0;
    for (std::size_t j = 0; j < live.size(); ++j) {
      sessions.push_back(lanes[live[j]].s.get());
      spans.emplace_back(rows[j]);
      pos0.push_back(sessions.back()->position());
      screen = std::min(screen, cases[live[j]].rule.screen);
      total += rows[j].size();
    }
    if (live.size() == 1)
      e.Verify(*sessions[0], spans[0], vl, screen);
    else
      e.VerifyBatch(sessions, spans, vl, screen);
    std::vector<int> keep(live.size());
    std::vector<std::size_t> row0(live.size());
    std::size_t at = 0;
    for (std::size_t j = 0; j < live.size(); ++j) {
      row0[j] = at;
      keep[j] = Take(e, r, cases[live[j]], lanes[live[j]], pk,
                     vl + at * Config::kVocab, rows[j], pos0[j], gen);
      at += rows[j].size();
    }
    for (std::size_t j = live.size(); j-- > 0;) {
      e.Accept(*sessions[j], keep[j]);
      e.SetFrontierLogits(
          *sessions[j],
          vl + (row0[j] + static_cast<std::size_t>(keep[j]) - 1) *
                   Config::kVocab,
          total <= Engine::kMaxVerifyRows);
    }
    (void)hipStreamSynchronize(e.stream());
  }
  std::vector<Out> out;
  for (auto& l : lanes)
    out.push_back({.tokens = std::move(l.tokens)});
  return out;
}

/// Runs every check (`vl`: Engine::kMaxBatchRows logits rows). False on any
/// difference.
inline bool Run(Engine& e, const std::string& model, float* vl,
                std::size_t gen) {
  const auto r = MakeToolRequest(model);
  std::vector<Case> cases;
  cases.push_back(MakeCase(r, "greedy", 0.0F, 0));
  cases.push_back(MakeCase(r, "default T1 min_p .005 seed 1", 1.0F, 1));
  cases.push_back(MakeCase(r, "default T1 min_p .005 seed 2", 1.0F, 2));
  // Rows screened to their maximum prove no coupled choice: every
  // verification ends at its first row and leaves the token to the whole one.
  cases.push_back(MakeCase(r, "seed 1, nothing proven", 1.0F, 1));
  cases.back().rule.screen = 0.0F;
  CoupledPicker pk;
  bool ok = true;
  const auto yes = [](bool b) { return b ? "yes" : "NO"; };
  const auto batched = Batched(e, r, cases, pk, vl, gen);
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto& k = cases[i];
    const auto whole = OneToken(e, r, k, pk, gen, true);
    pk.guided_stats() = {};
    const auto ar = OneToken(e, r, k, pk, gen, false);
    const auto chain =
        Speculative(e, r, k, pk, vl, gen, Engine::kDraftDepth, false);
    const auto tree = Speculative(e, r, k, pk, vl, gen, 0, true);
    const auto st = pk.guided_stats();
    std::string text;
    for (const auto t : ar.tokens)
      text += PieceOf(*r.tok, static_cast<std::uint32_t>(t));
    const bool call =
        text.find(nt::dialect::kCalls) != std::string::npos &&
        text.find("\"steps\"") != std::string::npos &&
        r.tok->IsStop(static_cast<std::uint32_t>(ar.tokens.back()));
    const bool same = ar.tokens == whole.tokens;
    const bool cs = chain.tokens == ar.tokens, ts = tree.tokens == ar.tokens,
               bs = batched[i].tokens == ar.tokens;
    const auto rate = [](const Out& o) { return o.tokens.size() / o.seconds; };
    std::printf(
        "Guided %s: %zu tokens (whole call: %s), AR %.1f tok/s (whole rows "
        "%.1f), chain %.1f (%.2f tokens/step), Tree %.1f (%.2f); == whole-row "
        "rule: %s, chain == AR: %s, tree == AR: %s, batched == AR: %s; %zu "
        "rows, %.2f queries a row, %zu not proven by the screen, %zu on the "
        "host\n",
        k.name.c_str(), ar.tokens.size(), yes(call), rate(ar), rate(whole),
        rate(chain), static_cast<double>(chain.tokens.size()) / chain.steps,
        rate(tree), static_cast<double>(tree.tokens.size()) / tree.steps,
        yes(same), yes(cs), yes(ts), yes(bs), st.rows,
        static_cast<double>(st.queries) / static_cast<double>(st.rows),
        st.unproven, st.host_rows);
    if (!call)
      std::printf("...%s\n", text.substr(text.size() - std::min<std::size_t>(
                                                           text.size(), 200))
                                 .c_str());
    ok = ok && call && same && cs && ts && bs;
  }
  return ok;
}

}  // namespace gufo::models::nemochonk::guided_checks
