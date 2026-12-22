// Draft traces of nemochonk_nano_spec_check (--trace <prompts.json>
// --trace-out <file>): what the MTP head drafts at every position of a
// reply, to choose the verification policy offline. Each prompt decodes one
// token a step, greedy and with the default sampler for seed 1, and before
// each token a chain of kMaxVerifyRows - 1 guided drafts follows it, so any
// policy's drafts and their acceptance can be replayed exactly. The output
// is one JSON line a reply, then the milliseconds of drafts and passes.
//
// prompts.json: [{"name", "kind", "prompt", "tool"?: {"name",
// "parameters"}, "effort"?: "low" | "high"}, ...]
#pragma once

#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/tests/oracle/nemochonk_guided_checks.hpp"

namespace gufo::models::nemochonk::draft_trace {

namespace gc = guided_checks;

/// A chain of drafts after `token`: each the rule's pick after the ones
/// before it, with the tokens the grammar forces after it.
inline void WriteChain(std::FILE* f, Engine& e, const gc::ToolRequest& r,
                       const Guided& rule, Session& s,
                       const sampling::SamplerState& start,
                       std::int32_t token) {
  auto state = start;  // has accepted `token`
  const auto pos0 = static_cast<std::uint32_t>(s.position());
  const auto forced = [&] {
    std::fprintf(f, "[");
    const auto ids = GuidedForced(state, *r.tok, Engine::kLookupDepth);
    for (std::size_t i = 0; i < ids.size(); ++i)
      std::fprintf(f, "%s%d", i ? "," : "", ids[i]);
    std::fprintf(f, "]");
  };
  std::fprintf(f, "[");
  forced();
  std::int32_t last = token;
  for (int d = 0; d + 1 < Engine::kMaxVerifyRows; ++d) {
    std::int32_t ids[kCoupledDraftTop];
    float lg[kCoupledDraftTop];
    e.MtpDraftTop(s, last, d, kCoupledDraftTop, ids, lg);
    const auto p =
        GuidedDraftPick(rule, ids, lg, kCoupledDraftTop,
                        pos0 + 1 + static_cast<std::uint32_t>(d), state);
    std::fprintf(f, ",[%d,%d,%.4f,%.4f,", p.best, p.alt, p.p_best, p.p_alt);
    const bool end =
        p.best < 0 || r.tok->IsStop(static_cast<std::uint32_t>(p.best));
    if (!end)
      state.Accept(static_cast<sampling::TokenId>(p.best));
    forced();
    std::fprintf(f, "]");
    if (end)
      break;
    last = p.best;
  }
  std::fprintf(f, "]");
}

inline std::vector<std::int32_t> TraceReply(std::FILE* f, Engine& e,
                                            const gc::ToolRequest& r,
                                            const gc::Case& k,
                                            CoupledPicker& pk, float* vl,
                                            std::size_t gen) {
  auto s = gc::Prefilled(e, r);
  auto state = k.sampler;
  std::vector<std::int32_t> tokens;
  std::fprintf(f, "\"d\":[");
  while (tokens.size() < gen) {
    const auto t = GuidedSelect(e, *s, pk, k.rule, state);
    if (r.tok->IsStop(static_cast<std::uint32_t>(t)))
      break;
    state.Accept(static_cast<sampling::TokenId>(t));
    if (!tokens.empty())
      std::fprintf(f, ",");
    WriteChain(f, e, r, k.rule, *s, state, t);
    tokens.push_back(t);
    const std::int32_t one[1] = {t};
    e.Verify(*s, one, vl, k.rule.screen);
    e.Accept(*s, 1);
    e.SetFrontierLogits(*s, vl, true);
    (void)hipStreamSynchronize(e.stream());
  }
  std::fprintf(f, "],\"tok\":[");
  for (std::size_t i = 0; i < tokens.size(); ++i)
    std::fprintf(f, "%s%d", i ? "," : "", tokens[i]);
  std::fprintf(f, "],\"prompt\":[");
  for (std::size_t i = 0; i < r.prompt.size(); ++i)
    std::fprintf(f, "%s%d", i ? "," : "", r.prompt[i]);
  std::fprintf(f, "]}\n");
  std::fflush(f);
  return tokens;
}

/// Milliseconds of a draft and of a step's pass (verify, predictions,
/// accept) by rows, over a reply's own tokens: all rows kept, then only the
/// first; the 4-row trees keep rows 0..2.
inline void Timings(std::FILE* f, Engine& e, const gc::ToolRequest& r,
                    const gc::Case& k, CoupledPicker& pk, float* vl,
                    std::span<const std::int32_t> tokens, int rounds) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  constexpr int kShapes = 2 * Engine::kMaxVerifyRows + 2;
  std::array<std::vector<double>, kShapes> pass;
  std::array<std::vector<double>, Engine::kMaxVerifyRows> drafts;
  auto s = gc::Prefilled(e, r);
  std::size_t at = 0;
  for (int round = 0; round < rounds; ++round)
    for (int i = 0; i < kShapes; ++i) {
      const int mode = i < 2 * Engine::kMaxVerifyRows
                           ? 0
                           : i - 2 * Engine::kMaxVerifyRows + 1;
      const int rows = mode ? 4 : i % Engine::kMaxVerifyRows + 1;
      const int last = mode ? 2 : i < Engine::kMaxVerifyRows ? rows - 1 : 0;
      if (at + static_cast<std::size_t>(rows) >= tokens.size())
        at = 0;
      const auto chain = tokens.subspan(at, static_cast<std::size_t>(rows));
      for (int d = 0; d + 1 < rows; ++d) {
        std::int32_t ids[kCoupledDraftTop];
        float lg[kCoupledDraftTop];
        const auto t0 = Clock::now();
        e.MtpDraftTop(*s, chain[static_cast<std::size_t>(d)], d,
                      kCoupledDraftTop, ids, lg);
        drafts[static_cast<std::size_t>(d)].push_back(ms(t0, Clock::now()));
      }
      std::uint32_t pos[Engine::kMaxVerifyRows];
      for (int j = 0; j < rows; ++j)
        pos[j] = static_cast<std::uint32_t>(s->position()) + 1 +
                 static_cast<std::uint32_t>(j);
      auto state = k.sampler;
      std::size_t accepted = 0;
      const auto t0 = Clock::now();
      e.Verify(*s, chain, vl, k.rule.screen, mode);
      (void)GuidedPredict(
          e.stream(), pk, k.rule, vl, chain, mode, pos, state,
          [](std::int32_t) { return false; }, &accepted);
      e.AcceptTree(*s, last);
      e.SetFrontierLogits(
          *s, vl + static_cast<std::size_t>(last) * Config::kVocab, true);
      (void)hipStreamSynchronize(e.stream());
      if (round > 0)
        pass[static_cast<std::size_t>(i)].push_back(ms(t0, Clock::now()));
      at += static_cast<std::size_t>(last) + 1;
    }
  const auto median = [](std::vector<double>& v) {
    if (v.empty())
      return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::fprintf(f, "{\"rule\":\"%s\",\"position\":%zu,\"draft_ms\":[",
               k.name.c_str(), s->position());
  for (std::size_t d = 0; d + 1 < drafts.size(); ++d)
    std::fprintf(f, "%s%.3f", d ? "," : "", median(drafts[d]));
  std::fprintf(f, "],\"pass_ms\":[");
  for (std::size_t i = 0; i < pass.size(); ++i)
    std::fprintf(f, "%s%.3f", i ? "," : "", median(pass[i]));
  std::fprintf(f, "]}\n");
  std::fflush(f);
}

inline void Run(Engine& e, const std::string& model, const std::string& prompts,
                const std::string& out, float* vl, std::size_t gen) {
  std::ifstream in(prompts);
  const std::string text{std::istreambuf_iterator<char>(in), {}};
  const auto list = json::parse(text);
  std::FILE* f = std::fopen(out.c_str(), "w");
  if (f == nullptr)
    throw std::runtime_error("cannot write " + out);
  CoupledPicker pk;
  auto r = gc::MakeToolRequest(model);
  for (std::size_t i = 0; i < list.size(); ++i) {
    const auto& p = list.items()[i];
    const auto* tool = p.find("tool");
    gc::SetRequest(r, p.member_str("prompt"),
                   tool ? tool->member_str("name") : "",
                   tool ? tool->find("parameters")->dump() : "",
                   p.member_str("effort") == "high" ? ReasoningEffort::kHigh
                                                    : ReasoningEffort::kLow);
    for (const float t : {0.0F, 1.0F}) {
      const auto k = gc::MakeCase(r, t > 0.0F ? "default" : "greedy", t, 1);
      std::fprintf(f, "{\"name\":\"%s\",\"kind\":\"%s\",\"rule\":\"%s\",",
                   p.member_str("name").c_str(), p.member_str("kind").c_str(),
                   k.name.c_str());
      const auto tokens = TraceReply(f, e, r, k, pk, vl, gen);
      std::printf("%s %s: %zu tokens\n", p.member_str("name").c_str(),
                  k.name.c_str(), tokens.size());
      std::fflush(stdout);
      if (i == 0)
        Timings(f, e, r, k, pk, vl, tokens, 16);
    }
  }
  std::fclose(f);
}

}  // namespace gufo::models::nemochonk::draft_trace
