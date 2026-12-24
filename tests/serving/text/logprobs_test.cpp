#include "src/serving/text/logprobs.hpp"

#include <cassert>
#include <string>
#include <vector>

#include "src/serving/api/responses_logprobs.hpp"

int main() {
  using namespace gufo::server;
  // Independent byte-fallback fixture: alternatives use preceding sampled
  // context, never another alternative at the same position.
  const std::vector<std::string> vocabulary{"\xc3", "\xa9", "A", "\xaa", "🙂"};
  LogprobDecoder decoder;
  const auto decode = [&](auto id) { return vocabulary.at(id); };
  const auto first = decoder.DecodeToken({{0, -1}, {{2, -2}, {4, -3}}}, decode);
  assert(first.entries[0].token.empty());
  assert(first.entries[1].token == "A");
  const auto second =
      decoder.DecodeToken({{1, -0.1}, {{3, -2}, {1, -0.1}}}, decode);
  assert(second.entries.size() == 2);
  assert(second.entries[0].token == "é" && second.entries[1].token == "ê");
  const auto disabled =
      gufo::json::parse(R"({"logprobs":null,"top_logprobs":null})");
  gufo::sampling::SamplingConfig config;
  assert(!ParseLogprobs(disabled, true, &config) && !config.logprobs);
  for (const auto* body :
       {"{}", R"({"logprobs":false})", R"({"top_logprobs":0})"}) {
    config.logprobs = 20;
    assert(!ParseLogprobs(gufo::json::parse(body), true, &config));
    assert(!config.logprobs);
  }
  assert(
      !ParseLogprobs(gufo::json::parse(R"({"logprobs":true})"), true, &config));
  assert(config.logprobs == 0);
  for (const auto* body :
       {"{}", R"({"include":null})", R"({"include":[],"top_logprobs":20})",
        R"({"include":["reasoning.encrypted_content"]})"}) {
    config.logprobs = 20;
    assert(!ParseResponsesLogprobs(gufo::json::parse(body), &config));
    assert(!config.logprobs);
  }
  for (const auto* body :
       {R"({"include":"message.output_text.logprobs"})",
        R"({"include":[null]})", R"({"include":[false]})",
        R"({"top_logprobs":-1})", R"({"top_logprobs":21})",
        R"({"top_logprobs":1.5})", R"({"top_logprobs":true})",
        R"({"top_logprobs":"3"})"})
    assert(ParseResponsesLogprobs(gufo::json::parse(body), &config));
  assert(!ParseResponsesLogprobs(
      gufo::json::parse(
          R"({"include":["message.output_text.logprobs"],"top_logprobs":null})"),
      &config));
  assert(config.logprobs == 0);
}
