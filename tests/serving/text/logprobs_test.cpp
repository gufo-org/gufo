#include "src/serving/text/logprobs.hpp"

#include <cassert>
#include <string>
#include <vector>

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
}
