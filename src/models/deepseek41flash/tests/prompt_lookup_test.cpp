// Copies from the answer being written need a longer match than copies from
// the prompt (PromptLookup::Find's `own`).
#include "prompt_lookup.hpp"

#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using Lookup = gufo::models::deepseek_v41_flash::lookup::PromptLookup<>;
using Tokens = std::vector<std::int32_t>;

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

Tokens Range(std::int32_t first, std::size_t count) {
  Tokens tokens(count);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}

void Append(Tokens& to, const Tokens& more) {
  to.insert(to.end(), more.begin(), more.end());
}

// A 40-token passage, other text, then `repeated` tokens of the passage from
// its sixth on; the last of them is the uncommitted anchor.
struct History {
  explicit History(std::size_t repeated) {
    committed = Range(1000, 40);
    Append(committed, Range(5000, 30));
    Append(committed, Range(1005, repeated - 1));
    anchor = 1005 + static_cast<std::int32_t>(repeated) - 1;
    lookup.Extend(committed);
  }
  Lookup::Match Find(std::size_t own) {
    return lookup.Find(committed, std::span<const std::int32_t>(&anchor, 1),
                       Lookup::kMinMatch, false, nullptr, own);
  }
  Tokens committed;
  std::int32_t anchor = 0;
  Lookup lookup;
};

void CheckOwnAnswer() {
  for (std::size_t repeated = Lookup::kMinMatch;
       repeated <= Lookup::kSampledMinMatch; ++repeated) {
    History h(repeated);
    const std::size_t start = 5 + repeated;
    Require(h.Find(start + 1).start == start,
            "a passage before the answer needs only the short match");
    Require(h.Find(start).length ==
                (repeated < Lookup::kSampledMinMatch ? 0 : repeated),
            "a passage of the answer passed on a short match");
  }
}

// The prompt's occurrence is taken when the answer's, though matching
// further back, is refused.
void CheckPromptBehindAnswer() {
  auto committed = Range(1003, 30);  // the prompt: 14 tokens will match
  Append(committed, Range(5000, 30));
  const std::size_t own = committed.size();
  Append(committed, Range(1000, 30));  // the answer: 17 tokens will match
  Append(committed, Range(6000, 30));
  Append(committed, Range(1000, 16));
  Lookup lookup;
  lookup.Extend(committed);
  const std::int32_t anchor = 1016;
  const std::span<const std::int32_t> tail(&anchor, 1);
  const auto any = lookup.Find(committed, tail);
  Require(any.start == own + 17 && any.length == 17,
          "setup: the answer's occurrence does not match further");
  const auto match =
      lookup.Find(committed, tail, Lookup::kMinMatch, false, nullptr, own);
  Require(match.start == 14 && match.length == 14,
          "the prompt's occurrence was not taken");
}

// A copy that resumes where an accepted one ended keeps its short gate.
void CheckResume() {
  History h(8);
  Require(h.Find(0).length == 0, "setup: eight tokens passed a fresh gate");
  h.lookup.Observe(5, 8, 8);
  Require(h.Find(0).start == 13, "a resumed copy needed the long match");
}

}  // namespace

int main() {
  try {
    CheckOwnAnswer();
    CheckPromptBehindAnswer();
    CheckResume();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "deepseek41flash_prompt_lookup_test passed\n";
  return 0;
}
