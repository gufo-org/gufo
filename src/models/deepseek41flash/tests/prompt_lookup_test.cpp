// Copies from the answer being written need a longer match than copies from
// the prompt (PromptLookup::Find's `own`), unless the answer is in a loop
// (Find's `period`).
#include "prompt_lookup.hpp"

#include <algorithm>
#include <cstddef>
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

// Other text, then an answer that repeats `period` tokens for `length` tokens;
// the last one is the uncommitted anchor.
struct Loop {
  Loop(std::size_t period, std::size_t length, Tokens before = Range(5000, 30))
      : context(std::move(before)), own(context.size()) {
    for (std::size_t i = 0; i < length; ++i) {
      context.push_back(1000 + static_cast<std::int32_t>(i % period));
    }
    next = 1000 + static_cast<std::int32_t>(length % period);
    this->period = period;
  }
  // Returns the proposed tokens, at most a verify pass's 15.
  Tokens Copy(bool loops = true) {
    const std::span<const std::int32_t> all(context);
    const auto committed = all.first(all.size() - 1);
    Lookup lookup;
    lookup.Extend(committed);
    std::size_t agreed = 0;
    match = lookup.Find(committed, all.last(1), Lookup::kMinMatch, false,
                        &agreed, own, loops ? &found : nullptr);
    Tokens copy;
    for (std::size_t k = 0; match.length != 0 && k < agreed && k < 15; ++k) {
      copy.push_back(context.at(match.start + (found != 0 ? k % found : k)));
    }
    return copy;
  }
  // Whether `copy` is how the loop goes on.
  bool Continues(const Tokens& copy) const {
    for (std::size_t k = 0; k < copy.size(); ++k) {
      if (copy[k] !=
          1000 + static_cast<std::int32_t>((next - 1000 + k) % period)) {
        return false;
      }
    }
    return true;
  }
  Tokens context;
  std::size_t own;
  std::size_t period = 0;
  std::int32_t next = 0;
  std::size_t found = 0;
  Lookup::Match match;
};

void CheckLoops() {
  for (std::size_t period = 1; period <= 40; ++period) {
    // The anchor has no indexed continuation, so a loop of one token is
    // found as one of two.
    const std::size_t distance = period == 1 ? 2 : period;
    const std::size_t needed = std::max(Lookup::kMinMatch, distance);
    Loop shorter(period, distance + needed - 1);
    // Without a full repeat the long match decides, as in any other text.
    Require(shorter.Copy().empty() == (needed <= Lookup::kSampledMinMatch),
            "a match shorter than its distance passed as a loop");
    Loop loop(period, distance + needed);
    const auto copy = loop.Copy();
    Require(loop.found == distance, "the loop was not recognised");
    Require(copy.size() == std::min<std::size_t>(needed, 15),
            "the copy did not continue round the loop");
    Require(loop.Continues(copy), "the copy left the loop");
  }
}

// Without `period` (sampled requests) nothing changes: the long match, and a
// copy that ends with the known text.
void CheckLoopsOff() {
  Require(Loop(2, 25).Copy(false).empty(),
          "a sampled request took the short match");
  Require(Loop(2, 26).Copy(false).size() == 1,
          "a sampled request copied round the loop");
}

// An earlier run of the same loop that ended makes its next end ambiguous:
// nothing is copied while that run matches at least half as far.
void CheckLoopThatEnded() {
  Loop first(3, 22);
  Append(first.context, Range(7000, 5));
  Loop again(3, 16, first.context);
  again.own = first.own;
  Require(again.Copy().empty() && again.found == 3,
          "a loop that ended before was copied round");
  Loop longer(3, 60, first.context);
  longer.own = first.own;
  const auto copy = longer.Copy();
  Require(copy.size() == 15 && longer.Continues(copy),
          "a much longer run was not copied");
}

// A phrase that returns once, further back than it is long, is not a loop.
void CheckAccidentalRepeat() {
  History h(Lookup::kSampledMinMatch - 1);
  std::size_t period = 1;
  const auto find = [&](std::size_t own) {
    return h.lookup.Find(h.committed,
                         std::span<const std::int32_t>(&h.anchor, 1),
                         Lookup::kMinMatch, false, nullptr, own, &period);
  };
  Require(find(0).length == 0 && period == 0, "a short repeat was copied");
  Require(find(Lookup::kNoResume).length != 0 && period == 0,
          "a phrase of the prompt was taken for a loop");
  // Too little context for a match, or nothing to resume: also no loop.
  period = 1;
  const auto none = h.lookup.Find(
      {}, std::span<const std::int32_t>(&h.anchor, 1), Lookup::kMinMatch, false,
      nullptr, Lookup::kNoResume, &period);
  Require(none.length == 0 && period == 0, "an early return left a period");
}

}  // namespace

int main() {
  try {
    CheckOwnAnswer();
    CheckPromptBehindAnswer();
    CheckResume();
    CheckLoops();
    CheckLoopsOff();
    CheckLoopThatEnded();
    CheckAccidentalRepeat();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "deepseek41flash_prompt_lookup_test passed\n";
  return 0;
}
