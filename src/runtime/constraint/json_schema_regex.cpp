#include "src/runtime/constraint/json_schema_regex.hpp"

#include <gufo/json_schema.h>
#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unicode/usetiter.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/runtime/constraint/json_schema_call.hpp"

namespace gufo::sampling {
namespace {
using Id = std::uint32_t;
constexpr Id kDead = JsonSchemaRegex::kDead;

// Reports an ICU set's ranges and multi-codepoint strings.
inline void ReportSet(const icu::UnicodeSet& set, GufoJsonSchemaRangeFn add,
                      GufoJsonSchemaStringFn add_string, void* sink) {
  for (int32_t i = 0; i < set.getRangeCount(); ++i)
    add(sink, static_cast<std::uint32_t>(set.getRangeStart(i)),
        static_cast<std::uint32_t>(set.getRangeEnd(i)));
  if (!set.hasStrings())
    return;
  icu::UnicodeSetIterator strings(set);
  strings.skipToStrings();
  std::vector<std::uint32_t> codepoints;
  while (strings.next()) {
    const auto& string = strings.getString();
    codepoints.clear();
    for (int32_t i = 0; i < string.length(); i = string.moveIndex32(i, 1))
      codepoints.push_back(static_cast<std::uint32_t>(string.char32At(i)));
    add_string(sink, codepoints.data(), codepoints.size());
  }
}

// Resolves Unicode properties and \s with ICU, so their names, aliases and
// Unicode version stay those of the pinned ICU.
int ResolveSet(void* context, const std::uint8_t* pattern, std::size_t len,
               GufoJsonSchemaRangeFn add, GufoJsonSchemaStringFn add_string,
               void* sink) noexcept {
  auto& call = *static_cast<detail::JsonSchemaCall*>(context);
  return call.failure.Guard(GUFO_JSON_SCHEMA_SET_FAILED, [&] {
    UErrorCode status = U_ZERO_ERROR;
    const icu::UnicodeSet set(icu::UnicodeString::fromUTF8(std::string_view(
                                  reinterpret_cast<const char*>(pattern), len)),
                              0, nullptr, status);
    if (status == U_MEMORY_ALLOCATION_ERROR)
      throw std::bad_alloc();
    if (U_FAILURE(status))
      return GUFO_JSON_SCHEMA_SET_REJECTED;
    ReportSet(set, add, add_string, sink);
    return GUFO_JSON_SCHEMA_SET_RESOLVED;
  });
}

}  // namespace

// The Rust compiler owns the tables; this keeps them alive.
struct JsonSchemaRegex::Impl {
  struct Free {
    void operator()(GufoJsonSchemaRegex* regex) const {
      gufo_json_schema_regex_free(regex);
    }
  };
  std::unique_ptr<GufoJsonSchemaRegex, Free> handle;
  GufoJsonSchemaRegexTables tables{};

  // Every accepting walk has length distance[start] plus the sum of its
  // edge slacks (1 + distance[next] - distance[current]).
  Id period = 0;  // GCD of these slacks over all live edges.
  // Largest of the cheapest slacks that keep a path going at each nonterminal.
  // kDead means some nonterminal can only step into terminal states.
  Id max_continuation_slack = 0;

  [[nodiscard]] bool HasAcceptingSuccessorWithin(Id state, Id remaining) const {
    for (auto i = tables.successor_offsets[state];
         i < tables.successor_offsets[state + 1]; ++i)
      if (Distance(tables.successors[i]) <= remaining)
        return true;
    return false;
  }

  void SummarizeLengths() {
    const auto* offsets = tables.successor_offsets;
    if (offsets[tables.states] == 0)
      return;
    std::vector<std::uint8_t> continues(tables.states);
    for (Id state = 0; state < tables.states; ++state)
      continues[state] = Distance(state) == 0
                             ? HasAcceptingSuccessorWithin(state, kDead - 1)
                             : Distance(state) != kDead;
    for (Id state = 0; state < tables.states; ++state) {
      if (!continues[state])
        continue;
      Id least_slack = kDead;
      for (auto i = offsets[state]; i < offsets[state + 1]; ++i) {
        const auto next = tables.successors[i];
        if (Distance(next) == kDead)
          continue;
        const Id slack = 1 + Distance(next) - Distance(state);
        if (slack != 0 && period != 1)
          period = std::gcd(period, slack);
        if (continues[next])
          least_slack = std::min(least_slack, slack);
      }
      max_continuation_slack = std::max(max_continuation_slack, least_slack);
    }
  }

  [[nodiscard]] bool CanFinishBeyondShortest(Id state, Id distance, Id minimum,
                                             Id maximum) const;

  [[nodiscard]] Id Next(Id state, Id cls) const {
    return tables.next[static_cast<std::size_t>(state) * tables.classes + cls];
  }
  [[nodiscard]] Id Distance(Id state) const { return tables.distance[state]; }
  void CheckState(Id state) const {
    if (state >= tables.states)
      throw std::out_of_range("JSON Schema regex state out of range");
  }
  // Whether class `cls` has a codepoint in [first, last].
  [[nodiscard]] bool ContainsSome(Id cls, Id first, Id last) const {
    const auto* ranges = tables.class_ranges;
    std::size_t low = tables.class_offsets[cls];
    // Each alphabet class contains at least one range.
    std::size_t high = tables.class_offsets[cls + 1] - 1;
    if (ranges[2 * high + 1] < first)
      return false;
    while (low < high) {
      const auto mid = (low + high) / 2;
      if (ranges[2 * mid + 1] < first)
        low = mid + 1;
      else
        high = mid;
    }
    return ranges[2 * low] <= last;
  }
};

JsonSchemaRegex::JsonSchemaRegex(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

std::shared_ptr<const JsonSchemaRegex> JsonSchemaRegex::Compile(
    std::span<const std::string> patterns, Id maximum, std::uint64_t* work) {
  std::vector<GufoJsonSchemaBytes> entries;
  entries.reserve(patterns.size());
  for (const auto& pattern : patterns)
    entries.push_back({reinterpret_cast<const std::uint8_t*>(pattern.data()),
                       pattern.size()});
  // Own the handle before anything else can throw.
  auto impl = std::make_shared<Impl>();
  detail::JsonSchemaCall call;
  GufoJsonSchemaRegex* handle = nullptr;
  const auto status = gufo_json_schema_regex_compile(
      entries.data(), entries.size(), maximum, work, ResolveSet,
      detail::JsonSchemaCall::Reason, &call, &handle);
  impl->handle.reset(handle);
  call.Check(status);
  call.Check(gufo_json_schema_regex_tables(handle, &impl->tables));
  impl->SummarizeLengths();
  return std::shared_ptr<const JsonSchemaRegex>(
      new JsonSchemaRegex(std::move(impl)));
}

bool JsonSchemaRegex::Accepting(Id state) const {
  if (state == kDead)
    return false;
  impl_->CheckState(state);
  return impl_->tables.accepting[state] != 0;
}
Id JsonSchemaRegex::MaximumSuffix() const {
  return impl_->tables.maximum_suffix;
}
Id JsonSchemaRegex::Advance(Id state, Id cp) const {
  if (state == kDead || cp > 0x10ffff)
    return kDead;
  const auto& tables = impl_->tables;
  const auto* starts = tables.lookup_starts;
  const auto index =
      std::upper_bound(starts, starts + tables.lookup_len + 1, cp) - starts - 1;
  const auto cls = tables.lookup_classes[index];
  if (cls == kDead)
    return kDead;
  impl_->CheckState(state);
  return impl_->Next(state, cls);
}
bool JsonSchemaRegex::CanFinish(Id state, Id minimum, Id maximum) const {
  if (state == kDead || minimum > maximum)
    return false;
  impl_->CheckState(state);
  const auto distance = impl_->Distance(state);
  if (distance == kDead || distance > maximum)
    return false;
  if (distance >= minimum)
    return true;
  return impl_->CanFinishBeyondShortest(state, distance, minimum, maximum);
}

bool JsonSchemaRegex::Impl::CanFinishBeyondShortest(Id state, Id distance,
                                                    Id minimum,
                                                    Id maximum) const {
  if (minimum == 1)
    return HasAcceptingSuccessorWithin(state, maximum - 1);
  const Id stride = period;
  if (stride == 0 ||
      (distance == 0 && !HasAcceptingSuccessorWithin(state, kDead - 1)))
    return false;
  const Id window = maximum - minimum;
  if (max_continuation_slack != kDead && window >= tables.maximum_suffix)
    return true;  // Follow any continuing path for minimum steps, then finish.
  // Align the interval to the only possible residue without rounding past
  // UINT32_MAX. A shortest walk witnesses the first length in the progression.
  if (stride > 1 && window < stride - 1) {
    const Id remainder = (minimum - distance) % stride;
    if (remainder != 0 && stride - remainder > window)
      return false;
  }
  // When each nonterminal has a continuing edge of slack 0 or one period,
  // every later length in its progression is attainable: take that edge and
  // apply the same argument to the shorter remaining length.
  if (max_continuation_slack <= stride)
    return true;
  // The caller already ruled out the shortest suffix.
  if (!tables.longer[state])
    return false;
  // The tables never change; keep their pointers out of the loop.
  const auto* offsets = tables.successor_offsets;
  const auto* successors = tables.successors;
  const auto* distances = tables.distance;
  std::vector<Id> active{state};
  auto anchor = active;
  constexpr Id kWordBits = std::numeric_limits<std::uint64_t>::digits;
  std::vector<std::uint64_t> reachable((tables.states + kWordBits - 1) /
                                       kWordBits);
  Id steps = 0, block = 1, cycle_length = 0;
  bool cycle = false;
  while (steps < minimum) {
    for (auto current : active)
      for (auto i = offsets[current]; i < offsets[current + 1]; ++i) {
        const auto successor = successors[i];
        if (distances[successor] != kDead)
          reachable[successor / kWordBits] |= std::uint64_t{1}
                                              << (successor % kWordBits);
      }
    active.clear();
    for (Id word = 0; word < reachable.size(); ++word) {
      auto bits = reachable[word];
      reachable[word] = 0;
      while (bits) {
        active.push_back(word * kWordBits + std::countr_zero(bits));
        bits &= bits - 1;
      }
    }
    if (active.empty())
      return false;
    ++steps;
    if (!cycle) {
      ++cycle_length;
      if (active == anchor) {
        // Brent cycle detection bounds scratch memory even for very large
        // minLength. Whole periods preserve the set of possible DFA states.
        steps += ((minimum - steps) / cycle_length) * cycle_length;
        cycle = true;
      } else if (cycle_length == block) {
        anchor = active;
        block *= 2;
        cycle_length = 0;
      }
    }
  }
  return std::ranges::any_of(active, [&](Id current) {
    return distances[current] <= maximum - minimum;
  });
}
bool JsonSchemaRegex::CanAdvance(Id state, Id first, Id last, Id minimum,
                                 Id maximum) const {
  if (state == kDead || first > last)
    return false;
  impl_->CheckState(state);
  // Without a minimum, the shortest suffix decides the bound exactly.
  for (Id cls = 0; cls < impl_->tables.classes; ++cls) {
    const auto next = impl_->Next(state, cls);
    if (next != kDead && impl_->ContainsSome(cls, first, last) &&
        (minimum == 0 ? impl_->Distance(next) <= maximum
                      : CanFinish(next, minimum, maximum)))
      return true;
  }
  return false;
}

}  // namespace gufo::sampling
