#include <bitset>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/constraint/json_constraint_limits.hpp"
#include "src/runtime/constraint/json_schema_lexeme.hpp"

namespace gufo::sampling {
using detail::kLexeme;
using detail::kTerminal;

std::shared_ptr<const JsonConstraint> JsonConstraint::WithReasoning(
    std::shared_ptr<const JsonConstraint> answer, std::string_view close,
    std::string_view open, std::size_t strict, bool open_required) {
  if (close.empty())
    throw std::invalid_argument("reasoning close delimiter must not be empty");
  if (strict >= close.size())
    throw std::invalid_argument("strict reasoning close must end inside it");
  if (open_required && open.empty())
    throw std::invalid_argument(
        "a required reasoning opener must not be empty");
  // Cache separately from schema compilation. No mutable phase belongs to the
  // model or cache: the normal grammar stack carries it through sampler copies,
  // draft rejection and request restart.
  using Key = std::tuple<std::shared_ptr<const JsonConstraint>, std::string,
                         std::string, std::size_t, bool>;
  static std::mutex mutex;
  static std::map<Key, std::shared_ptr<const JsonConstraint>> cache;
  Key key{answer, std::string(close), std::string(open), strict, open_required};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = cache.find(key); found != cache.end())
      return found->second;
  }
  auto grammar = std::shared_ptr<JsonConstraint>(new JsonConstraint(*answer));
  grammar->reasoning_rules_ = static_cast<std::uint32_t>(answer->rules_.size());
  grammar->reasoning_lexemes_ =
      static_cast<std::uint32_t>(answer->lexemes_.size());
  if (!answer->reasoning_tool_prefix_.empty()) {
    using End = JsonSchemaLexeme::ReasoningEnd;
    const auto lexeme = [&](End end) {
      const auto id =
          static_cast<std::uint32_t>(kLexeme | grammar->lexemes_.size());
      grammar->lexemes_.push_back(JsonSchemaLexeme::Reasoning(
          answer->reasoning_tool_prefix_, end, std::string(close)));
      return id;
    };
    Rule roots{{lexeme(End::kExplicit), answer->root_},
               {lexeme(End::kTool), answer->reasoning_tool_root_}};
    if (grammar->automatic_tools_) {
      roots.push_back({});
      roots.push_back({lexeme(End::kUnfinished)});
    }
    grammar->root_ = grammar->rules_.size();
    grammar->rules_.push_back(std::move(roots));
  } else {
    const auto base = static_cast<std::uint32_t>(grammar->rules_.size());
    grammar->rules_.resize(base + close.size());
    for (std::size_t prefix = 0; prefix < close.size(); ++prefix) {
      // Automatic calls must not turn a natural reasoning-only stop into a
      // mandatory call. The request's output cap also remains independent.
      if (grammar->automatic_tools_)
        grammar->rules_[base + prefix].push_back({});
      std::vector<std::bitset<256>> transitions(close.size() + 1);
      for (unsigned byte = 0; byte < 256; ++byte) {
        std::string candidate(close.substr(0, prefix));
        candidate += static_cast<char>(byte);
        std::size_t matched = std::min(candidate.size(), close.size());
        while (matched && !candidate.ends_with(close.substr(0, matched)))
          --matched;
        transitions[matched].set(byte);
      }
      for (std::size_t matched = 0; matched <= close.size(); ++matched) {
        // Past `strict` bytes of the close, only its next byte continues.
        if (transitions[matched].none() ||
            (strict && prefix >= strict && matched != prefix + 1))
          continue;
        const auto terminal = kTerminal | grammar->classes_.size();
        grammar->classes_.push_back(transitions[matched]);
        grammar->rules_[base + prefix].push_back(
            {static_cast<std::uint32_t>(terminal),
             matched == close.size()
                 ? answer->root_
                 : base + static_cast<std::uint32_t>(matched)});
      }
    }
    grammar->root_ = base;
  }
  if (!open.empty()) {
    // Reasoning is not open yet: the output either starts with the provider's
    // opener, then reasons, or (unless the opener is required) answers
    // directly.
    Sequence opened;
    for (const unsigned char byte : open)
      opened.push_back(kTerminal | byte);
    opened.push_back(grammar->root_);
    if (open_required)
      grammar->rules_.push_back({std::move(opened)});
    else
      grammar->rules_.push_back({{answer->root_}, std::move(opened)});
    grammar->root_ = grammar->rules_.size() - 1;
  }
  const std::lock_guard lock(mutex);
  if (const auto found = cache.find(key); found != cache.end())
    return found->second;
  // The cache keeps the answers' grammars alive too: bound their total size.
  auto kept = grammar->work_;
  for (const auto& [_, combined] : cache)
    kept += combined->work_;
  while (!cache.empty() &&
         (cache.size() >= 16 || kept > detail::kMaxCachedWork)) {
    kept -= cache.begin()->second->work_;
    cache.erase(cache.begin());
  }
  return cache.emplace(std::move(key), std::move(grammar)).first->second;
}

}  // namespace gufo::sampling
