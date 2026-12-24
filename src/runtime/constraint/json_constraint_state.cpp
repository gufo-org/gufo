// The grammar matcher: expanding and advancing parser states, and the
// vocabulary masks built from them.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/constraint/json_constraint_limits.hpp"

namespace gufo::sampling {
using namespace detail;

JsonConstraint::Stacks JsonConstraint::Expand(Stacks pending,
                                              std::size_t* steps) const {
  Stacks output;
  std::size_t work = 0;
  while (!pending.empty()) {
    if (++work > kMaxWork || pending.size() + output.size() > kMaxStates)
      throw ConstraintRuntimeError("JSON grammar state limit exceeded");
    auto stack = std::move(pending.back());
    pending.pop_back();
    if (stack.symbols.empty() || (stack.symbols.back() & kLeaf)) {
      output.push_back(std::move(stack));
      continue;
    }
    const auto rule = stack.symbols.back();
    stack.symbols.pop_back();
    if (rule & kArguments) {
      const auto& arguments = argument_sets_.at(rule & ~kArguments);
      if (stack.used_parameters.empty())
        stack.used_parameters.resize(arguments.required.size());
      if (stack.symbols.size() + 2 > kMaxStack)
        throw ConstraintRuntimeError("JSON grammar stack limit exceeded");
      bool complete = true;
      for (std::size_t word = 0; word < arguments.required.size(); ++word)
        complete &= (stack.used_parameters[word] & arguments.required[word]) ==
                    arguments.required[word];
      for (std::size_t i = 0; i < arguments.members.size(); ++i) {
        const auto bit = 1ULL << (i % 64);
        if (stack.used_parameters[i / 64] & bit)
          continue;
        if (pending.size() + output.size() >= kMaxStates)
          throw ConstraintRuntimeError("JSON grammar state limit exceeded");
        auto next = stack;
        next.used_parameters[i / 64] |= bit;
        next.symbols.push_back(rule);
        next.symbols.push_back(arguments.members[i]);
        pending.push_back(std::move(next));
      }
      if (complete) {
        stack.used_parameters.clear();
        pending.push_back(std::move(stack));
      }
      continue;
    }
    const auto& choices = rules_.at(rule);
    for (const auto& sequence : choices) {
      if (stack.symbols.size() + sequence.size() > kMaxStack)
        throw ConstraintRuntimeError("JSON grammar stack limit exceeded");
      // The final alternative owns the popped stack and its buffers.
      auto next = &sequence == &choices.back() ? std::move(stack) : stack;
      next.symbols.insert(next.symbols.end(), sequence.rbegin(),
                          sequence.rend());
      pending.push_back(std::move(next));
    }
  }
  if (steps)
    *steps = work;
  std::ranges::sort(output);
  output.erase(std::unique(output.begin(), output.end()), output.end());
  return output;
}

JsonConstraint::State JsonConstraint::Start(std::size_t* steps) const {
  Stacks pending(1);
  pending.front().symbols.push_back(root_);
  return State(Expand(std::move(pending), steps));
}

JsonConstraint::State JsonConstraint::Advance(const State& state,
                                              unsigned char byte) const {
  return State(Advance(state.Get(), byte));
}

JsonConstraint::Stacks JsonConstraint::Advance(const Stacks& state,
                                               unsigned char byte) const {
  Stacks next;
  for (const auto& stack : state) {
    if (stack.symbols.empty())
      continue;
    const auto symbol = stack.symbols.back();
    if (symbol & kLexeme) {
      const auto& lexeme = lexemes_.at(symbol & ~kLexeme);
      if (!lexeme->AllowsByte(byte))
        continue;
      auto lexeme_state = stack.lexeme;
      const auto result = lexeme->Advance(lexeme_state, byte);
      if (!result.prefix && !result.complete)
        continue;
      Stack candidate{stack.symbols, std::move(lexeme_state),
                      stack.used_parameters};
      if (result.complete) {
        if (result.prefix)
          next.push_back(candidate);
        candidate.symbols.pop_back();
        candidate.lexeme.clear();
      }
      next.push_back(std::move(candidate));
    } else if (classes_.at(symbol & ~kTerminal).test(byte)) {
      next.push_back(stack);
      next.back().symbols.pop_back();
    }
  }
  return Expand(std::move(next));
}

bool JsonConstraint::Complete(const State& state) const {
  return Complete(state.Get());
}

bool JsonConstraint::Complete(const Stacks& state) {
  return std::ranges::any_of(
      state, [](const auto& stack) { return stack.symbols.empty(); });
}

bool JsonConstraint::InReasoning(const State& state) const {
  return InReasoning(state.Get());
}

bool JsonConstraint::InReasoning(const Stacks& state) const {
  // Until the close or a call header completes, some stack still holds a
  // reasoning rule or lexeme, even where another reads the close's last byte.
  return std::ranges::any_of(state, [&](const auto& stack) {
    return std::ranges::any_of(stack.symbols, [&](std::uint32_t symbol) {
      if (symbol & kLexeme)
        return (symbol & ~kLexeme) >= reasoning_lexemes_;
      return !(symbol & (kTerminal | kArguments)) && symbol >= reasoning_rules_;
    });
  });
}

JsonConstraint::Stacks JsonConstraint::CanonicalMaskState(
    const Stacks& state, std::size_t token_bytes) const {
  auto canonical = state;
  for (auto& stack : canonical)
    if (!stack.symbols.empty() && (stack.symbols.back() & kLexeme))
      lexemes_.at(stack.symbols.back() & ~kLexeme)
          ->CanonicalMaskState(stack.lexeme, token_bytes);
  std::ranges::sort(canonical);
  canonical.erase(std::unique(canonical.begin(), canonical.end()),
                  canonical.end());
  return canonical;
}

ConstraintVocabulary::ConstraintVocabulary(std::uint32_t size,
                                           const Reader& reader) {
  if (size == 0 || size > 1048576)
    throw std::invalid_argument("constraint vocabulary size is unsupported");
  pieces_.reserve(size);
  // Flat links avoid tiny heap allocations. Temporary dense indexes accelerate
  // high-fanout prefixes during construction; retained traversal needs only
  // the compact child lists.
  trie_.reserve(std::min<std::size_t>(size * 4ULL, 4000000));
  next_token_.resize(size, UINT32_MAX);
  std::vector<std::uint32_t> dense_ids{0};
  dense_ids.reserve(trie_.capacity());
  std::vector<std::array<std::uint32_t, 256>> dense(1);
  dense.front().fill(UINT32_MAX);
  std::size_t total_bytes = 0;
  for (std::uint32_t token = 0; token < size; ++token) {
    pieces_.push_back(reader(token));
    const auto& piece = pieces_.back();
    if (piece.stop || piece.text.empty() ||
        piece.text.find('<') != std::string::npos)
      reasoning_boundary_tokens_.push_back(token);
    total_bytes += piece.text.size();
    if (total_bytes > 64 * 1024 * 1024)
      throw std::invalid_argument("constraint vocabulary exceeds 64 MiB");
    if (piece.stop || piece.text.empty())
      continue;
    if (piece.text.size() > 4096)
      throw std::invalid_argument(
          "constraint vocabulary token exceeds 4096 bytes");
    max_token_bytes_ = std::max(max_token_bytes_, piece.text.size());
    std::uint32_t node = 0;
    for (unsigned char byte : piece.text) {
      auto index = dense_ids[node];
      auto child = index == UINT32_MAX ? trie_[node].child : dense[index][byte];
      if (index == UINT32_MAX) {
        unsigned searched = 0;
        while (child != UINT32_MAX && trie_[child].byte != byte) {
          child = trie_[child].sibling;
          ++searched;
        }
        if (searched >= 8 && dense.size() < 8192) {
          index = static_cast<std::uint32_t>(dense.size());
          dense_ids[node] = index;
          auto& entries = dense.emplace_back();
          entries.fill(UINT32_MAX);
          for (auto edge = trie_[node].child; edge != UINT32_MAX;
               edge = trie_[edge].sibling)
            entries[trie_[edge].byte] = edge;
        }
      }
      if (child == UINT32_MAX) {
        if (trie_.size() >= 4000000)
          throw std::invalid_argument(
              "constraint token trie exceeds its node limit");
        child = static_cast<std::uint32_t>(trie_.size());
        const auto sibling = trie_[node].child;
        trie_[node].child = child;
        if (index != UINT32_MAX)
          dense[index][byte] = child;
        trie_.push_back({UINT32_MAX, sibling, UINT32_MAX, byte});
        dense_ids.push_back(UINT32_MAX);
      }
      node = child;
    }
    next_token_[token] = trie_[node].token;
    trie_[node].token = token;
  }
}

std::vector<std::uint8_t> ConstraintVocabulary::Allowed(
    const JsonConstraint& grammar, const JsonConstraint::State& state) const {
  return Allowed(grammar, state.Get());
}

std::vector<std::uint8_t> ConstraintVocabulary::Allowed(
    const JsonConstraint& grammar, const Stacks& state) const {
  if (std::ranges::any_of(state, [&](const auto& stack) {
        return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
               grammar.lexemes_.at(stack.symbols.back() & ~kLexeme)
                   ->PlainReasoning(stack.lexeme);
      })) {
    // Neither native boundary can begin without '<'. Most vocabulary entries
    // are therefore provably valid without walking their bytes. Boundary,
    // empty and stop tokens still use the complete grammar, including tokens
    // that contain both a boundary and constrained output.
    std::vector<std::uint8_t> mask(pieces_.size(), 1);
    const JsonConstraint::State start(state);
    for (const auto token : reasoning_boundary_tokens_)
      mask[token] = Allows(grammar, start, token);
    return mask;
  }
  std::vector<std::uint8_t> mask(pieces_.size());
  if (grammar.Complete(state)) {
    for (std::size_t i = 0; i < pieces_.size(); ++i)
      mask[i] = pieces_[i].stop ||
                (grammar.automatic_tools_ && pieces_[i].text.empty());
    if (grammar.stop_only_when_complete_)
      return mask;
  }
  // Intern the grammar states reached while walking the token trie. Long word
  // tokens share both trie prefixes and string-body transitions; expanding a
  // pushdown state once per byte edge would otherwise dominate decode time.
  constexpr auto kRejected = UINT32_MAX - 1;
  constexpr std::size_t kMaxLiveStates = 8191;  // 8192 including rejection.
  struct CachedState {
    const Stacks& state;
    bool direct;
    std::array<std::uint32_t, 256> next;
    CachedState(const Stacks& s, const JsonConstraint& grammar)
        : state(s), direct(std::ranges::any_of(s, [&](const auto& stack) {
            return !stack.symbols.empty() && (stack.symbols.back() & kLexeme) &&
                   !grammar.lexemes_.at(stack.symbols.back() & ~kLexeme)
                        ->CacheTransitions();
          })) {
      next.fill(UINT32_MAX);
    }
  };
  // Map keys own the states. Their references survive later insertions.
  std::map<Stacks, std::uint32_t> intern;
  std::deque<CachedState> states;
  const auto initial = intern.emplace(state, 0).first;
  states.emplace_back(initial->first, grammar);
  std::size_t work = 0;
  // Numeric predicates retain their scalar text; strings use compact lexer/DFA
  // states. Walk numeric branches with depth-bounded scratch rather than
  // allocating a 256-way transition table for every vocabulary prefix.
  auto direct = [&](auto&& self, std::uint32_t node,
                    const Stacks& current) -> void {
    if (++work > kMaxWork)
      throw ConstraintRuntimeError("JSON token mask work limit exceeded");
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      auto next = grammar.Advance(current, trie_[child].byte);
      if (!next.empty())
        self(self, child, next);
    }
  };
  auto walk = [&](auto&& self, std::uint32_t node,
                  std::uint32_t current) -> void {
    if (states[current].direct) {
      direct(direct, node, states[current].state);
      return;
    }
    if (++work > kMaxWork)
      throw ConstraintRuntimeError("JSON token mask work limit exceeded");
    for (auto token = trie_[node].token; token != UINT32_MAX;
         token = next_token_[token])
      mask[token] = 1;
    for (auto child = trie_[node].child; child != UINT32_MAX;
         child = trie_[child].sibling) {
      const auto byte = trie_[child].byte;
      auto& transition = states[current].next[byte];
      if (transition == UINT32_MAX) {
        auto next = grammar.Advance(states[current].state, byte);
        if (next.empty()) {
          transition = kRejected;
          continue;
        }
        if (states.size() >= kMaxLiveStates && !intern.contains(next)) {
          // Cache capacity is an optimization limit, not a language limit.
          direct(direct, child, next);
          continue;
        }
        auto [found, inserted] =
            intern.try_emplace(std::move(next), states.size());
        transition = found->second;
        if (inserted) {
          states.emplace_back(found->first, grammar);
        }
      }
      if (transition != kRejected)
        self(self, child, transition);
    }
  };
  walk(walk, 0, 0);
  if (std::ranges::none_of(mask, [](auto value) { return value != 0; }))
    throw ConstraintRuntimeError("JSON constraint has no valid token");
  return mask;
}

JsonConstraint::State ConstraintVocabulary::Accept(
    const JsonConstraint& grammar, const JsonConstraint::State& state,
    std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if ((piece.stop || (grammar.automatic_tools_ && piece.text.empty())) &&
      grammar.Complete(state))
    return state;
  if (piece.stop || piece.text.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  auto next = state.Get();
  for (unsigned char byte : piece.text)
    next = grammar.Advance(next, byte);
  if (next.empty())
    throw ConstraintRuntimeError("invalid token accepted by JSON constraint");
  return JsonConstraint::State(std::move(next));
}

bool ConstraintVocabulary::Allows(const JsonConstraint& grammar,
                                  const JsonConstraint::State& state,
                                  std::uint32_t token) const {
  const auto& piece = pieces_.at(token);
  if (grammar.stop_only_when_complete_ && grammar.Complete(state))
    return piece.stop;
  if (piece.stop)
    return grammar.Complete(state);
  if (piece.text.empty())
    return grammar.automatic_tools_ && grammar.Complete(state);
  auto next = state.Get();
  for (const unsigned char byte : piece.text) {
    next = grammar.Advance(next, byte);
    if (next.empty())
      return false;
  }
  return true;
}

TokenConstraint::MaskEntry TokenConstraint::LookupOrBuild(
    const JsonConstraint::State& state) const {
  auto canonical =
      grammar->CanonicalMaskState(state.Get(), vocabulary->max_token_bytes_);
  {
    const std::lock_guard lock(mutex_);
    if (initial_state_.empty())
      initial_state_ = grammar->CanonicalMaskState(
          grammar->Start().Get(), vocabulary->max_token_bytes_);
    if (const auto found = masks_.find(canonical); found != masks_.end()) {
      lru_.splice(lru_.begin(), lru_, found->second.lru);
      return found->second.entry;
    }
  }
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(
      vocabulary->Allowed(*grammar, canonical));
  auto bits = std::make_shared<TokenBitmask>();
  bits->words.assign((bytes->size() + 31U) / 32U, 0U);
  for (std::size_t i = 0; i < bytes->size(); ++i) {
    if ((*bytes)[i] != 0)
      bits->words[i >> 5] |= (std::uint32_t{1} << (i & 31U));
    else
      bits->restricts = true;
  }
  MaskEntry entry{std::move(bytes), std::move(bits)};
  const std::lock_guard lock(mutex_);
  if (const auto found = masks_.find(canonical); found != masks_.end()) {
    lru_.splice(lru_.begin(), lru_, found->second.lru);
    return found->second.entry;
  }
  // Each entry holds a byte and a bit mask of the whole vocabulary (about
  // 280 KiB for a 248K-token model). Long tool calls revisit at most a few
  // dozen canonical states, so 128 entries keep them without unbounded RAM.
  if (masks_.size() >= kMaskCacheEntries) {
    // Every request needs the initial mask, even when the model state is
    // cached. Keep it within the LRU budget instead of rebuilding the entire
    // vocabulary mask after each completed native call.
    auto victim = std::prev(lru_.end());
    if (*victim == initial_state_ && victim != lru_.begin())
      --victim;
    masks_.erase(*victim);
    lru_.erase(victim);
  }
  auto [slot, inserted] =
      masks_.emplace(std::move(canonical), CacheSlot{std::move(entry), {}});
  (void)inserted;
  lru_.push_front(slot->first);
  slot->second.lru = lru_.begin();
  return slot->second.entry;
}

std::shared_ptr<const std::vector<std::uint8_t>> TokenConstraint::Allowed(
    const JsonConstraint::State& state) const {
  return LookupOrBuild(state).bytes;
}

std::shared_ptr<const TokenBitmask> TokenConstraint::LookupCachedBitmask(
    const JsonConstraint::State& state) const {
  auto canonical =
      grammar->CanonicalMaskState(state.Get(), vocabulary->max_token_bytes_);
  const std::lock_guard lock(mutex_);
  const auto found = masks_.find(canonical);
  if (found == masks_.end())
    return nullptr;
  lru_.splice(lru_.begin(), lru_, found->second.lru);
  return found->second.entry.bits;
}

}  // namespace gufo::sampling
