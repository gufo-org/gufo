#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::sampling::detail {

// Rule references: a terminal byte range, a lexeme, or request-local
// tool arguments, else an index into the grammar's rules.
constexpr std::uint32_t kTerminal = 1U << 31;
constexpr std::uint32_t kLexeme = 1U << 30;
constexpr std::uint32_t kArguments = 1U << 29;
constexpr std::uint32_t kLeaf = kTerminal | kLexeme;
// Matcher bounds, shared with the compiler's state checks.
constexpr std::size_t kMaxStates = 8192;
constexpr std::size_t kMaxStack = 16384;
constexpr std::size_t kMaxWork = 2000000;

}  // namespace gufo::sampling::detail
