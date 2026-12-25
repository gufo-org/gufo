#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::sampling::detail {

// Rules, classes, lexemes and argument sets of one grammar, each.
constexpr std::size_t kMaxRules = 262144;
// Rule references: a terminal byte range, a lexeme, or request-local
// tool arguments, else an index into the grammar's rules.
constexpr std::uint32_t kTerminal = 1U << 31;
constexpr std::uint32_t kLexeme = 1U << 30;
constexpr std::uint32_t kArguments = 1U << 29;
constexpr std::uint32_t kLeaf = kTerminal | kLexeme;
// Work units for compiling one schema: everything the compiler does for it
// shares them (json_schema_work.hpp). A unit is one to three nanoseconds; the
// weights below keep the memory of a compile near 100 MiB.
constexpr std::uint64_t kMaxSchemaWork = std::uint64_t{1} << 27;
// Shared by the schemas a request compiles together, in their order.
constexpr std::uint64_t kMaxRequestWork = 2 * kMaxSchemaWork;
constexpr std::uint64_t kSearchWork = 128;
constexpr std::uint64_t kMemberWork = 16;
constexpr std::uint64_t kCopyWork = 128;
constexpr std::uint64_t kByteWork = 1;
constexpr std::uint64_t kRuleWork = 256;
constexpr std::uint64_t kSequenceWork = 32;
constexpr std::uint64_t kSymbolWork = 2;
constexpr std::uint64_t kClassWork = 64;
constexpr std::uint64_t kLexemeWork = 1024;
constexpr std::uint64_t kNumberWork = 4096;
constexpr std::uint64_t kExpandWork = 32;
// What the grammars of one cache may have taken to compile together. It bounds
// their memory, which the number of entries does not.
constexpr std::uint64_t kMaxCachedWork = kMaxSchemaWork;
// The JSON rules every compiler starts with, in place of the weights above.
constexpr std::uint64_t kPreludeWork = 8192;
constexpr std::uint64_t kConjunctionWork = 1024;
// Per byte of the serialized schema: each pass reads and prints all of it.
constexpr std::uint64_t kSchemaByteWork = 1;
// Matcher bounds, shared with the compiler's state checks.
constexpr std::size_t kMaxStates = 8192;
constexpr std::size_t kMaxStack = 16384;
constexpr std::size_t kMaxWork = 2000000;

}  // namespace gufo::sampling::detail
