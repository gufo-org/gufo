#pragma once

// The shared main of the doctest suites (gufo_test_main, registered with
// `gufo_add_test(... DISCOVER)`). Write cases with doctest's TEST_CASE and
// include "tests/support/doctest.hpp".

#include <span>
#include <string>
#include <string_view>

namespace gufo::test {

// The arguments the test executable started with, for options a suite reads
// itself (doctest ignores arguments it does not know).
std::span<char* const> Arguments();

// Registers a mode that runs instead of the test cases when the executable's
// first argument is `flag`, such as a fixture writer or a probe server; its
// result is the process exit code. Define one at namespace scope:
//   const gufo::test::Command kProbe("--probe", RunProbe);
struct Command {
  Command(std::string_view flag, int (*run)(int argc, char** argv));
};

// Registers process setup that runs once in main(), before any case or
// Command, for state every case needs (a registered tool dialect, a log sink)
// and that must not depend on static initialization order:
//   const gufo::test::Setup kDialects(RegisterDialects);
struct Setup {
  explicit Setup(void (*run)());
};

// Registers a check that runs after every case, for invariants each case
// must leave behind (balanced gauges, no live requests). It returns an empty
// string when the invariant holds, otherwise the failure, which fails the
// run and names the case:
//   const gufo::test::AfterEachCase kGauges(GaugesBalance);
struct AfterEachCase {
  explicit AfterEachCase(std::string (*check)());
};

}  // namespace gufo::test
