#define DOCTEST_CONFIG_IMPLEMENT
#include "tests/support/test_main.hpp"

#include <doctest/doctest.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace gufo::test {
namespace {

std::span<char* const>& StoredArguments() {
  static std::span<char* const> arguments;
  return arguments;
}

std::vector<std::pair<std::string, int (*)(int, char**)>>& Commands() {
  static std::vector<std::pair<std::string, int (*)(int, char**)>> commands;
  return commands;
}

std::vector<void (*)()>& Setups() {
  static std::vector<void (*)()> setups;
  return setups;
}

std::vector<std::string (*)()>& AfterEachChecks() {
  static std::vector<std::string (*)()> checks;
  return checks;
}

bool g_after_each_failed = false;
// Cases that passed the filters of the last run; -1 when nothing ran (a
// query such as --list-test-cases).
int g_selected_cases = -1;

// Runs the AfterEachCase checks when doctest finishes a case.
class AfterEachListener final : public doctest::IReporter {
public:
  explicit AfterEachListener(const doctest::ContextOptions&) {}
  void report_query(const doctest::QueryData&) override {}
  void test_run_start() override {}
  void test_run_end(const doctest::TestRunStats& stats) override {
    g_selected_cases = static_cast<int>(stats.numTestCasesPassingFilters);
  }
  void test_case_start(const doctest::TestCaseData& data) override {
    name_ = data.m_name;
  }
  void test_case_reenter(const doctest::TestCaseData&) override {}
  void test_case_end(const doctest::CurrentTestCaseStats&) override {
    for (const auto check : AfterEachChecks()) {
      if (const auto failure = check(); !failure.empty()) {
        std::cerr << "after test case " << name_ << ": " << failure << '\n';
        g_after_each_failed = true;
      }
    }
  }
  void test_case_exception(const doctest::TestCaseException&) override {}
  void subcase_start(const doctest::SubcaseSignature&) override {}
  void subcase_end() override {}
  void log_assert(const doctest::AssertData&) override {}
  void log_message(const doctest::MessageData&) override {}
  void test_case_skipped(const doctest::TestCaseData&) override {}

private:
  std::string name_;
};

REGISTER_LISTENER("gufo-after-each-case", 1, AfterEachListener);

}  // namespace

AfterEachCase::AfterEachCase(std::string (*check)()) {
  AfterEachChecks().push_back(check);
}

Setup::Setup(void (*run)()) {
  Setups().push_back(run);
}

std::span<char* const> Arguments() {
  return StoredArguments();
}

Command::Command(std::string_view flag, int (*run)(int, char**)) {
  for (const auto& [known, unused] : Commands()) {
    if (known == flag) {
      std::abort();  // two suites registered the same mode
    }
  }
  Commands().emplace_back(std::string(flag), run);
}

}  // namespace gufo::test

int main(int argc, char** argv) {
  gufo::test::StoredArguments() =
      std::span<char* const>(argv, static_cast<std::size_t>(argc));
  for (const auto setup : gufo::test::Setups()) {
    setup();
  }
  if (argc >= 2) {
    for (const auto& [flag, run] : gufo::test::Commands()) {
      if (flag == argv[1]) {
        return run(argc, argv);
      }
    }
  }
  doctest::Context context(argc, argv);
  const int result = context.run();
  if (result != 0) {
    return result;
  }
  // A CTest entry names one case: if no case matches it (a stale case list),
  // the entry must fail rather than pass without running anything.
  if (gufo::test::g_selected_cases == 0) {
    std::cerr << "no test case matches the filters\n";
    return 1;
  }
  return gufo::test::g_after_each_failed ? 1 : 0;
}
