// gufo_test_main and per-case CTest discovery (cmake/GufoTests.cmake).

#include <string_view>

#include "tests/support/doctest.hpp"

// CTest passes the registration's ARGS to every case; doctest ignores the
// ones it does not know and the suite reads them back.
TEST_CASE("ArgumentsReachTheSuite") {
  bool marker = false;
  const auto arguments = gufo::test::Arguments();
  for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
    marker |= std::string_view(arguments[i]) == "--suite-marker" &&
              std::string_view(arguments[i + 1]) == "seven";
  }
  CHECK(marker);
}

namespace {

int g_setups = 0;
void CountSetup() {
  ++g_setups;
}
const gufo::test::Setup kCountSetup(CountSetup);

}  // namespace

// Setup runs once, in main(), before the case.
TEST_CASE("SetupRunsBeforeCases") {
  CHECK(g_setups == 1);
}
