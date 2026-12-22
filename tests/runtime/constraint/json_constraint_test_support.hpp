#pragma once

// Helpers shared by the json_constraint_test sources.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "src/runtime/constraint/json_constraint.hpp"
#include "src/runtime/constraint/json_constraint_describe.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/runtime/constraint/typed_tagged_syntax.hpp"

using gufo::json::parse;
using namespace gufo::sampling;
using namespace gufo::sampling::test;

inline bool Accepts(const JsonConstraint& grammar, std::string_view text) {
  auto state = grammar.Start();
  for (unsigned char byte : text) {
    state = grammar.Advance(state, byte);
    if (state.empty())
      return false;
  }
  return grammar.Complete(state);
}
