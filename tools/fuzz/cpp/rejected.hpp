#pragma once

#include <cstdio>
#include <cstdlib>
#include <exception>

/// Prints why a reader rejected its input, when GUFO_FUZZ_VERBOSE is set.
inline void Rejected(const std::exception& error) {
  static const bool verbose = std::getenv("GUFO_FUZZ_VERBOSE") != nullptr;
  if (verbose) {
    std::fprintf(stderr, "rejected: %.300s\n", error.what());
  }
}
