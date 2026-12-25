// The setups in which a qwen4exp model gives an error of its announced memory
// need: the measured ones and no other. Needs no GPU.
#pragma once

#include <cstdint>
#include <iostream>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::testing::memory_need {

using models::qwen4exp::MemorySetup;
using models::qwen4exp::ModelTraits;

inline int failures = 0;

inline void Expect(const char* what, const ModelTraits& model,
                   const MemorySetup& setup, bool measured) {
  if (model.MemoryNeedError(setup).has_value() == measured)
    return;
  std::cerr << model.display_name() << ": " << what << " must "
            << (measured ? "" : "not ") << "give an error\n";
  ++failures;
}

/// `weights`: MemorySetup::weight_bytes of the measured files.
inline void Check(const ModelTraits& model, std::uint64_t weights) {
  const MemorySetup base{.weight_bytes = weights,
                         .max_context = 131072,
                         .sessions = 2,
                         .vision = true};
  const auto expect = [&](const char* what, bool measured, auto change) {
    MemorySetup setup = base;
    change(setup);
    Expect(what, model, setup, measured);
  };
  expect("a measured setup", true, [](MemorySetup&) {});
  expect("the short context", true,
         [](MemorySetup& s) { s.max_context = 8192; });
  expect("a shorter context", false,
         [](MemorySetup& s) { s.max_context = 4096; });
  expect("a longer context", false,
         [](MemorySetup& s) { s.max_context = 262144; });
  expect("more sessions", false, [](MemorySetup& s) { s.sessions = 3; });
  expect("DFlash2", false, [](MemorySetup& s) { s.dflash = true; });
  expect("no vision encoder", false, [](MemorySetup& s) { s.vision = false; });
  expect("other files", false, [](MemorySetup& s) { s.weight_bytes += 32; });
}

}  // namespace gufo::testing::memory_need
