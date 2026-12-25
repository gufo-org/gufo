// Prompts and decode rounds between the layers of another prompt's pass, on
// real weights, in AR and DFlash2 modes: every token and log-probability
// equals a lone run's (gufo::test::CheckNestedPrefills).
//
// qwen27b_nested_prefill_test [MODEL.gguf [DFLASH.gguf]]
// Without arguments, GUFO_QWEN27B_MODEL and GUFO_QWEN27B_DFLASH_MODEL name
// the weights; the test is skipped without a target model and runs AR only
// without a draft.

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/models/qwen/runner.hpp"
#include "tests/support/layered_prefill_conformance.hpp"
#include "tests/support/model_path.hpp"

namespace {
namespace ext = gufo::ext;

std::shared_ptr<ext::TextModelRunner> Create(const std::string& model,
                                             const std::string& draft) {
  ext::TextRunnerOptions options;
  options.model_path = model;
  options.max_context = 16384;
  options.session_count = 7;
  if (!draft.empty()) {
    options.speculative.backend = ext::TextSpeculativeBackend::kDFlash;
    options.speculative.draft_model_path = draft;
  }
  std::string error;
  auto runner = gufo::models::qwen::CreateQwenTextRunner(options, &error);
  if (!runner)
    throw std::runtime_error(error);
  return runner;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc > 3) {
    std::cerr << "Usage: qwen27b_nested_prefill_test [MODEL.gguf "
                 "[DFLASH.gguf]]\n";
    return 2;
  }
  std::string model, draft;
  if (argc > 1) {
    model = argv[1];
    draft = argc > 2 ? argv[2] : "";
  } else {
    model = gufo::testing::ModelPath("qwen27-q4/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                                     "GUFO_QWEN27B_MODEL")
                .string();
    draft =
        gufo::testing::ModelPath("qwen27-q4/Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                                 "GUFO_QWEN27B_DFLASH_MODEL")
            .string();
  }
  if (model.empty()) {
    std::cerr << "GUFO_QWEN27B_MODEL is not set; skipping\n";
    return 77;
  }
  // One runner at a time keeps a single copy of the weights resident.
  bool passed = gufo::test::CheckNestedPrefills("AR", Create(model, {}));
  if (!draft.empty())
    passed = gufo::test::CheckNestedPrefills("DFlash2", Create(model, draft)) &&
             passed;
  return passed ? 0 : 1;
} catch (const std::exception& failure) {
  std::cerr << "qwen27b_nested_prefill_test: " << failure.what() << '\n';
  return 1;
}
