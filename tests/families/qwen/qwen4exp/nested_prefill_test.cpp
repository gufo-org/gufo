// Prompts and decode rounds between the layers of another prompt's pass, on
// real weights, in AR, MTP and DFlash2 modes: every token and log-probability
// equals a lone run's (gufo::test::CheckNestedPrefills).
//
// nested_prefill_test [MODEL.gguf [MTP.gguf|- [DFLASH2.gguf]]]
// Without arguments, <ENV>_MODEL, <ENV>_MTP_MODEL and <ENV>_DFLASH_MODEL, with
// ENV the model's prefix (QWEN4EXP_TEST_MODEL_ENV), or the store name the
// weights. The test is skipped without a target model and leaves out the modes
// whose draft is missing.

#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "tests/support/layered_prefill_conformance.hpp"
#include "tests/support/model_path.hpp"
#include QWEN4EXP_TEST_MODEL_OPS
#include QWEN4EXP_TEST_MODEL_TRAITS

namespace {
namespace ext = gufo::ext;
namespace model_ns = QWEN4EXP_TEST_MODEL_NS;

std::shared_ptr<ext::TextModelRunner> Create(
    const std::string& model, ext::TextSpeculativeBackend backend = {},
    const std::string& draft = {}) {
  std::string error;
  ext::TextRunnerOptions options;
  options.reader = gufo::core::GgufReader::OpenFile(
      model, &error, {.allow_unsized_tensors = true});
  if (!options.reader)
    throw std::runtime_error(error);
  options.model_path = model;
  options.max_context = 16384;
  options.session_count = 7;
  if (!draft.empty()) {
    options.speculative.backend = backend;
    options.speculative.draft_model_path = draft;
  }
  auto runner = gufo::models::qwen4exp::CreateQwen4expTextRunner(
      model_ns::Traits(), model_ns::rocm::Ops(), options, &error);
  if (!runner)
    throw std::runtime_error(error);
  return runner;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc > 4) {
    std::cerr << "Usage: nested_prefill_test [MODEL.gguf [MTP.gguf|- "
                 "[DFLASH2.gguf]]]\n";
    return 2;
  }
  const std::string prefix = QWEN4EXP_TEST_MODEL_ENV;
  const auto path = [&](int index, const char* stored, const char* name) {
    if (argc > 1) {
      const std::string argument = argc > index ? argv[index] : "-";
      return argument == "-" ? std::string{} : argument;
    }
    return gufo::testing::ModelPath(stored, (prefix + name).c_str()).string();
  };
  const auto model = path(1, QWEN4EXP_TEST_STORE_MODEL, "_MODEL");
  const auto mtp = path(2, QWEN4EXP_TEST_STORE_MTP, "_MTP_MODEL");
  const auto dflash = path(3, QWEN4EXP_TEST_STORE_DFLASH, "_DFLASH_MODEL");
  if (model.empty()) {
    std::cerr << prefix << "_MODEL is not set; skipping\n";
    return 77;
  }
  // One runner at a time keeps a single copy of the weights resident.
  using enum ext::TextSpeculativeBackend;
  bool passed = gufo::test::CheckNestedPrefills("AR", Create(model));
  if (!mtp.empty())
    passed = gufo::test::CheckNestedPrefills("MTP", Create(model, kMtp, mtp)) &&
             passed;
  if (!dflash.empty())
    passed = gufo::test::CheckNestedPrefills("DFlash2",
                                             Create(model, kDFlash, dflash)) &&
             passed;
  return passed ? 0 : 1;
} catch (const std::exception& failure) {
  std::cerr << "nested_prefill_test: " << failure.what() << '\n';
  return 1;
}
