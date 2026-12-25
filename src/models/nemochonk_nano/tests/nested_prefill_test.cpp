// Prompts and decode rounds between the layers of another prompt's pass, on
// real weights, in AR and MTP modes: every token and log-probability
// equals a lone run's (gufo::test::CheckNestedPrefills).
//
// nemochonk_nano_nested_prefill_test [MODEL.gguf [MTP.gguf]]
// Without arguments, GUFO_NEMOCHONK_NANO_MODEL and GUFO_NEMOCHONK_NANO_MTP name
// the weights; the test is skipped without a target model and runs AR only
// without a draft.

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk_nano/nemochonk_runner.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"
#include "tests/support/layered_prefill_conformance.hpp"
#include "tests/support/model_path.hpp"

namespace {
namespace ext = gufo::ext;

std::shared_ptr<ext::TextModelRunner> Create(const std::string& model,
                                             const std::string& draft) {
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
    options.speculative.backend = ext::TextSpeculativeBackend::kMtp;
    options.speculative.draft_model_path = draft;
  }
  auto runner =
      gufo::models::nemochonk::CreateNemoChonkTextRunner(options, &error);
  if (!runner)
    throw std::runtime_error(error);
  return runner;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc > 3) {
    std::cerr << "Usage: nemochonk_nano_nested_prefill_test [MODEL.gguf "
                 "[MTP.gguf]]\n";
    return 2;
  }
  std::string model, draft;
  if (argc > 1) {
    model = argv[1];
    draft = argc > 2 ? argv[2] : "";
  } else {
    model =
        gufo::testing::ModelPath(
            "nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-"
            "00002.gguf",
            "GUFO_NEMOCHONK_NANO_MODEL")
            .string();
    draft = gufo::testing::ModelPath(
                "nemochonk-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
                "GUFO_NEMOCHONK_NANO_MTP")
                .string();
  }
  if (model.empty()) {
    std::cerr << "GUFO_NEMOCHONK_NANO_MODEL is not set; skipping\n";
    return 77;
  }
  ext::RegisterToolDialect(nemochonk::text::dialect::MakeToolDialect());
  // One runner at a time keeps a single copy of the weights resident.
  bool passed = gufo::test::CheckNestedPrefills("AR", Create(model, {}));
  if (!draft.empty())
    passed =
        gufo::test::CheckNestedPrefills("MTP", Create(model, draft)) && passed;
  return passed ? 0 : 1;
} catch (const std::exception& failure) {
  std::cerr << "nemochonk_nano_nested_prefill_test: " << failure.what() << '\n';
  return 1;
}
