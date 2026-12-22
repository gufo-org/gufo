// Prefill split invariance on real weights (#1843): a prompt synced in two
// passes, split at every row, must leave the same final logits, bit for bit,
// as one whole-prompt pass. The server splits a prompt this way whenever it
// resumes from a checkpoint, so a tail of a few rows must keep the arithmetic
// of a wide pass, or a greedy reply depends on what the cache holds.
//   qwen4_35b_a3b_split_prefill_test [MODEL.gguf]
// Without an argument, QWEN4_35B_A3B_MODEL names the first GGUF shard, else
// the store's qwen4-35b-a3b-q4 under GUFO_MODELS_DIR; the test is skipped
// when neither names it.

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/support/model_path.hpp"

namespace q = gufo::models::qwen4exp;

namespace {

constexpr std::uint32_t kContext = 1024;

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  if (argc == 2) {
    path = argv[1];
  } else if (argc == 1) {
    path = gufo::testing::ModelPath(
               "qwen4-35b-a3b-q4/UD-Q4_K_XL/"
               "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
               "QWEN4_35B_A3B_MODEL")
               .string();
    if (path.empty()) {
      std::cerr << "neither GUFO_MODELS_DIR nor QWEN4_35B_A3B_MODEL names the "
                   "model; skipping\n";
      return 77;
    }
  } else {
    std::cerr << "Usage: qwen4_35b_a3b_split_prefill_test [MODEL.gguf]\n";
    return 2;
  }
  q::ModelOptions options;
  options.max_context = kContext;
  options.traits = &gufo::models::qwen4_35b_a3b::Traits();
  options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
  std::string error;
  auto model = q::Model::Load(path, options, &error);
  if (!model) {
    std::cerr << "load: " << error << '\n';
    return 1;
  }
  bool passed = true;
  // Both are longer than two vector batches, so splits leave short pieces on
  // either side as well as two wide ones.
  for (const char* text :
       {"Describe a lighthouse at night in two short sentences.",
        "You are reviewing a short story about a lighthouse keeper who finds "
        "a message in a bottle. Summarize the plot in three sentences."}) {
    const auto prompt = model->Tokenize(text);
    auto whole = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      kContext, &error);
    if (!whole || !whole->Sync(prompt, &error)) {
      std::cerr << "sync: " << error << '\n';
      return 1;
    }
    const std::vector<float> expected(whole->Logits().begin(),
                                      whole->Logits().end());
    whole.reset();
    std::size_t differing = 0;
    for (std::size_t split = 1; split < prompt.size(); ++split) {
      auto session = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, kContext, &error);
      if (!session || !session->Sync(std::span(prompt).first(split), &error) ||
          !session->Sync(prompt, &error)) {
        std::cerr << "split sync: " << error << '\n';
        return 1;
      }
      const auto got = session->Logits();
      if (got.size() != expected.size() ||
          std::memcmp(got.data(), expected.data(),
                      expected.size() * sizeof(float)) != 0) {
        std::cerr << prompt.size() << "-token prompt split " << split << '+'
                  << prompt.size() - split << " changed the final logits\n";
        ++differing;
      }
    }
    std::cout << prompt.size()
              << "-token prompt: " << prompt.size() - 1 - differing << '/'
              << prompt.size() - 1 << " splits bit-identical\n";
    passed = passed && differing == 0;
  }
  std::cout << (passed ? "PASS" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
