#include <gufo/ext/experimental/text_tp.hpp>
#include <gufo/ext/generated/qwen4_35b_a3b_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/qwen4_35b_a3b/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

namespace gufo::models::qwen4_35b_a3b {
namespace {

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  return qwen4exp::CreateQwen4expTextRunner(Traits(), rocm::Ops(), options,
                                            error);
}

std::shared_ptr<ext::TextModelRunner> CreateTpRunner(
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error) {
  return qwen4exp::CreateQwen4expTpTextRunner(Traits(), rocm::Ops(), options,
                                              pair, error);
}

int RunBenchmark(const ext::TextBenchOptions& opt,
                 const std::shared_ptr<const core::GgufReader>& reader,
                 std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expBenchmark(Traits(), rocm::Ops(), opt, reader,
                                        model_load_start);
}

int RunPrompt(const ext::TextPromptOptions& opt, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expPrompt(Traits(), rocm::Ops(), opt, reader,
                                     model_load_start);
}

int RunChat(const ext::TextPromptOptions& opt, const core::GgufReader& reader,
            std::chrono::steady_clock::time_point model_load_start) {
  return qwen4exp::RunQwen4expChat(Traits(), rocm::Ops(), opt, reader,
                                   model_load_start);
}

}  // namespace
}  // namespace gufo::models::qwen4_35b_a3b
#endif

void qwen4_35b_a3b_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen4_35b_a3b::
                           kProvider_qwen4_35b_a3b_q4);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "qwen4-35b-a3b-q4",
      .probe = &gufo::models::qwen4_35b_a3b::ProbeQwen4,
      .probe_gguf = &gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf,
      .create = &gufo::models::qwen4_35b_a3b::CreateRunner,
      .bench_driver = &gufo::models::qwen4_35b_a3b::RunBenchmark,
      .prompt_driver = &gufo::models::qwen4_35b_a3b::RunPrompt,
      .chat_driver = &gufo::models::qwen4_35b_a3b::RunChat,
      .sampling_defaults = &gufo::models::qwen4_35b_a3b::Qwen4SamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
  // Register the TP=2 factory so `--tp-world-size 2` runs Qwen4-35B-A3B.
  gufo::ext::experimental::RegisterTpTextRunnerFactory(
      "qwen4-35b-a3b-q4", &gufo::models::qwen4_35b_a3b::CreateTpRunner);
#endif
}
