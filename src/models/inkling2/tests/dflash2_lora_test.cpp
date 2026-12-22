// External-weight oracle: MODEL, DFLASH2 and ADAPTER, as paths or environment.
#include <array>
#include <cstdlib>
#include <gufo/ext/component_cache_resources.hpp>
#include <iostream>
#include <string>

#include "src/models/inkling2/runner.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "tests/support/model_path.hpp"

namespace {
using namespace gufo;
using Tokens = std::vector<ext::TextRunnerToken>;
struct Outputs {
  std::array<Tokens, 2> adapted, stock;
  bool operator==(const Outputs&) const = default;
};

struct Guard final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

Outputs Generate(ext::TextRunnerOptions options, const char* adapter_path) {
  std::string why;
  const auto runner = models::inkling2::CreateInkling2TextRunner(options, &why);
  if (!runner)
    throw std::runtime_error(why);
  constexpr std::size_t cap = SIZE_MAX / 4;
  cache::ResourceLedger ledger({cap, cap, cap, cap});
  const auto resources = runner->CreateComponentCacheResources(ledger, 0);
  auto& cache = *resources->adapter;
  auto* lora = runner->TextLora();
  const auto registration = lora->Register(adapter_path);
  ext::TextLoraTerm term{registration.handle, 1.0F, {}};
  for (auto rank : registration.ranks)
    term.multipliers.push_back(
        registration.alpha == 0 ? 1.0F : registration.alpha / rank);
  auto selection =
      std::make_shared<const ext::TextLoraSelection>(1, std::move(term));
  const auto prompt = runner->Tokenize("The capital of France is");
  Guard guard;
  Outputs outputs;
  for (const bool adapted : {true, false}) {
    for (int sampled : {0, 1}) {
      auto slot = cache.CreateSlot(guard);
      auto state = runner->BindComponentState(cache, *slot);
      lora->Install(*state, adapted ? selection : nullptr);
      runner->Prefill(*state, prompt, 0, prompt.size());
      sampling::SamplingConfig config;
      config.temperature = sampled ? 0.7F : 0.0F;
      config.seed = 42;
      sampling::SamplerState sampler(config);
      auto& tokens = (adapted ? outputs.adapted : outputs.stock)[sampled];
      std::size_t drafted = 0, accepted = 0;
      while (tokens.size() < 32) {
        auto step = runner->DecodeStep(*state, 32 - tokens.size(), sampler);
        if (step.failure)
          std::rethrow_exception(step.failure);
        for (const auto& sel : step.selections)
          tokens.push_back(sel.token);
        drafted += step.draft_tokens - step.lookup_tokens;
        accepted += step.draft_accepted_tokens - step.lookup_accepted_tokens;
        if (step.stop)
          break;
        if (step.selections.empty())
          throw std::runtime_error("decode made no progress");
      }
      const bool spec =
          options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
      std::cout << (spec ? "DFlash2" : "AR")
                << (adapted ? " adapted" : " stock")
                << (sampled ? " sampled" : " greedy") << " accepted/drafted "
                << accepted << '/' << drafted << " tokens:";
      for (auto token : tokens)
        std::cout << ' ' << token;
      std::cout << '\n';
      if (tokens.size() < 2 || (spec && adapted && accepted == 0))
        throw std::runtime_error(
            "insufficient generation or no adapted neural proposal accepted");
    }
  }
  if (outputs.adapted == outputs.stock)
    throw std::runtime_error("adapter did not change either token sequence");
  return outputs;
}
}  // namespace

int main(int argc, char** argv) try {
  const std::string model_path =
      argc > 1 ? std::string(argv[1])
               : gufo::testing::ModelPath(
                     "inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf",
                     "GUFO_INKLING2_MODEL")
                     .string();
  const std::string draft_path =
      argc > 2 ? std::string(argv[2])
               : gufo::testing::ModelPath(
                     "inkling-2-mini/Inkling-2-Mini-DFlash2-Q4_K_M.gguf",
                     "GUFO_INKLING2_DFLASH2")
                     .string();
  const char* adapter = argc > 3 ? argv[3] : std::getenv("GUFO_INKLING2_LORA");
  if (model_path.empty() || draft_path.empty() || !adapter) {
    std::cerr
        << "Provide Inkling model, DFlash2 drafter and LoRA adapter paths.\n";
    return 77;
  }
  const char* model = model_path.c_str();
  const char* draft = draft_path.c_str();
  ext::TextRunnerOptions options;
  std::string why;
  options.reader =
      core::GgufReader::OpenFile(model, &why, {.allow_unsized_tensors = true});
  if (!options.reader)
    throw std::runtime_error(why);
  options.max_context = 128;
  const auto drafter = core::GgufReader::OpenFile(draft, &why);
  if (!drafter || !drafter->HasTensor("selector_hidden.weight"))
    throw std::runtime_error("not a DFlash2 drafter: " + std::string(draft));
  const auto ar = Generate(options, adapter);
  options.speculative.backend = ext::TextSpeculativeBackend::kDFlash;
  options.speculative.draft_model_path = draft;
  if (Generate(options, adapter) != ar)
    throw std::runtime_error("DFlash2 LoRA tokens differ from LoRA AR");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
