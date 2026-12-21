#include "src/cli/bench/bench.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"
#include "src/cli/provider_options.hpp"
#include "src/cli/runner_cli.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/serving/text/speculative_settings.hpp"

namespace gufo::cli {

namespace {

void PrintModelLoadTime(std::chrono::steady_clock::time_point start,
                        bool success = true) {
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto& output = success ? std::cout : std::cerr;
  output << "[Model Load]: " << load_seconds << " s";
  if (!success) {
    output << " (failed)";
  }
  output << '\n';
}

// Refuses simultaneous requests unless the benchmark that runs measures them:
// only a driver whose provider declares `bench_concurrency` does.
bool RefuseConcurrency(const BenchOptions& opt, std::string_view provider_id,
                       bool measures_concurrency) {
  if (measures_concurrency ||
      std::ranges::all_of(opt.concurrency,
                          [](std::size_t value) { return value == 1; }))
    return false;
  std::cerr << "Error: " << provider_id
            << " bench supports --concurrency 1 only; use the serving "
               "benchmark for concurrent requests\n";
  return true;
}

}  // namespace

std::optional<BenchOptions> CheckBenchCommandLine(BenchCommandLine line,
                                                  ProviderOptions& provider,
                                                  std::string* error_msg) {
  BenchOptions opt = std::move(line.options);
  provider.SetTokens(std::move(line.provider_tokens));
  const bool explicit_p = line.n_prompt_given;
  const bool explicit_n = line.n_gen_given;
  if (explicit_p && !explicit_n) {
    opt.n_gens.clear();
  } else if (!explicit_p && explicit_n) {
    opt.n_prompts.clear();
  }

  if (opt.repetitions == 0 || (opt.n_prompts.empty() && opt.n_gens.empty() &&
                               opt.validate_prefill_tokens == 0)) {
    if (error_msg)
      *error_msg =
          "Benchmark needs positive repetitions and at least one workload";
    return std::nullopt;
  }

  try {
    provider.Parse();
    opt.sampling.Validate();
    if (opt.sampling.seed < 0) {
      throw std::invalid_argument("benchmark seed must be non-negative");
    }
  } catch (const std::invalid_argument& error) {
    if (error_msg)
      *error_msg = error.what();
    return std::nullopt;
  }

  if (!line.speculative_given) {
    opt.speculative_backend = server::ImpliedSpeculativeBackend(
        opt.mtp_model_path, opt.dflash_model_path, opt.dspark_model_path);
  }
  try {
    (void)server::SpeculativeConfigFor(
        opt.speculative_backend, opt.mtp_model_path, opt.dflash_model_path,
        opt.dspark_model_path);
  } catch (const std::invalid_argument& exception) {
    if (error_msg)
      *error_msg = exception.what();
    return std::nullopt;
  }

  // Each model sets its draft settings (TextSpeculativeDefaults).
  for (const auto& [option, given] :
       {std::pair{"--draft-tokens", line.draft_tokens_given},
        std::pair{"--min-draft-tokens", line.min_draft_tokens_given},
        std::pair{"--draft-policy", line.draft_policy_given}}) {
    if (given)
      std::cerr << "Warning: " << option << " is deprecated and ignored\n";
  }

  return opt;
}

std::optional<BenchOptions> CheckBenchOptions(BenchCommandLine line,
                                              std::string* error_msg) {
  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);
  ProviderOptions provider(registry, "bench");
  return CheckBenchCommandLine(std::move(line), provider, error_msg);
}

int RunBench(const ext::Registry& registry, BenchCommandLine line,
             bool* print_usage) {
  *print_usage = false;
  std::string parse_err;
  ProviderOptions provider_options(registry, "bench");
  auto opt_res =
      CheckBenchCommandLine(std::move(line), provider_options, &parse_err);
  if (!opt_res.has_value()) {
    *print_usage = true;
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    return 0;
  }

  auto& opt = *opt_res;
  if (opt.model_path.empty()) {
    std::cerr << "Error: --model <PATH> is required\n";
    return 2;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  const auto run_shared = [&](const ext::TextProvider& provider) {
    if (RefuseConcurrency(opt, provider.id, false))
      return 2;
    try {
      opt.provider_options = provider_options.Select(provider.id);
    } catch (const std::invalid_argument& exception) {
      std::cerr << "Error: " << exception.what() << "\n";
      return 2;
    }
    return RunRunnerBench(opt, model_load_start);
  };
  // A model directory belongs to the provider whose probe claims it.
  if (const ext::TextProvider* provider = nullptr;
      ext::ProbeModelDirectory(opt.model_path, &provider)) {
    if (provider == nullptr) {
      std::cerr << "Error: no text provider claims model directory '"
                << opt.model_path << "'\n";
      return 1;
    }
    return run_shared(*provider);
  }
  std::string err;
  auto reader_owner = gufo::core::GgufReader::OpenFile(
      opt.model_path, &err, {.allow_unsized_tensors = true});
  if (!reader_owner) {
    std::cerr << "Error loading GGUF model '" << opt.model_path << "': " << err
              << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  const std::shared_ptr<const gufo::core::GgufReader> reader(
      std::move(reader_owner));

  const auto* provider = ext::ProbeTextProvider(*reader);
  if (provider == nullptr && reader->FirstUnsizedTensor() != nullptr) {
    std::cerr << "Error loading GGUF model '" << opt.model_path
              << "': " << reader->UnsizedTensorError() << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  if (provider != nullptr &&
      (provider->bench_driver == nullptr || opt.lora.Requested()) &&
      provider->create != nullptr) {
    // Adapted runs take the stock driver's built-in MTP default below.
    if (opt.lora.Requested())
      opt.mtp_model_path = server::DefaultMtpModelPath(
          opt.speculative_backend, *reader, opt.model_path, opt.mtp_model_path);
    return run_shared(*provider);
  }
  if (opt.lora.Requested()) {
    std::cerr << "Error: selected provider has no text LoRA runner\n";
    return 1;
  }
  if (provider == nullptr || provider->bench_driver == nullptr) {
    std::cerr << "Error: unsupported model architecture for benchmark\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  if (RefuseConcurrency(opt, provider->id, provider->bench_concurrency)) {
    PrintModelLoadTime(model_load_start, false);
    return 2;
  }
  try {
    opt.provider_options = provider_options.Select(provider->id);
    // Model-specific drivers use an empty backend for autoregression.
    if (opt.speculative_backend == "off")
      opt.speculative_backend.clear();
    // The driver reads the draft model from the command line; a checkpoint
    // with its own MTP block drafts from itself, as under `gufo serve`.
    opt.mtp_model_path = server::DefaultMtpModelPath(
        opt.speculative_backend, *reader, opt.model_path, opt.mtp_model_path);
    server::RequireDraftModel(opt.speculative_backend, opt.mtp_model_path,
                              opt.dflash_model_path, opt.dspark_model_path);
    const auto settings = server::ResolveSpeculativeSettings(
        *provider, opt.speculative_backend, {});
    opt.draft_tokens = settings.max_draft_tokens;
    opt.min_draft_tokens = settings.min_draft_tokens;
    opt.draft_policy = settings.draft_policy;
  } catch (const std::invalid_argument& exception) {
    std::cerr << "Error: " << exception.what() << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 2;
  }
  return provider->bench_driver(opt, reader, model_load_start);
}

}  // namespace gufo::cli
