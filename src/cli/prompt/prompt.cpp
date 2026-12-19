#include "src/cli/prompt/prompt.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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

std::optional<ReasoningEffort> ParseReasoningEffort(std::string_view value) {
  if (value == "minimal") {
    return ReasoningEffort::kMinimal;
  }
  if (value == "low") {
    return ReasoningEffort::kLow;
  }
  if (value == "medium") {
    return ReasoningEffort::kMedium;
  }
  if (value == "high") {
    return ReasoningEffort::kHigh;
  }
  if (value == "xhigh") {
    return ReasoningEffort::kXHigh;
  }
  if (value == "max") {
    return ReasoningEffort::kMax;
  }
  return std::nullopt;
}

}  // namespace

ReasoningOptions PromptReasoningOptions(const PromptOptions& options) {
  ReasoningOptions reasoning;
  reasoning.enabled = options.thinking_mode();
  reasoning.effort = ParseReasoningEffort(options.reasoning_effort);
  if (options.preserve_thinking != "auto")
    reasoning.preserve_thinking = options.preserve_thinking == "on";
  return reasoning;
}

std::optional<PromptOptions> CheckTextCommandLine(TextCommandLine line,
                                                  ProviderOptions& provider,
                                                  std::string* error_msg) {
  PromptOptions opt = std::move(line.options);
  if (!opt.use_chat_template && !opt.image_paths.empty()) {
    if (error_msg != nullptr)
      *error_msg = "--raw cannot be used with --image";
    return std::nullopt;
  }
  provider.SetTokens(std::move(line.provider_tokens));
  try {
    provider.Parse();
    opt.sampling.Validate();
  } catch (const std::invalid_argument& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return std::nullopt;
  }

  if (!line.speculative_given) {
    opt.speculative_backend = server::ImpliedSpeculativeBackend(
        opt.dflash_model_path, opt.dspark_model_path);
  }

  if (opt.force_cpu && !opt.speculative_backend.empty()) {
    if (error_msg != nullptr) {
      *error_msg =
          "speculative decoding requires the ROCm backend; remove --cpu";
    }
    return std::nullopt;
  }

  try {
    (void)server::SpeculativeConfigFor(
        opt.speculative_backend, opt.mtp_model_path, opt.dflash_model_path,
        opt.dspark_model_path);
  } catch (const std::invalid_argument& exception) {
    if (error_msg != nullptr)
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

  if (opt.reasoning_mode != "on" && opt.reasoning_mode != "off" &&
      opt.reasoning_mode != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--think must be on, off, or auto";
    }
    return std::nullopt;
  }
  if (opt.reasoning_effort != "auto" &&
      !ParseReasoningEffort(opt.reasoning_effort).has_value()) {
    if (error_msg != nullptr) {
      *error_msg =
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max";
    }
    return std::nullopt;
  }
  if (opt.reasoning_mode == "off" && opt.reasoning_effort != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--reasoning-effort cannot be set while --think is off";
    }
    return std::nullopt;
  }
  if (opt.preserve_thinking != "on" && opt.preserve_thinking != "off" &&
      opt.preserve_thinking != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--preserve-thinking must be on, off, or auto";
    }
    return std::nullopt;
  }

  return opt;
}

std::optional<PromptOptions> CheckPromptOptions(TextCommandLine line,
                                                std::string* error_msg) {
  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);
  ProviderOptions provider(registry, "prompt");
  return CheckTextCommandLine(std::move(line), provider, error_msg);
}

namespace {

// Delivers the selected provider's options and resolves its draft settings;
// false after reporting an error. The provider's own `driver` reads the draft
// model from the command line, so it needs one; a runner may carry its draft.
bool PrepareForProvider(const ProviderOptions& provider,
                        const ext::TextProvider& selected, bool driver,
                        PromptOptions* opt) {
  try {
    opt->provider_options = provider.Select(selected.id);
    if (driver) {
      server::RequireDraftModel(opt->speculative_backend, opt->mtp_model_path,
                                opt->dflash_model_path, opt->dspark_model_path);
      // The model's own driver sizes its context and never reads --context.
      if (opt->max_context != 0)
        throw std::invalid_argument("--context is not supported for " +
                                    selected.id + " models in prompt or chat");
    }
    const auto settings = server::ResolveSpeculativeSettings(
        selected, opt->speculative_backend, {});
    opt->draft_tokens = settings.max_draft_tokens;
    opt->min_draft_tokens = settings.min_draft_tokens;
    opt->draft_policy = settings.draft_policy;
  } catch (const std::invalid_argument& exception) {
    std::cerr << "Error: " << exception.what() << "\n";
    return false;
  }
  return true;
}

// Applies the provider's recommended sampling defaults under the explicit
// command-line settings, with the thinking mode `--think` selects.
bool ResolvePromptSampling(const ext::TextProvider& provider,
                           const core::GgufReader& reader, PromptOptions* opt) {
  if (provider.sampling_defaults == nullptr) {
    return true;
  }
  opt->sampling = sampling::ResolveTextSampling(
      provider.sampling_defaults(reader), opt->thinking_mode(), opt->sampling,
      opt->sampling_supplied);
  try {
    opt->sampling.Validate();
  } catch (const std::invalid_argument& exception) {
    std::cerr << "Error: invalid model sampling defaults: " << exception.what()
              << "\n";
    return false;
  }
  return true;
}

}  // namespace

int RunPrompt(const ext::Registry& registry, TextCommandLine line,
              bool* print_usage) {
  *print_usage = false;
  std::string parse_err;
  ProviderOptions provider_options(registry, "prompt");
  const auto opt_res =
      CheckTextCommandLine(std::move(line), provider_options, &parse_err);
  if (!opt_res.has_value()) {
    *print_usage = true;
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    return 0;
  }

  auto opt = *opt_res;

  if (!opt.prompt_file.empty()) {
    std::ifstream file(opt.prompt_file);
    if (!file.is_open()) {
      std::cerr << "Error: could not open prompt file '" << opt.prompt_file
                << "'\n";
      return 1;
    }
    std::string file_content((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    if (!opt.prompt_text.empty()) {
      opt.prompt_text = file_content + "\n" + opt.prompt_text;
    } else {
      opt.prompt_text = std::move(file_content);
    }
  }

  if (opt.prompt_text.empty() && opt.model_path.empty()) {
    *print_usage = true;
    return 0;
  }

  if (opt.model_path.empty()) {
    std::cout
        << "gufo prompt: prompt received: \"" << opt.prompt_text << "\"\n"
        << "(Specify --model <PATH.gguf> to execute local model generation)\n";
    return 0;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  // A model directory belongs to the provider whose probe claims it.
  if (const ext::TextProvider* provider = nullptr;
      ext::ProbeModelDirectory(opt.model_path, &provider)) {
    if (provider == nullptr) {
      std::cerr << "Error: no text provider claims model directory '"
                << opt.model_path << "'\n";
      return 1;
    }
    if (!PrepareForProvider(provider_options, *provider, false, &opt))
      return 2;
    return RunRunnerPrompt(opt, model_load_start);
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
  const bool shared = provider && provider->create &&
                      (!provider->prompt_driver || opt.lora.Requested());
  if (!shared && opt.lora.Requested()) {
    std::cerr << "Error: selected provider has no text LoRA runner\n";
    return 1;
  }
  if (!shared && (!provider || !provider->prompt_driver)) {
    std::cerr << "Error: unsupported model architecture for prompt\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  // A checkpoint with its own MTP block drafts from itself, as under
  // `gufo serve`. Adapted requests on the runner take the same default.
  if (!shared || opt.lora.Requested())
    opt.mtp_model_path = server::DefaultMtpModelPath(
        opt.speculative_backend, *reader, opt.model_path, opt.mtp_model_path);
  if (!PrepareForProvider(provider_options, *provider, !shared, &opt)) {
    PrintModelLoadTime(model_load_start, false);
    return 2;
  }
  if ((!shared || opt.lora.Requested()) &&
      !ResolvePromptSampling(*provider, *reader, &opt)) {
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  return shared ? RunRunnerPrompt(opt, model_load_start)
                : provider->prompt_driver(opt, *reader, model_load_start);
}

int RunChat(const ext::Registry& registry, TextCommandLine line,
            bool* print_usage) {
  *print_usage = false;
  std::string parse_err;
  ProviderOptions provider_options(registry, "chat");
  const auto opt_res =
      CheckTextCommandLine(std::move(line), provider_options, &parse_err);
  if (!opt_res.has_value()) {
    *print_usage = true;
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    return 0;
  }

  auto opt = *opt_res;
  if (opt.model_path.empty()) {
    std::cout << "gufo chat: interactive conversation mode\n"
              << "(Specify --model <PATH.gguf> to load model weights)\n";
    return 0;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  // A model directory belongs to the provider whose probe claims it.
  if (const ext::TextProvider* provider = nullptr;
      ext::ProbeModelDirectory(opt.model_path, &provider)) {
    if (provider == nullptr) {
      std::cerr << "Error: no text provider claims model directory '"
                << opt.model_path << "'\n";
      return 1;
    }
    if (!PrepareForProvider(provider_options, *provider, false, &opt))
      return 2;
    return RunRunnerChat(opt, model_load_start);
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
  const bool shared = provider && provider->create &&
                      (!provider->chat_driver || opt.lora.Requested());
  if (!shared && opt.lora.Requested()) {
    std::cerr << "Error: selected provider has no text LoRA runner\n";
    return 1;
  }
  if (!shared && (!provider || !provider->chat_driver)) {
    std::cerr << "Error: unsupported model architecture for chat\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  // A checkpoint with its own MTP block drafts from itself, as under
  // `gufo serve`. Adapted requests on the runner take the same default.
  if (!shared || opt.lora.Requested())
    opt.mtp_model_path = server::DefaultMtpModelPath(
        opt.speculative_backend, *reader, opt.model_path, opt.mtp_model_path);
  if (!PrepareForProvider(provider_options, *provider, !shared, &opt)) {
    PrintModelLoadTime(model_load_start, false);
    return 2;
  }
  if ((!shared || opt.lora.Requested()) &&
      !ResolvePromptSampling(*provider, *reader, &opt)) {
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  return shared ? RunRunnerChat(opt, model_load_start)
                : provider->chat_driver(opt, *reader, model_load_start);
}

}  // namespace gufo::cli
