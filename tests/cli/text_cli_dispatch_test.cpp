#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/bench/bench.hpp"
#include "src/cli/prompt/prompt.hpp"
#include "src/cli/provider_options.hpp"
#include "src/cli/runner_cli.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/speculative_settings.hpp"
#include "tests/fixtures/gguf_builder.hpp"
#include "tests/support/cli_command_line.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

std::string dispatched;
gufo::sampling::SamplingConfig dispatched_sampling;
gufo::ext::ParsedOptions dispatched_options;
std::size_t dispatched_draft_tokens = 0;
std::size_t dispatched_min_draft_tokens = 0;
std::string dispatched_draft_policy;
std::string dispatched_backend;
std::string dispatched_mtp_model;
bool invalid_defaults = false;
// What the runner-only providers' factories last received and answered.
int runner_created = 0;
gufo::ext::TextSpeculativeConfig runner_speculative;
std::string runner_error;

// The runner of `runner-text` drafts from a separate file; `self-draft-text`
// checkpoints carry their own draft, as EXL3 Flash-Next packs do. Neither
// returns a runner: the error tells which way the factory decided.
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, bool self_draft,
    std::string* error) {
  ++runner_created;
  runner_speculative = options.speculative;
  const bool missing = options.speculative.backend !=
                           gufo::ext::TextSpeculativeBackend::kDisabled &&
                       options.speculative.draft_model_path.empty();
  *error = missing && !self_draft ? "fixture runner requires a draft model"
                                  : "fixture runner";
  runner_error = *error;
  return nullptr;
}

std::optional<gufo::sampling::TextSamplingDefaults> SamplingDefaults(
    const gufo::core::GgufReader&) {
  gufo::sampling::TextSamplingDefaults defaults;
  defaults.thinking_unspecified = {.temperature = 0.75F, .top_k = 7};
  defaults.thinking_enabled = {.temperature = 0.25F, .top_k = 5};
  defaults.thinking_disabled = {.temperature = 0.5F, .top_k = 6};
  if (invalid_defaults) {
    defaults.thinking_unspecified.temperature = -1.0F;
  }
  return defaults;
}

template<typename Options>
int Dispatch(std::string_view command, const gufo::core::GgufReader& reader,
             const Options& driver_options) {
  const auto& options = driver_options.provider_options;
  dispatched_draft_tokens = driver_options.draft_tokens;
  dispatched_min_draft_tokens = driver_options.min_draft_tokens;
  dispatched_draft_policy = driver_options.draft_policy;
  dispatched_backend = driver_options.speculative_backend;
  dispatched_mtp_model = driver_options.mtp_model_path;
  const std::string_view architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (architecture != "test-text" && architecture != "other-text" &&
      architecture != "test-unsized") {
    return 1;
  }
  dispatched = std::string(command) + ":" + std::string(architecture);
  dispatched_options = options;
  return 42;
}

// A model directory a runner-only provider claims holds a file named after it.
bool ProbeDirectory(std::string_view root, std::string_view provider) {
  std::error_code error;
  return std::filesystem::is_regular_file(
      std::filesystem::path(root) / std::string(provider), error);
}

bool ProbeArchitecture(const gufo::core::GgufReader& reader,
                       std::string_view architecture) {
  return reader.GetMetadataString("general.architecture") == architecture;
}

}  // namespace

// Stand in for the generated registry. No provider exists until the CLI calls
// this function, so each command is tested in a separate process.
void gufo::ext::RegisterBuiltExtensions(gufo::ext::Registry& registry) {
  const std::vector<std::string> all = {"prompt", "chat", "bench"};
  registry.BeginExtension({.name = "fixture", .version = "1", .source = ""});
  // Provider options of each type, one restricted to prompt and chat, and a
  // core-owned spelling (--draft-tokens) that stays with core.
  registry.AddProvider({
      .id = "test-text",
      .keys = {"gguf:test-text"},
      .options =
          {
              {"--fixture-flag", OptionType::kBoolean, all, "A switch"},
              {"--fixture-count", OptionType::kInteger, all, ""},
              {"--fixture-scale", OptionType::kNumber, {"prompt", "chat"}, ""},
              {"--fixture-file", OptionType::kPath, all, ""},
              {"--draft-tokens", OptionType::kInteger, all, "Not delivered"},
          },
  });
  registry.AddProvider({
      .id = "other-text",
      .keys = {"gguf:other-text"},
      .options =
          {
              {"--other-only", OptionType::kString, all, ""},
              {"--fixture-count", OptionType::kInteger, all, ""},
          },
  });
  // Another capability's options never reach the text commands.
  registry.AddProvider({
      .id = "test-embedding",
      .capability = gufo::ext::Capability::kEmbeddings,
      .keys = {"safetensors:test-embedding"},
      .options = {{"--fixture-embedding", OptionType::kString, all, ""}},
  });
  registry.AddTextProvider({
      .id = "test-text",
      .probe_gguf =
          +[](const core::GgufReader& reader) {
            return ProbeArchitecture(reader, "test-text");
          },
      .create =
          +[](const TextRunnerOptions& options, std::string* error) {
            return CreateRunner(options, false, error);
          },
      .bench_driver =
          +[](const TextBenchOptions& options,
              const std::shared_ptr<const core::GgufReader>& reader,
              std::chrono::steady_clock::time_point) {
            return Dispatch("bench", *reader, options);
          },
      .prompt_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            dispatched_sampling = options.sampling;
            return Dispatch("prompt", reader, options);
          },
      .chat_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            dispatched_sampling = options.sampling;
            return Dispatch("chat", reader, options);
          },
      .sampling_defaults = &SamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 2,
                                .draft_policy = "calibrated",
                                .draft_policies = {"calibrated", "fixed"}}},
  });
  registry.AddTextProvider({
      .id = "other-text",
      .probe_gguf =
          +[](const core::GgufReader& reader) {
            return ProbeArchitecture(reader, "other-text");
          },
      .bench_driver =
          +[](const TextBenchOptions& options,
              const std::shared_ptr<const core::GgufReader>& reader,
              std::chrono::steady_clock::time_point) {
            return Dispatch("bench", *reader, options);
          },
      .prompt_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            return Dispatch("prompt", reader, options);
          },
      .chat_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            return Dispatch("chat", reader, options);
          },
      .bench_concurrency = true,
  });
  // Has no drivers: the commands load its runner through the server backend.
  registry.AddTextProvider({
      .id = "runner-text",
      .probe =
          +[](std::string_view root) {
            return ProbeDirectory(root, "runner-text");
          },
      .probe_gguf =
          +[](const core::GgufReader& reader) {
            return ProbeArchitecture(reader, "runner-text");
          },
      .create =
          +[](const TextRunnerOptions& options, std::string* error) {
            return CreateRunner(options, false, error);
          },
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 5,
                                .min_draft_tokens = 3,
                                .draft_policy = "calibrated",
                                .draft_policies = {"calibrated"}}},
  });
  registry.AddTextProvider({
      .id = "self-draft-text",
      .probe =
          +[](std::string_view root) {
            return ProbeDirectory(root, "self-draft-text");
          },
      .probe_gguf =
          +[](const core::GgufReader& reader) {
            return ProbeArchitecture(reader, "self-draft-text");
          },
      .create =
          +[](const TextRunnerOptions& options, std::string* error) {
            return CreateRunner(options, true, error);
          },
  });
  // Owns a tensor layout core cannot size; the others never see such a file.
  registry.AddTextProvider({
      .id = "test-unsized",
      .probe_gguf =
          +[](const core::GgufReader& reader) {
            return ProbeArchitecture(reader, "test-unsized");
          },
      .bench_driver =
          +[](const TextBenchOptions& options,
              const std::shared_ptr<const core::GgufReader>& reader,
              std::chrono::steady_clock::time_point) {
            return Dispatch("bench", *reader, options);
          },
      .prompt_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            dispatched_sampling = options.sampling;
            return Dispatch("prompt", reader, options);
          },
      .chat_driver =
          +[](const TextPromptOptions& options, const core::GgufReader& reader,
              std::chrono::steady_clock::time_point) {
            dispatched_sampling = options.sampling;
            return Dispatch("chat", reader, options);
          },
      .sampling_defaults = &SamplingDefaults,
      .accepts_unsized_tensors = true,
  });
}

namespace {

int Run(std::string_view command, std::span<const char* const> args) {
  dispatched.clear();
  dispatched_options.clear();
  return gufo::test::RunTextCommand(command, args);
}

int Run(std::string_view command, const std::string& model,
        std::vector<const char*> flags) {
  std::vector<const char*> args = {"--model", model.c_str()};
  args.insert(args.end(), flags.begin(), flags.end());
  return Run(command, args);
}

bool Fail(std::string_view command, std::string_view what) {
  std::cerr << "FAIL: " << command << ": " << what << "\n";
  return false;
}

// Declared options reach the selected provider's driver with explicit values
// only; other providers' options, undeclared commands, type errors and
// repeated options fail before dispatch.
bool CheckProviderOptions(std::string_view command, const std::string& model,
                          const std::string& other) {
  using gufo::ext::FindOption;
  const bool bench = command == "bench";
  const std::string selected = std::string(command) + ":test-text";
  if (Run(command, model, {}) != 42 || !dispatched_options.empty()) {
    return Fail(command, "no options must deliver an empty payload");
  }
  if (Run(command, model,
          {"--fixture-flag", "--fixture-count", "0", "--fixture-file=a b",
           "--draft-tokens", "9"}) != 42 ||
      dispatched != selected || dispatched_options.size() != 3 ||
      *FindOption<bool>(dispatched_options, "--fixture-flag") != true ||
      *FindOption<std::int64_t>(dispatched_options, "--fixture-count") != 0 ||
      *FindOption<std::string>(dispatched_options, "--fixture-file") != "a b") {
    return Fail(command,
                "explicit values, zero included, must be delivered "
                "and core-owned spellings stay with core");
  }
  if (Run(command, model, {"--fixture-flag=false"}) != 42 ||
      *FindOption<bool>(dispatched_options, "--fixture-flag") != false) {
    return Fail(command, "an explicit false must be delivered");
  }
  const int scale = Run(command, model, {"--fixture-scale", "0.5"});
  if (bench ? (scale != 2 || !dispatched.empty())
            : (scale != 42 || *FindOption<double>(dispatched_options,
                                                  "--fixture-scale") != 0.5)) {
    return Fail(command, "an option applies only to its declared commands");
  }
  for (const auto& flags : std::vector<std::vector<const char*>>{
           {"--fixture-count", "x"},
           {"--fixture-count", "1", "--fixture-count", "2"},
           {"--fixture-flag=yes"},
           {"--other-only", "x"},
           {"--fixture-embedding", "x"},
           {"--not-declared"}}) {
    if (Run(command, model, flags) != 2 || !dispatched.empty()) {
      return Fail(command, std::string("must reject ") + flags.front());
    }
  }
  if (bench &&
      (Run(command, model, {"--lora", "a.gguf", "--other-only", "x"}) != 2 ||
       !dispatched.empty()))
    return Fail(command, "shared bench must reject another provider's option");
  // Without adapter files the flag registers nothing: the provider's own
  // driver runs, with its options.
  if (Run(command, model, {"--lora-init-without-apply", "--fixture-flag"}) !=
          42 ||
      *FindOption<bool>(dispatched_options, "--fixture-flag") != true)
    return Fail(command, "the adapter flag alone must keep the driver");
  // The other provider receives only its own options.
  if (Run(command, other, {"--other-only", "x", "--draft-tokens", "9"}) != 42 ||
      dispatched_options.size() != 1 ||
      *FindOption<std::string>(dispatched_options, "--other-only") != "x") {
    return Fail(command, "the other provider must receive only its options");
  }
  return true;
}

// Draft settings: the provider's default for the backend, else the host's 7,
// 1 and no policy. The deprecated draft flags are ignored.
bool CheckSpeculativeDefaults(std::string_view command,
                              const std::string& model,
                              const std::string& other) {
  // Drivers use an empty backend for autoregression, even when a draft
  // path would otherwise select a backend.
  if (Run(command, model, {"--speculative", "off"}) != 42 ||
      !dispatched_backend.empty() ||
      Run(command, model,
          {"--speculative", "none", "--dflash-model", "ignored"}) != 42 ||
      !dispatched_backend.empty())
    return Fail(command, "explicit off and none must disable driver drafting");
  if (command != "bench" &&
      (Run(command, model, {"--cpu", "--speculative", "off"}) != 42 ||
       !dispatched_backend.empty() ||
       Run(command, model, {"--cpu", "--dflash-model", "draft"}) != 2))
    return Fail(command, "CPU must accept off and reject implied drafting");

  struct Case {
    const std::string* model;
    std::vector<const char*> flags;
    std::size_t max;
    std::size_t min;
    std::string_view policy;
    const char* what;
  };
  const std::vector<Case> cases = {
      {&model,
       {"--speculative", "mtp", "--mtp-model", "x"},
       15,
       2,
       "calibrated",
       "the defaults"},
      {&model,
       {"--speculative", "mtp", "--mtp-model", "x", "--draft-tokens", "9"},
       15,
       2,
       "calibrated",
       "an ignored limit"},
      {&model,
       {"--speculative", "mtp", "--mtp-model", "x", "--min-draft-tokens", "1",
        "--draft-policy", "fixed"},
       15,
       2,
       "calibrated",
       "an ignored minimum and policy"},
      {&model, {}, 7, 1, "", "no backend"},
      {&model,
       {"--speculative", "dspark", "--dspark-model", "x"},
       7,
       1,
       "",
       "a backend the provider does not declare"},
      {&other,
       {"--speculative", "mtp", "--mtp-model", "x"},
       7,
       1,
       "",
       "a provider declaring none"},
      {&other,
       {"--speculative", "dflash2", "--dflash-model", "x", "--draft-policy",
        "fixed"},
       7,
       1,
       "",
       "an ignored DFlash2 policy"},
  };
  for (const auto& entry : cases) {
    if (Run(command, *entry.model, entry.flags) != 42 ||
        dispatched_draft_tokens != entry.max ||
        dispatched_min_draft_tokens != entry.min ||
        dispatched_draft_policy != entry.policy) {
      return Fail(command,
                  std::string("wrong draft settings for ") + entry.what);
    }
  }
  const std::vector<std::pair<const std::string*, std::vector<const char*>>>
      ignored = {
          {&model, {"--draft-policy", "fixed"}},
          {&model,
           {"--speculative", "mtp", "--mtp-model", "x", "--draft-policy",
            "unknown"}},
          {&model,
           {"--speculative", "mtp", "--mtp-model", "x", "--draft-tokens", "2",
            "--min-draft-tokens", "3"}},
          {&other,
           {"--speculative", "mtp", "--mtp-model", "x", "--draft-policy",
            "fixed"}},
          {&model,
           {"--speculative", "mtp", "--mtp-model", "x", "--min-draft-tokens",
            "16"}},
          {&model,
           {"--speculative", "mtp", "--mtp-model", "x", "--draft-tokens", "1"}},
      };
  for (const auto& [selected, flags] : ignored) {
    if (Run(command, *selected, flags) != 42) {
      return Fail(command, "must ignore deprecated draft flags");
    }
  }
  return true;
}

bool CheckHelp(std::string_view command) {
  std::ostringstream captured;
  auto* const previous = std::cout.rdbuf(captured.rdbuf());
  const std::array<const char*, 1> args = {"--help"};
  Run(command, args);
  std::cout.rdbuf(previous);
  const auto help = captured.str();
  const bool listed =
      help.find("Provider options:") != std::string::npos &&
      help.find("--fixture-flag") != std::string::npos &&
      help.find("A switch (test-text)") != std::string::npos &&
      help.find("--fixture-count <N>") != std::string::npos &&
      help.find("(test-text, other-text)") != std::string::npos &&
      help.find("Not delivered") == std::string::npos &&
      help.find("--fixture-embedding") == std::string::npos;
  const bool scale = help.find("--fixture-scale") != std::string::npos;
  return listed && scale == (command != "bench")
             ? true
             : Fail(command, "help must list the declared provider options");
}

// The real command must select the provider's defaults for its thinking mode
// and keep explicit values, as #935 once dropped this step.
bool CheckSamplingDefaults(std::string_view command, const char* model) {
  struct Case {
    std::vector<const char*> flags;
    float temperature;
    int top_k;
  };
  const Case cases[] = {
      {{}, 0.75F, 7},
      {{"--think", "auto"}, 0.75F, 7},
      {{"--think", "on"}, 0.25F, 5},
      {{"--think", "off"}, 0.5F, 6},
      {{"--reasoning-effort", "high"}, 0.25F, 5},
      {{"--think", "off", "--temperature", "0"}, 0.0F, 6},
      {{"--think", "on", "--top-k", "0"}, 0.25F, 0},
  };
  for (const auto& entry : cases) {
    std::vector<const char*> args = {"--model", model};
    args.insert(args.end(), entry.flags.begin(), entry.flags.end());
    if (Run(command, args) != 42 ||
        dispatched_sampling.temperature != entry.temperature ||
        dispatched_sampling.top_k != entry.top_k) {
      return false;
    }
  }
  invalid_defaults = true;
  const std::array<const char*, 2> args = {"--model", model};
  const int status = Run(command, args);
  const bool rejected = status == 1 && dispatched.empty();
  // The omitted temperature must pick the invalid model preset; an explicit
  // zero overrides it and reaches the shared runner in both build presets.
  bool shared_ok = true;
  for (bool override : {false, true}) {
    std::vector<const char*> shared_args{"--model", model, "--lora", "a.gguf"};
    if (override)
      shared_args.insert(shared_args.end(), {"--temperature", "0"});
    std::ostringstream errors;
    auto* previous = std::cerr.rdbuf(errors.rdbuf());
    const auto shared_status = Run(command, shared_args);
    std::cerr.rdbuf(previous);
    const bool invalid = errors.str().find("invalid model sampling defaults") !=
                         std::string::npos;
    shared_ok &=
        shared_status == 1 && dispatched.empty() && invalid == !override;
  }
  invalid_defaults = false;
  return rejected && shared_ok;
}

// The runner options `flags` give a provider without a driver, as the command
// parses them and prepares its runner; false when either rejects them.
bool PrepareRunner(std::string_view command, std::string_view provider_id,
                   std::vector<const char*> flags,
                   gufo::ext::TextRunnerOptions* options) {
  const auto* provider = gufo::ext::FindTextProvider(provider_id);
  std::string error;
  if (command == "bench") {
    const auto parsed = gufo::test::ParseBenchOptions(flags, &error);
    return parsed &&
           gufo::cli::PrepareRunnerOptions(*parsed, *provider, options, &error);
  }
  const auto parsed = gufo::test::ParsePromptOptions(flags, &error);
  return parsed &&
         gufo::cli::PrepareRunnerOptions(*parsed, *provider, options, &error);
}

// A provider without a driver loads its runner with the speculative
// configuration `gufo serve` would give it: the backend, the draft model of
// that backend's option and the provider's draft settings. The factory then
// accepts or rejects the backend, so speculation is never dropped silently.
// The preparation is checked in every build; the load needs the GPU engine.
bool CheckRunnerSpeculative(std::string_view command,
                            const std::string& model) {
  runner_error.clear();
  using Backend = gufo::ext::TextSpeculativeBackend;
  struct Case {
    std::vector<const char*> flags;
    Backend backend;
    std::string_view draft_model;
    std::uint32_t max;
    std::uint32_t min;
    std::string_view policy;
    bool off = false;
  };
  const std::vector<Case> cases = {
      {{"--speculative", "mtp", "--mtp-model", "mtp.gguf", "--dflash-model",
        "dflash.gguf"},
       Backend::kMtp,
       "mtp.gguf",
       5,
       3,
       "calibrated"},
      {{"--speculative", "dflash2", "--dflash-model", "dflash.gguf"},
       Backend::kDFlash,
       "dflash.gguf",
       7,
       1,
       ""},
      {{"--dspark-model", "dspark.gguf"},
       Backend::kDSpark,
       "dspark.gguf",
       7,
       1,
       ""},
      {{"--dflash-model", "dflash.gguf"},
       Backend::kDFlash,
       "dflash.gguf",
       7,
       1,
       ""},
      {{"--mtp-model", "mtp.gguf"},
       Backend::kMtp,
       "mtp.gguf",
       5,
       3,
       "calibrated"},
      {{}, Backend::kDisabled, "", 7, 1, ""},
      {{"--speculative", "off"}, Backend::kDisabled, "", 7, 1, "", true},
      {{"--speculative", "none", "--dflash-model", "ignored.gguf"},
       Backend::kDisabled,
       "",
       7,
       1,
       "",
       true},
  };
  const auto matches = [](const gufo::ext::TextSpeculativeConfig& received,
                          const Case& entry) {
    return received.backend == entry.backend && received.off == entry.off &&
           received.draft_model_path == entry.draft_model &&
           received.max_draft_tokens == entry.max &&
           received.min_draft_tokens == entry.min &&
           received.draft_policy == entry.policy;
  };
  for (const auto& entry : cases) {
    gufo::ext::TextRunnerOptions prepared;
    if (!PrepareRunner(command, "runner-text", entry.flags, &prepared) ||
        !matches(prepared.speculative, entry)) {
      return Fail(command,
                  "the runner options must carry the speculative "
                  "settings");
    }
    runner_created = 0;
    runner_speculative = {};
    const int status = Run(command, model, entry.flags);
#if defined(ENGINE_ENABLE_HIP)
    const bool loaded = status == 1 && runner_created == 1 &&
                        matches(runner_speculative, entry);
#else
    // Without the GPU engine no runner loads.
    const bool loaded = status == 1 && runner_created == 0;
#endif
    if (!loaded) {
      return Fail(command, "the runner must receive the speculative settings");
    }
  }
  return true;
}

// Without its draft model a backend still reaches a runner, from a GGUF or a
// model directory, which decides as under `gufo serve`: a checkpoint may carry
// its own draft. A provider's own drivers read the draft model from the
// command line, so the command rejects a missing one before dispatching.
struct RunnerModel {
  std::string path;
  bool self_draft;
};

bool CheckMissingDraftModel(std::string_view command,
                            const std::string& driver_model,
                            const std::vector<RunnerModel>& runner_models) {
  using Backend = gufo::ext::TextSpeculativeBackend;
  const struct {
    const char* backend;
    Backend expected;
  } backends[] = {{"mtp", Backend::kMtp},
                  {"dflash2", Backend::kDFlash},
                  {"dspark", Backend::kDSpark}};
  for (const auto& [backend, expected] : backends) {
    const std::vector<const char*> flags = {"--speculative", backend};
    for (const auto* provider : {"runner-text", "self-draft-text"}) {
      gufo::ext::TextRunnerOptions prepared;
      if (!PrepareRunner(command, provider, flags, &prepared) ||
          prepared.speculative.backend != expected ||
          !prepared.speculative.draft_model_path.empty()) {
        return Fail(command,
                    "a runner must receive a backend without its "
                    "draft model");
      }
    }
    for (const auto& [model, self_draft] : runner_models) {
      runner_created = 0;
      runner_speculative = {};
      runner_error.clear();
      const int status = Run(command, model, flags);
#if defined(ENGINE_ENABLE_HIP)
      const bool decided =
          status == 1 && runner_created == 1 &&
          runner_speculative.backend == expected &&
          runner_error == (self_draft ? "fixture runner"
                                      : "fixture runner requires a draft "
                                        "model");
#else
      // Without the GPU engine no runner loads.
      (void)self_draft;
      const bool decided = status == 1 && runner_created == 0;
#endif
      if (!decided) {
        return Fail(command, "the runner must decide on a missing draft model");
      }
    }
    if (Run(command, driver_model, flags) != 2 || !dispatched.empty()) {
      return Fail(command, "a driver must not run without its draft model");
    }
  }
  return true;
}

// Each backend drafts from its own option's model, which may be empty; unknown
// backends are refused. RequireDraftModel refuses an empty draft model.
bool CheckSpeculativeConfig() {
  using Backend = gufo::ext::TextSpeculativeBackend;
  const auto is = [](std::string_view backend, const std::string& draft,
                     Backend expected, std::string_view draft_model) {
    const auto config =
        gufo::server::SpeculativeConfigFor(backend, draft, draft, draft);
    return config.backend == expected && config.draft_model_path == draft_model;
  };
  const auto rejects = [](std::string_view backend, std::string_view message) {
    try {
      gufo::server::RequireDraftModel(backend, {}, {}, {});
    } catch (const std::invalid_argument& exception) {
      return std::string_view(exception.what()) == message;
    }
    return false;
  };
  const bool mapped =
      is("", "d", Backend::kDisabled, "") &&
      is("off", "d", Backend::kDisabled, "") &&
      gufo::server::SpeculativeConfigFor("mtp", "m", "f", "s")
              .draft_model_path == "m" &&
      gufo::server::SpeculativeConfigFor("dflash2", "m", "f", "s")
              .draft_model_path == "f" &&
      gufo::server::SpeculativeConfigFor("dspark", "m", "f", "s")
              .draft_model_path == "s" &&
      is("mtp", "d", Backend::kMtp, "d") &&
      is("dflash2", "d", Backend::kDFlash, "d") &&
      is("dspark", "d", Backend::kDSpark, "d") &&
      is("mtp", "", Backend::kMtp, "") &&
      // Only an explicit off turns off a model's own drafter.
      gufo::server::SpeculativeConfigFor("off", "", "", "").off &&
      !gufo::server::SpeculativeConfigFor("", "", "", "").off &&
      !gufo::server::SpeculativeConfigFor("mtp", "m", "", "").off;
  bool required = true;
  try {
    gufo::server::RequireDraftModel("", {}, {}, {});
    gufo::server::RequireDraftModel("off", {}, {}, {});
    gufo::server::RequireDraftModel("mtp", "m", {}, {});
  } catch (const std::invalid_argument&) {
    required = false;
  }
  const bool rejected =
      required &&
      rejects("mtp",
              "MTP requires --mtp-model PATH: this GGUF carries no MTP block "
              "of its own. Pass the model's separate MTP draft GGUF.") &&
      rejects("dflash2", "DFlash2 requires --dflash-model") &&
      rejects("dspark", "DSpark requires --dspark-model") &&
      rejects("eagle", "speculative backend 'eagle' is not supported");
  return mapped && rejected
             ? true
             : Fail("speculative", "wrong configuration for a backend");
}

}  // namespace

// A driver given `--speculative mtp` without `--mtp-model` drafts from the
// checkpoint itself when its GGUF carries its own MTP block, as `gufo serve`
// does; an explicit `--mtp-model` still wins, and a GGUF that declares the
// block without its tensors still needs one.
bool CheckBuiltInMtpHead(std::string_view command) {
  const auto path =
      std::filesystem::temp_directory_path() /
      ("gufo-text-dispatch-" + std::to_string(gufo::platform::ProcessId()) +
       "-mtp-head.gguf");
  const auto write = [&](bool head) {
    gufo::test_fixture::GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "test-text");
    builder.AddMetadataUint32("test-text.block_count", 2);
    builder.AddMetadataUint32("test-text.nextn_predict_layers", 1);
    if (head) {
      builder.AddTensor("blk.1.nextn.eh_proj.weight", {32, 16},
                        gufo::core::GgmlType::kF32, 0);
    }
    const auto bytes = builder.Build(4096);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return static_cast<bool>(file);
  };
  const auto model = path.string();
  dispatched_mtp_model.clear();
  bool ok = write(true) &&
            Run(command, model, {"--speculative", "mtp"}) == 42 &&
            dispatched_mtp_model == model;
  if (!ok)
    Fail(command, "a GGUF with its MTP block must draft from itself");
  dispatched_mtp_model.clear();
  const bool explicit_ok =
      ok &&
      Run(command, model, {"--speculative", "mtp", "--mtp-model", "draft"}) ==
          42 &&
      dispatched_mtp_model == "draft";
  if (ok && !explicit_ok)
    Fail(command, "an explicit --mtp-model must win over the built-in block");
  dispatched_mtp_model.clear();
  const bool off_ok = explicit_ok && Run(command, model, {}) == 42 &&
                      dispatched_mtp_model.empty();
  if (explicit_ok && !off_ok)
    Fail(command, "no speculation must leave --mtp-model empty");
  const bool missing_ok = off_ok && write(false) &&
                          Run(command, model, {"--speculative", "mtp"}) == 2 &&
                          dispatched.empty();
  if (off_ok && !missing_ok)
    Fail(command, "a GGUF without the MTP tensors still needs --mtp-model");
  std::filesystem::remove(path);
  return missing_ok;
}

// `gufo serve` takes the same default from a model path: a GGUF with the MTP
// block drafts from itself, an explicit --mtp-model wins, and a GGUF without
// the block, a directory or a missing file keep the given path.
bool CheckServeMtpDefault() {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("gufo-text-dispatch-" + std::to_string(gufo::platform::ProcessId()) +
       "-serve-mtp");
  std::filesystem::create_directories(root);
  const auto write = [](const std::filesystem::path& path, bool head) {
    gufo::test_fixture::GgufBuilder builder;
    builder.AddMetadataString("general.architecture", "test-text");
    builder.AddMetadataUint32("test-text.block_count", 2);
    builder.AddMetadataUint32("test-text.nextn_predict_layers", 1);
    if (head) {
      builder.AddTensor("blk.1.nextn.eh_proj.weight", {32, 16},
                        gufo::core::GgmlType::kF32, 0);
    }
    const auto bytes = builder.Build(4096);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return static_cast<bool>(file);
  };
  const auto with_head = (root / "head.gguf").string();
  const auto without_head = (root / "plain.gguf").string();
  using gufo::server::DefaultMtpModelPathForFile;
  const bool ok =
      write(with_head, true) && write(without_head, false) &&
      DefaultMtpModelPathForFile("mtp", with_head, "") == with_head &&
      DefaultMtpModelPathForFile("mtp", with_head, "draft") == "draft" &&
      DefaultMtpModelPathForFile("", with_head, "").empty() &&
      DefaultMtpModelPathForFile("dflash2", with_head, "").empty() &&
      DefaultMtpModelPathForFile("mtp", without_head, "").empty() &&
      DefaultMtpModelPathForFile("mtp", root.string(), "").empty() &&
      DefaultMtpModelPathForFile("mtp", (root / "missing.gguf").string(), "")
          .empty();
  std::filesystem::remove_all(root);
  if (!ok)
    std::cerr << "FAIL: serve must default --mtp-model to a GGUF's built-in "
                 "MTP block only\n";
  return ok;
}

// Only a provider that accepts unsized tensors receives such a file, through
// the usual reader, probe and sampling defaults; for the others the command
// fails as before, without dispatching.
bool CheckUnsizedTensors(std::string_view command) {
  const auto path =
      std::filesystem::temp_directory_path() /
      ("gufo-text-dispatch-" + std::to_string(gufo::platform::ProcessId()) +
       "-unsized.gguf");
  const auto write = [&](std::string_view architecture) {
    gufo::test_fixture::GgufBuilder builder;
    builder.AddMetadataString("general.architecture",
                              std::string(architecture));
    // Q4_K rows are whole 256-element blocks; core cannot size 100 columns.
    builder.AddTensor("custom.weight", {100, 2}, gufo::core::GgmlType::kQ4_K,
                      0);
    const auto bytes = builder.Build(256);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return static_cast<bool>(file);
  };
  const auto model = path.string();
  const std::array<const char*, 2> args = {"--model", model.c_str()};
  bool ok = write("test-text") && Run(command, args) == 1 && dispatched.empty();
  dispatched_sampling = {};
  ok = ok && write("test-unsized") && Run(command, args) == 42 &&
       dispatched == std::string(command) + ":test-unsized" &&
       (command == "bench" || dispatched_sampling.temperature == 0.75F);
  std::filesystem::remove(path);
  return ok ? true
            : Fail(command,
                   "unsized tensors must reach only a provider accepting "
                   "them");
}

namespace {

// A server backend that, like the scheduler, hands Wait the answer's pieces
// only for a streamed request; every request's history is kept.
class ChatBackend final : public gufo::server::TextGenerationBackend {
public:
  std::vector<gufo::server::ChatRequest> requests;
  std::vector<std::string> raw_prompts;
  std::vector<std::size_t> raw_limits;
  // Prompts captured for reuse, unless the backend keeps none.
  std::vector<std::string> captured;
  bool captures = true;
  std::size_t max_tokens = 0;
  gufo::sampling::SamplingConfig sampling;

  std::string model_id() const override { return "chat-fixture"; }
  bool ready() const override { return true; }
  mutable std::size_t token_counts = 0;
  std::size_t count_tokens(std::string_view text) const override {
    ++token_counts;
    return text.size();
  }
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t limit,
      const gufo::sampling::SamplingConfig& config,
      const CancellationCheck& cancelled, bool stream, bool /*ignore_eos*/,
      std::string_view client, const std::vector<std::string>& stops,
      bool progress, bool cache_prompt, bool cache_persist, bool cache_capture,
      std::span<const gufo::ext::TextLoraScale> lora) override {
    // The fixture's raw completion has no end-of-sequence token.
    return TextGenerationBackend::start_complete(
        prompt, limit, config, cancelled, stream, false, client, stops,
        progress, cache_prompt, cache_persist, cache_capture, lora);
  }
  Result complete(std::string_view prompt, std::size_t limit,
                  const gufo::sampling::SamplingConfig& config,
                  const CancellationCheck&, const TokenCallback& on_token,
                  std::string_view, const std::vector<std::string>&,
                  bool cache_prompt, bool, bool cache_capture) override {
    raw_prompts.emplace_back(prompt);
    raw_limits.push_back(limit);
    max_tokens = limit;
    sampling = config;
    Result result;
    result.text = "raw answer";
    result.prompt_tokens = prompt.size();
    if (cache_prompt) {
      for (const auto& prefix : captured)
        if (prompt.starts_with(prefix))
          result.cached_prompt_tokens =
              std::max(result.cached_prompt_tokens, prefix.size());
    }
    if (cache_capture && captures)
      captured.emplace_back(prompt);
    // 2,000 tokens/s of prefill, 50 tokens/s of decode.
    result.prefill_ms =
        0.5 * static_cast<double>(prompt.size() - result.cached_prompt_tokens);
    result.completion_tokens = limit;
    result.decode_ms = 20.0 * static_cast<double>(limit - 1);
    if (on_token)
      on_token(gufo::server::TokenPiece(result.text));
    return result;
  }
  Result chat(const gufo::server::ChatRequest& request, std::size_t limit,
              const gufo::sampling::SamplingConfig& config,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    requests.push_back(request);
    max_tokens = limit;
    sampling = config;
    return Pending(requests.size(), true).Wait(on_token, {}, {});
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const gufo::server::ChatRequest& request, std::size_t,
      const gufo::sampling::SamplingConfig&, const CancellationCheck&,
      bool stream_output) override {
    requests.push_back(request);
    return std::make_shared<Pending>(requests.size(), stream_output);
  }

private:
  class Pending final : public GenerationRequest {
  public:
    Pending(std::size_t turn, bool stream) : turn_(turn), stream_(stream) {}
    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      const std::vector<std::string> pieces = {
          "<think>why ", std::to_string(turn_), "</think>", "Answer ",
          std::to_string(turn_)};
      Result result;
      for (const auto& piece : pieces) {
        result.text += piece;
        if (stream_ && on_token)
          on_token(gufo::server::TokenPiece(piece));
      }
      result.completion_tokens = pieces.size();
      return result;
    }
    void Cancel() noexcept override {}

  private:
    std::size_t turn_;
    bool stream_;
  };
};

class ImageFiles {
public:
  ImageFiles() {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      const auto path = directory.path() / (std::to_string(i) + ".png");
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(bytes[i].data()),
                 static_cast<std::streamsize>(bytes[i].size()));
      paths.push_back(path.string());
    }
  }

  bool Matches(const gufo::ext::ChatMessage& message) const {
    if (message.images.size() != bytes.size())
      return false;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      const auto& image = message.images[i];
      if (image.offset != 0 || !image.bytes || *image.bytes != bytes[i] ||
          image.detail != gufo::ext::ChatMessage::ImageDetail::kAuto)
        return false;
    }
    return true;
  }

  TemporaryDirectory directory{"gufo-cli-images"};
  const std::array<std::vector<std::uint8_t>, 2> bytes{
      {{'a', 0, 'b'}, {0xff, 'c'}}};
  std::vector<std::string> paths;
};

}  // namespace

// The runner-only prompt boundary carries ordered images and request options,
// while raw text still uses complete(). File failures must not reach a backend.
bool CheckPromptSession() {
  ChatBackend backend;
  ImageFiles images;
  gufo::ext::TextPromptOptions options;
  options.prompt_text = "Compare";
  options.system_prompt = "Be brief.";
  options.image_paths = images.paths;
  options.add_vision_id = true;
  options.reasoning_mode = "off";
  options.max_tokens = 23;
  options.sampling.temperature = 0.25F;
  options.sampling.seed = 7;
  std::ostringstream out;
  const auto result = gufo::cli::RunPromptSession(backend, options, out);
  const bool images_ok =
      backend.requests.size() == 1 && backend.raw_prompts.empty() &&
      backend.requests[0].messages.size() == 2 &&
      backend.requests[0].messages[0].role == gufo::ext::ChatRole::kSystem &&
      backend.requests[0].messages[0].content == "Be brief." &&
      backend.requests[0].messages[0].images.empty() &&
      backend.requests[0].messages[1].role == gufo::ext::ChatRole::kUser &&
      backend.requests[0].messages[1].content == "Compare" &&
      images.Matches(backend.requests[0].messages[1]) &&
      backend.requests[0].add_vision_id &&
      backend.requests[0].reasoning.enabled == false &&
      backend.max_tokens == 23 && backend.sampling.temperature == 0.25F &&
      backend.sampling.seed == 7 && out.str() == result.text &&
      result.text == "<think>why 1</think>Answer 1";
  if (!images_ok)
    return Fail("prompt", "images and prompt options must reach chat()");

  options.image_paths = {(images.directory.path() / "missing.png").string()};
  try {
    gufo::cli::RunPromptSession(backend, options, out);
    return Fail("prompt", "a missing image must fail before dispatch");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find(options.image_paths[0]) ==
        std::string::npos)
      return Fail("prompt", "an image read error must identify its path");
  }
  options.use_chat_template = false;
  try {
    gufo::cli::RunPromptSession(backend, options, out);
    return Fail("prompt", "raw images must fail before dispatch");
  } catch (const std::invalid_argument& error) {
    if (std::string(error.what()) != "--raw cannot be used with --image")
      return Fail("prompt", "raw images must have an explicit error");
  }
  if (backend.requests.size() != 1 || !backend.raw_prompts.empty())
    return Fail("prompt", "invalid image requests must not reach a backend");

  options.image_paths.clear();
  options.add_vision_id = false;
  out.str("");
  gufo::cli::RunPromptSession(backend, options, out);
  if (backend.raw_prompts != std::vector<std::string>{"Compare"} ||
      backend.requests.size() != 1 || out.str() != "raw answer")
    return Fail("prompt", "raw text must keep the complete() path");
  options.use_chat_template = true;
  options.system_prompt.clear();
  options.reasoning_mode = "auto";
  options.reasoning_effort = "low";
  options.preserve_thinking = "off";
  gufo::cli::RunPromptSession(backend, options, out);
  const auto& reasoning = backend.requests.back().reasoning;
  if (reasoning.enabled != true ||
      reasoning.effort != gufo::ReasoningEffort::kLow ||
      reasoning.preserve_thinking != false)
    return Fail("prompt",
                "runner must receive reasoning effort and preservation");
  options.reasoning_effort = "auto";
  options.preserve_thinking = "auto";
  gufo::cli::RunPromptSession(backend, options, out);
  const auto& text_request = backend.requests.back();
  return text_request.messages.size() == 1 &&
                 text_request.messages[0].content == "Compare" &&
                 text_request.messages[0].images.empty() &&
                 !text_request.add_vision_id &&
                 !text_request.reasoning.enabled &&
                 !text_request.reasoning.effort &&
                 !text_request.reasoning.preserve_thinking
             ? true
             : Fail("prompt", "text-only chat defaults must be retained");
}

// `gufo chat` on a runner-only provider prints each streamed answer and keeps
// the conversation, reasoning apart, for the next turn.
bool CheckChatSession() {
  ChatBackend backend;
  gufo::ext::TextPromptOptions options;
  options.system_prompt = "Be brief.";
  options.reasoning_effort = "xhigh";
  options.preserve_thinking = "on";
  ImageFiles images;
  options.image_paths = images.paths;
  options.add_vision_id = true;
  std::istringstream in("\nfirst\n\nsecond\n/exit\nnever\n");
  std::ostringstream out;
  std::size_t answers = 0;
  const int status = gufo::cli::RunChatSession(
      backend, options, in, out,
      [&](const gufo::server::TextGenerationBackend::Result&) {
        ++answers;
        if (answers == 1) {
          for (const auto& path : images.paths)
            std::filesystem::remove(path);
        }
      });
  using Role = gufo::ext::ChatRole;
  const auto& requests = backend.requests;
  for (const auto& request : requests) {
    if (request.reasoning.enabled != true ||
        request.reasoning.effort != gufo::ReasoningEffort::kXHigh ||
        request.reasoning.preserve_thinking != true)
      return Fail("chat", "every turn must receive the reasoning options");
  }
  const auto is = [](const gufo::ext::ChatMessage& message, Role role,
                     std::string_view content, std::string_view thought = {}) {
    return message.role == role && message.content == content &&
           message.thought == thought;
  };
  const bool ok =
      status == 0 && answers == 2 &&
      out.str() ==
          "\n> \n> <think>why 1</think>Answer 1\n\n> \n> <think>why "
          "2</think>Answer 2\n\n> " &&
      requests.size() == 2 && requests[0].messages.size() == 2 &&
      is(requests[0].messages[0], Role::kSystem, "Be brief.") &&
      is(requests[0].messages[1], Role::kUser, "first") &&
      requests[0].add_vision_id && images.Matches(requests[0].messages[1]) &&
      requests[1].messages.size() == 4 && requests[1].add_vision_id &&
      images.Matches(requests[1].messages[1]) &&
      is(requests[1].messages[2], Role::kAssistant, "Answer 1", "why 1") &&
      is(requests[1].messages[3], Role::kUser, "second") &&
      requests[1].messages[3].images.empty() &&
      requests[0].messages[1].images[0].bytes ==
          requests[1].messages[1].images[0].bytes;
  if (!ok)
    std::cerr << "chat output: " << out.str() << "\n";
  return ok ? true
            : Fail("chat", "streamed history must retain first-turn images");
}

bool CheckChatImageErrors() {
  ChatBackend backend;
  ImageFiles images;
  gufo::ext::TextPromptOptions options;
  options.image_paths = {(images.directory.path() / "missing.png").string()};
  std::istringstream in("first\n");
  std::ostringstream out;
  try {
    gufo::cli::RunChatSession(backend, options, in, out);
    return Fail("chat", "a missing first-turn image must fail before dispatch");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find(options.image_paths[0]) ==
        std::string::npos)
      return Fail("chat", "an image read error must identify its path");
  }
  std::istringstream exit("/exit\n");
  return gufo::cli::RunChatSession(backend, options, exit, out) == 0 &&
                 backend.requests.empty()
             ? true
             : Fail("chat",
                    "exiting before the first turn must not read images");
}

// `--concurrency` above 1 reaches only a driver whose provider declares
// `bench_concurrency`; other drivers and the shared runner refuse it before
// loading weights, and a list of ones runs as before.
bool CheckBenchConcurrency(const std::string& model, const std::string& other,
                           const std::vector<std::string>& runners) {
  if (Run("bench", model, {"--concurrency", "1,1"}) != 42 ||
      dispatched != "bench:test-text")
    return Fail("bench", "--concurrency 1 must reach any driver");
  if (Run("bench", model, {"--concurrency", "1,2"}) != 2 || !dispatched.empty())
    return Fail("bench", "a driver without bench_concurrency must refuse C>1");
  if (Run("bench", other, {"--concurrency", "1,4"}) != 42 ||
      dispatched != "bench:other-text")
    return Fail("bench", "bench_concurrency must deliver C>1 to the driver");
  for (const auto& runner : runners) {
    runner_created = 0;
    if (Run("bench", runner, {"--concurrency", "2"}) != 2 ||
        runner_created != 0)
      return Fail("bench", "the shared runner must refuse C>1 before loading");
    if (Run("bench", runner, {"--concurrency", "1"}) == 2)
      return Fail("bench", "the shared runner must accept --concurrency 1");
  }
  return true;
}

bool CheckBenchSession() {
  const struct {
    std::vector<std::size_t> prompts, generations, lengths, limits;
  } cases[] = {
      // An untimed and a timed pass each; generation continues 16 tokens.
      {{4, 8}, {}, {4, 4, 8, 8}, {1, 1, 1, 1}},
      {{}, {5, 9}, {16, 16, 16, 16}, {5, 5, 9, 9}},
      {{4, 8}, {5, 9}, {4, 4, 8, 8, 16, 16, 16, 16}, {1, 1, 1, 1, 5, 5, 9, 9}},
  };
  for (const auto& [prompts, generations, expected_lengths, expected_limits] :
       cases) {
    ChatBackend backend;
    std::ostringstream out;
    gufo::ext::Registry registry;
    gufo::cli::ProviderOptions provider(registry, "bench");
    gufo::cli::BenchCommandLine line;
    line.n_prompt_given = !prompts.empty();
    line.n_gen_given = !generations.empty();
    if (line.n_prompt_given)
      line.options.n_prompts = prompts;
    if (line.n_gen_given)
      line.options.n_gens = generations;
    const auto opt =
        gufo::cli::CheckBenchCommandLine(std::move(line), provider);
    if (!opt)
      return Fail("bench", "one-sided workloads must pass CLI validation");
    gufo::cli::RunBenchSession(backend, *opt, out);
    std::vector<std::size_t> lengths;
    for (const auto& prompt : backend.raw_prompts)
      lengths.push_back(prompt.size());
    if (lengths != expected_lengths || backend.raw_limits != expected_limits)
      return Fail("bench", "runner must execute each requested workload");
    const auto rows = out.str();
    if ((rows.find(" pp4 |") != std::string::npos) != !prompts.empty() ||
        (rows.find(" tg5 |") != std::string::npos) != !generations.empty())
      return Fail("bench", "runner must print only requested timing rows");
  }

  // The byte-count backend makes the reference prefix unambiguous. Bound
  // tokenizer calls instead of measuring wall time on the test machine.
  ChatBackend backend;
  gufo::ext::TextBenchOptions options;
  options.n_prompts = {32768};
  options.n_gens = {1};
  options.repetitions = 1;
  std::ostringstream out;
  gufo::cli::RunBenchSession(backend, options, out);
  std::string expected;
  while (expected.size() < 32768)
    expected += " the quick brown fox jumps over the lazy dog";
  expected.resize(32768);
  if (backend.raw_prompts.size() != 4 || backend.raw_prompts[0] != expected ||
      backend.token_counts > 80)
    return Fail(
        "bench",
        "long prompts need the same prefix with bounded tokenizer calls");
  return true;
}

// Each depth is a context the measured passes continue: only their own prompt
// is prefilled and timed. The rows line up under the header.
bool CheckBenchDepths() {
  gufo::ext::TextBenchOptions options;
  options.n_prompts = {4};
  options.n_gens = {5};
  options.n_depths = {0, 1000};
  options.repetitions = 2;
  ChatBackend backend;
  std::ostringstream out;
  gufo::cli::RunBenchSession(backend, options, out);
  std::vector<std::size_t> lengths;
  for (const auto& prompt : backend.raw_prompts)
    lengths.push_back(prompt.size());
  if (lengths != std::vector<std::size_t>{4, 4, 4, 16, 16, 16, 1000, 1004, 1000,
                                          1004, 1000, 1004, 1000, 1000, 1000,
                                          1000, 1000, 1000})
    return Fail("bench", "every depth must run each workload after a context");
  const std::string_view table =
      "| model        |               test |                   t/s |\n"
      "| ------------ | ------------------ | --------------------- |\n"
      "| chat-fixture |                pp4 |        2000.00 ± 0.00 |\n"
      "| chat-fixture |                tg5 |          50.00 ± 0.00 |\n"
      "| chat-fixture |        pp4 @ d1000 |        2000.00 ± 0.00 |\n"
      "| chat-fixture |        tg5 @ d1000 |          50.00 ± 0.00 |\n";
  if (out.str() != table) {
    std::cerr << out.str();
    return Fail("bench", "the table must be aligned and name each depth");
  }

  // A row must not report another depth's speed.
  ChatBackend forgetful;
  forgetful.captures = false;
  std::ostringstream refused;
  try {
    gufo::cli::RunBenchSession(forgetful, options, refused);
    return Fail("bench", "a context the cache lost must fail the benchmark");
  } catch (const std::runtime_error&) {
    return refused.str().find("@ d1000") == std::string::npos
               ? true
               : Fail("bench", "a lost context must report no row");
  }
}

// The in-process server backend logs as a command, warnings and errors only,
// unless --verbose asks for the server's lines.
bool CheckRunnerLogLevel(std::string_view command, const std::string& runner) {
  using gufo::server::Logger;
  using gufo::server::LogLevel;
  const auto level_after = [&](std::vector<const char*> flags) {
    Logger::SetLevel(LogLevel::kInfo);
    Run(command, runner, std::move(flags));
    const auto level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    return level;
  };
#if defined(ENGINE_ENABLE_HIP)
  constexpr auto quiet = LogLevel::kWarn;
#else
  // Without the GPU engine no runner loads.
  constexpr auto quiet = LogLevel::kInfo;
#endif
  return level_after({}) == quiet &&
                 level_after({"--verbose"}) == LogLevel::kInfo
             ? true
             : Fail(command, "only --verbose shows the server's log lines");
}

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  const std::string_view command = argv[1];
  const auto write_model = [](std::string_view architecture) {
    const auto path =
        std::filesystem::temp_directory_path() /
        ("gufo-text-dispatch-" + std::to_string(gufo::platform::ProcessId()) +
         "-" + std::string(architecture) + ".gguf");
    gufo::test_fixture::GgufBuilder builder;
    builder.AddMetadataString("general.architecture",
                              std::string(architecture));
    const auto bytes = builder.Build(0);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return file ? path : std::filesystem::path{};
  };
  const auto path = write_model("test-text");
  const auto other_path = write_model("other-text");
  const auto runner_path = write_model("runner-text");
  const auto self_draft_path = write_model("self-draft-text");
  // Model directories the runner-only providers claim.
  const auto write_directory = [](std::string_view provider) {
    const auto root =
        std::filesystem::temp_directory_path() /
        ("gufo-text-dispatch-" + std::to_string(gufo::platform::ProcessId()) +
         "-" + std::string(provider));
    std::filesystem::create_directories(root);
    std::ofstream(root / std::string(provider)) << "";
    return root;
  };
  const auto runner_dir = write_directory("runner-text");
  const auto self_draft_dir = write_directory("self-draft-text");
  if (path.empty() || other_path.empty() || runner_path.empty() ||
      self_draft_path.empty()) {
    return 1;
  }
  const auto model = path.string();
  const std::array<const char*, 2> args = {"--model", model.c_str()};
  int status = 1;
  if (command == "prompt" || command == "chat" || command == "bench") {
    status = gufo::test::RunTextCommand(command, args);
  }
  const bool dispatched_command =
      status == 42 && dispatched == std::string(command) + ":test-text";
  const bool sampling_ok =
      command == "bench" || CheckSamplingDefaults(command, model.c_str());
  const bool options_ok =
      CheckProviderOptions(command, model, other_path.string()) &&
      CheckSpeculativeDefaults(command, model, other_path.string()) &&
      CheckHelp(command) && CheckSpeculativeConfig() &&
      CheckBuiltInMtpHead(command) && CheckServeMtpDefault() &&
      CheckRunnerSpeculative(command, runner_path.string()) &&
      CheckRunnerLogLevel(command, runner_path.string()) &&
      CheckMissingDraftModel(command, model,
                             {{runner_path.string(), false},
                              {self_draft_path.string(), true},
                              {runner_dir.string(), false},
                              {self_draft_dir.string(), true}});
  const bool unsized_ok =
      CheckUnsizedTensors(command) &&
      (command != "prompt" || CheckPromptSession()) &&
      (command != "chat" || (CheckChatSession() && CheckChatImageErrors())) &&
      (command != "bench" ||
       (CheckBenchSession() && CheckBenchDepths() &&
        CheckBenchConcurrency(model, other_path.string(),
                              {runner_path.string(), runner_dir.string()})));
  std::filesystem::remove(path);
  std::filesystem::remove(other_path);
  std::filesystem::remove(runner_path);
  std::filesystem::remove(self_draft_path);
  std::filesystem::remove_all(runner_dir);
  std::filesystem::remove_all(self_draft_dir);
  if (!dispatched_command) {
    std::cerr << "FAIL: " << command
              << " must register and dispatch to its built text provider\n";
    return 1;
  }
  if (!sampling_ok) {
    std::cerr << "FAIL: " << command
              << " must resolve its provider's sampling defaults\n";
    return 1;
  }
  return options_ok && unsized_ok ? 0 : 1;
}
