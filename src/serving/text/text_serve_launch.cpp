#include "src/serving/text/text_serve_launch.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/ext/registry.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "src/serving/text/reasoning_loop_guard.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/speculative_settings.hpp"

namespace gufo::server {
namespace {

// Deep snapshot captures and post-failure device probes legitimately hold
// progress for tens of seconds.
constexpr std::uint64_t kMinStallTimeoutMs = 60000;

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

std::optional<ReasoningOptions> ResolveReasoningDefaults(
    std::string_view mode, std::string_view effort, std::string_view preserve,
    std::string* error) {
  ReasoningOptions options;
  if (mode == "on") {
    options.enabled = true;
  } else if (mode == "off") {
    options.enabled = false;
  } else if (mode != "auto") {
    *error = "--think must be on, off, or auto";
    return std::nullopt;
  }

  if (effort != "auto") {
    const auto parsed = ParseReasoningEffort(effort);
    if (!parsed.has_value()) {
      *error =
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max";
      return std::nullopt;
    }
    if (options.enabled == false) {
      *error = "--reasoning-effort cannot be set while --think is off";
      return std::nullopt;
    }
    options.enabled = true;
    options.effort = parsed;
  }

  if (preserve == "on") {
    options.preserve_thinking = true;
  } else if (preserve == "off") {
    options.preserve_thinking = false;
  } else if (preserve != "auto") {
    *error = "--preserve-thinking must be on, off, or auto";
    return std::nullopt;
  }
  return options;
}

}  // namespace

std::optional<ServeResult> LaunchTextServer(ServeLaunchContext& context,
                                            TextServeConfig& config) {
  if (!context.PrepareServerOptions("llm")) {
    return ServeResult{.exit_code = 2};
  }
  // Before any runner samples the host for its cache budget.
  mem::SetHostReserveBytes(config.cache_ram_reserve_bytes);
  // Every text runner declares a scheduling profile and the host splits
  // prompt passes beside decoders by layers.
  if (config.prefill_chunk_given) {
    Logger::Warn("scheduling",
                 "event=deprecated_option option=--prefill-chunk "
                 "action=ignored reason=layered_prefill");
  }
  // Each model sets its draft settings (TextSpeculativeDefaults).
  for (const auto& [option, given] :
       {std::pair{"--draft-tokens", config.draft_tokens_given},
        std::pair{"--min-draft-tokens", config.min_draft_tokens_given},
        std::pair{"--draft-policy", config.draft_policy_given}}) {
    if (given) {
      Logger::Warn("speculative",
                   std::string("event=deprecated_option option=") + option +
                       " action=ignored reason=model_owned");
    }
  }
  // Progress lines are INFO-tier. Under a quieter threshold `--log-progress`
  // would be accepted and then silently discarded, so reject the combination
  // instead of ignoring an option the caller asked for.
  if (config.log_progress && !Logger::Enabled(LogLevel::kInfo)) {
    std::cerr << "Error: --log-progress needs --log-level=info or "
                 "--log-level=debug\n";
    return ServeResult{.exit_code = 2};
  }
  // Opened before the model loads, so an unwritable path fails at once
  // instead of after the weights are resident.
  if (!config.trace_path.empty()) {
    if (const auto error = Trace::Open(config.trace_path)) {
      std::cerr << "Error: cannot open --trace file '" << config.trace_path
                << "': " << *error << "\n";
      return ServeResult{.exit_code = 2};
    }
    Logger::Warn("trace", "event=trace_enabled path=" + config.trace_path +
                              " content=prompts,generated_text,replies");
  }
  sampling::SamplingConfig validated_sampling;
  const bool sampling_valid = !ParseSamplingConfig(
      json::Value::object(), config.sampling, &validated_sampling);
  if (config.max_tokens < -1 || config.max_tokens == 0 ||
      config.max_tokens > std::numeric_limits<std::uint32_t>::max() ||
      config.max_pending_requests_per_client > config.max_pending_requests ||
      config.max_output_bytes == 0 || config.max_buffered_output_bytes == 0 ||
      config.max_buffered_output_bytes_total == 0 ||
      (!config.cache_disk_directory.empty() && config.cache_disk_bytes == 0) ||
      config.request_timeout_ms >
          static_cast<std::uint64_t>(
              std::chrono::milliseconds::max().count()) ||
      config.stall_timeout_ms > static_cast<std::uint64_t>(
                                    std::chrono::milliseconds::max().count()) ||
      (config.stall_timeout_ms != 0 &&
       config.stall_timeout_ms < kMinStallTimeoutMs) ||
      !sampling_valid) {
    std::cerr << "Error: sampling and scheduling limits are invalid\n";
    return ServeResult{.exit_code = 2};
  }
  std::string reasoning_error;
  auto reasoning_defaults =
      ResolveReasoningDefaults(config.reasoning_mode, config.reasoning_effort,
                               config.preserve_thinking, &reasoning_error);
  if (!reasoning_defaults.has_value()) {
    std::cerr << "Error: " << reasoning_error << "\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.reasoning_budget < -1) {
    std::cerr << "Error: --reasoning-budget must be -1 or nonnegative\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.reasoning_budget >= 0)
    reasoning_defaults->budget_tokens =
        static_cast<std::size_t>(config.reasoning_budget);
  const auto reasoning_loop_recovery =
      ParseReasoningLoopRecovery(config.reasoning_loop_recovery);
  if (!reasoning_loop_recovery.has_value()) {
    std::cerr << "Error: --reasoning-loop-recovery must be off or wrap\n";
    return ServeResult{.exit_code = 2};
  }

  TextSpeculativeConfig speculative_config;
  std::string speculative_backend = config.speculative_backend;
  if (speculative_backend.empty()) {
    speculative_backend = ImpliedSpeculativeBackend(config.dflash_model_path,
                                                    config.dspark_model_path);
  }
  if (speculative_backend.empty() || speculative_backend == "off") {
    speculative_config.backend = TextSpeculativeBackend::kDisabled;
  } else if (speculative_backend == "dflash2") {
    speculative_config.backend = TextSpeculativeBackend::kDFlash;
  } else if (speculative_backend == "dspark") {
    speculative_config.backend = TextSpeculativeBackend::kDSpark;
  } else if (speculative_backend == "mtp") {
    speculative_config.backend = TextSpeculativeBackend::kMtp;
  } else {
    std::cerr << "Error: speculative backend '" << speculative_backend
              << "' is not supported by the HTTP server\n";
    return ServeResult{.exit_code = 2};
  }
  const auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  // A missing draft model is the runner's to reject: a checkpoint may carry
  // its own draft.
  speculative_config.draft_model_path =
      speculative_config.backend == TextSpeculativeBackend::kDSpark
          ? config.dspark_model_path
      : speculative_config.backend == TextSpeculativeBackend::kMtp
          ? config.mtp_model_path
          : config.dflash_model_path;
  if (config.model.empty()) {
    std::cerr << "Error: --model <PATH> is required\n";
    return ServeResult{.exit_code = 2};
  }
  std::string err;
  ModelLoadLog load_log("text", config.model);
  TextSpeculativeConfig loaded_speculative = speculative_config;
  // A provider that declares `serving.hip: false` drives the GPU through its
  // own runtime, which cannot share the device with HIP in one process: the
  // server then makes no HIP call at all.
  bool provider_uses_hip = true;
  auto& backend = context.services().backend;
  backend = std::make_shared<InferenceBackend>();
  // The disk snapshot tier is walked during load, which can take minutes.
  // Answer 503 `Loading model` on the port meanwhile, as llama-server does,
  // so supervisors see a loading server rather than a refused connection.
  LoadingResponder loading(context.server().host, context.server().port);
  const bool load_ok = backend->load(
      config.model, &err, config.max_context, context.server().session_count,
      TextSchedulerPolicy{
          .max_pending_requests = config.max_pending_requests,
          .max_pending_requests_per_client =
              config.max_pending_requests_per_client,
          .max_output_bytes_per_request = config.max_output_bytes,
          .max_buffered_output_bytes_per_request =
              config.max_buffered_output_bytes,
          .max_buffered_output_bytes_total =
              config.max_buffered_output_bytes_total,
          .request_timeout =
              std::chrono::milliseconds{
                  static_cast<std::chrono::milliseconds::rep>(
                      config.request_timeout_ms)},
          .stall_timeout =
              std::chrono::milliseconds{
                  static_cast<std::chrono::milliseconds::rep>(
                      config.stall_timeout_ms)},
          .log_progress = config.log_progress,
          .reasoning_loop_recovery = *reasoning_loop_recovery,
      },
      speculative_config,
      TextDiskCacheConfig{
          .directory = config.cache_disk_directory,
          .capacity_bytes = config.cache_disk_bytes,
          .staging_capacity_bytes = config.cache_disk_staging_bytes,
          .model_artifact_fingerprint = {},
      },
      config.vision_model_path, config.cache_ram, config.enable_yarn,
      [&](const ext::TextProvider& provider, const core::GgufReader*,
          ext::TextRunnerOptions* options, std::string* error) {
        try {
          options->provider_options = SelectProviderOptions(
              context.registry(), context.provider_options().command,
              *provider_options, provider.id);
          for (const auto& info : context.registry().Providers()) {
            if (info.id == provider.id)
              provider_uses_hip = info.uses_hip;
          }
          ApplySpeculativeSettings(
              ResolveSpeculativeSettings(provider, speculative_backend, {}),
              &options->speculative);
          loaded_speculative = options->speculative;
          return true;
        } catch (const std::invalid_argument& exception) {
          *error = exception.what();
          return false;
        }
      },
      [&loading](double progress, std::string_view message) {
        loading.SetProgress(progress, message);
      });
  loading.stop();
  if (!load_ok) {
    std::cerr << "Error loading model '" << config.model << "': " << err
              << "\n";
    return ServeResult{.exit_code = 1};
  }
  backend->set_model_ids(std::move(config.served_model_names));
  backend->set_served_artifact(config.model, config.served_version);
  backend->set_sampling_defaults(
      config.max_tokens < 0 ? 0 : static_cast<std::size_t>(config.max_tokens),
      config.sampling, config.sampling_supplied);
  backend->set_reasoning_defaults(*reasoning_defaults);
  const auto effective_sampling =
      backend->sampling_defaults().Resolve(reasoning_defaults->enabled);
  ChatRequest default_request;
  default_request.reasoning = *reasoning_defaults;
  const auto initial_output = backend->initial_output_state(default_request);
  std::ostringstream sampling_log;
  sampling_log << "event=defaults thinking="
               << (initial_output ==
                           TextGenerationBackend::InitialOutputState::kReasoning
                       ? "on"
                   : TextGenerationBackend::IsContent(initial_output) ? "off"
                                                                      : "auto")
               << " temperature=" << effective_sampling.temperature
               << " top_k=" << effective_sampling.top_k
               << " top_p=" << effective_sampling.top_p
               << " min_p=" << effective_sampling.min_p
               << " min_keep=" << effective_sampling.min_keep
               << " seed=" << effective_sampling.seed
               << " repeat_penalty=" << effective_sampling.repeat_penalty
               << " repeat_last_n=" << effective_sampling.repeat_last_n
               << " frequency_penalty=" << effective_sampling.frequency_penalty
               << " presence_penalty=" << effective_sampling.presence_penalty
               << " reasoning_loop_recovery="
               << ReasoningLoopRecoveryName(*reasoning_loop_recovery);
  Logger::Info("sampling", sampling_log.str());
  const char* speculation =
      speculative_config.backend == TextSpeculativeBackend::kDFlash ? "dflash2"
      : speculative_config.backend == TextSpeculativeBackend::kDSpark ? "dspark"
      : speculative_config.backend == TextSpeculativeBackend::kMtp    ? "mtp"
                                                                      : "off";
  std::string served_names;
  if (const auto ids = backend->model_ids(); ids.size() > 1) {
    served_names = " served_names=" + ids.front();
    for (std::size_t i = 1; i < ids.size(); ++i)
      served_names += "," + ids[i];
  }
  load_log.Complete(
      "model=" + backend->model_id() +
          " sessions=" + std::to_string(context.server().session_count) +
          " context_tokens=" + std::to_string(backend->max_context()) +
          " speculative=" + speculation + " draft_limit=" +
          std::to_string(loaded_speculative.max_draft_tokens) +
          (loaded_speculative.draft_policy.empty()
               ? std::string()
               : " draft_policy=" + loaded_speculative.draft_policy) +
          " disk_cache=" +
          (config.cache_disk_directory.empty() ? "off" : "enabled") +
          served_names,
      provider_uses_hip);
  return std::nullopt;
}

}  // namespace gufo::server
