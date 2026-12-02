#include "src/serving/launch/serve_launch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>

#include "gufo/ext/options.hpp"
#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/diagnostics/gpu_queues.hpp"
#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/tts_service.hpp"
#include "src/serving/decision/decision_service.hpp"
#include "src/serving/embed/embedding_service.hpp"
#include "src/serving/embed/rerank_service.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/speculative_settings.hpp"
#include "src/serving/vision/video_jobs.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace gufo::server {
namespace {

/// GPU memory at a failed load, after its partial allocations are freed.
/// On Linux the runtime's free bytes are what the kernel still lets this
/// process map (GTT, TTM and the system-wide GPU limit, which counts other
/// processes); with plenty of host memory available, a small value names
/// another GPU user. On Windows they count only this process's allocations.
/// GTT counters come from amdgpu sysfs and are absent on Windows.
std::string GpuMemoryStatus() {
  std::ostringstream out;
#if defined(ENGINE_ENABLE_HIP)
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) == hipSuccess) {
    out << " gpu_device_free_mib=" << free / (1024 * 1024)
        << " gpu_device_total_mib=" << total / (1024 * 1024);
  } else {
    (void)hipGetLastError();
  }
#endif
  if (const auto gtt = diagnostics::LinuxSysfs().QueryGtt()) {
    out << " gtt_used_mib=" << gtt->used_bytes / (1024 * 1024)
        << " gtt_total_mib=" << gtt->total_bytes / (1024 * 1024);
  }
  return out.str();
}

class ModelLoadLog {
public:
  ModelLoadLog(std::string kind, const std::filesystem::path& artifact)
      : kind_(std::move(kind)), start_(std::chrono::steady_clock::now()) {
    Logger::Info("loader", "event=load_started kind=" + kind_ +
                               " artifact=" + artifact.string() + " " +
                               Logger::MemoryStatus());
  }
  ~ModelLoadLog() {
    if (!completed_) {
      try {
        Logger::Error("loader", "event=load_failed kind=" + kind_ + " " +
                                    Logger::MemoryStatus() + GpuMemoryStatus());
      } catch (...) {
      }
    }
  }
  ModelLoadLog(const ModelLoadLog&) = delete;
  ModelLoadLog& operator=(const ModelLoadLog&) = delete;

  void Complete(std::string_view details, bool gpu_loaded = true) {
    completed_ = true;
    std::ostringstream out;
    out << "event=load_completed kind=" << kind_ << " elapsed_ms="
        << std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start_)
               .count()
        << " monotonic_us="
        << std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
               .count()
        << ' ' << details << ' ' << Logger::MemoryStatus();
#if defined(ENGINE_ENABLE_HIP)
    std::size_t free = 0, total = 0;
    if (gpu_loaded && hipMemGetInfo(&free, &total) == hipSuccess) {
      out << " gpu_device_used_mib=" << (total - free) / (1024 * 1024)
          << " gpu_device_total_mib=" << total / (1024 * 1024);
    }
    // State promised to sessions at full context but mapped only as written.
    if (const auto state = mem::StateLedger::Process().Totals();
        state.reserved_bytes != 0)
      out << " state_reserved_mib=" << state.reserved_bytes / (1024 * 1024)
          << " state_mapped_mib=" << state.mapped_bytes / (1024 * 1024)
          << " state_pooled_mib=" << state.pooled_bytes / (1024 * 1024)
          << " state_outstanding_mib="
          << state.outstanding_bytes / (1024 * 1024);
#else
    (void)gpu_loaded;
#endif
    Logger::Info("loader", out.str());
  }

private:
  std::string kind_;
  std::chrono::steady_clock::time_point start_;
  bool completed_{false};
};

// Installs a terminate handler that names the reason before the process dies.
// A HIP or driver failure during a load throws, and an exception that reaches
// the top of main terminates without unwinding the stack, so ModelLoadLog's
// destructor never runs and the log ends at event=load_started.
void ReportTerminationReason() {
  static std::terminate_handler previous = nullptr;
  previous = std::set_terminate([] {
    std::string reason = "unknown";
    if (std::current_exception() != nullptr) {
      try {
        std::rethrow_exception(std::current_exception());
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        reason = "non-standard exception";
      }
    }
    try {
      Logger::Error("server", "event=terminated reason=" + reason);
    } catch (...) {
      // The handler must not throw on its way out.
    }
    if (previous != nullptr) {
      previous();
    }
    std::abort();
  });
}

// Exit status after the GPU context is lost (EX_TEMPFAIL). Only a new process
// recovers, so a supervisor must restart it.
constexpr int kDeviceLostExitStatus = 75;
// Deep snapshot captures and post-failure device probes legitimately hold
// progress for tens of seconds.
constexpr std::uint64_t kMinStallTimeoutMs = 60000;

// A lost GPU context cannot recover in-process. Leave through the SIGTERM
// shutdown path so a supervisor restarts the server, and bound that teardown:
// joining requests or freeing device memory may block on the dead device.
void ShutdownAfterDeviceLoss() {
  constexpr auto kShutdownTimeout = std::chrono::seconds(10);
  // Arm the watchdog before logging or shutdown: neither a blocked log sink
  // nor a dead-device join may prevent the forced exit.
  try {
    std::thread([kShutdownTimeout] {
      std::this_thread::sleep_for(kShutdownTimeout);
      ::_exit(kDeviceLostExitStatus);
    }).detach();
  } catch (...) {
    ::_exit(kDeviceLostExitStatus);
  }
  Logger::Error("server",
                "event=device_lost_shutdown exit_status=" +
                    std::to_string(kDeviceLostExitStatus) +
                    " timeout_s=" + std::to_string(kShutdownTimeout.count()));
  (void)std::raise(SIGTERM);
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

std::optional<std::string> ReadTextFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::string text{std::istreambuf_iterator<char>(file),
                   std::istreambuf_iterator<char>()};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  return text;
}

// Resolve a `--voice-text` value: an existing file is read for its contents,
// anything else is taken as the transcript itself.
std::string ResolveReferenceText(const std::string& value) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) {
    if (const auto text = ReadTextFile(std::filesystem::path(value))) {
      return *text;
    }
  }
  return value;
}

// Build the registered voices from `--voice NAME=WAV` and the optional
// `--voice-text NAME=<text|path>` overrides. Resolution happens after parsing
// so the two flags may appear in any order.
bool BuildVoicePresets(
    const std::vector<std::pair<std::string, std::string>>& voice_specs,
    const std::map<std::string, std::string>& text_specs,
    const std::map<std::string, std::string>& language_specs,
    std::map<std::string, TtsVoicePreset>* presets, std::string* error) {
  for (const auto& [name, wav] : voice_specs) {
    if (presets->contains(name)) {
      *error = "duplicate --voice name '" + name + "'";
      return false;
    }
    const std::filesystem::path wav_path(wav);
    std::ifstream wav_file(wav_path, std::ios::binary);
    if (!wav_file) {
      *error = "cannot open voice reference " + wav_path.string();
      return false;
    }
    const std::vector<char> wav_bytes{std::istreambuf_iterator<char>(wav_file),
                                      std::istreambuf_iterator<char>()};

    TtsVoicePreset preset;
    std::string decode_error;
    if (!DecodeWav(std::as_bytes(std::span<const char>(wav_bytes)),
                   &preset.reference_audio, &decode_error)) {
      *error = wav_path.string() + ": " + decode_error;
      return false;
    }

    // An explicit --voice-text wins; otherwise fall back to a `.txt` sidecar
    // beside the WAV. With neither, the voice clones from the speaker
    // embedding alone, which needs no transcript.
    if (const auto override_text = text_specs.find(name);
        override_text != text_specs.end()) {
      preset.reference_text = ResolveReferenceText(override_text->second);
    } else {
      std::filesystem::path sidecar = wav_path;
      sidecar.replace_extension(".txt");
      if (const auto text = ReadTextFile(sidecar)) {
        preset.reference_text = *text;
      }
    }
    preset.speaker_embedding_only = preset.reference_text.empty();
    if (const auto language = language_specs.find(name);
        language != language_specs.end()) {
      preset.language = language->second;
    }
    presets->emplace(name, std::move(preset));
  }

  for (const auto& [name, unused] : text_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-text names unknown voice '" + name + "'";
      return false;
    }
  }
  for (const auto& [name, unused] : language_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-lang names unknown voice '" + name + "'";
      return false;
    }
  }
  return true;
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

// The primary served ID, or empty when the caller supplies none and the
// service default applies.
std::string PrimaryModelName(const std::vector<std::string>& names) {
  return names.empty() ? std::string() : names.front();
}

// The accepted aliases after the primary ID.
std::vector<std::string> ModelAliases(const std::vector<std::string>& names) {
  if (names.size() <= 1)
    return {};
  return {names.begin() + 1, names.end()};
}

/// The provider options given on the command line, parsed against the
/// registry; nullopt after reporting a usage error.
std::optional<ext::ParsedOptions> ParseProviderOptions(
    const ext::Registry& registry, const ServeProviderOptions& options) {
  const std::vector<std::string_view> tokens(options.tokens.begin(),
                                             options.tokens.end());
  try {
    return ext::ParseOptions(registry, options.command, tokens);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return std::nullopt;
  }
}

/// The services one modality loads; HttpServer serves whichever are set.
struct Services {
  std::shared_ptr<InferenceBackend> backend;
  std::shared_ptr<VideoJobService> video_jobs;
  std::shared_ptr<TtsService> tts;
  std::shared_ptr<AsrService> asr;
  std::shared_ptr<ImageService> images;
  std::shared_ptr<EmbeddingService> embeddings;
  std::shared_ptr<DecisionService> decisions;
  std::shared_ptr<RerankService> rerank;
};

class Launch {
public:
  Launch(const ext::Registry& registry, ServeServerConfig server,
         ServeProviderOptions provider_options)
      : registry_(registry),
        server_(std::move(server)),
        provider_options_(std::move(provider_options)) {}

  std::optional<ServeResult> Run(RerankServeConfig& config);
  std::optional<ServeResult> Run(DecisionServeConfig& config);
  std::optional<ServeResult> Run(EmbeddingServeConfig& config);
  std::optional<ServeResult> Run(ImageServeConfig& config);
  std::optional<ServeResult> Run(VideoServeConfig& config);
  std::optional<ServeResult> Run(SpeechServeConfig& config);
  std::optional<ServeResult> Run(TextServeConfig& config);

  /// Serves the loaded services until shutdown.
  ServeResult Serve();

private:
  bool PrepareServerOptions(std::string_view subcommand,
                            std::uint32_t provider_hardware_queues = 0);

  const ext::Registry& registry_;
  ServeServerConfig server_;
  ServeProviderOptions provider_options_;
  Services services_;
};

// Hardware queues are claimed on the first HIP dispatch and held for the
// lifetime of the process, so the budget is decided once per invocation,
// after the modality parser has armed the log threshold and before any
// model loads. It lives in `PrepareServerOptions` so the emitted
// `queue_budget` line already obeys `--log-level`. Help output loads nothing
// and returns before that point.
//
// `provider_hardware_queues` is the queue cap a speech provider declares in
// its metadata; zero keeps the modality default.
bool Launch::PrepareServerOptions(std::string_view subcommand,
                                  std::uint32_t provider_hardware_queues) {
  if (!IsListenAddress(server_.host)) {
    std::cerr << "Error: --host must be an IPv4 or IPv6 address\n";
    return false;
  }
  if (server_.port < 0 || server_.port > 65535) {
    std::cerr << "Error: --port must be between 0 and 65535\n";
    return false;
  }
  if (server_.session_count == 0 || server_.max_connections == 0 ||
      server_.max_request_body_bytes == 0) {
    std::cerr << "Error: server limits must be positive\n";
    return false;
  }
  // Arm verbosity here: this runs after every server option is parsed and
  // before the first loader, cache or HTTP line is written, so one call sets
  // the level for all modalities. `-v/--verbose` is shorthand for
  // `--log-level=debug`, so the two spellings together are a conflict to
  // report, not a precedence to resolve silently.
  if (server_.verbose && server_.log_level.has_value()) {
    std::cerr << "Error: --verbose is shorthand for --log-level=debug, so "
                 "it cannot combine with --log-level\n";
    return false;
  }
  const LogLevel resolved = server_.verbose
                                ? LogLevel::kDebug
                                : server_.log_level.value_or(LogLevel::kInfo);
  Logger::SetLevel(resolved);
  // The queue plan is applied only after a valid invocation is established,
  // and the `queue_budget` line is emitted now so an absolute threshold
  // (`--log-level=error`) suppresses this INFO startup diagnostic with the
  // rest of the boot sequence instead of leaking it before SetLevel ran.
  const auto profile = subcommand == "llm" ? diagnostics::QueueProfile::kText
                       : (subcommand == "tts" || subcommand == "asr")
                           ? diagnostics::QueueProfile::kAudio
                           : diagnostics::QueueProfile::kUnmeasured;
  const auto plan = diagnostics::PlanQueues(
      profile, diagnostics::QueryQueueCensus(),
      std::getenv("GPU_MAX_HW_QUEUES"), provider_hardware_queues);
  diagnostics::ApplyQueuePlan(plan);
  Logger::Info("gpu", diagnostics::DescribeQueuePlan(subcommand, plan));
  if (plan.may_exceed_budget) {
    Logger::Warn("gpu", diagnostics::DescribeQueuePressure(plan));
  }
  // Deliberately emitted before the model opens: a load that fails or hangs
  // never reaches the INFO `event=listening` banner in HttpServer::run, so
  // this is the only record of the resolved options and the armed threshold.
  // The overlap on the listener limits is intentional: the two lines mark
  // different points in the lifecycle at different tiers, so neither can
  // replace the other.
  const std::string options_line =
      "event=options host=" + server_.host +
      " port=" + std::to_string(server_.port) +
      " max_connections=" + std::to_string(server_.max_connections) +
      " max_request_bytes=" + std::to_string(server_.max_request_body_bytes) +
      " log_level=" + std::string(LogLevelName(resolved));
  Logger::Debug("server", options_line);
  return true;
}

std::optional<ServeResult> Launch::Run(RerankServeConfig& config) {
  auto provider_options = ParseProviderOptions(registry_, provider_options_);
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!PrepareServerOptions("rerank"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for rerank server\n";
    return ServeResult{.exit_code = 2};
  }
  const auto& names = config.served_model_names;
  ModelLoadLog load_log("rerank", config.model);
  try {
    services_.rerank = std::make_shared<RerankService>(RerankServiceOptions{
        .model_root = config.model,
        .provider_options = std::move(*provider_options),
        .validate_model = true,
        .model_id = names.empty() ? std::string() : names.front(),
        .model_aliases = ModelAliases(names),
        .runner = {},
    });
  } catch (const std::exception& error) {
    std::cerr << "Error loading rerank model: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (!services_.rerank->ready()) {
    std::cerr << "Error enabling rerank service: "
              << services_.rerank->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=" + services_.rerank->model_id());
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(DecisionServeConfig& config) {
  auto provider_options = ParseProviderOptions(registry_, provider_options_);
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!PrepareServerOptions("decision"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty() || config.context == 0) {
    std::cerr << "Error: --model and a positive --context are required for "
                 "decision server\n";
    return ServeResult{.exit_code = 2};
  }
  ModelLoadLog load_log("decision", config.model);
  std::string error;
  services_.decisions = CreateDecisionService(
      {.model_root = config.model.string(),
       .projector_path = config.mmproj.string(),
       .maximum_context_tokens = config.context,
       .provider_options = *provider_options},
      PrimaryModelName(config.served_model_names), &error);
  if (!services_.decisions) {
    std::cerr << "Error loading decision model: " << error << '\n';
    return ServeResult{.exit_code = 1};
  }
  services_.decisions->model_aliases = ModelAliases(config.served_model_names);
  load_log.Complete("model=" + services_.decisions->model_id +
                    " context_tokens=" + std::to_string(config.context));
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(EmbeddingServeConfig& config) {
  auto provider_options = ParseProviderOptions(registry_, provider_options_);
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!PrepareServerOptions("embedding"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for embedding server\n";
    return ServeResult{.exit_code = 2};
  }
  const auto& names = config.served_model_names;
  ModelLoadLog load_log("embedding_gemma2", config.model);
  std::map<std::string, std::string> prompts;
  std::string prompts_error;
  if (!LoadSentenceTransformerPrompts(config.model, &prompts, &prompts_error)) {
    std::cerr << "Error: " << prompts_error << '\n';
    return ServeResult{.exit_code = 1};
  }
  try {
    services_.embeddings =
        std::make_shared<EmbeddingService>(EmbeddingServiceOptions{
            .model_root = config.model,
            .provider_options = std::move(*provider_options),
            .validate_model = true,
            .model_id = names.empty() ? "embeddinggemma-2" : names.front(),
            .model_aliases = ModelAliases(names),
            .prompts = std::move(prompts),
            .default_prompt_name = config.default_prompt_name,
            .runner = {},
        });
  } catch (const std::exception& error) {
    std::cerr << "Error loading EmbeddingGemma 2: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (!services_.embeddings->ready()) {
    std::cerr << "Error enabling EmbeddingGemma 2 service: "
              << services_.embeddings->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete(
      "model=" + services_.embeddings->model_id() +
      " context_tokens=" + std::to_string(EmbeddingService::kMaxInputTokens));
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(ImageServeConfig& config) {
  auto provider_options = ParseProviderOptions(registry_, provider_options_);
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!PrepareServerOptions("image"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for image server\n";
    return ServeResult{.exit_code = 2};
  }
  // Adapter names and defaults are usage errors: report them before the
  // runner loads any weights.
  try {
    ValidateLoraOptions(config.loras);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  }
  // Selection reads only the probe's metadata, so option errors (another
  // provider's option, a missing sidecar path) stop before any weights load.
  const ext::ImageProvider* provider = nullptr;
  try {
    provider = &SelectImageProvider(registry_, config.model, *provider_options);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  } catch (const std::exception& error) {
    std::cerr << "Error loading image model: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  const auto& names = config.served_model_names;
  std::string kind = provider->id;
  std::ranges::replace(kind, '-', '_');
  ModelLoadLog load_log(kind, config.model);
  try {
    services_.images = std::make_shared<ImageService>(
        CreateImageRunner(*provider, config.model, *provider_options),
        names.empty() ? (provider->id == "qwen-image-21" ||
                                 provider->id == "qwen-image-2.1"
                             ? "Qwen-Image-2.1"
                             : provider->id)
                      : names.front(),
        ModelAliases(names), config.loras);
  } catch (const std::exception& error) {
    std::cerr << "Error loading image model " << provider->id << ": "
              << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  std::string loaded = "model=" + services_.images->model_id() +
                       " provider=" + provider->id +
                       " weights=mapped upload=on_demand";
  if (!config.loras.files.empty())
    loaded += " loras=" + std::to_string(config.loras.files.size());
  load_log.Complete(loaded);
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(VideoServeConfig& config) {
  if (!PrepareServerOptions("video")) {
    return ServeResult{.exit_code = 2};
  }

  if (config.ttl_seconds == 0 ||
      config.ttl_seconds >
          static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
    std::cerr << "Error: --ttl must be a positive duration\n";
    return ServeResult{.exit_code = 2};
  }

  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for video server\n";
    return ServeResult{.exit_code = 2, .print_usage = true};
  }

  ModelLoadLog load_log("video_inventory", config.model);
  services_.video_jobs =
      std::make_shared<VideoJobService>(VideoJobServiceOptions{
          .model_root = config.model,
          .source_manifest = config.manifest,
          .storage_root = config.root,
          .queue_capacity = 1,
          .artifact_ttl = std::chrono::seconds(
              static_cast<std::chrono::seconds::rep>(config.ttl_seconds)),
          // Video's canonical names select presets, so every supplied
          // name is an accepted alias of the root minimax-h3 (#957).
          .model_aliases = config.served_model_names,
          .validate_model_inventory = true,
          .id_factory = {},
          .now = {},
          .runner = {},
      });
  if (!services_.video_jobs->ready()) {
    std::cerr << "Error enabling MiniMax H3 video service: "
              << services_.video_jobs->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy",
                    false);
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(SpeechServeConfig& config) {
  const bool is_tts = config.tts;
  const std::string subcommand = is_tts ? "tts" : "asr";
  auto provider_options = ParseProviderOptions(registry_, provider_options_);
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  // The queue cap is fixed by the first HIP dispatch, so the provider is
  // found here from the model files alone, by the probe the service runs to
  // select it.
  std::uint32_t provider_hardware_queues = 0;
  if (!config.model.empty()) {
    const std::string model_root = config.model.string();
    std::string provider_id;
    if (is_tts) {
      if (const auto* found = ext::ProbeTtsProvider(model_root))
        provider_id = found->id;
    } else if (const auto* found = ext::ProbeAsrProvider(model_root)) {
      provider_id = found->id;
    }
    for (const auto& info : registry_.Providers()) {
      if (!provider_id.empty() && info.id == provider_id)
        provider_hardware_queues = info.hardware_queues;
    }
  }
  if (!PrepareServerOptions(subcommand, provider_hardware_queues))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for " << subcommand
              << " server\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.context < (is_tts ? 1U : 32U)) {
    std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
              << '\n';
    return ServeResult{.exit_code = 2};
  }
  ModelLoadLog load_log(subcommand, config.model);
  const auto& names = config.served_model_names;
  if (is_tts) {
    std::map<std::string, TtsVoicePreset> voice_presets;
    std::string error;
    if (!BuildVoicePresets(config.voice_specs, config.voice_text_specs,
                           config.voice_lang_specs, &voice_presets, &error)) {
      std::cerr << "Error: " << error << '\n';
      return ServeResult{.exit_code = 2};
    }
    try {
      services_.tts = std::make_shared<TtsService>(TtsServiceOptions{
          .model_root = config.model,
          .projector_path = config.mmproj,
          .provider_options = *provider_options,
          .native_context_tokens = config.context,
          .validate_model = true,
          .model_id = PrimaryModelName(names),
          .model_aliases = ModelAliases(names),
          .voices = {},
          .voice_presets = std::move(voice_presets),
          .runner = {},
      });
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!services_.tts->ready()) {
      std::cerr << "Error enabling Qwen3-TTS service: "
                << services_.tts->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    load_log.Complete(
        "model=" + services_.tts->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  } else {
    try {
      services_.asr = std::make_shared<AsrService>(AsrServiceOptions{
          .model_root = config.model,
          .projector_path = config.mmproj,
          .provider_options = *provider_options,
          .native_context_tokens = config.context,
          .validate_model = true,
          .model_id = PrimaryModelName(names),
          .model_aliases = ModelAliases(names),
          .runner = {},
      });
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!services_.asr->ready()) {
      std::cerr << "Error enabling Qwen3-ASR service: "
                << services_.asr->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    load_log.Complete(
        "model=" + services_.asr->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  }
  return std::nullopt;
}

std::optional<ServeResult> Launch::Run(TextServeConfig& config) {
  if (!PrepareServerOptions("llm")) {
    return ServeResult{.exit_code = 2};
  }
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
  const auto provider_options =
      ParseProviderOptions(registry_, provider_options_);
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
  auto& backend = services_.backend;
  backend = std::make_shared<InferenceBackend>();
  // The disk snapshot tier is walked during load, which can take minutes.
  // Answer 503 `Loading model` on the port meanwhile, as llama-server does,
  // so supervisors see a loading server rather than a refused connection.
  LoadingResponder loading(server_.host, server_.port);
  const bool load_ok = backend->load(
      config.model, &err, config.max_context, server_.session_count,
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
          options->provider_options =
              SelectProviderOptions(registry_, provider_options_.command,
                                    *provider_options, provider.id);
          for (const auto& info : registry_.Providers()) {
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
               << " presence_penalty=" << effective_sampling.presence_penalty;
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
          " sessions=" + std::to_string(server_.session_count) +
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

ServeResult Launch::Serve() {
  // run() joins every request thread, so no hook call outlives it.
  std::atomic<bool> device_lost{false};
  HttpServer server(
      server_.host, server_.port, services_.backend, services_.video_jobs,
      services_.tts, services_.asr,
      HttpServerOptions{
          .max_request_body_bytes = server_.max_request_body_bytes,
          .max_connections = server_.max_connections,
          .keep_alive = true,
          .on_device_lost =
              [&device_lost] {
                device_lost.store(true);
                ShutdownAfterDeviceLoss();
              },
      },
      services_.images, services_.embeddings, services_.decisions,
      services_.rerank);
  std::string err;
  if (!server.start(&err)) {
    std::cerr << "Error starting HTTP server: " << err << "\n";
    return ServeResult{.exit_code = 1};
  }
  // Releasing model state on a lost device crashes; the kernel reclaims it.
  // The backend is checked as well: an external SIGTERM can stop the server
  // after the scheduler records the loss but before a request fires the hook.
  const auto exit_if_device_lost = [&device_lost,
                                    &backend = services_.backend] {
    if (device_lost.load() || (backend != nullptr && backend->device_lost())) {
      ::_exit(kDeviceLostExitStatus);
    }
  };
  try {
    server.run(/*handle_signals=*/true);
  } catch (...) {
    exit_if_device_lost();
    throw;
  }
  exit_if_device_lost();
  return ServeResult{.exit_code = 0};
}

}  // namespace

void PrepareServeProcess() {
  (void)std::setvbuf(stdout, nullptr, _IONBF, 0);
  (void)std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  // An exception that escapes a load path terminates without unwinding, so no
  // destructor reports it and the process exits with an empty log. Naming the
  // reason here is the difference between a diagnosable failure and a server
  // that simply vanished after event=load_started.
  ReportTerminationReason();
  platform::InstallFatalSignalReporter();
}

ServeResult RunServer(const ext::Registry& registry, ServeConfig config) {
  Launch launch(registry, std::move(config.server),
                std::move(config.provider_options));
  if (const auto result =
          std::visit([&launch](auto& modality) { return launch.Run(modality); },
                     config.modality)) {
    return *result;
  }
  return launch.Serve();
}

}  // namespace gufo::server
