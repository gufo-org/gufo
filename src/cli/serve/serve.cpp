#include "src/cli/serve/serve.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/cli/arg_parser.hpp"
#include "src/cli/provider_options.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/serve/asr_service.hpp"
#include "src/cli/serve/decision_service.hpp"
#include "src/cli/serve/embedding_service.hpp"
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/image_service.hpp"
#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/rerank_service.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/speculative_settings.hpp"
#include "src/core/diagnostics/gpu_queues.h"
#include "src/core/diagnostics/linux_sysfs.h"
#include "src/core/hip/arch.hpp"
#include "src/core/platform/shutdown_signal.hpp"
#include "src/mem/ledger.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif
#include "src/cli/serve/audio_buffer.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/cli/serve/tts_service.hpp"
#include "src/cli/serve/video_jobs.hpp"
#include "src/cli/video/video.hpp"

namespace gufo::cli {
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
    server::Logger::Info("loader", "event=load_started kind=" + kind_ +
                                       " artifact=" + artifact.string() + " " +
                                       server::Logger::MemoryStatus());
  }
  ~ModelLoadLog() {
    if (!completed_) {
      try {
        server::Logger::Error(
            "loader", "event=load_failed kind=" + kind_ + " " +
                          server::Logger::MemoryStatus() + GpuMemoryStatus());
      } catch (...) {
      }
    }
  }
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
        << ' ' << details << ' ' << server::Logger::MemoryStatus();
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
    server::Logger::Info("loader", out.str());
  }

private:
  std::string kind_;
  std::chrono::steady_clock::time_point start_;
  bool completed_{false};
};

void InstallFatalSignalReporter() {
  platform::InstallFatalSignalReporter();
}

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
      server::Logger::Error("server", "event=terminated reason=" + reason);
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
  server::Logger::Error(
      "server", "event=device_lost_shutdown exit_status=" +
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

// Server-level options are accepted on either side of the modality
// subcommand. Registering them from one place keeps `gufo serve --help`, every
// `gufo serve <modality> --help`, and the parser that actually consumes them
// from drifting apart.

/// `--log-level` and its `-v/--verbose` shorthand share one sink. `level`
/// holds the canonical spelling when given and stays empty otherwise; the two
/// spellings together are a conflict, reported where the level is armed.
struct ServerLogOptions {
  bool verbose = false;
  std::optional<server::LogLevel> level;
};

// Verbosity help text. `gufo serve --help` lists these options by hand while
// every modality help registers them through the parser, so both readings share
// one source for the wording.
constexpr std::string_view kLogLevelHelp =
    "Log verbosity: error, warn, info or debug (default: info)";
constexpr std::string_view kVerboseHelp = "Shorthand for --log-level=debug";
constexpr std::string_view kTraceHelp =
    "Append text request bodies, rendered prompts, generated text and replies "
    "to PATH as JSON Lines; the file holds client content";

void AddCacheRamOption(gufo::cli::ArgParser& parser,
                       server::TextRunnerRamCacheOptions* target) {
  parser.AddCustomOption(
      "", "--cache-ram-bytes", "N|off",
      "Retained RAM-cache byte budget (default: 0 = auto: half of free "
      "RAM, at most 32 GiB; explicit values may use free RAM minus 4 GiB). "
      "off keeps no RAM checkpoints and commits no cache memory; "
      "sessions still reuse their own live state, and --cache-disk still "
      "works (Qwen and Flash-Next then use up to 512 MiB of backing for "
      "disk captures)",
      "Cache",
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto parsed = server::ParseRamCacheOption(value, error);
        if (parsed)
          *target = *parsed;
        return parsed.has_value();
      });
}

void AddServerOptions(gufo::cli::ArgParser& parser, std::string* host,
                      int* port, std::size_t* session_count,
                      std::size_t* max_connections,
                      std::size_t* max_request_body_bytes,
                      ServerLogOptions* log) {
  parser.AddOption("-i", "--host", "IP", "Bind address", "Server", host);
  parser.AddOption("-p", "--port", "N", "Port to listen on", "Server", port);
  if (session_count != nullptr)
    parser.AddOption("-j", "--sessions", "N",
                     "Preallocated GPU request sessions", "Server",
                     session_count);
  parser.AddOption("", "--max-connections", "N",
                   "Maximum simultaneous HTTP connections", "Server",
                   max_connections);
  parser.AddOption("", "--max-request-bytes", "N",
                   "Maximum HTTP request body bytes", "Server",
                   max_request_body_bytes);
  parser.AddCustomOption(
      "", "--log-level", "LEVEL", kLogLevelHelp, "Logging",
      [log](std::string_view flag, std::string_view value, std::string* error) {
        const auto level = server::LogLevelFromName(value);
        if (!level.has_value()) {
          *error = std::string(flag) + " must be error, warn, info or debug";
          return false;
        }
        log->level = *level;
        return true;
      });
  parser.AddFlag("-v", "--verbose", kVerboseHelp, "Logging", &log->verbose);
}

// Help-only sinks for AddServerOptions, so subcommand help can list the
// server options it shares with `gufo serve` without parsing into them.
struct ServerOptionHelpTargets {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(8) * 1024 * 1024;
  ServerLogOptions log;
};

void AddServerOptionsForHelp(gufo::cli::ArgParser& parser,
                             ServerOptionHelpTargets* targets,
                             bool include_sessions = true) {
  AddServerOptions(parser, &targets->host, &targets->port,
                   include_sessions ? &targets->session_count : nullptr,
                   &targets->max_connections, &targets->max_request_body_bytes,
                   &targets->log);
}

// Split a `NAME=VALUE` CLI spec. Returns false when either side is empty.
bool SplitNameValue(std::string_view spec, std::string_view flag,
                    std::string* name, std::string* value, std::string* error) {
  const std::size_t separator = spec.find('=');
  if (separator == std::string_view::npos || separator == 0 ||
      separator + 1 >= spec.size()) {
    *error = std::string(flag) + " expects NAME=VALUE";
    return false;
  }
  *name = std::string(spec.substr(0, separator));
  *value = std::string(spec.substr(separator + 1));
  return true;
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
    std::map<std::string, server::TtsVoicePreset>* presets,
    std::string* error) {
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

    server::TtsVoicePreset preset;
    std::string decode_error;
    if (!server::DecodeWav(std::as_bytes(std::span<const char>(wav_bytes)),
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

// `--served-model-name` is repeatable for every modality: the first ID is
// primary and the rest are accepted aliases, so llama-swap `aliases:` entries
// can reach the process unchanged (#957).
void AddServedModelNamesOption(ArgParser& parser,
                               std::vector<std::string>* names) {
  parser.AddCustomOption(
      "", "--served-model-name", "NAME",
      "Public API model ID (repeatable; the first is primary)", "Model",
      [names](std::string_view, std::string_view value, std::string* err) {
        if (std::ranges::find(*names, value) != names->end()) {
          *err = "duplicate --served-model-name";
          return false;
        }
        if (!value.empty())
          names->emplace_back(value);
        return true;
      });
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

struct SpeechOptions {
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::size_t context;
  std::vector<std::string> served_model_names;
  std::vector<std::pair<std::string, std::string>> voice_specs;
  std::map<std::string, std::string> voice_text_specs;
  std::map<std::string, std::string> voice_lang_specs;
};

void AddSpeechOptions(ArgParser& parser, bool tts, SpeechOptions* options) {
  parser.AddOption("-m", "--model", "PATH",
                   tts ? "Speech synthesis model (Qwen3-TTS 12Hz 1.7B "
                         "directory, or an extension model's artifact)"
                       : "Speech recognition model (Qwen3-ASR 1.7B "
                         "directory, or an extension model's artifact)",
                   "Model", &options->model);
  parser.AddOption("", "--mmproj", "GGUF",
                   "Audio projector sidecar of models that take one (default: "
                   "the model's own lookup)",
                   "Model", &options->mmproj);
  parser.AddOption("-c", "--context", "N",
                   tts ? "Context capacity (default: 4096)"
                       : "Context capacity per audio chunk (default: 1024)",
                   "Model", &options->context);
  AddServedModelNamesOption(parser, &options->served_model_names);
  if (!tts)
    return;
  parser.AddCustomOption(
      "", "--voice", "NAME=PATH",
      "Register a named Qwen3-TTS Base voice from a reference WAV "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string path;
        if (!SplitNameValue(value, "--voice", &name, &path, err)) {
          return false;
        }
        options->voice_specs.emplace_back(std::move(name), std::move(path));
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-lang", "NAME=LANGUAGE",
      "Language a --voice speaks; used when a request omits 'language' "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string language;
        if (!SplitNameValue(value, "--voice-lang", &name, &language, err)) {
          return false;
        }
        if (!options->voice_lang_specs
                 .emplace(std::move(name), std::move(language))
                 .second) {
          *err = "duplicate --voice-lang name";
          return false;
        }
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-text", "NAME=TEXT|PATH",
      "Reference transcript for a --voice, given inline or as a file path; "
      "defaults to a .txt sidecar beside the WAV (repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string text;
        if (!SplitNameValue(value, "--voice-text", &name, &text, err)) {
          return false;
        }
        if (!options->voice_text_specs.emplace(std::move(name), std::move(text))
                 .second) {
          *err = "duplicate --voice-text name";
          return false;
        }
        return true;
      });
}

struct ImageOptions {
  std::filesystem::path model;
  std::vector<std::string> names;
  server::ImageLoraOptions loras;
};

void AddImageOptions(ArgParser& parser, ImageOptions* options) {
  parser.AddOption("-m", "--model", "DIR",
                   "Image model directory (Diffusers layout)", "Model",
                   &options->model);
  AddServedModelNamesOption(parser, &options->names);
  parser.AddCustomOption(
      "", "--lora", "NAME=PATH",
      "Register a LoRA adapter for the Qwen-Image-2.1 transformer; requests "
      "select it by name (repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string path;
        if (!SplitNameValue(value, "--lora", &name, &path, err)) {
          return false;
        }
        options->loras.files.emplace_back(std::move(name), std::move(path));
        return true;
      });
  parser.AddCustomOption(
      "", "--lora-default", "NAME:SCALE",
      "Apply a registered --lora to requests that omit 'loras' (repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        const std::size_t separator = value.rfind(':');
        float scale = 0;
        if (separator == std::string_view::npos || separator == 0) {
          *err = "--lora-default expects NAME:SCALE";
          return false;
        }
        const auto text = value.substr(separator + 1);
        const auto [end, ec] =
            std::from_chars(text.data(), text.data() + text.size(), scale);
        if (text.empty() || ec != std::errc{} ||
            end != text.data() + text.size()) {
          *err = "--lora-default expects NAME:SCALE";
          return false;
        }
        options->loras.defaults.push_back(
            {std::string(value.substr(0, separator)), scale});
        return true;
      });
}

void AddEmbeddingOptions(ArgParser& parser, std::filesystem::path* model,
                         std::vector<std::string>* served_model_names,
                         std::string* default_prompt_name) {
  parser.AddOption("-m", "--model", "DIR", "EmbeddingGemma 2 model directory",
                   "Model", model);
  AddServedModelNamesOption(parser, served_model_names);
  parser.AddOption("", "--default-prompt-name", "NAME",
                   "Checkpoint prompt for text inputs without prompt_name "
                   "(default: none)",
                   "Model", default_prompt_name);
}

void AddRerankOptions(ArgParser& parser, std::filesystem::path* model,
                      std::vector<std::string>* served_model_names) {
  parser.AddOption("-m", "--model", "DIR", "Reranking model directory", "Model",
                   model);
  AddServedModelNamesOption(parser, served_model_names);
}

void AddDecisionOptions(ArgParser& parser, std::filesystem::path* model,
                        std::filesystem::path* mmproj,
                        std::vector<std::string>* names, std::size_t* context) {
  parser.AddOption("-m", "--model", "PATH", "Decision model artifact", "Model",
                   model);
  parser.AddOption("", "--mmproj", "GGUF",
                   "Image/audio projector sidecar of models that take one",
                   "Model", mmproj);
  AddServedModelNamesOption(parser, names);
  parser.AddOption("-c", "--context", "N",
                   "Longest complete decision prompt (default: 8192)", "Model",
                   context);
}

}  // namespace

void PrintServeHelp(std::string_view program_name,
                    std::string_view subcommand) {
  if (subcommand == "decision") {
    std::filesystem::path model, mmproj;
    std::vector<std::string> names;
    std::size_t context = 8192;
    ArgParser parser(std::string(program_name) + " serve decision",
                     "Serve decision models (/v1/systemone).");
    AddDecisionOptions(parser, &model, &mmproj, &names, &context);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ProviderOptions provider_options(registry, "serve decision",
                                     ext::Capability::kDecision);
    provider_options.Register(parser);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "rerank") {
    std::filesystem::path model;
    std::vector<std::string> names;
    ArgParser parser(std::string(program_name) + " serve rerank",
                     "Serve reranking models (/v1/rerank, /v1/reranking, "
                     "/rerank).");
    AddRerankOptions(parser, &model, &names);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ProviderOptions provider_options(registry, "serve rerank",
                                     ext::Capability::kRerank);
    provider_options.Register(parser);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "image") {
    ImageOptions options;
    ArgParser parser(std::string(program_name) + " serve image",
                     "Serve image generation and editing (Qwen-Image-2.1 or "
                     "an image extension provider).");
    AddImageOptions(parser, &options);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    ProviderOptions provider_options(registry,
                                     std::string(ext::kImageServeCommand),
                                     ext::Capability::kImageGeneration);
    provider_options.Register(parser);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "embedding") {
    std::filesystem::path model;
    std::vector<std::string> names;
    std::string default_prompt_name;
    ArgParser parser(
        std::string(program_name) + " serve embedding",
        "Serve EmbeddingGemma 2 text, image and audio embeddings.");
    AddEmbeddingOptions(parser, &model, &names, &default_prompt_name);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ProviderOptions provider_options(registry, "serve embedding",
                                     ext::Capability::kEmbeddings);
    provider_options.Register(parser);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    gufo::cli::ArgParser parser(
        std::string(program_name) + " serve video",
        "Start the MiniMax H3 text-to-video HTTP generation server.");
    parser.AddOption("-m", "--model", "DIR",
                     "Operator-supplied MiniMax H3 directory", "Model",
                     &video_model);
    parser.AddOption(
        "", "--root", "DIR",
        "Storage root for persistent video jobs (default: video-jobs)",
        "Storage", &video_root);
    parser.AddOption("", "--manifest", "PATH", "Pinned H3 manifest override",
                     "Storage", &video_manifest);
    parser.AddOption("", "--ttl", "SEC",
                     "Completed-artifact TTL in seconds (default: 3600)",
                     "Storage", &video_ttl_seconds);
    std::vector<std::string> video_names;
    AddServedModelNamesOption(parser, &video_names);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "tts" || subcommand == "asr") {
    const bool tts = subcommand == "tts";
    SpeechOptions options{.context = tts ? 4096U : 1024U};
    ArgParser parser(
        std::string(program_name) + " serve " + std::string(subcommand),
        tts ? "Serve Qwen3-TTS speech synthesis."
            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, tts, &options);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ProviderOptions provider_options(registry,
                                     "serve " + std::string(subcommand),
                                     tts ? ext::Capability::kSpeechSynthesis
                                         : ext::Capability::kSpeechRecognition);
    provider_options.Register(parser);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "llm") {
    std::string model;
    std::string served_model_name;
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string preserve_thinking = "auto";
    std::int64_t reasoning_budget = -1;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string vision_model_path;
    std::size_t draft_tokens = 7;
    std::size_t min_draft_tokens = 1;
    // Parsed for the deprecated --prefill-chunk only; never used.
    std::size_t prefill_chunk_tokens = 0;
    std::size_t max_pending_requests = 16;
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    server::TextRunnerRamCacheOptions cache_ram;
    std::filesystem::path cache_disk_directory;
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    bool log_progress = false;
    bool enable_yarn = false;
    std::string trace_path;

    gufo::cli::ArgParser parser(
        std::string(program_name) + " serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");

    // Model & Context
    parser.AddOption("-m", "--model", "PATH",
                     "Path to GGUF model file (required)", "Model", &model);
    parser.AddOption("", "--mmproj", "PATH",
                     "Qwen BF16 vision sidecar (auto-discovered beside model)",
                     "Model", &vision_model_path);
    parser.AddOption("", "--served-model-name", "ID",
                     "Model identifier exposed by the OpenAI API (repeatable; "
                     "the first is primary)",
                     "Model", &served_model_name);
    parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);
    parser.AddFlag("", "--enable-yarn",
                   "Flash-Next: YaRN for --context above the native 262144; "
                   "each session stays native until it holds more than "
                   "262144 tokens",
                   "Model", &enable_yarn);

    // Sampling Defaults
    parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    RegisterSamplingOptions(parser, &sampling_config, "Sampling Defaults", true,
                            true);

    // Reasoning Defaults
    parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    parser.AddOption("", "--preserve-thinking", "MODE",
                     "Replay prior reasoning: on, off, or auto",
                     "Reasoning Defaults", &preserve_thinking);
    parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);

    // Speculative & Hardware
    parser.AddOption("", "--speculative", "MODE",
                     "HTTP draft backend: dspark, dflash2, mtp, or off",
                     "Speculative", &speculative_backend);
    parser.AddOption("", "--dflash-model", "PATH",
                     "Path to Qwen DFlash2 GGUF file", "Speculative",
                     &dflash_model_path);
    parser.AddOption("", "--draft-policy", "POLICY",
                     "Deprecated and ignored: each model sets its draft length",
                     "Speculative", &draft_policy);
    parser.AddOption("", "--dspark-model", "PATH",
                     "Path to DeepSeek V4 Flash DSpark support GGUF file",
                     "Speculative", &dspark_model_path);
    parser.AddOption("", "--mtp-model", "PATH",
                     "Path to the Qwen MTP draft GGUF (Qwen3.8-Flash-Next: the "
                     "mtp-...-shared-*.gguf sidecar)",
                     "Speculative", &mtp_model_path);
    parser.AddOption("-d", "--draft-tokens", "N",
                     "Deprecated and ignored: each model sets its draft length",
                     "Speculative", &draft_tokens);

    parser.AddOption("", "--min-draft-tokens", "N",
                     "Deprecated and ignored: each model sets its draft length",
                     "Speculative", &min_draft_tokens);
    parser.AddOption(
        "", "--prefill-chunk", "N",
        "Deprecated and ignored: prompts beside decoders are split by layers",
        "Scheduling", &prefill_chunk_tokens);
    parser.AddOption("", "--max-pending", "N",
                     "Maximum queued generation requests; 0 rejects when every "
                     "session is busy (default: 16)",
                     "Scheduling", &max_pending_requests);
    parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    parser.AddOption("", "--max-output-bytes", "N",
                     "Maximum generated bytes per request (default: 1048576)",
                     "Scheduling", &max_output_bytes);
    parser.AddOption("", "--max-buffered-output-bytes", "N",
                     "Maximum queued stream bytes per request (default: 65536)",
                     "Scheduling", &max_buffered_output_bytes);
    parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    AddCacheRamOption(parser, &cache_ram);
    parser.AddOption("", "--cache-disk", "DIR",
                     "Opt-in restart-safe continuation cache directory "
                     "(Flash-Next: owned by one process)",
                     "Cache", &cache_disk_directory);
    parser.AddOption("", "--cache-disk-bytes", "N",
                     "Retained disk-cache byte budget (default: " +
                         std::to_string(cache_disk_bytes) + ")",
                     "Cache", &cache_disk_bytes);
    parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 8 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    parser.AddFlag("", "--log-progress",
                   "Log live prefill and decode progress (needs "
                   "--log-level=info or debug)",
                   "Logging", &log_progress);
    parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging", &trace_path);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
    ProviderOptions provider(registry, "serve");
    provider.Register(parser);
    parser.PrintHelp();
    return;
  }

  std::cout
      << "Usage: " << program_name
      << " serve [SERVER_OPTIONS] [COMMAND] [OPTIONS]\n\n"
      << "Start the OpenAI-compatible HTTP server for a specific model "
         "modality.\n\n"
      << "Commands:\n"
      << "  llm       Serve text LLM endpoints (/v1/chat/completions, "
         "/v1/completions) [default]\n"
      << "  video     Serve MiniMax H3 video generation endpoint "
         "(/v1/video/generations)\n"
      << "  image     Serve Qwen-Image-2.1 (/v1/images/generations, "
         "/v1/images/edits)\n"
      << "  tts       Serve Qwen3-TTS speech synthesis (/v1/audio/speech)\n"
      << "  asr       Serve Qwen3-ASR transcription "
         "(/v1/audio/transcriptions)\n"
      << "  embedding Serve EmbeddingGemma 2 text, image and audio embeddings "
         "(/v1/embeddings)\n"
      << "  decision  Serve decision models (/v1/systemone)\n"
      << "  rerank    Serve reranking models (/v1/rerank, /v1/reranking, "
         "/rerank)\n\n"
      << "Server:\n"
      << "  -i, --host <IP>        Bind address (default: 127.0.0.1)\n"
      << "  -p, --port <N>         Port to listen on (default: 8080)\n"
      << "  -j, --sessions <N>     Preallocated GPU request sessions (default: "
         "1)\n"
      << "      --max-connections <N>\n"
      << "                         Maximum simultaneous HTTP connections "
         "(default: 16)\n"
      << "      --max-request-bytes <N>\n"
      << "                         Maximum HTTP request body bytes (default: "
         "8388608)\n"
      << "\nLogging:\n"
      << "      --log-level <LEVEL>\n"
      << "                         " << kLogLevelHelp << "\n"
      << "  -v, --verbose          " << kVerboseHelp << "\n"
      << "\nGeneral:\n"
      << "  -h, --help             Print help\n";
}

int RunServe(std::span<const char* const> args) {
  (void)std::setvbuf(stdout, nullptr, _IONBF, 0);
  (void)std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  // An exception that escapes a load path terminates without unwinding, so no
  // destructor reports it and the process exits with an empty log. Naming the
  // reason here is the difference between a diagnosable failure and a server
  // that simply vanished after event=load_started.
  ReportTerminationReason();
  InstallFatalSignalReporter();

  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);

  std::string host = "127.0.0.1";
  if (const char* env_host = std::getenv("HOST");
      env_host != nullptr && *env_host != '\0') {
    host = env_host;
  }

  int port = 8080;
  if (const char* env_port = std::getenv("PORT");
      env_port != nullptr && *env_port != '\0') {
    const std::string_view sv(env_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      port = parsed_port;
    }
  }

  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(8) * 1024 * 1024;
  ServerLogOptions log_options;

  // Identify the modality only after leading server options. The selected
  // parser consumes every option together, so --served-model-name -v and
  // --model audio cannot be mistaken for server flags or subcommands.
  ArgParser server_parser("gufo serve");
  const auto add_server_options = [&](ArgParser& parser,
                                      bool include_sessions = true) {
    AddServerOptions(parser, &host, &port,
                     include_sessions ? &session_count : nullptr,
                     &max_connections, &max_request_body_bytes, &log_options);
  };
  add_server_options(server_parser);
  std::string subcommand = "llm";
  std::vector<const char*> sub_args(args.begin(), args.end());
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const auto equals = arg.find('=');
    const auto* option = server_parser.FindOption(arg.substr(0, equals));
    if (option != nullptr) {
      if (!option->is_flag && equals == std::string_view::npos) {
        ++i;
      }
      continue;
    }
    if (arg == "llm" || arg == "video" || (arg == "tts" || arg == "asr") ||
        arg == "image" || arg == "embedding" || arg == "decision" ||
        arg == "rerank") {
      subcommand = arg;
      sub_args.erase(sub_args.begin() + static_cast<std::ptrdiff_t>(i));
    } else if (arg == "--help" || arg == "-h" || arg == "help") {
      const std::string_view topic =
          arg == "help" && i + 1 < args.size() ? args[i + 1] : "";
      if (!topic.empty() && topic != "llm" && topic != "video" &&
          topic != "tts" && topic != "asr" && topic != "image" &&
          topic != "embedding" && topic != "decision" && topic != "rerank") {
        std::cerr << "Error: unknown serve command '" << topic << "'\n";
        return 2;
      }
      PrintServeHelp("gufo", topic);
      return 0;
    }
    break;
  }
  // Hardware queues are claimed on the first HIP dispatch and held for the
  // lifetime of the process, so the budget is decided once per invocation,
  // after the modality parser has armed the log threshold and before any
  // model loads. It lives in `prepare_server_options` so the emitted
  // `queue_budget` line already obeys `--log-level`. Help output loads nothing
  // and returns before that point.

  // Queue cap a speech provider declares in its metadata; zero keeps the
  // modality default. Set by the speech branch before prepare_server_options.
  std::uint32_t provider_hardware_queues = 0;
  const auto prepare_server_options = [&] {
    if (!gufo::server::IsListenAddress(host)) {
      std::cerr << "Error: --host must be an IPv4 or IPv6 address\n";
      return false;
    }
    if (port < 0 || port > 65535) {
      std::cerr << "Error: --port must be between 0 and 65535\n";
      return false;
    }
    if (session_count == 0 || max_connections == 0 ||
        max_request_body_bytes == 0) {
      std::cerr << "Error: server limits must be positive\n";
      return false;
    }
    // Arm verbosity here: this runs after every server option is parsed and
    // before the first loader, cache or HTTP line is written, so one call sets
    // the level for all modalities. `-v/--verbose` is shorthand for
    // `--log-level=debug`, so the two spellings together are a conflict to
    // report, not a precedence to resolve silently.
    if (log_options.verbose && log_options.level.has_value()) {
      std::cerr << "Error: --verbose is shorthand for --log-level=debug, so "
                   "it cannot combine with --log-level\n";
      return false;
    }
    const server::LogLevel resolved =
        log_options.verbose
            ? server::LogLevel::kDebug
            : log_options.level.value_or(server::LogLevel::kInfo);
    server::Logger::SetLevel(resolved);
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
    server::Logger::Info("gpu",
                         diagnostics::DescribeQueuePlan(subcommand, plan));
    if (plan.may_exceed_budget) {
      server::Logger::Warn("gpu", diagnostics::DescribeQueuePressure(plan));
    }
    // Which part this process is actually driving. The queue plan above and
    // the text cache identity below both key on the architecture, so the
    // resolved device belongs in the boot log next to them, before any model
    // opens. gfx1150 and gfx1151 share an instruction set but not a memory
    // subsystem, and printing only the family would hide that distinction
    // from the one record an operator reads when a run looks unexpectedly slow.
    server::Logger::Info("gpu",
                         "event=device arch=" + hip::DeviceDescription());
    // Deliberately emitted before the model opens: a load that fails or hangs
    // never reaches the INFO `event=listening` banner in HttpServer::run, so
    // this is the only record of the resolved options and the armed threshold.
    // The overlap on the listener limits is intentional: the two lines mark
    // different points in the lifecycle at different tiers, so neither can
    // replace the other.
    const std::string options_line =
        "event=options host=" + host + " port=" + std::to_string(port) +
        " max_connections=" + std::to_string(max_connections) +
        " max_request_bytes=" + std::to_string(max_request_body_bytes) +
        " log_level=" + std::string(server::LogLevelName(resolved));
    server::Logger::Debug("server", options_line);
    return true;
  };
  std::string parse_err;

  std::shared_ptr<server::InferenceBackend> backend;
  std::shared_ptr<server::VideoJobService> video_jobs;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> images;
  std::shared_ptr<server::EmbeddingService> embeddings;
  std::shared_ptr<server::DecisionService> decisions;
  std::shared_ptr<server::RerankService> rerank;

  if (subcommand == "rerank") {
    std::filesystem::path model;
    std::vector<std::string> names;
    ArgParser parser("gufo serve rerank",
                     "Serve reranking models (/v1/rerank, /v1/reranking, "
                     "/rerank).");
    AddRerankOptions(parser, &model, &names);
    add_server_options(parser, false);
    ProviderOptions declared_options(registry, "serve rerank",
                                     ext::Capability::kRerank);
    declared_options.Register(parser);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "rerank");
      return 0;
    }
    ext::ParsedOptions provider_options;
    try {
      provider_options = declared_options.Parse();
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for rerank server\n";
      return 2;
    }
    ModelLoadLog load_log("rerank", model);
    try {
      rerank =
          std::make_shared<server::RerankService>(server::RerankServiceOptions{
              .model_root = model,
              .provider_options = std::move(provider_options),
              .validate_model = true,
              .model_id = names.empty() ? std::string() : names.front(),
              .model_aliases = ModelAliases(names),
              .runner = {},
          });
    } catch (const std::exception& error) {
      std::cerr << "Error loading rerank model: " << error.what() << '\n';
      return 1;
    }
    if (!rerank->ready()) {
      std::cerr << "Error enabling rerank service: "
                << rerank->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete("model=" + rerank->model_id());
  } else if (subcommand == "decision") {
    std::filesystem::path model, mmproj;
    std::vector<std::string> names;
    std::size_t context = 8192;
    ArgParser parser("gufo serve decision",
                     "Serve decision models (/v1/systemone).");
    AddDecisionOptions(parser, &model, &mmproj, &names, &context);
    add_server_options(parser, false);
    ProviderOptions declared_options(registry, "serve decision",
                                     ext::Capability::kDecision);
    declared_options.Register(parser);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "decision");
      return 0;
    }
    ext::ParsedOptions provider_options;
    try {
      provider_options = declared_options.Parse();
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty() || context == 0) {
      std::cerr << "Error: --model and a positive --context are required for "
                   "decision server\n";
      return 2;
    }
    ModelLoadLog load_log("decision", model);
    std::string error;
    decisions =
        server::CreateDecisionService({.model_root = model.string(),
                                       .projector_path = mmproj.string(),
                                       .maximum_context_tokens = context,
                                       .provider_options = provider_options},
                                      PrimaryModelName(names), &error);
    if (!decisions) {
      std::cerr << "Error loading decision model: " << error << '\n';
      return 1;
    }
    decisions->model_aliases = ModelAliases(names);
    load_log.Complete("model=" + decisions->model_id +
                      " context_tokens=" + std::to_string(context));
  } else if (subcommand == "embedding") {
    std::filesystem::path model;
    std::vector<std::string> names;
    std::string default_prompt_name;
    ArgParser parser(
        "gufo serve embedding",
        "Serve EmbeddingGemma 2 text, image and audio embeddings.");
    AddEmbeddingOptions(parser, &model, &names, &default_prompt_name);
    add_server_options(parser, false);
    ProviderOptions declared_options(registry, "serve embedding",
                                     ext::Capability::kEmbeddings);
    declared_options.Register(parser);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "embedding");
      return 0;
    }
    ext::ParsedOptions provider_options;
    try {
      provider_options = declared_options.Parse();
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for embedding server\n";
      return 2;
    }
    ModelLoadLog load_log("embedding_gemma2", model);
    std::map<std::string, std::string> prompts;
    std::string prompts_error;
    if (!server::LoadSentenceTransformerPrompts(model, &prompts,
                                                &prompts_error)) {
      std::cerr << "Error: " << prompts_error << '\n';
      return 1;
    }
    try {
      embeddings = std::make_shared<server::EmbeddingService>(
          server::EmbeddingServiceOptions{
              .model_root = model,
              .provider_options = std::move(provider_options),
              .validate_model = true,
              .model_id = names.empty() ? "embeddinggemma-2" : names.front(),
              .model_aliases = ModelAliases(names),
              .prompts = std::move(prompts),
              .default_prompt_name = default_prompt_name,
              .runner = {},
          });
    } catch (const std::exception& error) {
      std::cerr << "Error loading EmbeddingGemma 2: " << error.what() << '\n';
      return 1;
    }
    if (!embeddings->ready()) {
      std::cerr << "Error enabling EmbeddingGemma 2 service: "
                << embeddings->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete(
        "model=" + embeddings->model_id() + " context_tokens=" +
        std::to_string(server::EmbeddingService::kMaxInputTokens));
  } else if (subcommand == "image") {
    ImageOptions options;
    ArgParser parser("gufo serve image",
                     "Serve image generation and editing (Qwen-Image-2.1 or "
                     "an image extension provider).");
    AddImageOptions(parser, &options);
    // Edits accept up to 20 MiB of reference images; the 8 MiB default
    // rejected an 8-reference edit with 413. A leading --max-request-bytes
    // keeps its value.
    if (max_request_body_bytes == static_cast<std::size_t>(8) * 1024 * 1024)
      max_request_body_bytes = 32ULL << 20;
    add_server_options(parser, false);
    ProviderOptions declared_options(registry,
                                     std::string(ext::kImageServeCommand),
                                     ext::Capability::kImageGeneration);
    declared_options.Register(parser);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "image");
      return 0;
    }
    ext::ParsedOptions provider_options;
    try {
      provider_options = declared_options.Parse();
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (options.model.empty()) {
      std::cerr << "Error: --model <DIR> is required for image server\n";
      return 2;
    }
    // Adapter names and defaults are usage errors: report them before the
    // runner loads any weights.
    try {
      server::ValidateLoraOptions(options.loras);
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    // Selection reads only the probe's metadata, so option errors (another
    // provider's option, a missing sidecar path) stop before any weights load.
    const ext::ImageProvider* provider = nullptr;
    try {
      provider = &server::SelectImageProvider(registry, options.model,
                                              provider_options);
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    } catch (const std::exception& error) {
      std::cerr << "Error loading image model: " << error.what() << '\n';
      return 1;
    }
    std::string kind = provider->id;
    std::ranges::replace(kind, '-', '_');
    ModelLoadLog load_log(kind, options.model);
    try {
      images = std::make_shared<server::ImageService>(
          server::CreateImageRunner(*provider, options.model, provider_options),
          options.names.empty() ? (provider->id == "qwen-image-21" ||
                                           provider->id == "qwen-image-2.1"
                                       ? "Qwen-Image-2.1"
                                       : provider->id)
                                : options.names.front(),
          ModelAliases(options.names), options.loras);
    } catch (const std::exception& error) {
      std::cerr << "Error loading image model " << provider->id << ": "
                << error.what() << '\n';
      return 1;
    }
    std::string loaded = "model=" + images->model_id() +
                         " provider=" + provider->id +
                         " weights=mapped upload=on_demand";
    if (!options.loras.files.empty())
      loaded += " loras=" + std::to_string(options.loras.files.size());
    load_log.Complete(loaded);
  } else if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    gufo::cli::ArgParser video_parser(
        "gufo serve video", "Start the MiniMax H3 video generation server.");
    video_parser.AddOption("-m", "--model", "DIR",
                           "Operator-supplied MiniMax H3 directory", "Model",
                           &video_model);
    video_parser.AddOption("", "--root", "DIR",
                           "Storage root for persistent video jobs", "Storage",
                           &video_root);
    video_parser.AddOption("", "--manifest", "PATH",
                           "Pinned H3 manifest override", "Storage",
                           &video_manifest);
    video_parser.AddOption("", "--ttl", "SEC",
                           "Completed-artifact TTL in seconds", "Storage",
                           &video_ttl_seconds);
    std::vector<std::string> video_names;
    AddServedModelNamesOption(video_parser, &video_names);

    add_server_options(video_parser);
    if (!video_parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("gufo", "video");
      return 2;
    }
    if (video_parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "video");
      return 0;
    }
    if (!prepare_server_options()) {
      return 2;
    }

    if (video_ttl_seconds == 0 ||
        video_ttl_seconds >
            static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
      std::cerr << "Error: --ttl must be a positive duration\n";
      return 2;
    }

    if (video_model.empty()) {
      std::cerr << "Error: --model <DIR> is required for video server\n";
      PrintServeHelp("gufo", "video");
      return 2;
    }

    ModelLoadLog load_log("video_inventory", video_model);
    video_jobs = std::make_shared<server::VideoJobService>(
        server::VideoJobServiceOptions{
            .model_root = video_model,
            .source_manifest = video_manifest,
            .storage_root = video_root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(video_ttl_seconds)),
            // Video's canonical names select presets, so every supplied
            // name is an accepted alias of the root minimax-h3 (#957).
            .model_aliases = video_names,
            .validate_model_inventory = true,
            .id_factory = {},
            .now = {},
            .runner = {},
        });
    if (!video_jobs->ready()) {
      std::cerr << "Error enabling MiniMax H3 video service: "
                << video_jobs->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete(
        "model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy", false);
  } else if (subcommand == "tts" || subcommand == "asr") {
    const bool is_tts = subcommand == "tts";
    SpeechOptions options{.context = is_tts ? 4096U : 1024U};
    ArgParser parser("gufo serve " + subcommand,
                     is_tts ? "Serve Qwen3-TTS speech synthesis."
                            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, is_tts, &options);
    add_server_options(parser, false);
    ProviderOptions declared_options(registry, "serve " + subcommand,
                                     is_tts
                                         ? ext::Capability::kSpeechSynthesis
                                         : ext::Capability::kSpeechRecognition);
    declared_options.Register(parser);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("gufo", subcommand);
      return 0;
    }
    ext::ParsedOptions provider_options;
    try {
      provider_options = declared_options.Parse();
    } catch (const std::invalid_argument& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    // The queue cap is fixed by the first HIP dispatch, so the provider is
    // found here from the model files alone, by the probe the service runs to
    // select it.
    if (!options.model.empty()) {
      const std::string model_root = options.model.string();
      std::string provider_id;
      if (is_tts) {
        if (const auto* found = ext::ProbeTtsProvider(model_root))
          provider_id = found->id;
      } else if (const auto* found = ext::ProbeAsrProvider(model_root)) {
        provider_id = found->id;
      }
      for (const auto& info : registry.Providers()) {
        if (!provider_id.empty() && info.id == provider_id)
          provider_hardware_queues = info.hardware_queues;
      }
    }
    if (!prepare_server_options())
      return 2;
    if (options.model.empty()) {
      std::cerr << "Error: --model <DIR> is required for " << subcommand
                << " server\n";
      return 2;
    }
    if (options.context < (is_tts ? 1U : 32U)) {
      std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
                << '\n';
      return 2;
    }
    ModelLoadLog load_log(subcommand, options.model);
    if (is_tts) {
      std::map<std::string, server::TtsVoicePreset> voice_presets;
      if (!BuildVoicePresets(options.voice_specs, options.voice_text_specs,
                             options.voice_lang_specs, &voice_presets,
                             &parse_err)) {
        std::cerr << "Error: " << parse_err << '\n';
        return 2;
      }
      try {
        tts = std::make_shared<server::TtsService>(server::TtsServiceOptions{
            .model_root = options.model,
            .projector_path = options.mmproj,
            .provider_options = provider_options,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = PrimaryModelName(options.served_model_names),
            .model_aliases = ModelAliases(options.served_model_names),
            .voices = {},
            .voice_presets = std::move(voice_presets),
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
        return 1;
      }
      if (!tts->ready()) {
        std::cerr << "Error enabling Qwen3-TTS service: "
                  << tts->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + tts->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    } else {
      try {
        asr = std::make_shared<server::AsrService>(server::AsrServiceOptions{
            .model_root = options.model,
            .projector_path = options.mmproj,
            .provider_options = provider_options,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = PrimaryModelName(options.served_model_names),
            .model_aliases = ModelAliases(options.served_model_names),
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
        return 1;
      }
      if (!asr->ready()) {
        std::cerr << "Error enabling Qwen3-ASR service: "
                  << asr->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + asr->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    }
  } else {
    // Default to LLM server
    std::string model;
    std::vector<std::string> served_model_names;
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string preserve_thinking = "auto";
    std::int64_t reasoning_budget = -1;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string vision_model_path;
    std::size_t draft_tokens = 7;
    std::size_t min_draft_tokens = 1;
    // Parsed for the deprecated --prefill-chunk only; never used.
    std::size_t prefill_chunk_tokens = 0;
    std::size_t max_pending_requests = 16;
    // Defaults to --max-pending after parsing unless supplied.
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    server::TextRunnerRamCacheOptions cache_ram;
    std::filesystem::path cache_disk_directory;
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    bool log_progress = false;
    bool enable_yarn = false;
    std::string trace_path;

    gufo::cli::ArgParser llm_parser(
        "gufo serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");
    llm_parser.AddOption("-m", "--model", "PATH",
                         "Path to GGUF model file (required)", "Model", &model);
    llm_parser.AddOption(
        "", "--mmproj", "PATH",
        "Qwen BF16 vision sidecar (auto-discovered beside model)", "Model",
        &vision_model_path);
    llm_parser.AddCustomOption(
        "", "--served-model-name", "ID",
        "Model identifier exposed by the OpenAI API (repeatable; the first "
        "is primary)",
        "Model",
        [&served_model_names](std::string_view, std::string_view value,
                              std::string* err) {
          if (std::ranges::find(served_model_names, value) !=
              served_model_names.end()) {
            *err = "duplicate --served-model-name";
            return false;
          }
          if (!value.empty())
            served_model_names.emplace_back(value);
          return true;
        });
    llm_parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);
    llm_parser.AddFlag("", "--enable-yarn",
                       "Flash-Next: YaRN for --context above the native "
                       "262144; each session stays native until it holds more "
                       "than 262144 tokens",
                       "Model", &enable_yarn);
    llm_parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    RegisterSamplingOptions(llm_parser, &sampling_config, "Sampling Defaults",
                            true, true);
    llm_parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    llm_parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    llm_parser.AddOption("", "--preserve-thinking", "MODE",
                         "Replay prior reasoning: on, off, or auto",
                         "Reasoning Defaults", &preserve_thinking);
    llm_parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);
    llm_parser.AddOption("", "--speculative", "MODE",
                         "HTTP draft backend: dspark, dflash2, mtp, or off",
                         "Speculative", &speculative_backend);
    llm_parser.AddOption("", "--dflash-model", "PATH",
                         "Path to Qwen DFlash2 GGUF file", "Speculative",
                         &dflash_model_path);
    llm_parser.AddOption(
        "", "--draft-policy", "POLICY",
        "Deprecated and ignored: each model sets its draft length",
        "Speculative", &draft_policy);
    llm_parser.AddOption("", "--dspark-model", "PATH",
                         "Path to DeepSeek V4 Flash DSpark support GGUF file",
                         "Speculative", &dspark_model_path);
    llm_parser.AddOption(
        "", "--mtp-model", "PATH",
        "Path to the Qwen MTP draft GGUF (Qwen3.8-Flash-Next: the "
        "mtp-...-shared-*.gguf sidecar)",
        "Speculative", &mtp_model_path);
    llm_parser.AddOption(
        "-d", "--draft-tokens", "N",
        "Deprecated and ignored: each model sets its draft length",
        "Speculative", &draft_tokens);

    llm_parser.AddOption(
        "", "--min-draft-tokens", "N",
        "Deprecated and ignored: each model sets its draft length",
        "Speculative", &min_draft_tokens);
    llm_parser.AddOption(
        "", "--prefill-chunk", "N",
        "Deprecated and ignored: prompts beside decoders are split by layers",
        "Scheduling", &prefill_chunk_tokens);
    llm_parser.AddOption(
        "", "--max-pending", "N",
        "Maximum queued generation requests; 0 rejects when every "
        "session is busy (default: 16)",
        "Scheduling", &max_pending_requests);
    llm_parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    llm_parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    llm_parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    llm_parser.AddOption(
        "", "--max-output-bytes", "N",
        "Maximum generated bytes per request (default: 1048576)", "Scheduling",
        &max_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-bytes", "N",
        "Maximum queued stream bytes per request (default: 65536)",
        "Scheduling", &max_buffered_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    AddCacheRamOption(llm_parser, &cache_ram);
    llm_parser.AddOption("", "--cache-disk", "DIR",
                         "Opt-in restart-safe continuation cache directory "
                         "(Flash-Next: owned by one process)",
                         "Cache", &cache_disk_directory);
    llm_parser.AddOption("", "--cache-disk-bytes", "N",
                         "Retained disk-cache byte budget (default: " +
                             std::to_string(cache_disk_bytes) + ")",
                         "Cache", &cache_disk_bytes);
    llm_parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 8 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    llm_parser.AddFlag("", "--log-progress",
                       "Log live prefill and decode progress (needs "
                       "--log-level=info or debug)",
                       "Logging", &log_progress);
    llm_parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging",
                         &trace_path);

    add_server_options(llm_parser);
    ProviderOptions provider_options(registry, "serve");
    provider_options.Register(llm_parser);
    if (!llm_parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("gufo", "llm");
      return 2;
    }
    if (llm_parser.IsHelpRequested()) {
      PrintServeHelp("gufo", "llm");
      return 0;
    }
    if (!llm_parser.WasSupplied("--max-pending-per-client")) {
      max_pending_requests_per_client = max_pending_requests;
    }
    if (!prepare_server_options()) {
      return 2;
    }
    // Every text runner declares a scheduling profile and the host splits
    // prompt passes beside decoders by layers.
    if (llm_parser.WasSupplied("--prefill-chunk")) {
      server::Logger::Warn(
          "scheduling",
          "event=deprecated_option option=--prefill-chunk action=ignored "
          "reason=layered_prefill");
    }
    // Each model sets its draft settings (TextSpeculativeDefaults).
    for (const char* option :
         {"--draft-tokens", "--min-draft-tokens", "--draft-policy"}) {
      if (llm_parser.WasSupplied(option)) {
        server::Logger::Warn("speculative",
                             std::string("event=deprecated_option option=") +
                                 option + " action=ignored reason=model_owned");
      }
    }
    // Progress lines are INFO-tier. Under a quieter threshold `--log-progress`
    // would be accepted and then silently discarded, so reject the combination
    // instead of ignoring an option the caller asked for.
    if (log_progress && !server::Logger::Enabled(server::LogLevel::kInfo)) {
      std::cerr << "Error: --log-progress needs --log-level=info or "
                   "--log-level=debug\n";
      return 2;
    }
    // Opened before the model loads, so an unwritable path fails at once
    // instead of after the weights are resident.
    if (!trace_path.empty()) {
      if (const auto error = server::Trace::Open(trace_path)) {
        std::cerr << "Error: cannot open --trace file '" << trace_path
                  << "': " << *error << "\n";
        return 2;
      }
      server::Logger::Warn("trace",
                           "event=trace_enabled path=" + trace_path +
                               " content=prompts,generated_text,replies");
    }
    sampling::SamplingConfig validated_sampling;
    const bool sampling_valid = !server::ParseSamplingConfig(
        json::Value::object(), sampling_config, &validated_sampling);
    if (max_tokens < -1 || max_tokens == 0 ||
        max_tokens > std::numeric_limits<std::uint32_t>::max() ||
        max_pending_requests_per_client > max_pending_requests ||
        max_output_bytes == 0 || max_buffered_output_bytes == 0 ||
        max_buffered_output_bytes_total == 0 ||
        (!cache_disk_directory.empty() && cache_disk_bytes == 0) ||
        request_timeout_ms > static_cast<std::uint64_t>(
                                 std::chrono::milliseconds::max().count()) ||
        stall_timeout_ms > static_cast<std::uint64_t>(
                               std::chrono::milliseconds::max().count()) ||
        (stall_timeout_ms != 0 && stall_timeout_ms < kMinStallTimeoutMs) ||
        !sampling_valid) {
      std::cerr << "Error: sampling and scheduling limits are invalid\n";
      return 2;
    }
    auto reasoning_defaults = ResolveReasoningDefaults(
        reasoning_mode, reasoning_effort, preserve_thinking, &parse_err);
    if (!reasoning_defaults.has_value()) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    if (reasoning_budget < -1) {
      std::cerr << "Error: --reasoning-budget must be -1 or nonnegative\n";
      return 2;
    }
    if (reasoning_budget >= 0)
      reasoning_defaults->budget_tokens =
          static_cast<std::size_t>(reasoning_budget);

    server::TextSpeculativeConfig speculative_config;
    if (speculative_backend.empty() && !dspark_model_path.empty()) {
      speculative_backend = "dspark";
    }
    if (speculative_backend.empty() || speculative_backend == "off") {
      speculative_config.backend = server::TextSpeculativeBackend::kDisabled;
    } else if (speculative_backend == "dflash2") {
      speculative_config.backend = server::TextSpeculativeBackend::kDFlash;
    } else if (speculative_backend == "dspark") {
      speculative_config.backend = server::TextSpeculativeBackend::kDSpark;
    } else if (speculative_backend == "mtp") {
      speculative_config.backend = server::TextSpeculativeBackend::kMtp;
    } else {
      std::cerr << "Error: speculative backend '" << speculative_backend
                << "' is not supported by the HTTP server\n";
      return 2;
    }
    try {
      provider_options.Parse();
    } catch (const std::invalid_argument& exception) {
      std::cerr << "Error: " << exception.what() << '\n';
      return 2;
    }
    // A missing draft model is the runner's to reject: a checkpoint may carry
    // its own draft.
    speculative_config.draft_model_path =
        speculative_config.backend == server::TextSpeculativeBackend::kDSpark
            ? dspark_model_path
        : speculative_config.backend == server::TextSpeculativeBackend::kMtp
            ? mtp_model_path
            : dflash_model_path;
    if (model.empty()) {
      std::cerr << "Error: --model <PATH> is required\n";
      return 2;
    }
    std::string err;
    ModelLoadLog load_log("text", model);
    server::TextSpeculativeConfig loaded_speculative = speculative_config;
    // A provider that declares `serving.hip: false` drives the GPU through its
    // own runtime, which cannot share the device with HIP in one process: the
    // server then makes no HIP call at all.
    bool provider_uses_hip = true;
    backend = std::make_shared<server::InferenceBackend>();
    // The disk snapshot tier is walked during load, which can take minutes.
    // Answer 503 `Loading model` on the port meanwhile, as llama-server does,
    // so supervisors see a loading server rather than a refused connection.
    server::LoadingResponder loading(host, port);
    const bool load_ok = backend->load(
        model, &err, max_context, session_count,
        server::TextSchedulerPolicy{
            .max_pending_requests = max_pending_requests,
            .max_pending_requests_per_client = max_pending_requests_per_client,
            .max_output_bytes_per_request = max_output_bytes,
            .max_buffered_output_bytes_per_request = max_buffered_output_bytes,
            .max_buffered_output_bytes_total = max_buffered_output_bytes_total,
            .request_timeout =
                std::chrono::milliseconds{
                    static_cast<std::chrono::milliseconds::rep>(
                        request_timeout_ms)},
            .stall_timeout =
                std::chrono::milliseconds{
                    static_cast<std::chrono::milliseconds::rep>(
                        stall_timeout_ms)},
            .log_progress = log_progress,
        },
        speculative_config,
        server::TextDiskCacheConfig{
            .directory = cache_disk_directory,
            .capacity_bytes = cache_disk_bytes,
            .staging_capacity_bytes = cache_disk_staging_bytes,
            .model_artifact_fingerprint = {},
        },
        vision_model_path, cache_ram, enable_yarn,
        [&](const ext::TextProvider& provider, const core::GgufReader*,
            ext::TextRunnerOptions* options, std::string* error) {
          try {
            options->provider_options = provider_options.Select(provider.id);
            for (const auto& info : registry.Providers()) {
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
      std::cerr << "Error loading model '" << model << "': " << err << "\n";
      return 1;
    }
    backend->set_model_ids(std::move(served_model_names));
    // As `gufo --version` prints it; CMake defines both for this target.
    backend->set_served_artifact(model,
                                 GUFO_RELEASE_VERSION " (" GUFO_REVISION ")");
    backend->set_sampling_defaults(
        max_tokens < 0 ? 0 : static_cast<std::size_t>(max_tokens),
        sampling_config, SamplingOptionsSupplied(llm_parser));
    backend->set_reasoning_defaults(*reasoning_defaults);
    const auto effective_sampling =
        backend->sampling_defaults().Resolve(reasoning_defaults->enabled);
    server::ChatRequest default_request;
    default_request.reasoning = *reasoning_defaults;
    const auto initial_output = backend->initial_output_state(default_request);
    std::ostringstream sampling_log;
    sampling_log << "event=defaults thinking="
                 << (initial_output == server::TextGenerationBackend::
                                           InitialOutputState::kReasoning
                         ? "on"
                     : server::TextGenerationBackend::IsContent(initial_output)
                         ? "off"
                         : "auto")
                 << " temperature=" << effective_sampling.temperature
                 << " top_k=" << effective_sampling.top_k
                 << " top_p=" << effective_sampling.top_p
                 << " min_p=" << effective_sampling.min_p
                 << " min_keep=" << effective_sampling.min_keep
                 << " seed=" << effective_sampling.seed
                 << " repeat_penalty=" << effective_sampling.repeat_penalty
                 << " repeat_last_n=" << effective_sampling.repeat_last_n
                 << " frequency_penalty="
                 << effective_sampling.frequency_penalty
                 << " presence_penalty=" << effective_sampling.presence_penalty;
    server::Logger::Info("sampling", sampling_log.str());
    const char* speculation =
        speculative_config.backend == server::TextSpeculativeBackend::kDFlash
            ? "dflash2"
        : speculative_config.backend == server::TextSpeculativeBackend::kDSpark
            ? "dspark"
        : speculative_config.backend == server::TextSpeculativeBackend::kMtp
            ? "mtp"
            : "off";
    std::string served_names;
    if (const auto ids = backend->model_ids(); ids.size() > 1) {
      served_names = " served_names=" + ids.front();
      for (std::size_t i = 1; i < ids.size(); ++i)
        served_names += "," + ids[i];
    }
    load_log.Complete(
        "model=" + backend->model_id() +
            " sessions=" + std::to_string(session_count) +
            " context_tokens=" + std::to_string(backend->max_context()) +
            " speculative=" + speculation + " draft_limit=" +
            std::to_string(loaded_speculative.max_draft_tokens) +
            (loaded_speculative.draft_policy.empty()
                 ? std::string()
                 : " draft_policy=" + loaded_speculative.draft_policy) +
            " disk_cache=" +
            (cache_disk_directory.empty() ? "off" : "enabled") + served_names,
        provider_uses_hip);
  }

  // run() joins every request thread, so no hook call outlives it.
  std::atomic<bool> device_lost{false};
  server::HttpServer server(
      host, port, backend, video_jobs, tts, asr,
      server::HttpServerOptions{
          .max_request_body_bytes = max_request_body_bytes,
          .max_connections = max_connections,
          .keep_alive = true,
          .on_device_lost =
              [&device_lost] {
                device_lost.store(true);
                ShutdownAfterDeviceLoss();
              },
      },
      images, embeddings, decisions, rerank);
  std::string err;
  if (!server.start(&err)) {
    std::cerr << "Error starting HTTP server: " << err << "\n";
    return 1;
  }
  // Releasing model state on a lost device crashes; the kernel reclaims it.
  // The backend is checked as well: an external SIGTERM can stop the server
  // after the scheduler records the loss but before a request fires the hook.
  const auto exit_if_device_lost = [&device_lost, &backend] {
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
  return 0;
}

}  // namespace gufo::cli
