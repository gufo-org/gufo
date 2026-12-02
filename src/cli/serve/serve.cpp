#include "src/cli/serve/serve.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/cli/arg_parser.hpp"
#include "src/cli/provider_options.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/video/video.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_launch.hpp"

// `gufo serve`: options, help and the modality subcommands. The parsed values
// become a server::ServeConfig; src/serving/launch validates them, loads the
// model and runs the server.

namespace gufo::cli {
namespace {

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

void AddSpeechOptions(ArgParser& parser, bool tts,
                      server::SpeechServeConfig* options) {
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

void AddImageOptions(ArgParser& parser, server::ImageServeConfig* options) {
  parser.AddOption("-m", "--model", "DIR",
                   "Image model directory (Diffusers layout)", "Model",
                   &options->model);
  AddServedModelNamesOption(parser, &options->served_model_names);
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
    server::ImageServeConfig options;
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
    server::SpeechServeConfig options;
    options.tts = tts;
    options.context = tts ? 4096U : 1024U;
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
  server::PrepareServeProcess();

  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);

  server::ServeConfig config;
  server::ServeServerConfig& server_config = config.server;
  if (const char* env_host = std::getenv("HOST");
      env_host != nullptr && *env_host != '\0') {
    server_config.host = env_host;
  }

  if (const char* env_port = std::getenv("PORT");
      env_port != nullptr && *env_port != '\0') {
    const std::string_view sv(env_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      server_config.port = parsed_port;
    }
  }

  ServerLogOptions log_options;

  // Identify the modality only after leading server options. The selected
  // parser consumes every option together, so --served-model-name -v and
  // --model audio cannot be mistaken for server flags or subcommands.
  ArgParser server_parser("gufo serve");
  const auto add_server_options = [&](ArgParser& parser,
                                      bool include_sessions = true) {
    AddServerOptions(parser, &server_config.host, &server_config.port,
                     include_sessions ? &server_config.session_count : nullptr,
                     &server_config.max_connections,
                     &server_config.max_request_body_bytes, &log_options);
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
  std::string parse_err;

  // Hands the parsed modality to src/serving/launch, which validates every
  // value, loads the model and serves until shutdown.
  const auto run_server = [&](server::ServeModalityConfig modality,
                              const ProviderOptions* declared) {
    server_config.verbose = log_options.verbose;
    server_config.log_level = log_options.level;
    if (declared != nullptr) {
      config.provider_options = {.command = declared->command(),
                                 .tokens = declared->tokens()};
    }
    config.modality = std::move(modality);
    const auto result = server::RunServer(registry, std::move(config));
    if (result.print_usage) {
      PrintServeHelp("gufo", subcommand);
    }
    return result.exit_code;
  };

  if (subcommand == "rerank") {
    server::RerankServeConfig rerank;
    ArgParser parser("gufo serve rerank",
                     "Serve reranking models (/v1/rerank, /v1/reranking, "
                     "/rerank).");
    AddRerankOptions(parser, &rerank.model, &rerank.served_model_names);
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
    return run_server(std::move(rerank), &declared_options);
  }
  if (subcommand == "decision") {
    server::DecisionServeConfig decision;
    ArgParser parser("gufo serve decision",
                     "Serve decision models (/v1/systemone).");
    AddDecisionOptions(parser, &decision.model, &decision.mmproj,
                       &decision.served_model_names, &decision.context);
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
    return run_server(std::move(decision), &declared_options);
  }
  if (subcommand == "embedding") {
    server::EmbeddingServeConfig embedding;
    ArgParser parser(
        "gufo serve embedding",
        "Serve EmbeddingGemma 2 text, image and audio embeddings.");
    AddEmbeddingOptions(parser, &embedding.model, &embedding.served_model_names,
                        &embedding.default_prompt_name);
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
    return run_server(std::move(embedding), &declared_options);
  }
  if (subcommand == "image") {
    server::ImageServeConfig image;
    ArgParser parser("gufo serve image",
                     "Serve image generation and editing (Qwen-Image-2.1 or "
                     "an image extension provider).");
    AddImageOptions(parser, &image);
    // Edits accept up to 20 MiB of reference images; the 8 MiB default
    // rejected an 8-reference edit with 413. A leading --max-request-bytes
    // keeps its value.
    if (server_config.max_request_body_bytes ==
        static_cast<std::size_t>(8) * 1024 * 1024)
      server_config.max_request_body_bytes = 32ULL << 20;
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
    return run_server(std::move(image), &declared_options);
  }
  if (subcommand == "video") {
    server::VideoServeConfig video;
    video.manifest = DefaultH3SourceManifest();

    gufo::cli::ArgParser video_parser(
        "gufo serve video", "Start the MiniMax H3 video generation server.");
    video_parser.AddOption("-m", "--model", "DIR",
                           "Operator-supplied MiniMax H3 directory", "Model",
                           &video.model);
    video_parser.AddOption("", "--root", "DIR",
                           "Storage root for persistent video jobs", "Storage",
                           &video.root);
    video_parser.AddOption("", "--manifest", "PATH",
                           "Pinned H3 manifest override", "Storage",
                           &video.manifest);
    video_parser.AddOption("", "--ttl", "SEC",
                           "Completed-artifact TTL in seconds", "Storage",
                           &video.ttl_seconds);
    AddServedModelNamesOption(video_parser, &video.served_model_names);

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
    return run_server(std::move(video), nullptr);
  }
  if (subcommand == "tts" || subcommand == "asr") {
    const bool is_tts = subcommand == "tts";
    server::SpeechServeConfig speech;
    speech.tts = is_tts;
    speech.context = is_tts ? 4096U : 1024U;
    ArgParser parser("gufo serve " + subcommand,
                     is_tts ? "Serve Qwen3-TTS speech synthesis."
                            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, is_tts, &speech);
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
    return run_server(std::move(speech), &declared_options);
  }

  // Default to LLM server
  server::TextServeConfig text;
  std::string draft_policy;
  // Parsed for the deprecated options only; never used.
  std::size_t draft_tokens = 7;
  std::size_t min_draft_tokens = 1;
  std::size_t prefill_chunk_tokens = 0;
  // Defaults to --max-pending after parsing unless supplied.
  text.max_pending_requests_per_client = 0;

  gufo::cli::ArgParser llm_parser(
      "gufo serve llm",
      "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");
  llm_parser.AddOption("-m", "--model", "PATH",
                       "Path to GGUF model file (required)", "Model",
                       &text.model);
  llm_parser.AddOption(
      "", "--mmproj", "PATH",
      "Qwen BF16 vision sidecar (auto-discovered beside model)", "Model",
      &text.vision_model_path);
  llm_parser.AddCustomOption(
      "", "--served-model-name", "ID",
      "Model identifier exposed by the OpenAI API (repeatable; the first "
      "is primary)",
      "Model",
      [&served_model_names = text.served_model_names](
          std::string_view, std::string_view value, std::string* err) {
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
      "Context tokens per session (default: 0 = model native context)", "Model",
      &text.max_context);
  llm_parser.AddFlag("", "--enable-yarn",
                     "Flash-Next: YaRN for --context above the native "
                     "262144; each session stays native until it holds more "
                     "than 262144 tokens",
                     "Model", &text.enable_yarn);
  llm_parser.AddOption(
      "-n", "--max-tokens", "N",
      "Default new-token limit (default: -1 = until EOS or context full)",
      "Sampling Defaults", &text.max_tokens);
  RegisterSamplingOptions(llm_parser, &text.sampling, "Sampling Defaults", true,
                          true);
  llm_parser.AddOption(
      "", "--think", "MODE",
      "Default reasoning mode: on, off, or auto (default: model)",
      "Reasoning Defaults", &text.reasoning_mode);
  llm_parser.AddOption(
      "", "--reasoning-effort", "LEVEL",
      "Default effort: auto, minimal, low, medium, high, xhigh, or max",
      "Reasoning Defaults", &text.reasoning_effort);
  llm_parser.AddOption("", "--preserve-thinking", "MODE",
                       "Replay prior reasoning: on, off, or auto",
                       "Reasoning Defaults", &text.preserve_thinking);
  llm_parser.AddOption(
      "", "--reasoning-budget", "N",
      "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
      "(default: -1)",
      "Reasoning Defaults", &text.reasoning_budget);
  llm_parser.AddOption("", "--speculative", "MODE",
                       "HTTP draft backend: dspark, dflash2, mtp, or off",
                       "Speculative", &text.speculative_backend);
  llm_parser.AddOption("", "--dflash-model", "PATH",
                       "Path to Qwen DFlash2 GGUF file", "Speculative",
                       &text.dflash_model_path);
  llm_parser.AddOption(
      "", "--draft-policy", "POLICY",
      "Deprecated and ignored: each model sets its draft length", "Speculative",
      &draft_policy);
  llm_parser.AddOption("", "--dspark-model", "PATH",
                       "Path to DeepSeek V4 Flash DSpark support GGUF file",
                       "Speculative", &text.dspark_model_path);
  llm_parser.AddOption(
      "", "--mtp-model", "PATH",
      "Path to the Qwen MTP draft GGUF (Qwen3.8-Flash-Next: the "
      "mtp-...-shared-*.gguf sidecar)",
      "Speculative", &text.mtp_model_path);
  llm_parser.AddOption(
      "-d", "--draft-tokens", "N",
      "Deprecated and ignored: each model sets its draft length", "Speculative",
      &draft_tokens);

  llm_parser.AddOption(
      "", "--min-draft-tokens", "N",
      "Deprecated and ignored: each model sets its draft length", "Speculative",
      &min_draft_tokens);
  llm_parser.AddOption(
      "", "--prefill-chunk", "N",
      "Deprecated and ignored: prompts beside decoders are split by layers",
      "Scheduling", &prefill_chunk_tokens);
  llm_parser.AddOption("", "--max-pending", "N",
                       "Maximum queued generation requests; 0 rejects when "
                       "every session is busy (default: 16)",
                       "Scheduling", &text.max_pending_requests);
  llm_parser.AddOption(
      "", "--max-pending-per-client", "N",
      "Maximum queued requests per client IP (default: --max-pending)",
      "Scheduling", &text.max_pending_requests_per_client);
  llm_parser.AddOption(
      "", "--request-timeout-ms", "MS",
      "Queue plus generation timeout; 0 disables it (default: 0)", "Scheduling",
      &text.request_timeout_ms);
  llm_parser.AddOption(
      "", "--stall-timeout-ms", "MS",
      "Exit as device_lost when generation makes no progress for this "
      "long; at least 60000, 0 disables it (default: 0)",
      "Scheduling", &text.stall_timeout_ms);
  llm_parser.AddOption("", "--max-output-bytes", "N",
                       "Maximum generated bytes per request (default: 1048576)",
                       "Scheduling", &text.max_output_bytes);
  llm_parser.AddOption(
      "", "--max-buffered-output-bytes", "N",
      "Maximum queued stream bytes per request (default: 65536)", "Scheduling",
      &text.max_buffered_output_bytes);
  llm_parser.AddOption(
      "", "--max-buffered-output-total", "N",
      "Maximum queued stream bytes across requests (default: 262144)",
      "Scheduling", &text.max_buffered_output_bytes_total);
  AddCacheRamOption(llm_parser, &text.cache_ram);
  llm_parser.AddOption("", "--cache-disk", "DIR",
                       "Opt-in restart-safe continuation cache directory "
                       "(Flash-Next: owned by one process)",
                       "Cache", &text.cache_disk_directory);
  llm_parser.AddOption("", "--cache-disk-bytes", "N",
                       "Retained disk-cache byte budget (default: " +
                           std::to_string(text.cache_disk_bytes) + ")",
                       "Cache", &text.cache_disk_bytes);
  llm_parser.AddOption(
      "", "--cache-disk-staging-bytes", "N",
      "Flash-Next: pinned disk transfer buffer allocated at startup within "
      "the RAM ceiling, not a checkpoint size limit (default: 0 = 8 MiB). "
      "Other models: RAM limit for queued snapshots and each disk read "
      "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
      "Cache", &text.cache_disk_staging_bytes);
  llm_parser.AddFlag("", "--log-progress",
                     "Log live prefill and decode progress (needs "
                     "--log-level=info or debug)",
                     "Logging", &text.log_progress);
  llm_parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging",
                       &text.trace_path);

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
    text.max_pending_requests_per_client = text.max_pending_requests;
  }
  text.sampling_supplied = SamplingOptionsSupplied(llm_parser);
  text.prefill_chunk_given = llm_parser.WasSupplied("--prefill-chunk");
  text.draft_tokens_given = llm_parser.WasSupplied("--draft-tokens");
  text.min_draft_tokens_given = llm_parser.WasSupplied("--min-draft-tokens");
  text.draft_policy_given = llm_parser.WasSupplied("--draft-policy");
  // As `gufo --version` prints it; CMake defines both for this target.
  text.served_version = GUFO_RELEASE_VERSION " (" GUFO_REVISION ")";
  return run_server(std::move(text), &provider_options);
}

}  // namespace gufo::cli
